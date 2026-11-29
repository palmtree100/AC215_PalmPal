"""Integration tests: real training + evaluation runs on a tiny dataset.

train.main() and evaluate.main() run unchanged (real timm model, real DataLoaders,
real optimizer, real files written) — only the scale is tiny: 3 species x 6
training images, timm's ~100K-parameter ``test_efficientnet``, 2 epochs, CPU.

The last test checks the train/serve contract: a model.pt written by train.py
must load and predict through the API service's own vision_adapter.py.
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

import evaluate
import train
from tests.conftest import CLASSES, jpeg_bytes

pytestmark = pytest.mark.integration

API_VISION_ADAPTER = Path(__file__).resolve().parents[3] / "api-service" / "vision_adapter.py"


@pytest.fixture
def fake_wandb(monkeypatch):
    log = SimpleNamespace(init=None, logs=[], finished=False)
    mod = ModuleType("wandb")
    mod.init = lambda **kw: setattr(log, "init", kw)
    mod.log = lambda data: log.logs.append(data)
    mod.finish = lambda: setattr(log, "finished", True)
    monkeypatch.setitem(sys.modules, "wandb", mod)
    return log


@pytest.mark.parametrize("unfreeze, samples_per_class", [
    (0, 0),      # frozen backbone, all training images (head-only baseline)
    (2, 4),      # fine-tune the top 2 layers on 4 images/class (backbone gets its own LR group)
])
def test_train_writes_checkpoint_metrics_and_history(tiny_config, monkeypatch, unfreeze, samples_per_class):
    monkeypatch.setattr(train, "UNFREEZE", unfreeze)
    monkeypatch.setattr(train, "SAMPLES_PER_CLASS", samples_per_class)

    train.main()

    out = tiny_config
    ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    assert ckpt["classes"] == CLASSES and ckpt["num_classes"] == 3
    assert ckpt["timm_name"] == "test_efficientnet" and ckpt["input_size"] == 32

    metrics = json.loads((out / "metrics.json").read_text())
    assert 0.0 <= metrics["test_top1"] <= metrics["test_top5"] <= 1.0
    assert metrics["config"]["n_train"] == (samples_per_class * 3 if samples_per_class else 18)
    assert (metrics["config"]["lr_backbone"] is not None) == (unfreeze > 0)

    history = json.loads((out / "history.json").read_text())
    assert 1 <= len(history["val_loss"]) <= train.EPOCHS


def test_train_logs_to_wandb_when_enabled(tiny_config, monkeypatch, fake_wandb):
    monkeypatch.setattr(train, "USE_WANDB", True)
    monkeypatch.setenv("WANDB_TAGS", "v2+arch")

    train.main()

    assert fake_wandb.init["name"] == "test_run" and fake_wandb.init["tags"] == ["v2", "arch"]
    assert sum(1 for entry in fake_wandb.logs if "val_loss" in entry) == train.EPOCHS
    assert "test_macro_f1" in fake_wandb.logs[-1] and fake_wandb.finished


def test_train_stops_early_when_val_loss_stops_improving(tiny_config, monkeypatch):
    monkeypatch.setattr(train, "EPOCHS", 6)
    monkeypatch.setattr(train, "PATIENCE", 1)
    monkeypatch.setattr(train, "LR", 0.0)            # nothing learns -> val loss never improves
    monkeypatch.setattr(train, "FT_LR", 0.0)

    train.main()

    history = json.loads((tiny_config / "history.json").read_text())
    assert len(history["val_loss"]) == 2              # epoch 1 sets the best, epoch 2 triggers the stop


@pytest.fixture
def trained_model(tiny_config):
    train.main()
    return tiny_config


def run_evaluate(monkeypatch, model_dir, data_dir, output, min_f1):
    monkeypatch.setattr(sys, "argv", [
        "evaluate.py", "--model-dir", str(model_dir), "--data-dir", str(data_dir),
        "--output", str(output), "--min-macro-f1", str(min_f1), "--batch-size", "4", "--num-workers", "0"])
    monkeypatch.setattr(evaluate, "pick_device", lambda: torch.device("cpu"))
    evaluate.main()


@pytest.mark.parametrize("min_f1, passes", [(0.0, True), (1.01, False)])
def test_evaluate_quality_gate(trained_model, tiny_dataset, tmp_path, monkeypatch, min_f1, passes):
    output = tmp_path / "eval" / "eval_metrics.json"

    if passes:
        run_evaluate(monkeypatch, trained_model, tiny_dataset, output, min_f1)
    else:
        with pytest.raises(SystemExit) as exit_info:
            run_evaluate(monkeypatch, trained_model, tiny_dataset, output, min_f1)
        assert exit_info.value.code == 1               # a failing gate fails the pipeline step

    metrics = json.loads(output.read_text())           # metrics are written either way
    assert metrics["n_images"] == 6 and metrics["passed_quality_gate"] is passes


def test_evaluate_refuses_mismatched_species(trained_model, tiny_dataset, tmp_path, monkeypatch):
    (tiny_dataset / "test" / "zz_extra_species").mkdir()
    (tiny_dataset / "test" / "zz_extra_species" / "0.jpg").write_bytes(jpeg_bytes())

    with pytest.raises(SystemExit, match="don't match"):
        run_evaluate(monkeypatch, trained_model, tiny_dataset, tmp_path / "m.json", 0.0)


@pytest.mark.parametrize("mps, cuda, expected", [(False, True, "cuda"), (True, False, "mps"), (False, False, "cpu")])
def test_evaluate_pick_device(monkeypatch, mps, cuda, expected):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert evaluate.pick_device().type == expected


@pytest.mark.skipif(not API_VISION_ADAPTER.exists(), reason="api-service not found next to model-training")
def test_trained_checkpoint_loads_in_the_api_vision_adapter(trained_model, monkeypatch):
    """Train/serve contract: what train.py saves is exactly what the API knows how to serve."""
    spec = importlib.util.spec_from_file_location("api_vision_adapter", API_VISION_ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    monkeypatch.setattr(adapter, "MODEL_DIR", trained_model)

    result = adapter.predict_palm(jpeg_bytes((200, 30, 30)))

    assert result["species"] in CLASSES and result["mock"] is False
    assert [c["species"] for c in result["top5"]] and len(result["top5"]) == 3
    assert sum(c["confidence"] for c in result["top5"]) == pytest.approx(1.0, abs=1e-5)
