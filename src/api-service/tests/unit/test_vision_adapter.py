"""Unit tests for vision_adapter.py (PyTorch / timm checkpoint version).

Prediction-logic tests use a fake model; loader tests use a tiny real
checkpoint (tests/tiny_model.py). See also test_vision_preprocessing.py, which
checks the exact preprocessing numbers.
"""
import os
import shutil
import subprocess
import sys

import pytest
import torch
from PIL import Image

import vision_adapter
from tests.conftest import FAKE_LOGITS, FakeModel
from tests.tiny_model import CLASSES as TINY_CLASSES

# ---------- predict_palm ----------


def test_predict_palm_returns_top1_and_sorted_top5(fake_model, jpeg_bytes):
    result = vision_adapter.predict_palm(jpeg_bytes)

    assert result["species"] == "Sabal palmetto"
    assert result["mock"] is False
    assert len(result["top5"]) == 5
    assert [c["species"] for c in result["top5"][:3]] == ["Sabal palmetto", "Sabal minor", "Serenoa repens"]
    confidences = [c["confidence"] for c in result["top5"]]
    assert confidences == sorted(confidences, reverse=True)
    assert result["confidence"] == confidences[0]


def test_predict_palm_confidences_are_softmax_probabilities(fake_model, png_bytes):
    result = vision_adapter.predict_palm(png_bytes)

    expected = torch.tensor([FAKE_LOGITS]).softmax(dim=1)[0]
    assert result["confidence"] == pytest.approx(float(expected.max()))
    assert all(0.0 <= c["confidence"] <= 1.0 for c in result["top5"])


def test_predict_palm_sends_one_preprocessed_rgb_image(fake_model, png_bytes):
    vision_adapter.predict_palm(png_bytes)

    # 64x48 PNG -> preprocess (resize to 32x32) -> a batch of 1 RGB image
    assert tuple(fake_model.seen_batches[0].shape) == (1, 3, 32, 32)


def test_predict_palm_top_k_capped_by_number_of_classes(monkeypatch, jpeg_bytes):
    model = FakeModel([0.3, 0.7])

    def preprocess(image):
        return torch.zeros(3, 8, 8)

    monkeypatch.setattr(vision_adapter, "load_vision_model", lambda: (model, preprocess, ["A", "B"]))

    result = vision_adapter.predict_palm(jpeg_bytes)

    assert [c["species"] for c in result["top5"]] == ["B", "A"]


def test_predict_palm_does_not_load_model_for_empty_upload(monkeypatch):
    monkeypatch.setattr(vision_adapter, "load_vision_model",
                        lambda: pytest.fail("model should not load for an empty upload"))
    with pytest.raises(ValueError, match="empty"):
        vision_adapter.predict_palm(b"")


# ---------- load_vision_model ----------


def test_load_model_builds_eval_model_from_checkpoint(model_dir):
    model_dir()

    model, preprocess, classes = vision_adapter.load_vision_model()

    assert classes == TINY_CLASSES
    assert model.training is False  # eval mode: no dropout / batch-norm updates
    assert model.num_classes == len(TINY_CLASSES)


def test_load_model_preprocess_uses_checkpoint_input_size(model_dir):
    model_dir(input_size=48)
    _, preprocess, _ = vision_adapter.load_vision_model()

    tensor = preprocess(Image.new("RGB", (300, 200)))

    assert tuple(tensor.shape) == (3, 48, 48)


def test_load_model_rejects_class_count_mismatch(model_dir):
    model_dir(classes=TINY_CLASSES[:2], num_classes=3)  # 2 labels, 3 outputs
    with pytest.raises(ValueError, match="do not match"):
        vision_adapter.load_vision_model()


def test_load_model_is_cached(model_dir, monkeypatch):
    model_dir()
    calls = []
    real_load = torch.load
    monkeypatch.setattr(torch, "load", lambda *a, **k: calls.append(a) or real_load(*a, **k))

    vision_adapter.load_vision_model()
    vision_adapter.load_vision_model()

    assert len(calls) == 1  # the checkpoint is read from disk only once


# ---------- which model folder: selected_model/selected_model_name.txt ----------

def _repo_with_selection(root, text):
    (root / "selected_model").mkdir(parents=True)
    (root / "selected_model" / "selected_model_name.txt").write_text(text)
    code_dir = root / "src" / "api-service"
    code_dir.mkdir(parents=True)
    return code_dir


def test_selected_model_dir_follows_the_selection_file(tmp_path):
    code_dir = _repo_with_selection(tmp_path, "v2/some_run/model.pt\n")
    assert vision_adapter._selected_model_dir(code_dir) == tmp_path / "models" / "v2" / "some_run"


def test_selected_model_dir_rejects_an_invalid_selection(tmp_path):
    code_dir = _repo_with_selection(tmp_path, "../../etc/passwd")
    with pytest.raises(ValueError, match="Invalid selected model path"):
        vision_adapter._selected_model_dir(code_dir)


def test_selected_model_dir_without_a_checkout_has_no_model(tmp_path):
    # No selected_model/ above this folder: the API starts, /api/identify answers 503
    assert vision_adapter._selected_model_dir(tmp_path) == vision_adapter.Path("models")


def test_module_imports_outside_the_repo_layout(tmp_path):
    """The CI test image keeps the code in /app with no MODEL_DIR: importing must not crash."""
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy(vision_adapter.__file__, app)
    env = {k: v for k, v in os.environ.items() if k != "MODEL_DIR"}
    result = subprocess.run(
        [sys.executable, "-c", "import vision_adapter; print(vision_adapter.MODEL_DIR)"],
        cwd=app, env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "models"
