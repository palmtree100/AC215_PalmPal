"""Unit tests for the cloud entrypoints: Vertex pipeline steps and the Vertex custom-job task.

Each one downloads inputs, runs train.py / evaluate.py as a subprocess with settings
in environment variables, then uploads outputs. Cloud Storage and the subprocess are
replaced by recorders, so these tests check the wiring: which settings reach the
training script, and that failures propagate.
"""
import sys
from types import SimpleNamespace

import pytest

import pipeline_evaluate
import pipeline_train
from trainer import task


@pytest.fixture
def recorder(monkeypatch):
    rec = SimpleNamespace(downloads=[], uploads=[], runs=[], returncode=0)

    def run(cmd, env=None, check=False):
        rec.runs.append(SimpleNamespace(cmd=cmd, env=env or {}, check=check))
        return SimpleNamespace(returncode=rec.returncode)

    for module in (pipeline_train, pipeline_evaluate):
        monkeypatch.setattr(module, "download_prefix", lambda uri, dest: rec.downloads.append((uri, str(dest))) or 1)
        monkeypatch.setattr(module, "upload_dir", lambda src, uri: rec.uploads.append((str(src), uri)) or 1)
        monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(task.subprocess, "run", run)
    return rec


# --- pipeline_train --------------------------------------------------------

BASE_TRAIN_ARGS = ["pipeline_train.py", "--dataset-uri", "gs://b/ds", "--model-uri", "gs://b/model"]


@pytest.mark.parametrize("extra, expected_env, absent", [
    ([], {"MODEL": "efficientnet_b0.ra_in1k", "EPOCHS": "25", "UNFREEZE": "0",
          "PLATFORM": "vertex-pipeline"}, ["RUN_NAME", "USE_WANDB"]),
    (["--unfreeze", "16", "--epochs", "30", "--run-name", "uf16"],
     {"UNFREEZE": "16", "EPOCHS": "30", "RUN_NAME": "uf16"}, ["USE_WANDB"]),
    (["--wandb-key", "k123", "--wandb-tags", "v2+ft"],
     {"USE_WANDB": "true", "WANDB_API_KEY": "k123", "WANDB_TAGS": "v2+ft"}, []),
])
def test_pipeline_train_passes_settings_to_train_py(recorder, monkeypatch, extra, expected_env, absent):
    monkeypatch.setattr(sys, "argv", BASE_TRAIN_ARGS + extra)

    pipeline_train.main()

    (run,) = recorder.runs
    assert run.cmd[-1].endswith("train.py") and run.check is True
    assert all(run.env[k] == v for k, v in expected_env.items())
    assert all(k not in run.env for k in absent)
    assert recorder.downloads[0][0] == "gs://b/ds"
    assert recorder.uploads[0][1] == "gs://b/model"


# --- pipeline_evaluate -----------------------------------------------------

@pytest.mark.parametrize("returncode", [0, 1])
def test_pipeline_evaluate_uploads_metrics_even_when_gate_fails(recorder, monkeypatch, returncode):
    recorder.returncode = returncode
    monkeypatch.setattr(sys, "argv", ["pipeline_evaluate.py", "--dataset-uri", "gs://b/ds/",
                                      "--model-uri", "gs://b/model", "--evaluation-uri", "gs://b/eval",
                                      "--min-macro-f1", "0.3"])

    with pytest.raises(SystemExit) as exit_info:
        pipeline_evaluate.main()

    assert exit_info.value.code == returncode                     # the step's status = the gate's result
    assert recorder.downloads[0][0] == "gs://b/ds/test"           # only the test split is downloaded
    assert recorder.uploads == [("/tmp/eval", "gs://b/eval")]     # uploaded in both cases
    assert recorder.runs[0].cmd[-2:] == ["--min-macro-f1", "0.3"]


# --- vertex/package/trainer/task.py ----------------------------------------

@pytest.mark.parametrize("uri, expected", [
    ("gs://palmpal/data/v2/processed", "/gcs/palmpal/data/v2/processed"),
    ("/already/local", "/already/local"),
])
def test_gcs_to_fuse(uri, expected):
    assert task.gcs_to_fuse(uri) == expected


@pytest.mark.parametrize("has_gsutil", [True, False])
def test_copy_from_gcs_uses_gsutil_or_fuse_mount(monkeypatch, recorder, tmp_path, has_gsutil):
    monkeypatch.setattr(task.shutil, "which", lambda name: "/usr/bin/gsutil" if has_gsutil else None)
    copies = []
    monkeypatch.setattr(task.shutil, "copytree", lambda src, dst, dirs_exist_ok: copies.append((src, dst)))

    task.copy_from_gcs("gs://b/data/", str(tmp_path / "data"))

    if has_gsutil:
        assert recorder.runs[0].cmd[:2] == ["gsutil", "-m"] and recorder.runs[0].cmd[-2] == "gs://b/data/*"
        assert copies == []
    else:
        assert copies == [("/gcs/b/data", str(tmp_path / "data"))] and recorder.runs == []


@pytest.mark.parametrize("has_gsutil", [True, False])
def test_copy_to_gcs_uses_gsutil_or_fuse_mount(monkeypatch, recorder, has_gsutil):
    monkeypatch.setattr(task.shutil, "which", lambda name: "/usr/bin/gsutil" if has_gsutil else None)
    copies = []
    monkeypatch.setattr(task.shutil, "copytree", lambda src, dst, dirs_exist_ok: copies.append((src, dst)))

    task.copy_to_gcs("/tmp/model_out", "gs://b/model/run1")

    if has_gsutil:
        assert recorder.runs[0].cmd[-1] == "gs://b/model/run1/"
    else:
        assert copies == [("/tmp/model_out", "/gcs/b/model/run1")]


@pytest.mark.parametrize("model_out, aip_dir, expected_dest", [
    ("gs://b/model/run1", None, "gs://b/model/run1"),
    ("", "gs://b/aip", "gs://b/aip"),          # Vertex's default output folder
    ("", None, None),                          # nowhere to upload -> artifacts stay local
])
def test_task_main_trains_then_uploads(monkeypatch, recorder, model_out, aip_dir, expected_dest):
    copied = []
    monkeypatch.setattr(task, "copy_from_gcs", lambda src, dst: copied.append(("from", src)))
    monkeypatch.setattr(task, "copy_to_gcs", lambda src, dst: copied.append(("to", dst)))
    if aip_dir:
        monkeypatch.setenv("AIP_MODEL_DIR", aip_dir)
    else:
        monkeypatch.delenv("AIP_MODEL_DIR", raising=False)
    argv = ["task.py", "--data-uri", "gs://b/data", "--model", "convnext_tiny", "--wandb-key", "k",
            "--run-name", "r1", "--unknown-vertex-flag", "ignored"]
    if model_out:
        argv += ["--model-out", model_out]
    monkeypatch.setattr(sys, "argv", argv)

    task.main()

    env = recorder.runs[0].env
    settings = (env["MODEL"], env["PLATFORM"], env["USE_WANDB"], env["RUN_NAME"])
    assert settings == ("convnext_tiny", "vertex", "true", "r1")
    assert copied[0] == ("from", "gs://b/data")
    assert (copied[1:] == [("to", expected_dest)]) if expected_dest else (copied[1:] == [])
