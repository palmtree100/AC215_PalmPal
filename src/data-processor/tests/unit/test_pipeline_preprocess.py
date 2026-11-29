"""Unit test for pipeline_preprocess.py: downloads -> extend.py with the right env -> upload.

Cloud Storage and the extend.py subprocess are replaced by recorders, so the test
checks the step's wiring (which file goes where, which settings reach extend.py).
"""
import sys

import pytest

import pipeline_preprocess


@pytest.mark.parametrize("extra_args, val, test", [
    ([], "100", "100"),                                            # defaults
    (["--val-per-class", "50", "--test-per-class", "25"], "50", "25"),
])
def test_preprocess_step_wiring(monkeypatch, extra_args, val, test):
    log = []
    monkeypatch.setattr(pipeline_preprocess, "download_prefix", lambda uri, dest: log.append(("prefix", uri)) or 3)
    monkeypatch.setattr(pipeline_preprocess, "download_file", lambda uri, dest: log.append(("file", uri, dest.name)))
    monkeypatch.setattr(pipeline_preprocess, "upload_dir", lambda src, uri: log.append(("upload", uri)) or 3)
    runs = []
    monkeypatch.setattr(pipeline_preprocess.subprocess, "run",
                        lambda cmd, env, check: runs.append((cmd, env, check)))
    monkeypatch.setattr(sys, "argv", [
        "pipeline_preprocess.py", "--raw-uri", "gs://b/data/raw", "--manifest-uri", "gs://b/data/manifest.csv",
        "--species-uri", "gs://b/data/species.csv", "--frozen-splits-uri", "gs://b/v1/splits.csv",
        "--output-uri", "gs://b/pipeline/out", *extra_args])

    pipeline_preprocess.main()

    assert log == [
        ("prefix", "gs://b/data/raw"),
        ("file", "gs://b/data/manifest.csv", "manifest.csv"),
        ("file", "gs://b/data/species.csv", "species.csv"),
        ("file", "gs://b/v1/splits.csv", "frozen_splits.csv"),
        ("upload", "gs://b/pipeline/out"),
    ]
    cmd, env, check = runs[0]
    assert cmd[-1].endswith("extend.py") and check is True     # a failed extend.py fails the step
    assert env["FROZEN_SPLITS"].endswith("frozen_splits.csv")
    assert (env["VAL_PER_CLASS"], env["TEST_PER_CLASS"]) == (val, test)


def test_missing_required_argument_exits(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pipeline_preprocess.py", "--raw-uri", "gs://b/raw"])
    with pytest.raises(SystemExit):
        pipeline_preprocess.main()
