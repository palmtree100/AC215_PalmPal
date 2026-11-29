"""Unit tests for summarize_benchmark.py (the MS3 comparison table)."""
import csv
import json
import sys

import pytest

import summarize_benchmark as sb


def write_run(models_dir, name, f1, epochs=25, val_loss=None, **cfg):
    d = models_dir / name
    d.mkdir(parents=True)
    config = {"model": "efficientnetb0", "epochs": epochs, "unfreeze": 0, "samples_per_class": 400,
              "n_train": 12800, "data_version": "v2", **cfg}
    (d / "metrics.json").write_text(json.dumps({
        "run_name": name, "config": config,
        "test_top1": 0.5, "test_top5": 0.8, "test_macro_f1": f1}))
    if val_loss is not None:
        (d / "history.json").write_text(json.dumps({"val_loss": val_loss}))


@pytest.mark.parametrize("val_loss, epochs, expected_best, expected_cut_off", [
    ([1.0, 0.8, 0.9, 0.95], 25, 2, ""),          # early stopping: best epoch 2 of 4
    ([1.0, 0.8, 0.7], 3, 3, "YES"),              # best = last = epoch limit -> still improving
    ([1.0, 0.8, 0.7], 25, 3, ""),                # best = last, but stopped before the limit
])
def test_load_runs_reads_epochs_and_cut_off_flag(tmp_path, val_loss, epochs, expected_best, expected_cut_off):
    write_run(tmp_path, "run_a", 0.6, epochs=epochs, val_loss=val_loss)

    (row,) = sb.load_runs(tmp_path)

    assert row["epochs_run"] == len(val_loss)
    assert row["best_epoch"] == expected_best
    assert row["still_improving"] == expected_cut_off


def test_load_runs_without_history_and_with_all_samples(tmp_path):
    write_run(tmp_path, "run_b", 0.5, samples_per_class=0)

    (row,) = sb.load_runs(tmp_path)

    assert row["epochs_run"] is None and row["best_epoch"] is None
    assert row["samples_per_class"] == "all"         # 0 in the config means "all images"


def test_load_runs_finds_nested_version_folders(tmp_path):
    write_run(tmp_path / "v1", "old_run", 0.4)
    write_run(tmp_path / "v2", "new_run", 0.6)
    assert sorted(r["run_name"] for r in sb.load_runs(tmp_path)) == ["new_run", "old_run"]


@pytest.mark.parametrize("key, value, expected", [
    ("test_macro_f1", 0.61449, "0.614"),
    ("test_top1", 1, "1.000"),
    ("test_top5", None, "-"),
    ("model", "convnext_tiny", "convnext_tiny"),
    ("unfreeze", 16, "16"),
])
def test_fmt(key, value, expected):
    assert sb.fmt(key, value) == expected


def test_main_sorts_by_macro_f1_and_writes_csv(tmp_path, monkeypatch, capsys):
    write_run(tmp_path, "mid", 0.55)
    write_run(tmp_path, "best", 0.61)
    write_run(tmp_path, "unknown", None)
    write_run(tmp_path, "worst", 0.40)
    monkeypatch.setattr(sys, "argv", ["summarize_benchmark.py", "--models-dir", str(tmp_path)])

    sb.main()

    with open(tmp_path / "benchmark_summary.csv") as f:
        names = [r["run_name"] for r in csv.DictReader(f)]
    assert names == ["best", "mid", "worst", "unknown"]       # best first, missing F1 last
    table = capsys.readouterr().out
    assert table.startswith("| Run | Model |") and "| best |" in table


def test_main_with_no_runs_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["summarize_benchmark.py", "--models-dir", str(tmp_path)])
    with pytest.raises(SystemExit, match="No <run>/metrics.json"):
        sb.main()
