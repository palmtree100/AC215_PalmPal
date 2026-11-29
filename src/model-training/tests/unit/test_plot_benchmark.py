"""Smoke test for plot_benchmark.py: given the 11 MS3 benchmark runs, it writes the 4 figures.

The real run folders (models/v2/...) are not in git, so the test writes fake
metrics.json/history.json files with the same run names and checks that every
figure is produced as a non-empty PNG.
"""
import json

import pytest

import plot_benchmark as pb

RUNS = [
    "vertex_arch_efficientnet_b0_n400_v2", "vertex_arch_efficientnet_b3_n400_v2",
    "vertex_arch_densenet121_n400_v2", "vertex_arch_convnext_tiny_n400_v2",
    "vertex_arch_resnet50_n400_v2", "vertex_ft_efficientnet_b0_uf4_n400_v2",
    "vertex_ft_efficientnet_b0_uf8_n400_v2", "vertex_ft_efficientnet_b0_uf16_n400_v2",
    "vertex_ds_efficientnet_b0_n100_v2", "vertex_ds_efficientnet_b0_n200_v2",
    "vertex_ds_efficientnet_b0_n800_v2",
]


@pytest.fixture
def fake_runs(tmp_path, monkeypatch):
    for i, run in enumerate(RUNS):
        d = tmp_path / "runs" / run
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(
            {"test_macro_f1": 0.45 + i * 0.01, "test_top1": 0.5, "config": {"epochs": 25}}))
        (d / "history.json").write_text(json.dumps({"val_loss": [1.0, 0.9, 0.8 - i * 0.001]}))
    monkeypatch.setattr(pb, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(pb, "OUT", tmp_path / "figures")
    return tmp_path / "figures"


def test_load_reads_scores_and_best_epoch(fake_runs):
    r = pb.load("vertex_arch_efficientnet_b0_n400_v2")
    assert r == {"f1": 0.45, "top1": 0.5, "epochs": 3, "best": 3, "max_epochs": 25}


@pytest.mark.parametrize("plot, filename", [
    (pb.plot_arch, "arch.png"),
    (pb.plot_finetune, "finetune.png"),
    (pb.plot_datascale, "datascale.png"),
    (pb.plot_levers, "levers.png"),
])
def test_each_figure_is_written(fake_runs, plot, filename):
    plot()

    png = fake_runs / filename
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 1000
