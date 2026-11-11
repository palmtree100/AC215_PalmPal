"""Aggregate PalmPal benchmark runs into one comparison table.

Scans a models directory for <run>/metrics.json files (written by train.py) and prints
a Markdown table sorted by macro-F1 — the headline numbers for the MS3 presentation.
Also writes benchmark_summary.csv next to the models dir.

Usage (from repo root):
  uv run --project src/model-training python src/model-training/summarize_benchmark.py
  uv run --project src/model-training python src/model-training/summarize_benchmark.py --models-dir models
"""
import argparse
import csv
import json
from pathlib import Path

COLUMNS = [
    ("run_name", "Run"),
    ("model", "Model"),
    ("data_version", "Data"),
    ("unfreeze", "Unfreeze"),
    ("samples_per_class", "Imgs/class"),
    ("n_train", "Train imgs"),
    ("epochs_run", "Epochs"),
    ("best_epoch", "Best ep."),
    ("still_improving", "Cut off?"),
    ("test_top1", "Top-1"),
    ("test_top5", "Top-5"),
    ("test_macro_f1", "Macro-F1"),
]


def load_runs(models_dir):
    rows = []
    for metrics_path in sorted(models_dir.rglob("metrics.json")):   # models/<run>/ or models/<ver>/<run>/
        with metrics_path.open() as f:
            m = json.load(f)
        cfg = m.get("config", {})
        epochs_run = best_epoch = None
        hist_path = metrics_path.parent / "history.json"
        if hist_path.exists():
            val_loss = json.loads(hist_path.read_text()).get("val_loss", [])
            if val_loss:
                epochs_run = len(val_loss)
                best_epoch = min(range(len(val_loss)), key=val_loss.__getitem__) + 1
        # "Cut off": best epoch was the LAST epoch AND training hit the epoch limit,
        # i.e. it was still improving when stopped (early stopping never triggered).
        cut_off = (best_epoch is not None and best_epoch == epochs_run == cfg.get("epochs"))
        rows.append({
            "run_name": m.get("run_name", metrics_path.parent.name),
            "model": cfg.get("model", "?"),
            "data_version": cfg.get("data_version", "v1"),
            "unfreeze": cfg.get("unfreeze", "?"),
            "samples_per_class": cfg.get("samples_per_class", "?") or "all",
            "n_train": cfg.get("n_train", "?"),
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "still_improving": "YES" if cut_off else "",
            "test_top1": m.get("test_top1"),
            "test_top5": m.get("test_top5"),
            "test_macro_f1": m.get("test_macro_f1"),
        })
    return rows


def fmt(key, val):
    if val is None:
        return "-"
    if key in ("test_top1", "test_top5", "test_macro_f1") and isinstance(val, (int, float)):
        return f"{val:.3f}"
    return str(val)


def print_markdown(rows):
    headers = [label for _, label in COLUMNS]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join("---" for _ in headers) + "|")
    for r in rows:
        print("| " + " | ".join(fmt(key, r[key]) for key, _ in COLUMNS) + " |")


def write_csv(rows, out_path):
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([key for key, _ in COLUMNS])
        for r in rows:
            writer.writerow([r[key] for key, _ in COLUMNS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models", help="dir containing <run>/metrics.json")
    args = ap.parse_args()

    models_dir = Path(args.models_dir)
    rows = load_runs(models_dir)
    if not rows:
        raise SystemExit(f"No <run>/metrics.json found under {models_dir}/")

    # sort best macro-F1 first (None last)
    rows.sort(key=lambda r: (r["test_macro_f1"] is None, -(r["test_macro_f1"] or 0)))

    print_markdown(rows)
    out_path = models_dir / "benchmark_summary.csv"
    write_csv(rows, out_path)
    print(f"\nWrote {out_path} ({len(rows)} runs)")


if __name__ == "__main__":
    main()
