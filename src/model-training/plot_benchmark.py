"""Plot the MS3 vision benchmark (dataset v2) from the saved results in models/v2/.

Writes four PNGs (for the README and slides) to docs/ms3/figures/:
  arch.png       macro-F1 of 5 frozen architectures (400 train imgs/species)
  finetune.png   macro-F1 vs share of EfficientNet-B0 unfrozen (head only, top 4/8/16 layers)
  datascale.png  macro-F1 vs training images per species (100/200/400/800, B0 frozen)
  levers.png     the headline: what each change buys over the frozen-B0 baseline

Every number is read from models/v2/<run>/metrics.json (and history.json for epoch notes).
  uv run --project src/model-training --extra plots python src/model-training/plot_benchmark.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "models" / "v2"
OUT = ROOT / "docs" / "ms3" / "figures"

# palette: one series hue + neutral inks (validated: contrast >= 3:1 on the surface)
SURFACE, INK, INK_2, GRID, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
})
B0 = "vertex_arch_efficientnet_b0_n400_v2"   # the shared baseline run (arch / finetune / datascale)


def load(run):
    m = json.loads((RUNS / run / "metrics.json").read_text())
    vl = json.loads((RUNS / run / "history.json").read_text())["val_loss"]
    best = min(range(len(vl)), key=vl.__getitem__) + 1
    return {"f1": m["test_macro_f1"], "top1": m["test_top1"], "epochs": len(vl), "best": best,
            "max_epochs": m["config"]["epochs"]}


def style(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def baseline_line(ax, value, label):
    ax.axhline(value, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(ax.get_xlim()[1], value + 0.004, label, color=INK_2, fontsize=8, ha="right", va="bottom")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def plot_arch():
    rows = [("EfficientNet-B0", B0), ("EfficientNet-B3", "vertex_arch_efficientnet_b3_n400_v2"),
            ("DenseNet-121", "vertex_arch_densenet121_n400_v2"),
            ("ConvNeXt-Tiny", "vertex_arch_convnext_tiny_n400_v2"),
            ("ResNet-50", "vertex_arch_resnet50_n400_v2")]
    data = sorted(((name, load(run)) for name, run in rows), key=lambda r: r[1]["f1"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    labels = []
    for i, (name, r) in enumerate(data):
        ax.barh(i, r["f1"], height=0.55, color=BLUE, zorder=2)
        near_limit = r["best"] >= r["max_epochs"] - 1        # best epoch at/just before the cap
        ax.text(r["f1"] + 0.006, i, f"{r['f1']:.3f}" + ("*" if near_limit else ""),
                va="center", color=INK, fontsize=9)
        labels.append(name)
    ax.set_yticks(range(len(data)), labels, color=INK)
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("Test macro-F1 (32 species)")
    style(ax, "Architecture: frozen backbones score within 4 points of each other",
          "ImageNet-1k weights, frozen backbone, 400 training images/species, dataset v2, Vertex AI T4")
    ax.text(0, -0.28, "* still improving near the 25-epoch limit (best epoch 24–25), so a slight underestimate",
            transform=ax.transAxes, color=INK_2, fontsize=8)
    save(fig, "arch.png")


def plot_finetune():
    # share of EfficientNet-B0's 4.0M weights that are trained (from set_trainability in train.py)
    pts = [(1, "head only", B0), (23, "top 4", "vertex_ft_efficientnet_b0_uf4_n400_v2"),
           (36, "top 8", "vertex_ft_efficientnet_b0_uf8_n400_v2"),
           (58, "top 16", "vertex_ft_efficientnet_b0_uf16_n400_v2")]
    xs, ys = [p[0] for p in pts], [load(p[2])["f1"] for p in pts]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    for x, (_, lab, _), y in zip(xs, pts, ys):
        ax.annotate(lab, (x, y), xytext=(0, -16), textcoords="offset points", ha="center",
                    color=INK_2, fontsize=8)
    for x, y in [(xs[0], ys[0]), (xs[-1], ys[-1])]:
        ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    color=INK, fontsize=9)
    ax.set_xlim(-3, 65)
    ax.set_ylim(0.40, 0.66)
    ax.set_xlabel("Share of EfficientNet-B0's weights trained (%)")
    ax.set_ylabel("Test macro-F1")
    style(ax, "Fine-tuning: every layer group unfrozen adds 2.5–3 points",
          "EfficientNet-B0, 400 training images/species, dataset v2; head LR 1e-3, backbone LR 1e-5")
    save(fig, "finetune.png")


def plot_datascale():
    pts = [(100, "vertex_ds_efficientnet_b0_n100_v2"), (200, "vertex_ds_efficientnet_b0_n200_v2"),
           (400, B0), (800, "vertex_ds_efficientnet_b0_n800_v2")]
    xs, ys = [p[0] for p in pts], [load(p[1])["f1"] for p in pts]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.plot(xs, ys, color=BLUE, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, zorder=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.minorticks_off()
    for x, y in [(xs[0], ys[0]), (xs[-1], ys[-1])]:
        ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 9), textcoords="offset points", ha="center",
                    color=INK, fontsize=9)
    ax.set_xlim(85, 940)
    ax.set_ylim(0.40, 0.66)
    ax.set_xlabel("Training images per species (doubling scale)")
    ax.set_ylabel("Test macro-F1")
    style(ax, "Data scaling: more photos help, with diminishing returns",
          "EfficientNet-B0, frozen backbone, dataset v2; same 100 val + 100 test images/species at every point")
    save(fig, "datascale.png")


def plot_levers():
    base = load(B0)["f1"]
    rows = [("Baseline: EfficientNet-B0, frozen, 400/species", base),
            ("Bigger frozen model (best: ConvNeXt-Tiny)", load("vertex_arch_convnext_tiny_n400_v2")["f1"]),
            ("2× the data (800/species)", load("vertex_ds_efficientnet_b0_n800_v2")["f1"]),
            ("Fine-tune top 16 layers of B0", load("vertex_ft_efficientnet_b0_uf16_n400_v2")["f1"])]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for i, (name, f1) in enumerate(reversed(rows)):
        ax.barh(i, f1, height=0.55, color=BLUE if f1 > base else INK_2, zorder=2)
        delta = "" if f1 == base else f"  (+{(f1 - base) * 100:.1f} pts)"
        ax.text(f1 + 0.006, i, f"{f1:.3f}{delta}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)], color=INK)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Test macro-F1 (32 species)")
    style(ax, "Fine-tuning beats a bigger model and twice the data",
          "Change in test macro-F1 over the frozen EfficientNet-B0 baseline, dataset v2")
    save(fig, "levers.png")


if __name__ == "__main__":
    plot_arch()
    plot_finetune()
    plot_datascale()
    plot_levers()
