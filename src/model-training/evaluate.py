"""PalmPal — evaluate a saved model.pt on a held-out split (default: test).

Rebuilds the model from the checkpoint alone (timm name, species list, input size, mean/std),
applies the SAME eval preprocessing as train.py (resize -> normalize), and reports top-1,
top-5 and macro-F1. Optionally acts as a quality gate: exits with an error if macro-F1 is
below --min-macro-f1, so a pipeline stops instead of passing on a bad model.

  python evaluate.py --model-dir models/v2/<run> --data-dir data/processed_v2 \
      --output eval_metrics.json --min-macro-f1 0.3
"""
import argparse
import json
import sys
from pathlib import Path

import timm
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="folder containing model.pt")
    ap.add_argument("--data-dir", required=True, help="processed dataset folder (has test/)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--output", default="eval_metrics.json")
    ap.add_argument("--min-macro-f1", type=float, default=0.0, help="quality gate (0 = off)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    ckpt = torch.load(Path(args.model_dir) / "model.pt", map_location="cpu", weights_only=False)
    model = timm.create_model(ckpt["timm_name"], pretrained=False, num_classes=ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    device = pick_device()
    model.to(device).eval()

    size = ckpt["input_size"]
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    ds = ImageFolder(str(Path(args.data_dir) / args.split), transform=tf)
    if ds.classes != ckpt["classes"]:
        raise SystemExit("ERROR: the dataset's species folders don't match the model's species list.")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    y_true, y_pred, top5_hits = [], [], 0
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device)).cpu()
            top5 = logits.topk(min(5, logits.size(1)), dim=1).indices  # < 5 classes: top-k = all
            top5_hits += (top5 == y.unsqueeze(1)).any(dim=1).sum().item()
            y_pred += logits.argmax(dim=1).tolist()
            y_true += y.tolist()

    n = len(y_true)
    metrics = {
        "split": args.split,
        "n_images": n,
        "model": ckpt["timm_name"],
        "top1": sum(int(a == b) for a, b in zip(y_true, y_pred)) / n,
        "top5": top5_hits / n,
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "min_macro_f1": args.min_macro_f1,
    }
    metrics["passed_quality_gate"] = metrics["macro_f1"] >= args.min_macro_f1
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    if not metrics["passed_quality_gate"]:
        print(f"QUALITY GATE FAILED: macro-F1 {metrics['macro_f1']:.3f} < {args.min_macro_f1}")
        sys.exit(1)


if __name__ == "__main__":
    main()
