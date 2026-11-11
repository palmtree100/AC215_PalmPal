"""PalmPal model-training — transfer-learning baseline + benchmark harness (PyTorch + timm).

Everything that varies across the MS3 benchmark is an environment-variable knob:
  MODEL              architecture (efficientnetb0|efficientnetb3|densenet121|convnext_tiny|mobilenetv2|resnet50,
                     or any raw timm model name, e.g. "efficientnet_b0.ra_in1k")
  WEIGHTS            pretraining source ("imagenet" -> timm pretrained weights, or "none")
  SAMPLES_PER_CLASS  learning-curve control (0 = all train images; >0 = subsample per class)
  UNFREEZE           fine-tune depth (top-N backbone leaf layers to unfreeze; 0 = frozen backbone / head only)

Reads data/processed/{train,val,test}/<class>/*.jpg (from data-processor).
Writes the trained model (model.pt) + metrics.json + history.json to OUTPUT_DIR.

Why timm: it gives one clean API over many backbones (incl. iNaturalist / BioCLIP
pretraining later), builds the right classification head for num_classes, and reports
each model's expected input size + normalization so training and serving preprocess
pixels identically (train/serve parity).
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

import timm

# ---------------- config ----------------
PROCESSED_DIR = Path(os.environ.get("PROCESSED_DIR", "data/processed"))
MODEL = os.environ.get("MODEL", "efficientnetb0").lower()
WEIGHTS = os.environ.get("WEIGHTS", "imagenet")                      # "imagenet" | "none"
INPUT_SIZE = int(os.environ.get("INPUT_SIZE", "0"))                  # 0 = model default
SAMPLES_PER_CLASS = int(os.environ.get("SAMPLES_PER_CLASS", "0"))    # 0 = all train imgs
UNFREEZE = int(os.environ.get("UNFREEZE", "0"))                      # top-N backbone leaf layers to unfreeze
EPOCHS = int(os.environ.get("EPOCHS", "15"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
LR = float(os.environ.get("LR", "1e-3"))
FT_LR = float(os.environ.get("FT_LR", "1e-5"))                       # lower LR when unfreezing
DROPOUT = float(os.environ.get("DROPOUT", "0.2"))
PATIENCE = int(os.environ.get("PATIENCE", "3"))
SEED = int(os.environ.get("SEED", "42"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "4"))
RUN_NAME = os.environ.get("RUN_NAME", f"{MODEL}_{WEIGHTS}_n{SAMPLES_PER_CLASS}_uf{UNFREEZE}")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", f"models/{RUN_NAME}"))
USE_WANDB = os.environ.get("USE_WANDB", "false").lower() == "true"

# friendly name -> timm model name. Unknown names pass straight through to timm,
# so a raw timm id (e.g. "efficientnet_b0.ra_in1k") also works for MODEL.
TIMM_NAMES = {
    "efficientnetb0": "efficientnet_b0",
    "efficientnetb3": "efficientnet_b3",
    "densenet121":    "densenet121",
    "convnext_tiny":  "convnext_tiny",
    "mobilenetv2":    "mobilenetv2_100",
    "resnet50":       "resnet50",
}

NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm, nn.LayerNorm)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")        # Apple-Silicon GPU
    if torch.cuda.is_available():
        return torch.device("cuda")       # Vertex AI / any NVIDIA GPU
    return torch.device("cpu")


# ---------------- data ----------------
def subsample_indices(dataset, samples_per_class, seed):
    """Pick up to `samples_per_class` image indices per class (seeded)."""
    rnd = random.Random(seed)
    by_class = {}
    for idx, target in enumerate(dataset.targets):
        by_class.setdefault(target, []).append(idx)
    keep = []
    for target in sorted(by_class):
        files = by_class[target]
        if samples_per_class and len(files) > samples_per_class:
            files = rnd.sample(files, samples_per_class)
        keep += files
    return keep


def build_transforms(input_size, mean, std):
    # Eval transform = exact resize + normalize. Serving uses this SAME recipe
    # (resize to input_size, same mean/std) so train and serve preprocess identically.
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    # Train transform adds light augmentation on top (flip / rotate / zoom-ish crop).
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


def make_loader(root, transform, shuffle, indices=None):
    ds = ImageFolder(str(root), transform=transform)
    if indices is not None:
        ds = Subset(ds, indices)
    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=shuffle,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )
    return loader


# ---------------- model ----------------
def set_trainability(model, unfreeze_n):
    """Freeze the backbone, always train the head, and (if unfreeze_n>0) unfreeze the
    top-N backbone leaf layers for fine-tuning. Norm layers are kept frozen (a common
    convention: don't disturb pretrained BatchNorm statistics with few trainable layers).
    """
    for p in model.parameters():
        p.requires_grad = False

    head = set(model.get_classifier().modules())
    for p in model.get_classifier().parameters():
        p.requires_grad = True

    if unfreeze_n > 0:
        # leaf modules that own parameters, in (roughly) forward order
        leaves = [
            m for m in model.modules()
            if not list(m.children()) and list(m.parameters(recurse=False))
        ]
        candidates = [m for m in leaves if m not in head]
        count = 0
        for m in reversed(candidates):        # reversed = top of the network first
            if count >= unfreeze_n:
                break
            if isinstance(m, NORM_TYPES):     # keep norm layers frozen; don't count them
                continue
            for p in m.parameters(recurse=False):
                p.requires_grad = True
            count += 1


def freeze_norm_eval(model):
    """Put frozen norm layers in eval() during training so their running stats
    (e.g. BatchNorm mean/var) are not updated — matches the frozen-weights intent."""
    for m in model.modules():
        if isinstance(m, NORM_TYPES) and not any(
            p.requires_grad for p in m.parameters(recurse=False)
        ):
            m.eval()


# ---------------- train / eval loops ----------------
def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()
    if training:
        freeze_norm_eval(model)

    total, correct1, correct5, loss_sum = 0, 0, 0, 0.0
    all_true, all_pred = [], []

    torch.set_grad_enabled(training)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        if training:
            loss.backward()
            optimizer.step()

        loss_sum += loss.item() * labels.size(0)
        total += labels.size(0)
        top5 = logits.topk(min(5, logits.size(1)), dim=1).indices
        correct1 += (top5[:, 0] == labels).sum().item()
        correct5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
        all_true.append(labels.cpu().numpy())
        all_pred.append(top5[:, 0].cpu().numpy())
    torch.set_grad_enabled(True)

    y_true = np.concatenate(all_true) if all_true else np.array([])
    y_pred = np.concatenate(all_pred) if all_pred else np.array([])
    return {
        "loss": loss_sum / max(total, 1),
        "top1": correct1 / max(total, 1),
        "top5": correct5 / max(total, 1),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def macro_f1(y_true, y_pred):
    try:
        from sklearn.metrics import f1_score
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    except ImportError:
        return None


def main():
    seed_everything(SEED)
    device = pick_device()

    # ---- build model (timm handles the head for num_classes) ----
    timm_name = TIMM_NAMES.get(MODEL, MODEL)
    pretrained = WEIGHTS != "none"

    # peek at class count from the train folder so timm builds the right head
    classes = sorted(d.name for d in (PROCESSED_DIR / "train").iterdir() if d.is_dir())
    num_classes = len(classes)

    model = timm.create_model(
        timm_name, pretrained=pretrained, num_classes=num_classes, drop_rate=DROPOUT,
    )
    data_cfg = timm.data.resolve_model_data_config(model)
    mean = list(data_cfg["mean"])
    std = list(data_cfg["std"])
    size = INPUT_SIZE or int(data_cfg["input_size"][-1])

    set_trainability(model, UNFREEZE)
    model.to(device)

    # ---- data ----
    train_tf, eval_tf = build_transforms(size, mean, std)
    keep = subsample_indices(ImageFolder(str(PROCESSED_DIR / "train")), SAMPLES_PER_CLASS, SEED) \
        if SAMPLES_PER_CLASS else None
    train_loader = make_loader(PROCESSED_DIR / "train", train_tf, shuffle=True, indices=keep)
    val_loader = make_loader(PROCESSED_DIR / "val", eval_tf, shuffle=False)
    test_loader = make_loader(PROCESSED_DIR / "test", eval_tf, shuffle=False)

    n_train = len(keep) if keep is not None else len(train_loader.dataset)
    print(f"[{RUN_NAME}] {num_classes} classes | train={n_train} "
          f"val={len(val_loader.dataset)} test={len(test_loader.dataset)} | "
          f"model={timm_name} size={size} device={device.type}")

    # ---- optimizer: two learning rates ----
    # The new head starts random, so it always trains at the normal LR. Unfrozen backbone
    # layers already hold good pretrained features, so they get the much lower FT_LR —
    # big updates there would wreck them (catastrophic forgetting).
    head_params = [p for p in model.get_classifier().parameters() if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    param_groups = [{"params": head_params, "lr": LR}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": FT_LR})
    optimizer = torch.optim.Adam(param_groups)
    criterion = nn.CrossEntropyLoss()

    # ---- W&B (optional) ----
    wandb = None
    if USE_WANDB:
        try:
            import wandb as _wandb
            wandb = _wandb
            # group = dataset (e.g. "v2-dataset"); tags = dataset + experiment(s), "+" or "," separated
            tags = [t for t in os.environ.get("WANDB_TAGS", "").replace("+", ",").split(",") if t]
            wandb.init(project=os.environ.get("WANDB_PROJECT", "palmpal"), name=RUN_NAME,
                       group=os.environ.get("WANDB_GROUP") or None, tags=tags or None, config={
                "model": MODEL, "timm_name": timm_name, "weights": WEIGHTS,
                "samples_per_class": SAMPLES_PER_CLASS, "unfreeze": UNFREEZE,
                "epochs": EPOCHS, "batch_size": BATCH_SIZE,
                "lr_head": LR, "lr_backbone": FT_LR if backbone_params else None,
                "seed": SEED, "n_train": n_train,
                "data_version": os.environ.get("DATA_VERSION", "v1"),
                "platform": os.environ.get("PLATFORM", "local"),
                "input_size": size, "num_classes": num_classes, "framework": "pytorch",
            })
        except ImportError:
            print("USE_WANDB set but wandb not installed; continuing without it.")

    # ---- training loop with early stopping (restore best weights) ----
    history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "val_macro_f1": []}
    best_val, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        va_f1 = macro_f1(va["y_true"], va["y_pred"])

        history["loss"].append(tr["loss"])
        history["accuracy"].append(tr["top1"])
        history["val_loss"].append(va["loss"])
        history["val_accuracy"].append(va["top1"])
        history["val_macro_f1"].append(va_f1)

        print(f"  epoch {epoch:2d}/{EPOCHS} | "
              f"train loss {tr['loss']:.3f} acc {tr['top1']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['top1']:.3f} f1 {va_f1:.3f}")
        if wandb:
            wandb.log({
                "epoch": epoch, "train_loss": tr["loss"], "train_top1": tr["top1"],
                "val_loss": va["loss"], "val_top1": va["top1"],
                "val_top5": va["top5"], "val_macro_f1": va_f1,
            })

        if va["loss"] < best_val - 1e-4:
            best_val, bad_epochs = va["loss"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"  early stopping at epoch {epoch} (no val improvement for {PATIENCE})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # ---- evaluate best model on the held-out test set ----
    te = run_epoch(model, test_loader, criterion, device)
    test_f1 = macro_f1(te["y_true"], te["y_pred"])
    try:
        from sklearn.metrics import classification_report
        per_class = classification_report(
            te["y_true"], te["y_pred"], target_names=classes, output_dict=True, zero_division=0,
        )
    except ImportError:
        per_class = {}

    metrics = {
        "run_name": RUN_NAME,
        "config": {
            "model": MODEL, "timm_name": timm_name, "weights": WEIGHTS,
            "samples_per_class": SAMPLES_PER_CLASS, "unfreeze": UNFREEZE,
            "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "lr_head": LR, "lr_backbone": FT_LR if backbone_params else None,
            "n_train": n_train, "data_version": os.environ.get("DATA_VERSION", "v1"),
            "platform": os.environ.get("PLATFORM", "local"),
            "input_size": size, "seed": SEED, "framework": "pytorch",
            "mean": mean, "std": std,
        },
        "num_classes": num_classes,
        "test_top1": te["top1"],
        "test_top5": te["top5"],
        "test_loss": te["loss"],
        "test_macro_f1": test_f1,
        "per_class": per_class,
        "classes": classes,
    }

    # ---- save artifact: self-contained checkpoint for the serving adapter ----
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "timm_name": timm_name,
        "model": MODEL,
        "classes": classes,
        "num_classes": num_classes,
        "input_size": size,
        "mean": mean,
        "std": std,
    }, OUTPUT_DIR / "model.pt")
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(OUTPUT_DIR / "history.json", "w") as f:
        json.dump(history, f)

    print(f"\n[{RUN_NAME}] test top-1={te['top1']:.3f} top-5={te['top5']:.3f} macro-F1={test_f1}")
    print(f"Saved model + metrics to {OUTPUT_DIR}")
    if wandb:
        wandb.log({"test_top1": te["top1"], "test_top5": te["top5"], "test_macro_f1": test_f1})
        wandb.finish()


if __name__ == "__main__":
    main()
