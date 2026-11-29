"""Shared fixtures for model-training tests.

Training for real needs a GPU, ImageNet weights and 30k photos. Tests instead use:
  * ``tiny_dataset`` - processed/{train,val,test}/<species>/*.jpg with a few 32x32
                       images per class (each class a different colour, so it is learnable)
  * ``tiny_config``  - points train.py's settings at that dataset, timm's ``test_efficientnet``
                       (a real ~100K-parameter EfficientNet built for testing), no pretrained
                       download, 2 epochs, CPU only, no worker processes
"""
import io

import pytest
import torch
from PIL import Image

import train

CLASSES = ["cocos_nucifera", "sabal_palmetto", "serenoa_repens"]
COLOURS = [(200, 30, 30), (30, 200, 30), (30, 30, 200)]


def write_split(root, split, per_class):
    for cls, colour in zip(CLASSES, COLOURS):
        d = root / split / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            shade = tuple(max(0, c - 8 * i) for c in colour)
            Image.new("RGB", (32, 32), shade).save(d / f"{i}.jpg")


@pytest.fixture
def tiny_dataset(tmp_path):
    root = tmp_path / "processed"
    write_split(root, "train", per_class=6)
    write_split(root, "val", per_class=2)
    write_split(root, "test", per_class=2)
    return root


@pytest.fixture
def tiny_config(tiny_dataset, tmp_path, monkeypatch):
    out = tmp_path / "model_out"
    for name, value in {
        "PROCESSED_DIR": tiny_dataset, "OUTPUT_DIR": out, "MODEL": "test_efficientnet",
        "WEIGHTS": "none", "INPUT_SIZE": 32, "EPOCHS": 2, "BATCH_SIZE": 4, "NUM_WORKERS": 0,
        "PATIENCE": 3, "SAMPLES_PER_CLASS": 0, "UNFREEZE": 0, "USE_WANDB": False,
        "RUN_NAME": "test_run",
    }.items():
        monkeypatch.setattr(train, name, value)
    monkeypatch.setattr(train, "pick_device", lambda: torch.device("cpu"))
    return out


def jpeg_bytes(colour=(0, 128, 0)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), colour).save(buf, format="JPEG")
    return buf.getvalue()
