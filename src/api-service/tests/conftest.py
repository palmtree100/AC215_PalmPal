"""Shared pytest fixtures for the PalmPal api-service tests.

The trained checkpoint is not stored in git, so tests never load the real
production model. Instead they use:
  * ``fake_model``  - replaces ``load_vision_model`` with a tiny in-memory fake
                      (fast; used by unit tests of the prediction logic)
  * ``model_dir``   - points MODEL_DIR at a temp folder holding a tiny *real*
                      PyTorch checkpoint (tests/tiny_model.py)
"""
import io

import pytest
import torch
from PIL import Image
from torchvision import transforms

import vision_adapter
from tests.tiny_model import build_tiny_model

# Keep a handle on the real (lru_cached) loader so we can reset its cache even
# while a test has monkeypatched the module attribute.
_REAL_LOADER = vision_adapter.load_vision_model

CLASSES = [
    "Cocos nucifera",
    "Sabal palmetto",
    "Serenoa repens",
    "Sabal minor",
    "Washingtonia robusta",
    "Phoenix canariensis",
]
# Logits the fake model returns: "Sabal palmetto" wins, then Sabal minor, Serenoa repens, ...
FAKE_LOGITS = [0.5, 3.0, 1.5, 2.0, 0.1, 1.0]


@pytest.fixture(autouse=True)
def clear_model_cache():
    """load_vision_model is lru_cached; reset it so tests don't leak into each other."""
    _REAL_LOADER.cache_clear()
    yield
    _REAL_LOADER.cache_clear()


def _image_bytes(fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (34, 139, 34)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def jpeg_bytes() -> bytes:
    return _image_bytes("JPEG")


@pytest.fixture
def png_bytes() -> bytes:
    return _image_bytes("PNG")


class FakeModel:
    """Mimics the bit of a PyTorch model that predict_palm uses: model(batch) -> logits."""

    def __init__(self, logits):
        self.logits = torch.tensor([logits], dtype=torch.float32)
        self.seen_batches = []

    def __call__(self, batch):
        self.seen_batches.append(batch)
        return self.logits


@pytest.fixture
def fake_model(monkeypatch):
    """Patch load_vision_model to return a fake model (no checkpoint file needed)."""
    model = FakeModel(FAKE_LOGITS)
    preprocess = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    monkeypatch.setattr(vision_adapter, "load_vision_model",
                        lambda: (model, preprocess, CLASSES))
    return model


@pytest.fixture
def model_dir(tmp_path, monkeypatch):
    """Return a writer that saves a tiny real checkpoint into a temp MODEL_DIR."""

    def write(**overrides):
        build_tiny_model(tmp_path, **overrides)
        return tmp_path

    monkeypatch.setattr(vision_adapter, "MODEL_DIR", tmp_path)
    return write
