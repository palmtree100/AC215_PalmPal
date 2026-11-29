"""Integration test: API route + vision_adapter + real PyTorch/timm model.

Builds a tiny real checkpoint (tests/tiny_model.py) in the same format
model-training produces, then uploads a real JPEG through the FastAPI route.
This checks that the pieces work together: file upload -> image decoding ->
checkpoint loading (torch.load + timm) -> preprocessing -> forward pass ->
softmax/top-5 -> JSON response.
"""
import pytest
from fastapi.testclient import TestClient

import backend
import vision_adapter
from tests.tiny_model import EXPECTED_ORDER

pytestmark = pytest.mark.integration


def test_identify_end_to_end_with_real_model(model_dir, jpeg_bytes):
    model_dir()
    client = TestClient(backend.app)

    response = client.post("/api/identify", files={"file": ("palm.jpg", jpeg_bytes, "image/jpeg")})

    assert response.status_code == 200
    body = response.json()
    assert body["species"] == EXPECTED_ORDER[0]  # the class the bias favours
    assert body["mock"] is False
    assert [c["species"] for c in body["top5"]] == EXPECTED_ORDER
    assert sum(c["confidence"] for c in body["top5"]) == pytest.approx(1.0, abs=1e-5)


def test_identify_returns_503_when_checkpoint_missing(tmp_path, monkeypatch, jpeg_bytes):
    monkeypatch.setattr(vision_adapter, "MODEL_DIR", tmp_path / "does-not-exist")
    client = TestClient(backend.app)

    response = client.post("/api/identify", files={"file": ("palm.jpg", jpeg_bytes, "image/jpeg")})

    assert response.status_code == 503
    assert "Trained model not found" in response.json()["detail"]
