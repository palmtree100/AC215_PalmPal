"""Unit tests for the FastAPI routes in backend.py.

The vision model (predict_palm) and the RAG service (requests.post) are replaced
with fakes, so each test checks only the route's own logic.
"""
import logging

import pytest
import requests
from fastapi.testclient import TestClient

import backend

client = TestClient(backend.app)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.ok = 200 <= status_code < 400

    def json(self):
        if self._payload is None:
            raise ValueError("no JSON body")
        return self._payload


# ---------- /health and /api/species ----------

def test_health_reports_mode():
    assert client.get("/health").json() == {"status": "ok", "mode": "vision-integration"}


def test_species_list_is_mock():
    body = client.get("/api/species").json()
    assert body["mock"] is True
    assert "Cocos nucifera" in body["species"]
    assert len(body["species"]) == len(set(body["species"]))


# ---------- /api/identify ----------

PREDICTION = {
    "species": "Sabal palmetto",
    "confidence": 0.6,
    "top5": [{"species": "Sabal palmetto", "confidence": 0.6}],
    "mock": False,
}


@pytest.mark.parametrize("filename, content_type", [
    ("palm.jpg", "image/jpeg"),
    ("palm.png", "image/png"),
])
def test_identify_success(monkeypatch, filename, content_type):
    received = []
    monkeypatch.setattr(backend, "predict_palm", lambda b: received.append(b) or PREDICTION)

    response = client.post("/api/identify", files={"file": (filename, b"img-bytes", content_type)})

    assert response.status_code == 200
    assert response.json() == PREDICTION
    assert received == [b"img-bytes"]


def test_identify_rejects_wrong_file_type(monkeypatch):
    monkeypatch.setattr(backend, "predict_palm", lambda b: pytest.fail("model should not run"))

    response = client.post("/api/identify", files={"file": ("notes.txt", b"hello", "text/plain")})

    assert response.status_code == 400
    assert "JPG or PNG" in response.json()["detail"]


def test_identify_rejects_empty_file(monkeypatch):
    monkeypatch.setattr(backend, "predict_palm", lambda b: pytest.fail("model should not run"))

    response = client.post("/api/identify", files={"file": ("palm.jpg", b"", "image/jpeg")})

    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_identify_invalid_image_returns_400(monkeypatch):
    def raise_value_error(_):
        raise ValueError("The uploaded file is not a valid image.")
    monkeypatch.setattr(backend, "predict_palm", raise_value_error)

    response = client.post("/api/identify", files={"file": ("palm.jpg", b"xx", "image/jpeg")})

    assert response.status_code == 400
    assert response.json()["detail"] == "The uploaded file is not a valid image."


def test_identify_missing_model_returns_503(monkeypatch):
    def raise_missing(_):
        raise FileNotFoundError("Trained model not found: models/x/model.keras")
    monkeypatch.setattr(backend, "predict_palm", raise_missing)

    response = client.post("/api/identify", files={"file": ("palm.jpg", b"xx", "image/jpeg")})

    assert response.status_code == 503
    assert "Trained model not found" in response.json()["detail"]


# ---------- /api/chat ----------

def test_chat_forwards_question_to_rag(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json, timeout))
        return FakeResponse(200, {"answer": "Sabal palmetto is Florida's state tree.", "sources": []})

    monkeypatch.setattr(backend.requests, "post", fake_post)

    response = client.post("/api/chat", json={"question": "What is a cabbage palm?"})

    assert response.status_code == 200
    assert response.json()["answer"].startswith("Sabal palmetto")
    assert calls == [(backend.RAG_API_URL, {"question": "What is a cabbage palm?"}, 60)]


def test_chat_rag_unreachable_returns_503(monkeypatch):
    def fake_post(*args, **kwargs):
        raise requests.ConnectionError("connection refused")
    monkeypatch.setattr(backend.requests, "post", fake_post)

    response = client.post("/api/chat", json={"question": "hi"})

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG service is currently unavailable."


def test_chat_passes_through_rag_json_error(monkeypatch):
    monkeypatch.setattr(backend.requests, "post",
                        lambda *a, **k: FakeResponse(500, {"detail": "vector store offline"}))

    response = client.post("/api/chat", json={"question": "hi"})

    assert response.status_code == 500
    assert response.json()["detail"] == "vector store offline"


def test_chat_passes_through_rag_text_error(monkeypatch):
    monkeypatch.setattr(backend.requests, "post",
                        lambda *a, **k: FakeResponse(502, None, text="Bad Gateway"))

    response = client.post("/api/chat", json={"question": "hi"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Bad Gateway"


# ---------- monitoring middleware ----------

def test_each_request_gets_a_unique_request_id():
    ids = {client.get("/health").headers["x-request-id"] for _ in range(3)}
    assert len(ids) == 3


def test_requests_are_logged_with_status_and_latency(caplog):
    with caplog.at_level(logging.INFO, logger="palmpal.api"):
        client.get("/health")

    line = next(r.getMessage() for r in caplog.records if "path=/health" in r.getMessage())
    assert "method=GET" in line and "status=200" in line and "duration_ms=" in line


def test_unhandled_errors_are_logged(monkeypatch, caplog):
    def crash(_):
        raise RuntimeError("boom")
    monkeypatch.setattr(backend, "predict_palm", crash)
    crash_client = TestClient(backend.app, raise_server_exceptions=False)

    with caplog.at_level(logging.ERROR, logger="palmpal.api"):
        response = crash_client.post("/api/identify",
                                     files={"file": ("palm.jpg", b"xx", "image/jpeg")})

    assert response.status_code == 500
    assert any("Unhandled API error" in r.getMessage() for r in caplog.records)
