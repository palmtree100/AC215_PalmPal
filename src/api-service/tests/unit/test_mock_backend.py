"""Unit tests for mock_backend.py (the stub API used for frontend development)."""
from fastapi.testclient import TestClient

from mock_backend import app

client = TestClient(app)


def test_mock_health():
    assert client.get("/health").json() == {"status": "ok", "mode": "mock"}


def test_mock_species():
    body = client.get("/api/species").json()
    assert body["mock"] is True and len(body["species"]) == 10


def test_mock_chat_echoes_question():
    body = client.post("/api/chat", json={"question": "What is a date palm?"}).json()
    assert body["question"] == "What is a date palm?"
    assert body["mock"] is True and body["sources"] == []


def test_mock_identify_with_image():
    body = client.post("/api/identify",
                       files={"file": ("palm.jpg", b"img", "image/jpeg")}).json()
    assert body["filename"] == "palm.jpg" and body["species"] is None


def test_mock_identify_empty_file():
    body = client.post("/api/identify",
                       files={"file": ("palm.jpg", b"", "image/jpeg")}).json()
    assert body["error"] == "Empty image file"
