"""Integration test: API /api/chat -> real HTTP call -> a local stand-in RAG server.

Instead of faking ``requests.post``, this starts a real HTTP server on localhost
(tests/fake_rag_server.py) that speaks the same contract as rag-service. The API
makes a genuine network request to it, so the URL config, JSON encoding and
error handling are all exercised.
"""
import socket
import threading
from http.server import HTTPServer

import pytest
from fastapi.testclient import TestClient

import backend
from tests.fake_rag_server import ERROR_TRIGGER, FakeRagHandler

pytestmark = pytest.mark.integration


@pytest.fixture
def rag_server(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), FakeRagHandler)  # port 0 = any free port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(backend, "RAG_API_URL",
                        f"http://127.0.0.1:{server.server_port}/api/chat")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def client():
    return TestClient(backend.app)


def test_chat_round_trip_through_rag_server(rag_server, client):
    response = client.post("/api/chat", json={"question": "Is Sabal minor cold hardy?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "Answer about: Is Sabal minor cold hardy?",
                               "sources": ["palms_of_florida.pdf"]}


def test_chat_relays_rag_server_error(rag_server, client):
    response = client.post("/api/chat", json={"question": ERROR_TRIGGER})

    assert response.status_code == 500
    assert response.json()["detail"] == "vector store offline"


def test_chat_returns_503_when_rag_server_down(monkeypatch, client):
    with socket.socket() as s:  # find a port with nothing listening on it
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]
    monkeypatch.setattr(backend, "RAG_API_URL", f"http://127.0.0.1:{free_port}/api/chat")

    response = client.post("/api/chat", json={"question": "hello?"})

    assert response.status_code == 503
