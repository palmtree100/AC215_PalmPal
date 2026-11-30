from fastapi.testclient import TestClient

import api

client = TestClient(api.app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_chat_endpoint_returns_rag_response(monkeypatch):
    monkeypatch.setattr(
        api,
        "chat_a",
        lambda question: {
            "answer": f"Answer for: {question}",
            "sources": ["guide.txt"],
            "mock": False,
        },
    )

    response = client.post("/api/chat", json={"question": "Palm care?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Answer for: Palm care?",
        "sources": ["guide.txt"],
        "mock": False,
    }


def test_chat_endpoint_maps_value_error_to_bad_request(monkeypatch):
    def invalid_question(_question):
        raise ValueError("Question cannot be empty.")

    monkeypatch.setattr(api, "chat_a", invalid_question)

    response = client.post("/api/chat", json={"question": " "})

    assert response.status_code == 400
    assert response.json()["detail"] == "Question cannot be empty."


def test_chat_endpoint_maps_service_error_to_unavailable(monkeypatch):
    def service_failure(_question):
        raise RuntimeError("internal detail")

    monkeypatch.setattr(api, "chat_a", service_failure)

    response = client.post("/api/chat", json={"question": "Palm care?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG service is currently unavailable."


def test_chat_endpoint_requires_question():
    response = client.post("/api/chat", json={})

    assert response.status_code == 422
