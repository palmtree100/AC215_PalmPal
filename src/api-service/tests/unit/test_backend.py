
from fastapi.testclient import TestClient
from backend import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "x-request-id" in response.headers


def test_identify_missing_image():
    response = client.post(
        "/api/identify",
        json={}
    )

    assert response.status_code == 422
    assert "x-request-id" in response.headers


def test_chat_missing_question():
    response = client.post(
        "/api/chat",
        json={}
    )

    assert response.status_code == 422
    assert "x-request-id" in response.headers
