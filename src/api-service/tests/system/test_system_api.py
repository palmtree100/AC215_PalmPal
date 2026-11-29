"""System (end-to-end) tests: real HTTP requests to a running api-service.

Nothing is replaced inside the API: these tests talk to the server the way the
frontend does. They need a running server, so they skip themselves otherwise.

  * In CI, the workflow starts the built Docker image (with a tiny model mounted
    and a stand-in RAG container next to it), then runs these tests.
  * Locally, start the stack (e.g. ``docker compose up``) and run:
        API_BASE_URL=http://localhost:8000 uv run --extra test python -m pytest tests/system

Set API_BASE_URL to point at a different server (default http://localhost:8000).
CI sets SYSTEM_TESTS_REQUIRED=1, so an unreachable server fails the run instead
of silently skipping every test.
"""
import io
import os

import pytest
import requests
from PIL import Image

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
REQUIRED = os.getenv("SYSTEM_TESTS_REQUIRED") == "1"


def _api_is_running() -> bool:
    try:
        return requests.get(f"{API_BASE_URL}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


pytestmark = [
    pytest.mark.system,
    pytest.mark.skipif(not REQUIRED and not _api_is_running(),
                       reason=f"API not running at {API_BASE_URL}"),
]


@pytest.fixture(scope="module")
def palm_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (46, 125, 50)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health_check_is_ok():
    response = requests.get(f"{API_BASE_URL}/health", timeout=10)

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.headers.get("x-request-id")  # monitoring middleware is active


def test_species_list_is_served():
    response = requests.get(f"{API_BASE_URL}/api/species", timeout=10)

    assert response.status_code == 200
    assert len(response.json()["species"]) > 0


def test_user_uploads_photo_and_gets_species_with_top5(palm_jpeg):
    """The main user flow: upload a photo -> top-1 species + a ranked top-5 shortlist."""
    response = requests.post(f"{API_BASE_URL}/api/identify",
                             files={"file": ("palm.jpg", palm_jpeg, "image/jpeg")},
                             timeout=60)

    assert response.status_code == 200
    body = response.json()
    assert body["mock"] is False
    assert body["species"] == body["top5"][0]["species"]
    confidences = [c["confidence"] for c in body["top5"]]
    assert 1 <= len(confidences) <= 5
    assert confidences == sorted(confidences, reverse=True)
    assert all(0.0 <= c <= 1.0 for c in confidences)


def test_upload_of_non_image_is_rejected():
    response = requests.post(f"{API_BASE_URL}/api/identify",
                             files={"file": ("notes.txt", b"hello", "text/plain")},
                             timeout=10)

    assert response.status_code == 400


def test_user_asks_a_question_and_gets_an_answer():
    """The second user flow: ask a question -> the API relays it to RAG -> an answer."""
    response = requests.post(f"{API_BASE_URL}/api/chat",
                             json={"question": "How cold-hardy is Sabal minor?"},
                             timeout=120)

    assert response.status_code == 200
    assert response.json()["answer"]


def test_unknown_route_returns_404():
    assert requests.get(f"{API_BASE_URL}/does-not-exist", timeout=10).status_code == 404
