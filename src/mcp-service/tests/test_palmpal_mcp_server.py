import base64

import pytest

import palmpal_mcp_server as server


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_identify_forwards_image_to_api(monkeypatch):
    image = b"palm-image"
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({"species": "Palm"})

    monkeypatch.setattr(server.requests, "post", fake_post)
    result = server.identify(base64.b64encode(image).decode(), "image/png")

    assert result == {"species": "Palm"}
    assert calls[0][0] == f"{server.API_BASE_URL}/api/identify"
    assert calls[0][1]["files"]["file"] == ("palm.png", image, "image/png")


def test_identify_rejects_invalid_image_input():
    with pytest.raises(ValueError, match="valid base64"):
        server.identify("not base64")


def test_chat_forwards_question_to_api(monkeypatch):
    calls = []

    def fake_post(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse({"answer": "Palm answer"})

    monkeypatch.setattr(server.requests, "post", fake_post)
    result = server.chat("How should I care for a palm?")

    assert result == {"answer": "Palm answer"}
    assert calls[0] == (
        f"{server.API_BASE_URL}/api/chat",
        {"json": {"question": "How should I care for a palm?"}, "timeout": 90},
    )


def test_chat_rejects_empty_question():
    with pytest.raises(ValueError, match="must not be empty"):
        server.chat("  ")
