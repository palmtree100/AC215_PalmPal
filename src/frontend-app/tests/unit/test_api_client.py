"""Unit tests for api_client.py: the frontend's HTTP calls to api-service (requests faked)."""
import importlib

import pytest
import requests

import api_client


class FakeResponse:
    def __init__(self, payload=None, status=200):
        self.payload, self.status = payload or {}, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} error")

    def json(self):
        return self.payload


@pytest.fixture
def calls(monkeypatch):
    log = []

    def record(method):
        def fake(url, **kwargs):
            log.append((method, url, kwargs))
            return FakeResponse({"ok": True})
        return fake

    monkeypatch.setattr(api_client.requests, "post", record("POST"))
    monkeypatch.setattr(api_client.requests, "get", record("GET"))
    return log


@pytest.mark.parametrize("filename, expected_type", [
    ("palm.jpg", "image/jpeg"),
    ("palm.jpeg", "image/jpeg"),
    ("palm.png", "image/png"),
    ("palm", "image/jpeg"),           # no extension -> safe default
])
def test_identify_palm_uploads_file_with_content_type(calls, filename, expected_type):
    assert api_client.identify_palm(b"img", filename) == {"ok": True}

    method, url, kwargs = calls[0]
    assert (method, url) == ("POST", f"{api_client.API_BASE_URL}/api/identify")
    assert kwargs["files"] == {"file": (filename, b"img", expected_type)}
    assert kwargs["timeout"] == 60


def test_ask_palmpal_sends_question_as_json(calls):
    api_client.ask_palmpal("Is Sabal minor cold hardy?")

    method, url, kwargs = calls[0]
    assert (method, url) == ("POST", f"{api_client.API_BASE_URL}/api/chat")
    assert kwargs == {"json": {"question": "Is Sabal minor cold hardy?"}, "timeout": 90}


def test_get_species(calls):
    api_client.get_species()

    method, url, kwargs = calls[0]
    assert (method, url, kwargs) == ("GET", f"{api_client.API_BASE_URL}/api/species", {"timeout": 10})


@pytest.mark.parametrize("call", [
    lambda: api_client.identify_palm(b"img", "palm.jpg"),
    lambda: api_client.ask_palmpal("hi"),
    lambda: api_client.get_species(),
], ids=["identify_palm", "ask_palmpal", "get_species"])
@pytest.mark.parametrize("status", [400, 503])
def test_http_errors_are_raised_for_the_page_to_handle(monkeypatch, call, status):
    monkeypatch.setattr(api_client.requests, "post", lambda url, **kw: FakeResponse(status=status))
    monkeypatch.setattr(api_client.requests, "get", lambda url, **kw: FakeResponse(status=status))
    with pytest.raises(requests.HTTPError):
        call()


@pytest.mark.parametrize("env_value, expected", [
    (None, "http://localhost:8000"),                       # local default
    ("http://api-service:8000", "http://api-service:8000"),  # docker compose
    ("http://127.0.0.1:8000/", "http://127.0.0.1:8000"),   # trailing slash removed
])
def test_api_base_url_comes_from_environment(monkeypatch, env_value, expected):
    if env_value is None:
        monkeypatch.delenv("PALMPAL_API_URL", raising=False)
    else:
        monkeypatch.setenv("PALMPAL_API_URL", env_value)
    try:
        assert importlib.reload(api_client).API_BASE_URL == expected
    finally:
        monkeypatch.delenv("PALMPAL_API_URL", raising=False)
        importlib.reload(api_client)
