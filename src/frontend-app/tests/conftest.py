"""Shared fixtures for the frontend (Streamlit) tests.

Page tests use Streamlit's own testing tool, AppTest, which runs app.py headless
(no browser) and lets a test click, type, upload and read what the page shows.
The backend is never called for real in unit tests: identify_palm / ask_palmpal
in api_client are replaced with fakes.
"""
import io
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import api_client

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")

PAGES = {
    "home": "🏠 Home",
    "identify": "📷 Identify a Palm",
    "chat": "💬 Ask PalmPal",
    "library": "🌿 Palm Library",
}

PREDICTION = {
    "species": "sabal_palmetto",
    "confidence": 0.62,
    "top5": [
        {"species": "sabal_palmetto", "confidence": 0.62},
        {"species": "sabal_minor", "confidence": 0.21},
        {"species": "serenoa_repens", "confidence": 0.09},
    ],
    "mock": False,
}


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (34, 139, 34)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def open_page():
    def _open():
        return AppTest.from_file(
            APP_PATH, default_timeout=30
        ).run()

    return _open


@pytest.fixture
def submit_prompt(monkeypatch):
    from types import SimpleNamespace
    import streamlit as st

    def submit(at, text="", image=None):
        files = []

        if image is not None:
            files.append(SimpleNamespace(
                name="palm.png",
                getvalue=lambda: image,
            ))

        prompt = SimpleNamespace(
            text=text,
            files=files,
        )

        with monkeypatch.context() as patch:
            patch.setattr(
                st, "chat_input",
                lambda *args, **kwargs: prompt,
            )
            at.run()

        return at

    return submit


@pytest.fixture
def fake_api(monkeypatch):
    """Replace the two backend calls with recorders; tests set .identify_result / .chat_result."""

    class FakeApi:
        identify_result = PREDICTION
        chat_result = {"answer": "Sabal palmetto is the state tree of Florida.",
                       "sources": ["palm_01_sabal_palmetto.txt"]}

        def __init__(self):
            self.identify_calls, self.chat_calls = [], []

        def identify(self, image_bytes, filename="palm.jpg"):
            self.identify_calls.append((image_bytes, filename))
            if isinstance(self.identify_result, Exception):
                raise self.identify_result
            return self.identify_result

        def chat(self, question):
            self.chat_calls.append(question)
            if isinstance(self.chat_result, Exception):
                raise self.chat_result
            return self.chat_result

    api = FakeApi()
    monkeypatch.setattr(api_client, "identify_palm", api.identify)
    monkeypatch.setattr(api_client, "ask_palmpal", api.chat)
    return api


def texts(elements):
    return [e.value for e in elements]
