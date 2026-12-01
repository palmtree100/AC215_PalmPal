"""Integration test: the real Streamlit page + real api_client -> HTTP -> a stand-in api-service.

Nothing inside the frontend is faked. A local HTTP server answers /api/identify and
/api/chat with the same JSON contract as api-service (docs/ms4/API_CONTRACT.md),
so the test covers multipart upload encoding, JSON parsing and error handling
across a real network call.
"""
import json
import threading
from email import message_from_bytes
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import api_client
from tests.conftest import png_bytes, texts

pytestmark = pytest.mark.integration


class FakeApiService(BaseHTTPRequestHandler):
    received = []
    fail = False

    def do_POST(self):
        if self.fail:
            return self._json(503, {"detail": "RAG service is currently unavailable."})
        if self.path == "/api/identify":
            body = self.rfile.read(int(self.headers["Content-Length"]))      # multipart/form-data
            head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
            upload = next(message_from_bytes(head + body, policy=HTTP).iter_parts())
            FakeApiService.received.append(("identify", upload.get_filename(), upload.get_content_type(),
                                            len(upload.get_payload(decode=True))))
            return self._json(200, {"species": "cocos_nucifera", "confidence": 0.8, "mock": False,
                                    "top5": [{"species": "cocos_nucifera", "confidence": 0.8},
                                             {"species": "phoenix_canariensis", "confidence": 0.1}]})
        if self.path == "/api/chat":
            question = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["question"]
            FakeApiService.received.append(("chat", question))
            return self._json(200, {"answer": f"About {question}", "sources": ["palm_07_cocos_nucifera.txt"]})
        self._json(404, {"detail": "Not Found"})

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def api_server(monkeypatch):
    FakeApiService.received, FakeApiService.fail = [], False
    server = HTTPServer(("127.0.0.1", 0), FakeApiService)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(api_client, "API_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    yield FakeApiService
    server.shutdown()
    server.server_close()


def test_identify_round_trip(open_page, api_server):
    at = open_page("identify")
    at.file_uploader[0].upload("coconut.png", png_bytes(), "image/png").run()
    at.button[0].click().run()

    (call,) = api_server.received
    assert call[:3] == ("identify", "coconut.png", "image/png") and call[3] > 0   # real multipart upload
    assert "Cocos nucifera" in texts(at.subheader)
    assert at.metric[0].value == "80.0%"


def test_chat_round_trip(open_page, api_server):
    at = open_page("chat")
    at.chat_input[0].set_value("Where do coconuts grow?").run()

    assert api_server.received == [("chat", "Where do coconuts grow?")]
    assert at.session_state["messages"][-1]["content"] == "About Where do coconuts grow?"
    assert "1. palm_07_cocos_nucifera.txt" in texts(at.caption)


@pytest.mark.parametrize("page", ["identify", "chat"])
def test_backend_error_shows_friendly_message(open_page, api_server, page):
    api_server.fail = True
    at = open_page(page)
    if page == "identify":
        at.file_uploader[0].upload("palm.png", png_bytes(), "image/png").run()
        at.button[0].click().run()
    else:
        at.chat_input[0].set_value("Hello?").run()

    assert not at.exception
    assert any("currently unavailable" in e for e in texts(at.error))
