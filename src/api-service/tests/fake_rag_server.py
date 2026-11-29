"""A stand-in for rag-service that speaks the same HTTP contract.

    POST /api/chat {"question": "..."}  ->  200 {"answer": "...", "sources": [...]}

The real rag-service needs Vertex AI / Gemini credentials and a ChromaDB index,
which CI does not have, so tests use this instead. It is a real HTTP server, so
the api-service makes genuine network calls to it.

Used by the integration tests (imported, run in a thread) and by CI's system
test (run as its own container next to the API container):

    python tests/fake_rag_server.py --port 8001
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

ERROR_TRIGGER = "trigger-error"


class FakeRagHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        question = json.loads(self.rfile.read(length) or b"{}").get("question", "")

        if self.path != "/api/chat":
            self._send(404, {"detail": "Not Found"})
        elif question == ERROR_TRIGGER:
            self._send(500, {"detail": "vector store offline"})
        else:
            self._send(200, {"answer": f"Answer about: {question}",
                             "sources": ["palms_of_florida.pdf"]})

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep test output quiet
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    print(f"Fake RAG server listening on {args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), FakeRagHandler).serve_forever()
