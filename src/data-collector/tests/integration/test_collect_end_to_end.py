"""Integration test: the whole collector (`collect.py --all`) against a stand-in iNaturalist.

A local HTTP server answers the same API routes the collector uses (taxa,
species_counts, observations, photo files), so the real code runs unchanged:
real HTTP requests, JSON parsing, image download/resize, files on disk, and the
manifest. Nothing touches the internet.
"""
import csv
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from PIL import Image

import collect

pytestmark = pytest.mark.integration

# taxon_id -> (name, observation_count, cc_photo_ids)
SPECIES = {
    1: ("Sabal palmetto", 900, [11, 12, 13]),
    2: ("Cocos nucifera", 800, [21, 22, 23, 24]),
    3: ("Serenoa repens", 700, [31]),
}


def photo_bytes(pid):
    buf = io.BytesIO()
    Image.new("RGB", (1024, 768), (pid * 7 % 256, pid * 3 % 256, 120)).save(buf, format="JPEG")
    return buf.getvalue()


def make_handler(base_url):
    class FakeINat(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/v1/taxa":
                return self._json({"results": [{"id": 7, "name": "Arecaceae"}]})
            if url.path == "/v1/observations/species_counts":
                return self._json({"results": [{"taxon": {"id": t, "name": n}, "count": c}
                                               for t, (n, c, _) in SPECIES.items()]})
            if url.path == "/v1/observations":
                name, _, pids = SPECIES[int(q["taxon_id"])]
                if "photo_license" in q:                      # CC-count query (per_page=1)
                    return self._json({"total_results": len(pids)})
                obs = [{"id": 1000 + p, "photos": [{"id": p, "license_code": "cc-by",
                                                    "url": f"{base_url}/photos/{p}/square.jpg"}]}
                       for p in pids]
                return self._json({"results": obs if q.get("page") == "1" else [],
                                   "total_results": len(obs)})
            if url.path.startswith("/photos/"):
                return self._bytes(photo_bytes(int(url.path.split("/")[2])), "image/jpeg")
            self.send_error(404)

        def _json(self, payload):
            self._bytes(json.dumps(payload).encode(), "application/json")

        def _bytes(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return FakeINat


@pytest.fixture
def fake_inat_server(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), None)
    base = f"http://127.0.0.1:{server.server_port}"
    server.RequestHandlerClass = make_handler(base)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(collect, "BASE", f"{base}/v1")
    yield base
    server.shutdown()
    server.server_close()


def test_collect_all_builds_species_list_images_and_manifest(
        fake_inat_server, data_dir, fast, monkeypatch):
    monkeypatch.setattr(collect, "NUM_SPECIES", 2)
    monkeypatch.setattr(collect, "POOL_SIZE", 3)
    monkeypatch.setattr(collect, "IMAGE_SIZE", 128)
    monkeypatch.setattr("sys.argv", ["collect.py", "--all"])

    collect.main()

    # species.csv: top 2 by CC-licensed observations (Cocos 4 > Sabal 3 > Serenoa 1)
    species = collect.load_species()
    assert [s["slug"] for s in species] == ["cocos_nucifera", "sabal_palmetto"]

    # manifest: one row per downloaded photo, pointing at a real resized file
    with open(collect.MANIFEST_CSV) as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["photo_id"] for r in rows) == ["11", "12", "13", "21", "22", "23", "24"]
    for r in rows:
        with Image.open(r["local_path"]) as im:
            assert max(im.size) == 128

    # idempotent: a second run downloads nothing new and keeps the manifest unchanged
    before = collect.MANIFEST_CSV.read_text()
    monkeypatch.setattr("sys.argv", ["collect.py", "--download"])
    collect.main()
    assert collect.MANIFEST_CSV.read_text() == before
