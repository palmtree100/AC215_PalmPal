"""Shared fixtures for data-collector tests.

No test touches the real iNaturalist API or the real data/ folder:
  * ``data_dir``  - points every output path (species.csv, raw/, manifest.csv) at a temp folder
  * ``fast``      - removes the polite rate-limit sleeps so tests run instantly
  * ``jpeg``      - makes small real JPEG bytes (different colours -> different content)
"""
import io

import pytest
from PIL import Image

import collect


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "DATA_DIR", tmp_path)
    monkeypatch.setattr(collect, "SPECIES_CSV", tmp_path / "species.csv")
    monkeypatch.setattr(collect, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(collect, "MANIFEST_CSV", tmp_path / "manifest.csv")
    return tmp_path


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(collect, "RATE_DELAY", 0)
    monkeypatch.setattr(collect.time, "sleep", lambda _s: None)


def make_jpeg(color=(0, 128, 0), size=(800, 600)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def jpeg():
    return make_jpeg
