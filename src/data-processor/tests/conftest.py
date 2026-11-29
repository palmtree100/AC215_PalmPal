"""Shared fixtures for data-processor tests.

``dataset`` points every input/output path of process.py and extend.py at a temp
folder and returns a small helper object for writing real (tiny) JPEGs, the
manifest (photo -> observation) and the species list.
"""
import csv
import io

import pytest
from PIL import Image

import extend
import process


def jpeg_bytes(seed: int) -> bytes:
    """A tiny real JPEG whose bytes depend on `seed` (different seeds -> different files)."""
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (seed % 256, (seed * 7) % 256, (seed * 13) % 256)).save(buf, format="JPEG")
    return buf.getvalue()


class Dataset:
    def __init__(self, root):
        self.root = root
        self.raw = root / "raw"
        self.manifest_rows = []

    def add_photo(self, slug, photo_id, obs_id, content=None):
        d = self.raw / slug
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{photo_id}.jpg"
        path.write_bytes(content if content is not None else jpeg_bytes(int(photo_id)))
        self.manifest_rows.append({"photo_id": str(photo_id), "observation_id": str(obs_id)})
        return path

    def add_observations(self, slug, n_obs, photos_per_obs=1, start_pid=1, start_obs=1):
        pid = start_pid
        for o in range(start_obs, start_obs + n_obs):
            for _ in range(photos_per_obs):
                self.add_photo(slug, pid, f"obs{o}")
                pid += 1
        return pid

    def write_manifest(self):
        with open(process.MANIFEST_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["photo_id", "observation_id"])
            w.writeheader()
            w.writerows(self.manifest_rows)

    def write_species(self, slugs):
        with open(process.SPECIES_CSV, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["rank", "slug"])
            w.writeheader()
            w.writerows({"rank": i, "slug": s} for i, s in enumerate(slugs, 1))


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    ds = Dataset(tmp_path)
    monkeypatch.setattr(process, "RAW_DIR", ds.raw)
    monkeypatch.setattr(process, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(process, "SPECIES_CSV", tmp_path / "species.csv")
    monkeypatch.setattr(process, "MANIFEST_CSV", tmp_path / "manifest.csv")
    monkeypatch.setattr(process, "PROCESS_LIMIT", 0)
    monkeypatch.setattr(process, "CLEAN", True)
    # extend.py imported RAW_DIR from process at import time, so patch its copy too
    monkeypatch.setattr(extend, "RAW_DIR", ds.raw)
    monkeypatch.setattr(extend, "FROZEN_SPLITS", tmp_path / "processed" / "splits.csv")
    monkeypatch.setattr(extend, "OUT_DIR", tmp_path / "processed_v2")
    monkeypatch.delenv("ALLOW_PHOTO_SPLIT", raising=False)
    return ds
