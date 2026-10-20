"""PalmPal data-processor — turn raw collected images into clean train/val/test splits.

Steps per species:
  1. validate : open each image; drop corrupt/truncated files
  2. dedupe   : drop exact duplicates (md5 of file bytes)
  3. split    : OBSERVATION-grouped, per-class, seeded split into train/val/test. All photos from
                the same iNaturalist observation go to the SAME split, so near-duplicate photos of
                one plant can't leak across train/test.
  4. write    : copy files into data/processed/<split>/<slug>/ and record data/processed/splits.csv

Reads the species list from data/species.csv and the photo->observation map from data/manifest.csv.
Config is via environment variables (see README). Run once after the dataset is final.
"""
import csv
import hashlib
import os
import random
import shutil
from pathlib import Path

from PIL import Image

RAW_DIR = Path(os.environ.get("RAW_DIR", "data/raw"))
PROCESSED_DIR = Path(os.environ.get("PROCESSED_DIR", "data/processed"))
SPECIES_CSV = Path(os.environ.get("SPECIES_CSV", "data/species.csv"))
MANIFEST_CSV = Path(os.environ.get("MANIFEST_CSV", "data/manifest.csv"))
TRAIN_FRAC = float(os.environ.get("TRAIN_FRAC", "0.70"))
VAL_FRAC = float(os.environ.get("VAL_FRAC", "0.15"))
# test = remainder
SEED = int(os.environ.get("SEED", "42"))
CLEAN = os.environ.get("CLEAN", "true").lower() == "true"
PROCESS_LIMIT = int(os.environ.get("PROCESS_LIMIT", "0"))  # 0 = all species (>0 for smoke tests)


def species_slugs():
    if SPECIES_CSV.exists():
        with open(SPECIES_CSV) as f:
            slugs = [row["slug"] for row in csv.DictReader(f)]
    else:
        slugs = sorted(d.name for d in RAW_DIR.iterdir() if d.is_dir())
    return slugs[:PROCESS_LIMIT] if PROCESS_LIMIT else slugs


def load_observation_map():
    """photo_id -> observation_id, from the manifest (enables leakage-free grouped splits)."""
    mapping = {}
    if MANIFEST_CSV.exists():
        with open(MANIFEST_CSV) as f:
            for row in csv.DictReader(f):
                mapping[row["photo_id"]] = row["observation_id"]
    return mapping


def clean_images(species_dir):
    """Return a list of valid, de-duplicated image paths for one species."""
    good, seen_hashes = [], set()
    for p in sorted(species_dir.glob("*.jpg")):
        try:
            with Image.open(p) as im:
                im.verify()  # catches truncated/corrupt files
        except Exception:
            print(f"    drop corrupt: {p.name}")
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen_hashes:
            print(f"    drop duplicate: {p.name}")
            continue
        seen_hashes.add(h)
        good.append(p)
    return good


def split_by_observation(files, obs_map):
    """Group photos by observation, then split the OBSERVATIONS 70/15/15 (seeded).
    All photos of one observation stay together -> no train/test leakage.
    Returns {split: [(path, observation_id), ...]}."""
    groups = {}
    for p in files:
        obs_id = obs_map.get(p.stem, p.stem)  # filename stem is the photo_id
        groups.setdefault(obs_id, []).append(p)
    obs_ids = sorted(groups)                   # deterministic order before shuffle
    random.Random(SEED).shuffle(obs_ids)
    n = len(obs_ids)
    n_train, n_val = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
    split_ids = {
        "train": obs_ids[:n_train],
        "val": obs_ids[n_train:n_train + n_val],
        "test": obs_ids[n_train + n_val:],
    }
    return {s: [(p, oid) for oid in ids for p in groups[oid]] for s, ids in split_ids.items()}


def main():
    if CLEAN and PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR, ignore_errors=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    obs_map = load_observation_map()
    if not obs_map:
        msg = (f"manifest not found at {MANIFEST_CSV} — cannot build leakage-free "
               "observation-grouped splits")
        if os.environ.get("ALLOW_PHOTO_SPLIT", "false").lower() != "true":
            raise SystemExit(
                f"ERROR: {msg}.\n"
                "Run data-collector first (it writes data/manifest.csv), or set "
                "ALLOW_PHOTO_SPLIT=true to allow per-photo splitting (LEAKAGE POSSIBLE)."
            )
        print(f"! {msg}; ALLOW_PHOTO_SPLIT=true -> per-photo grouping (LEAKAGE POSSIBLE)")

    rows = []
    totals = {"train": 0, "val": 0, "test": 0}
    for slug in species_slugs():
        sdir = RAW_DIR / slug
        if not sdir.is_dir():
            print(f"! missing raw dir for {slug} — skipping")
            continue
        imgs = clean_images(sdir)
        parts = split_by_observation(imgs, obs_map)
        for split, items in parts.items():
            dest = PROCESSED_DIR / split / slug
            dest.mkdir(parents=True, exist_ok=True)
            for p, oid in items:
                shutil.copy2(p, dest / p.name)
                rows.append({"slug": slug, "split": split, "observation_id": oid, "path": str(dest / p.name)})
            totals[split] += len(items)
        print(f"{slug:<32} train={len(parts['train']):>4} val={len(parts['val']):>4} test={len(parts['test']):>4}")

    with open(PROCESSED_DIR / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "split", "observation_id", "path"])
        w.writeheader()
        w.writerows(rows)

    grand = sum(totals.values())
    print("-" * 56)
    print(f"TOTAL  train={totals['train']}  val={totals['val']}  test={totals['test']}  (all={grand})")
    print(f"Splits manifest: {PROCESSED_DIR / 'splits.csv'}")


if __name__ == "__main__":
    main()
