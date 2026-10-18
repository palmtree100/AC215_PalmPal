"""PalmPal data-processor — turn raw collected images into clean train/val/test splits.

Steps per species:
  1. validate  : open each image; drop corrupt/truncated files
  2. dedupe    : drop exact duplicates (md5 of file bytes)
  3. split     : stratified (per-class) random split into train/val/test (seeded -> reproducible)
  4. write     : copy files into data/processed/<split>/<slug>/ and record data/processed/splits.csv

Reads the species list from data/species.csv (falls back to whatever dirs exist under raw/).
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


def split_items(items):
    rnd = random.Random(SEED)
    items = items[:]
    rnd.shuffle(items)
    n = len(items)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    return {
        "train": items[:n_train],
        "val": items[n_train:n_train + n_val],
        "test": items[n_train + n_val:],
    }


def main():
    if CLEAN and PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR, ignore_errors=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    totals = {"train": 0, "val": 0, "test": 0}
    for slug in species_slugs():
        sdir = RAW_DIR / slug
        if not sdir.is_dir():
            print(f"! missing raw dir for {slug} — skipping")
            continue
        imgs = clean_images(sdir)
        parts = split_items(imgs)
        for split, files in parts.items():
            dest = PROCESSED_DIR / split / slug
            dest.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, dest / f.name)
                manifest_rows.append({"slug": slug, "split": split, "path": str(dest / f.name)})
            totals[split] += len(files)
        print(f"{slug:<32} train={len(parts['train']):>4} val={len(parts['val']):>4} test={len(parts['test']):>4}")

    with open(PROCESSED_DIR / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slug", "split", "path"])
        w.writeheader()
        w.writerows(manifest_rows)

    grand = sum(totals.values())
    print("-" * 56)
    print(f"TOTAL  train={totals['train']}  val={totals['val']}  test={totals['test']}  (all={grand})")
    print(f"Splits manifest: {PROCESSED_DIR / 'splits.csv'}")


if __name__ == "__main__":
    main()
