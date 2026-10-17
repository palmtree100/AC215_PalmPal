"""PalmPal data-collector — download palm (Arecaceae) images from the iNaturalist API.

Two stages:
  --discover : find the top-N species by research-grade observation count -> data/species.csv
  --download : for each species in species.csv, download up to MAX_PER_SPECIES CC-licensed
               photos, resize to IMAGE_SIZE, save under data/raw/<slug>/, and record every
               image in data/manifest.csv (the reproducible dataset snapshot).
  --all      : discover, then download.

Idempotent: re-running skips photos already in the manifest / on disk.
Config is via environment variables (see README). All defaults are sensible for MS2.
"""
import argparse
import csv
import io
import os
import re
import time
from pathlib import Path

import requests
from PIL import Image

BASE = "https://api.inaturalist.org/v1"
UA = os.environ.get("INAT_USER_AGENT", "PalmPal-AC215/1.0 (educational project)")
HEADERS = {"User-Agent": UA}

# --- config (env-overridable) ---
FAMILY = os.environ.get("INAT_FAMILY", "Arecaceae")
NUM_SPECIES = int(os.environ.get("NUM_SPECIES", "32"))
MAX_PER_SPECIES = int(os.environ.get("MAX_PER_SPECIES", "200"))  # 0 = no cap (all photos)
IMAGE_SIZE = int(os.environ.get("IMAGE_SIZE", "512"))
QUALITY_GRADE = os.environ.get("QUALITY_GRADE", "research")
PHOTO_SIZE = os.environ.get("PHOTO_SIZE", "large")  # iNat source size to fetch before resize
LICENSED_ONLY = os.environ.get("LICENSED_ONLY", "true").lower() == "true"
RATE_DELAY = float(os.environ.get("RATE_DELAY", "1.0"))  # seconds between API pages
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))

SPECIES_CSV = DATA_DIR / "species.csv"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
MANIFEST_FIELDS = [
    "taxon_id", "scientific_name", "slug", "observation_id",
    "photo_id", "license_code", "source_url", "local_path",
]


def api_get(path, **params):
    r = requests.get(f"{BASE}/{path}", params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def photo_url(square_url, size=PHOTO_SIZE):
    # .../photos/12345/square.jpg -> .../photos/12345/large.jpg
    return square_url.replace("/square.", f"/{size}.")


def discover():
    fam = api_get("taxa", q=FAMILY, rank="family")
    tid = fam["results"][0]["id"]
    data = api_get(
        "observations/species_counts",
        taxon_id=tid, quality_grade=QUALITY_GRADE, rank="species",
        per_page=max(NUM_SPECIES, 40),
    )
    rows = []
    for i, r in enumerate(data["results"][:NUM_SPECIES], 1):
        t = r["taxon"]
        rows.append({
            "rank": i,
            "taxon_id": t["id"],
            "scientific_name": t["name"],
            "common_name": t.get("preferred_common_name", ""),
            "slug": slugify(t["name"]),
            "observation_count": r["count"],
        })
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(SPECIES_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Discovered top {len(rows)} {FAMILY} species (taxon {tid}) -> {SPECIES_CSV}")
    return rows


def load_species():
    with open(SPECIES_CSV) as f:
        return list(csv.DictReader(f))


def seen_photo_ids():
    ids = set()
    if MANIFEST_CSV.exists():
        with open(MANIFEST_CSV) as f:
            for row in csv.DictReader(f):
                ids.add(row["photo_id"])
    return ids


def download_species(sp, seen):
    slug, taxon_id, sci = sp["slug"], sp["taxon_id"], sp["scientific_name"]
    out_dir = RAW_DIR / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = MAX_PER_SPECIES
    got, page, new_rows = 0, 1, []
    while True:
        data = api_get(
            "observations",
            taxon_id=taxon_id, quality_grade=QUALITY_GRADE, photos="true",
            per_page=50, page=page,
        )
        results = data.get("results", [])
        if not results:
            break
        for obs in results:
            for p in obs.get("photos", []):
                if cap and got >= cap:
                    break
                pid = str(p["id"])
                lic = p.get("license_code")
                if LICENSED_ONLY and not lic:
                    continue  # null license = all-rights-reserved; skip
                if pid in seen:
                    continue
                dest = out_dir / f"{pid}.jpg"
                if dest.exists():
                    seen.add(pid)
                    continue
                url = photo_url(p["url"])
                try:
                    content = requests.get(url, headers=HEADERS, timeout=60).content
                    img = Image.open(io.BytesIO(content)).convert("RGB")
                    img.thumbnail((IMAGE_SIZE, IMAGE_SIZE))  # preserves aspect ratio
                    img.save(dest, "JPEG", quality=90)
                except Exception as e:  # skip unreadable/broken photos, keep going
                    print(f"    ! skip photo {pid}: {e}")
                    continue
                seen.add(pid)
                got += 1
                new_rows.append({
                    "taxon_id": taxon_id, "scientific_name": sci, "slug": slug,
                    "observation_id": obs["id"], "photo_id": pid, "license_code": lic,
                    "source_url": url, "local_path": str(dest),
                })
            if cap and got >= cap:
                break
        if cap and got >= cap:
            break
        if page * 50 >= data.get("total_results", 0):
            break
        page += 1
        time.sleep(RATE_DELAY)
    return new_rows, got


def download_all(limit=0):
    species = load_species()
    if limit:
        species = species[:limit]
    seen = seen_photo_ids()
    write_header = not MANIFEST_CSV.exists()
    total = 0
    for sp in species:
        new_rows, got = download_species(sp, seen)
        if new_rows:
            with open(MANIFEST_CSV, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
                if write_header:
                    w.writeheader()
                    write_header = False
                w.writerows(new_rows)
        total += got
        print(f"[{sp.get('rank', '?'):>2}] {sp['scientific_name']:<32} +{got} images")
        time.sleep(RATE_DELAY)
    print(f"Done. {total} new images. Manifest: {MANIFEST_CSV}")


def main():
    ap = argparse.ArgumentParser(description="PalmPal iNaturalist image collector")
    ap.add_argument("--discover", action="store_true", help="find top-N species -> species.csv")
    ap.add_argument("--download", action="store_true", help="download images listed in species.csv")
    ap.add_argument("--all", action="store_true", help="discover, then download")
    ap.add_argument("--limit", type=int, default=0, help="only download the first N species (for smoke tests)")
    args = ap.parse_args()

    if args.all or args.discover:
        discover()
    if args.all or args.download:
        if not SPECIES_CSV.exists():
            discover()
        download_all(limit=args.limit)
    if not (args.discover or args.download or args.all):
        ap.print_help()


if __name__ == "__main__":
    main()
