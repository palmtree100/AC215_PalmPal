"""Pipeline step 1 (preprocess): build a dataset version in the cloud.

Runs inside the data-processor container on Vertex AI Pipelines:
  1. download the raw photos, the manifest (photo -> observation), the species list and the
     FROZEN split (the earlier version's splits.csv) from the bucket,
  2. run extend.py — validate images, drop duplicates, keep the frozen val/test photos in
     place, fill val/test to N per species with new observations, everything else -> train,
     and verify the result (fails loudly on any leakage),
  3. upload the finished train/val/test folders (+ splits.csv) to the step's output location.

Same code and same inputs as the local build, so the pipeline reproduces the dataset exactly.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from gcs_utils import download_file, download_prefix, upload_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-uri", required=True, help="gs://bucket/data/raw (one folder per species)")
    ap.add_argument("--manifest-uri", required=True, help="gs://bucket/data/manifest.csv")
    ap.add_argument("--species-uri", required=True, help="gs://bucket/data/species.csv")
    ap.add_argument("--frozen-splits-uri", required=True, help="splits.csv of the version to extend")
    ap.add_argument("--output-uri", required=True, help="where to write the processed dataset")
    ap.add_argument("--val-per-class", default="100")
    ap.add_argument("--test-per-class", default="100")
    args = ap.parse_args()

    work = Path("/tmp/work")
    raw, out = work / "raw", work / "out" / "processed"
    print(f"Downloading raw photos from {args.raw_uri} ...", flush=True)
    n = download_prefix(args.raw_uri, raw)
    print(f"  {n} files", flush=True)
    download_file(args.manifest_uri, work / "manifest.csv")
    download_file(args.species_uri, work / "species.csv")
    download_file(args.frozen_splits_uri, work / "frozen_splits.csv")

    env = os.environ.copy()
    env.update({
        "RAW_DIR": str(raw), "MANIFEST_CSV": str(work / "manifest.csv"),
        "SPECIES_CSV": str(work / "species.csv"), "FROZEN_SPLITS": str(work / "frozen_splits.csv"),
        "OUT_DIR": str(out), "VAL_PER_CLASS": args.val_per_class, "TEST_PER_CLASS": args.test_per_class,
    })
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "extend.py")], env=env, check=True)

    print(f"Uploading dataset to {args.output_uri} ...", flush=True)
    n = upload_dir(out, args.output_uri)
    print(f"  {n} files uploaded", flush=True)


if __name__ == "__main__":
    main()
