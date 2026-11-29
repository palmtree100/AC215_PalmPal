"""Vertex AI entrypoint — copies data from GCS, runs train.py, uploads the model.

Vertex runs this as `python -m trainer.task <args>` inside a prebuilt PyTorch container.
It reuses the SAME train.py as local runs (copied in next to this file by
package-trainer.sh), so there is one source of truth for the training code.

GCS access: uses gsutil if the image has it; otherwise falls back to Vertex's built-in
Cloud Storage FUSE mount, which exposes gs://<bucket>/<path> as /gcs/<bucket>/<path>.
"""
import argparse
import os
import shutil
import subprocess
import sys


def gcs_to_fuse(uri):
    """gs://bucket/path -> /gcs/bucket/path (Vertex's Cloud Storage FUSE mount)."""
    return "/gcs/" + uri[len("gs://"):] if uri.startswith("gs://") else uri


def copy_from_gcs(src_uri, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    if shutil.which("gsutil"):
        subprocess.run(["gsutil", "-m", "-q", "cp", "-r", src_uri.rstrip("/") + "/*", dst_dir], check=True)
    else:
        shutil.copytree(gcs_to_fuse(src_uri.rstrip("/")), dst_dir, dirs_exist_ok=True)


def copy_to_gcs(src_dir, dst_uri):
    if shutil.which("gsutil"):
        subprocess.run(["gsutil", "-m", "-q", "cp", "-r", src_dir.rstrip("/") + "/*", dst_uri.rstrip("/") + "/"],
                       check=True)
    else:
        shutil.copytree(src_dir, gcs_to_fuse(dst_uri.rstrip("/")), dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-uri", required=True, help="gs://bucket/data/<version>/processed")
    ap.add_argument("--model-out", default="", help="gs://bucket/model/<run> (where to upload artifacts)")
    ap.add_argument("--wandb-key", default="")
    ap.add_argument("--wandb-project", default="palmpal")
    ap.add_argument("--wandb-group", default="")
    ap.add_argument("--wandb-tags", default="", help='"+"-separated, e.g. v2+arch (commas split gcloud args)')
    ap.add_argument("--run-name", default="")
    ap.add_argument("--data-version", default="v1")
    ap.add_argument("--model", default="efficientnetb0")
    ap.add_argument("--epochs", default="15")
    ap.add_argument("--unfreeze", default="0")
    ap.add_argument("--samples-per-class", default="0")
    ap.add_argument("--seed", default="42")
    args, _ = ap.parse_known_args()

    # 1) copy the dataset from GCS to local disk (many small files read every epoch —
    #    much faster from local disk than over the network)
    local_data = "/tmp/data/processed"
    print(f"Copying {args.data_uri} -> {local_data} ...", flush=True)
    copy_from_gcs(args.data_uri, local_data)

    # 2) run the shared train.py (sits beside this file after packaging)
    here = os.path.dirname(os.path.abspath(__file__))
    out_local = "/tmp/model_out"
    env = os.environ.copy()
    env.update({
        "PROCESSED_DIR": local_data,
        "OUTPUT_DIR": out_local,
        "MODEL": args.model,
        "EPOCHS": args.epochs,
        "UNFREEZE": args.unfreeze,
        "SAMPLES_PER_CLASS": args.samples_per_class,
        "SEED": args.seed,
        "DATA_VERSION": args.data_version,
        "WANDB_PROJECT": args.wandb_project,
        "WANDB_GROUP": args.wandb_group,
        "WANDB_TAGS": args.wandb_tags,
        "PLATFORM": "vertex",
    })
    if args.run_name:
        env["RUN_NAME"] = args.run_name
    if args.wandb_key:
        env["WANDB_API_KEY"] = args.wandb_key
        env["USE_WANDB"] = "true"
    subprocess.run([sys.executable, os.path.join(here, "train.py")], env=env, check=True)

    # 3) upload artifacts (model.pt + metrics.json + history.json) to GCS
    dest = args.model_out or os.environ.get("AIP_MODEL_DIR", "")
    if dest:
        copy_to_gcs(out_local, dest)
        print(f"Uploaded model artifacts to {dest}", flush=True)
    else:
        print("No --model-out / AIP_MODEL_DIR set; artifacts left in the job's /tmp only.")


if __name__ == "__main__":
    main()
