"""Pipeline step 2 (train): train a model on the dataset produced by the preprocess step.

Runs inside the model-training GPU container on Vertex AI Pipelines (on a T4):
  1. download the dataset (train/val/test folders) from the preprocess step's output,
  2. run the SAME train.py used locally and on Vertex custom jobs (logs to W&B),
  3. upload model.pt + metrics.json + history.json to this step's model output.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from gcs_utils import download_prefix, upload_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-uri", required=True)
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--model", default="efficientnet_b0.ra_in1k")
    ap.add_argument("--epochs", default="25")
    ap.add_argument("--unfreeze", default="0")
    ap.add_argument("--samples-per-class", default="0")
    ap.add_argument("--seed", default="42")
    ap.add_argument("--run-name", default="")
    ap.add_argument("--data-version", default="v2")
    ap.add_argument("--wandb-key", default="")
    ap.add_argument("--wandb-project", default="palmpal")
    ap.add_argument("--wandb-group", default="")
    ap.add_argument("--wandb-tags", default="")
    args = ap.parse_args()

    data, out = Path("/tmp/data/processed"), Path("/tmp/model_out")
    print(f"Downloading dataset from {args.dataset_uri} ...", flush=True)
    print(f"  {download_prefix(args.dataset_uri, data)} files", flush=True)

    env = os.environ.copy()
    env.update({
        "PROCESSED_DIR": str(data), "OUTPUT_DIR": str(out), "MODEL": args.model,
        "EPOCHS": args.epochs, "UNFREEZE": args.unfreeze,
        "SAMPLES_PER_CLASS": args.samples_per_class, "SEED": args.seed,
        "DATA_VERSION": args.data_version, "PLATFORM": "vertex-pipeline",
        "WANDB_PROJECT": args.wandb_project, "WANDB_GROUP": args.wandb_group,
        "WANDB_TAGS": args.wandb_tags,
    })
    if args.run_name:
        env["RUN_NAME"] = args.run_name
    if args.wandb_key:
        env["WANDB_API_KEY"], env["USE_WANDB"] = args.wandb_key, "true"
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "train.py")], env=env, check=True)

    print(f"Uploading model to {args.model_uri} ...", flush=True)
    print(f"  {upload_dir(out, args.model_uri)} files", flush=True)


if __name__ == "__main__":
    main()
