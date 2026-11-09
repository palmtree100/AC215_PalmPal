"""Vertex AI entrypoint — downloads data from GCS, runs train.py, uploads the model.

Vertex runs this as `python -m trainer.task <args>` inside a prebuilt PyTorch container.
It reuses the SAME train.py as local runs (copied in next to this file by
package-trainer.sh), so there is one source of truth for the training code.
"""
import argparse
import os
import subprocess
import sys


def gsutil(*args):
    subprocess.run(["gsutil", "-m", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-uri", required=True, help="gs://bucket/processed")
    ap.add_argument("--model-out", default="", help="gs://bucket/model (where to upload artifacts)")
    ap.add_argument("--wandb-key", default="")
    ap.add_argument("--model", default="efficientnetb0")
    ap.add_argument("--epochs", default="15")
    ap.add_argument("--unfreeze", default="0")
    ap.add_argument("--samples-per-class", default="0")
    args, _ = ap.parse_known_args()

    # 1) pull the dataset down from GCS
    local_data = "/tmp/data/processed"
    os.makedirs(local_data, exist_ok=True)
    gsutil("cp", "-r", args.data_uri.rstrip("/") + "/*", local_data)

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
    })
    if args.wandb_key:
        env["WANDB_API_KEY"] = args.wandb_key
        env["USE_WANDB"] = "true"
    subprocess.run([sys.executable, os.path.join(here, "train.py")], env=env, check=True)

    # 3) upload artifacts (model.pt + metrics) to GCS
    dest = os.environ.get("AIP_MODEL_DIR") or args.model_out
    if dest:
        gsutil("cp", "-r", out_local + "/*", dest.rstrip("/") + "/")
        print(f"Uploaded model artifacts to {dest}")
    else:
        print("No --model-out / AIP_MODEL_DIR set; artifacts left in the job's /tmp only.")


if __name__ == "__main__":
    main()
