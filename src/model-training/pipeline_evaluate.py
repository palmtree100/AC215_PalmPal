"""Pipeline step 3 (evaluate): score the trained model on the held-out test set.

Runs inside the model-training container on Vertex AI Pipelines:
  1. download the test split (from the preprocess step) and model.pt (from the train step),
  2. run evaluate.py — top-1 / top-5 / macro-F1 + the quality gate,
  3. upload eval_metrics.json to this step's output (the next step shows it in the Vertex UI).
The step FAILS if macro-F1 is below --min-macro-f1, so the pipeline run is marked failed.
"""
import argparse
import subprocess
import sys
from pathlib import Path

from gcs_utils import download_prefix, upload_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-uri", required=True)
    ap.add_argument("--model-uri", required=True)
    ap.add_argument("--evaluation-uri", required=True)
    ap.add_argument("--min-macro-f1", default="0.0")
    args = ap.parse_args()

    data, model, out = Path("/tmp/data/processed"), Path("/tmp/model"), Path("/tmp/eval")
    download_prefix(args.dataset_uri.rstrip("/") + "/test", data / "test")
    download_prefix(args.model_uri, model)
    here = Path(__file__).resolve().parent
    result = subprocess.run([sys.executable, str(here / "evaluate.py"), "--model-dir", str(model),
                             "--data-dir", str(data), "--output", str(out / "eval_metrics.json"),
                             "--min-macro-f1", args.min_macro_f1])
    upload_dir(out, args.evaluation_uri)       # upload the metrics even if the gate failed
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
