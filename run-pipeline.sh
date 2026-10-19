#!/bin/bash
# PalmPal — run the full vision pipeline in CONTAINERS with ONE command:
#   data-collector  ->  data-processor  ->  model-training
#
# Requires: Docker running + a .env file (cp .env.example .env).
# Override any knob via env, e.g.:
#   MODEL=densenet121 EPOCHS=10 SAMPLES_PER_CLASS=150 ./run-pipeline.sh
set -e
cd "$(dirname "$0")"

echo "==> [1/3] data-collector  (download images + build manifest)"
docker compose run --rm data-collector --all

echo "==> [2/3] data-processor  (validate/dedup + train/val/test split)"
docker compose run --rm data-processor

echo "==> [3/3] model-training  (transfer-learning baseline)"
docker compose run --rm model-training

echo "==> Pipeline complete. Trained model + metrics are in ./models/"
