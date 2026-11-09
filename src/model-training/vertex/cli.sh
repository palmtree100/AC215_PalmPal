#!/bin/bash
# Submit ONE Vertex AI custom training job (CPU — no GPU quota needed).
# "One successful run is sufficient" for MS3, so this is a small, fast run.
#   export WANDB_KEY=...                       # your W&B API key
#   GCS_BUCKET_URI=gs://palmpal-trainer ./src/model-training/vertex/cli.sh
set -e
: "${GCS_BUCKET_URI:?set GCS_BUCKET_URI, e.g. gs://palmpal-trainer}"
export GCP_REGION="${GCP_REGION:-us-central1}"

# ⚠️ CONFIRM THIS TAG before running — list valid PyTorch CPU images with:
#   gcloud artifacts docker tags list us-docker.pkg.dev/vertex-ai/training | grep pytorch-cpu
# (docs: https://cloud.google.com/vertex-ai/docs/training/pre-built-containers)
export EXECUTOR_IMAGE_URI="us-docker.pkg.dev/vertex-ai/training/pytorch-cpu.2-4.py310:latest"

export UUID=$(openssl rand -hex 4)
export DISPLAY_NAME="palmpal_training_${UUID}"
export PYTHON_PACKAGE_URI="${GCS_BUCKET_URI}/palmpal-trainer.tar.gz"
export DATA_URI="${GCS_BUCKET_URI}/processed"
export MODEL_OUT="${GCS_BUCKET_URI}/model"

# small run: few epochs, subsampled data — just enough to log one real run
export CMDARGS="--data-uri=${DATA_URI},--model-out=${MODEL_OUT},--model=efficientnetb0,--epochs=5,--samples-per-class=100,--wandb-key=${WANDB_KEY}"

gcloud ai custom-jobs create \
  --region="${GCP_REGION}" \
  --display-name="${DISPLAY_NAME}" \
  --python-package-uris="${PYTHON_PACKAGE_URI}" \
  --worker-pool-spec="machine-type=n1-standard-4,replica-count=1,executor-image-uri=${EXECUTOR_IMAGE_URI},python-module=trainer.task" \
  --args="${CMDARGS}"

echo "Submitted ${DISPLAY_NAME}. Watch it: Vertex AI > Training > Custom Jobs (region ${GCP_REGION})."
