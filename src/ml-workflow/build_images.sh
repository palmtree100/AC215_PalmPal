#!/bin/bash
# Build the pipeline's container images for Google's machines (linux/amd64 — a Mac builds
# arm64 by default) and push them to Artifact Registry, where Vertex AI Pipelines pulls them.
#   ./src/ml-workflow/build_images.sh              # build + push both images
#   PUSH=false ./src/ml-workflow/build_images.sh   # build only
# Prereqs: Docker Desktop running; Artifact Registry repo "palmpal-classifier-pipeline" (Docker, us-central1);
# the gcloud account has Artifact Registry Writer.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROJECT="${GCP_PROJECT:-palmpal}"
REGION="${GCP_REGION:-us-central1}"
REPO="${IMAGE_REPO:-${REGION}-docker.pkg.dev/${PROJECT}/palmpal-classifier-pipeline}"
TAG="${IMAGE_TAG:-ms3-v1}"            # must match IMAGE_TAG in pipeline.py
PUSH="${PUSH:-true}"

echo "=== data-processor -> ${REPO}/data-processor:${TAG}"
docker buildx build --platform linux/amd64 --load \
  -t "${REPO}/data-processor:${TAG}" "${ROOT}/src/data-processor"

echo "=== model-training (GPU) -> ${REPO}/model-training-gpu:${TAG}"
docker buildx build --platform linux/amd64 --load -f "${ROOT}/src/model-training/Dockerfile.gpu" \
  -t "${REPO}/model-training-gpu:${TAG}" "${ROOT}/src/model-training"

if [[ "$PUSH" == "true" ]]; then
  gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet   # lets docker push via gcloud
  docker push "${REPO}/data-processor:${TAG}"
  docker push "${REPO}/model-training-gpu:${TAG}"
fi
echo "Done."
