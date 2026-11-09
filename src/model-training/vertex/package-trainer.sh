#!/bin/bash
# Package the trainer and upload it to GCS for Vertex AI.
# Copies the shared train.py in beside task.py (one source of truth), tars the
# package, and uploads it. Run after creating a bucket:
#   GCS_BUCKET_URI=gs://palmpal-trainer ./src/model-training/vertex/package-trainer.sh
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
: "${GCS_BUCKET_URI:?set GCS_BUCKET_URI, e.g. gs://palmpal-trainer}"

cp ../train.py package/trainer/train.py          # share the exact local trainer
rm -f trainer.tar.gz
tar czf trainer.tar.gz package
gsutil cp trainer.tar.gz "${GCS_BUCKET_URI}/palmpal-trainer.tar.gz"
echo "Uploaded ${GCS_BUCKET_URI}/palmpal-trainer.tar.gz"
