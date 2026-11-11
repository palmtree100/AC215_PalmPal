#!/bin/bash
# Upload the pipeline's INPUTS to the bucket: the raw photos (one folder per species), the
# manifest (photo -> observation, the dataset snapshot), the species list, and dataset v1's
# split (the frozen val/test the preprocess step extends). rsync only sends new/changed files.
#   ./src/ml-workflow/upload_raw_data.sh
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUCKET="${GCS_BUCKET_URI:-gs://palmpal-image-classifier}"

gcloud storage rsync --recursive "${ROOT}/data/raw" "${BUCKET}/data/raw"
gcloud storage cp "${ROOT}/data/manifest.csv" "${ROOT}/data/species.csv" "${BUCKET}/data/"
gcloud storage cp "${ROOT}/data/processed/splits.csv" "${BUCKET}/data/v1/processed/splits.csv"
echo "Pipeline inputs are in ${BUCKET}/data/"
