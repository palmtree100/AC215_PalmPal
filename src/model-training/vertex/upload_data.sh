#!/bin/bash
# Upload the processed dataset to GCS so the Vertex AI training job can read it.
# Run from anywhere, after creating a bucket:
#   GCS_BUCKET_URI=gs://palmpal-trainer ./src/model-training/vertex/upload_data.sh
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
: "${GCS_BUCKET_URI:?set GCS_BUCKET_URI, e.g. gs://palmpal-trainer}"

echo "Uploading ${ROOT}/data/processed -> ${GCS_BUCKET_URI}/processed ..."
gsutil -m cp -r "${ROOT}/data/processed" "${GCS_BUCKET_URI}/processed_tmp" 2>/dev/null || true
# gsutil copies the dir itself; normalize so the layout is <bucket>/processed/{train,val,test}
gsutil -m cp -r "${ROOT}/data/processed/"* "${GCS_BUCKET_URI}/processed/"
echo "Done. Data is at ${GCS_BUCKET_URI}/processed/{train,val,test}/<class>/*.jpg"
