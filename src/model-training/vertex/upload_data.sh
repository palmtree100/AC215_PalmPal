#!/bin/bash
# Upload a processed dataset version to GCS so Vertex AI training jobs can read it.
# Layout: <bucket>/data/<version>/processed/{train,val,test}/<class>/*.jpg
#   ./src/model-training/vertex/upload_data.sh            # v1 (data/processed)
#   DATA_VERSION=v2 ./src/model-training/vertex/upload_data.sh   # v2 (data/processed_v2)
# rsync only uploads files that are new or changed, so re-running is cheap.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
GCS_BUCKET_URI="${GCS_BUCKET_URI:-gs://palmpal-image-classifier}"
DATA_VERSION="${DATA_VERSION:-v1}"

case "$DATA_VERSION" in
  v1) LOCAL="${ROOT}/data/processed" ;;
  *)  LOCAL="${ROOT}/data/processed_${DATA_VERSION}" ;;
esac
DEST="${GCS_BUCKET_URI}/data/${DATA_VERSION}/processed"

echo "Uploading ${LOCAL} -> ${DEST} ..."
gcloud storage rsync --recursive "${LOCAL}" "${DEST}"
echo "Done. Data is at ${DEST}/{train,val,test}/<class>/*.jpg"
