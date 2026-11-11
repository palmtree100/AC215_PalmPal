#!/bin/bash
set -e
# Activate the uv-managed virtual environment, then run:
#   - a specific script if the first argument is one (e.g. the Vertex pipeline step:
#     docker run <image> pipeline_preprocess.py --raw-uri ...), otherwise
#   - the processor itself with any args passed (docker compose / run-pipeline.sh).
source /opt/venv/bin/activate
if [[ "${1:-}" == *.py ]]; then
  exec python "$@"
fi
exec python process.py "$@"
