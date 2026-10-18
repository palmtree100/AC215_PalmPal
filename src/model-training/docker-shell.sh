#!/bin/bash
# Run the model-training container. Run from the repo root.
#   ./src/model-training/docker-shell.sh
# Override knobs via env, e.g.:
#   MODEL=densenet121 SAMPLES_PER_CLASS=150 UNFREEZE=20 ./src/model-training/docker-shell.sh
set -e
docker compose run --rm model-training "$@"
