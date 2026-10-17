#!/bin/bash
# Run the data-collector container. Run from the repo root.
#   ./src/data-collector/docker-shell.sh --discover         # just find the species
#   ./src/data-collector/docker-shell.sh --download         # download images
#   ./src/data-collector/docker-shell.sh --all              # both (default)
set -e

export IMAGE_SIZE=${IMAGE_SIZE:-512}
export MAX_PER_SPECIES=${MAX_PER_SPECIES:-200}
export NUM_SPECIES=${NUM_SPECIES:-32}

docker compose run --rm data-collector "${@:---all}"
