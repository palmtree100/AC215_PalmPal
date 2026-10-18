#!/bin/bash
# Run the data-processor container. Run from the repo root.
#   ./src/data-processor/docker-shell.sh
set -e
docker compose run --rm data-processor "$@"
