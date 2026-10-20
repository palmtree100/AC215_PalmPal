#!/bin/bash
# Run the RAG service container. Run from the repo root.
#   ./src/rag-service/docker-shell.sh                      # interactive uv shell
#   ./src/rag-service/docker-shell.sh python cli.py --help
# GCP creds come from .env (GCP_PROJECT_ID, GOOGLE_APPLICATION_CREDENTIALS)
# and the key mounted from ./secrets. Needs the chromadb service for indexing/query.
set -e
export MSYS_NO_PATHCONV=1

docker compose run --rm --build rag-cli "$@"
