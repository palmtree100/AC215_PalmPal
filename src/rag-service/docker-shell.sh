#!/bin/bash

# exit immediately if a command exits with a non-zero status
set -e
export MSYS_NO_PATHCONV=1

# Set variables  
# export GCP_PROJECT="ac215-project" # CHANGE TO YOUR PROJECT ID
export GCP_PROJECT="palmpal-514210"
export GOOGLE_APPLICATION_CREDENTIALS="/secrets/palmpal-sa.json"
# export IMAGE_NAME="palmpal-cli"
export IMAGE_NAME="llm-rag-cli"

# Run all containers using docker compose run --rm
# docker compose run --rm $IMAGE_NAME

# Rebuild image and Run all containers using docker compose run --rm
# docker compose run --rm --build $IMAGE_NAME
docker compose up -d --build rag-api
docker compose run --rm --build "$IMAGE_NAME"
