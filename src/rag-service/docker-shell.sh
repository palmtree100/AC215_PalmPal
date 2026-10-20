#!/bin/bash

# exit immediately if a command exits with a non-zero status
set -e
export MSYS_NO_PATHCONV=1

# Set variables  
# export GCP_PROJECT="ac215-project" # CHANGE TO YOUR PROJECT ID
export GCP_PROJECT="e115-508704" # CHANGE TO YOUR PROJECT ID
export GOOGLE_APPLICATION_CREDENTIALS="/secrets/llm-service-account.json"
# export IMAGE_NAME="palmpal-cli"
export IMAGE_NAME="llm-rag-cli"

# Run all containers using docker compose run --rm
# docker compose run --rm $IMAGE_NAME

# Rebuild image and Run all containers using docker compose run --rm
# docker compose run --rm --build $IMAGE_NAME
#docker compose -f C:/Users/musay/E115/PalmPal-milestone2-integration/palmpal-rag/docker-compose.yml up -d --build rag-api
#docker compose -f C:/Users/musay/E115/PalmPal-milestone2-integration/palmpal-rag/docker-compose.yml run --rm --build "$IMAGE_NAME"
docker compose up -d --build rag-api
docker compose run --rm --build "$IMAGE_NAME"
