#!/bin/bash
# PalmPal — build the whole project in CONTAINERS with ONE command:
#   data-collector  ->  data-processor  ->  model-training  ->  rag-service (index corpus)
#
# Requires: Docker running + a .env file (cp .env.example .env).
# Override any knob via env, e.g.:
#   MODEL=densenet121 EPOCHS=10 SAMPLES_PER_CLASS=150 ./run-pipeline.sh
#
# RAG indexing needs GCP creds (Vertex AI). It runs only if a service-account key is
# present, so vision-only runs don't fail. Control it with:
#   RUN_RAG=auto|true|false   (default auto: run iff secrets/llm-service-account.json exists)
#   CHUNK_TYPE=char-split     (char-split | recursive-split | semantic-split)
set -e
cd "$(dirname "$0")"

RUN_RAG="${RUN_RAG:-auto}"
CHUNK_TYPE="${CHUNK_TYPE:-char-split}"

echo "==> [1/4] data-collector  (download images + build manifest)"
docker compose run --rm data-collector --all

echo "==> [2/4] data-processor  (validate/dedup + train/val/test split)"
docker compose run --rm data-processor

echo "==> [3/4] model-training  (transfer-learning baseline)"
docker compose run --rm model-training

echo "==> [4/4] rag-service  (chunk -> embed -> load corpus into ChromaDB)"
should_run_rag() {
  case "$RUN_RAG" in
    false) return 1 ;;
    true)  return 0 ;;
    *)     [ -f secrets/llm-service-account.json ] ;;   # auto
  esac
}
if should_run_rag; then
  # chromadb is started automatically (rag-cli depends_on chromadb)
  docker compose run --rm rag-cli python cli.py --chunk --embed --load --chunk_type "$CHUNK_TYPE"
else
  echo "    skipped — no GCP key at secrets/llm-service-account.json (set RUN_RAG=true to force)"
fi

echo "==> Pipeline complete. Model + metrics in ./models/; RAG vectors in ChromaDB."
