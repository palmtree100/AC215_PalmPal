#!/usr/bin/env bash
# Start PalmPal on the VM. The attached service account supplies Vertex AI credentials.
set -euo pipefail
export HOME=/root

if ! command -v curl >/dev/null; then
    apt-get update
    apt-get install -y curl
fi
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sh
if ! command -v gcloud >/dev/null; then
    apt-get update
    apt-get install -y ca-certificates curl gnupg
    install -m 0755 -d /etc/apt/keyrings
    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg |
        gpg --dearmor -o /etc/apt/keyrings/cloud.google.gpg
    echo "deb [signed-by=/etc/apt/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" \
        > /etc/apt/sources.list.d/google-cloud-sdk.list
    apt-get update
    apt-get install -y google-cloud-cli
fi
gcloud auth configure-docker "${REGISTRY_HOST}" --quiet

docker network inspect palmpal-network >/dev/null 2>&1 || docker network create palmpal-network
docker rm -f palmpal-frontend-app palmpal-api-service palmpal-rag-api palmpal-chromadb 2>/dev/null || true

docker run -d --name palmpal-chromadb --network palmpal-network \
    -p 127.0.0.1:18000:8000 \
    --restart always \
    "${CHROMA_IMAGE}"

ready=0
for _ in $(seq 1 30); do
    # if docker exec palmpal-chromadb python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v2/heartbeat')"; then
    if curl -fsS --max-time 2 http://127.0.0.1:18000/api/v2/heartbeat >/dev/null; then
        ready=1
        break
    fi
    sleep 2
done
[[ "${ready}" -eq 1 ]] || { echo "Chroma did not become ready" >&2; exit 1; }

docker run -d --name palmpal-rag-api --network palmpal-network \
    -e GCP_PROJECT="${GCP_PROJECT}" \
    -e GCP_LOCATION=global \
    -e CHROMADB_HOST=palmpal-chromadb \
    -e CHROMADB_PORT=8000 \
    --restart always \
    "${RAG_API_IMAGE}"

docker run -d --name palmpal-api-service --network palmpal-network \
    -e RAG_API_URL=http://palmpal-rag-api:8080/api/chat \
    --restart always \
    "${API_IMAGE}"

docker run -d --name palmpal-frontend-app --network palmpal-network \
    -e PALMPAL_API_URL=http://palmpal-api-service:8000 \
    -p 80:8501 \
    --restart always \
    "${FRONTEND_IMAGE}"

echo "PalmPal containers started"
