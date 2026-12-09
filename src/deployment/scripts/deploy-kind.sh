#!/usr/bin/env bash
# Build PalmPal's production images, copy them into kind and start the app.
#   ./scripts/deploy-kind.sh                  (after ./scripts/create-cluster-kind.sh)
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
repo="${PALMPAL_ROOT:-$(cd ../.. && pwd)}"
cluster=palmpal-app
tag=local
key="${GOOGLE_APPLICATION_CREDENTIALS:-/secrets/palmpal-sa.json}"
k() { kubectl --context "kind-${cluster}" -n palmpal-app "$@"; }

if [[ ! -f "${key}" ]]; then
    echo "${key} is missing: PalmPal's RAG service needs Vertex AI credentials." >&2
    exit 1
fi

bash ./scripts/prepare-model.sh
docker build -f "${repo}/src/api-service/Dockerfile.cloud_run" \
    -t "palmpal-api-service:${tag}" "${repo}"
docker build -f "${repo}/src/rag-service/Dockerfile.api" \
    -t "palmpal-rag-api:${tag}" "${repo}/src/rag-service"
docker build -f "${repo}/src/rag-service/Dockerfile.chroma" \
    -t "palmpal-chromadb:${tag}" "${repo}/src/rag-service"
docker build -f "${repo}/src/frontend-app/Dockerfile" \
    -t "palmpal-frontend-app:${tag}" "${repo}/src/frontend-app"
kind load docker-image "palmpal-api-service:${tag}" --name "${cluster}"
kind load docker-image "palmpal-rag-api:${tag}" --name "${cluster}"
kind load docker-image "palmpal-chromadb:${tag}" --name "${cluster}"
kind load docker-image "palmpal-frontend-app:${tag}" --name "${cluster}"

# kind uses a local key for Vertex AI instead of GKE Workload Identity.
k apply -f k8s/base/namespace.yaml
k create secret generic gcp-key --from-file=key.json="${key}" --dry-run=client -o yaml | k apply -f -
k create configmap gcp-settings \
    --from-literal=GCP_PROJECT="${GCP_PROJECT:?Set GCP_PROJECT}" \
    --from-literal=GCP_LOCATION="${GCP_LOCATION:-global}" \
    --dry-run=client -o yaml | k apply -f -

redeploy=$(k get deployment api-service -o name 2>/dev/null || true)
chroma_exists=$(k get statefulset vector-db -o name 2>/dev/null || true)
k apply -k k8s/kind
if [[ -n "${redeploy}" ]]; then
    k rollout restart deployment/api-service deployment/rag-api deployment/frontend-react
fi
if [[ -n "${chroma_exists}" ]]; then
    k rollout restart statefulset/vector-db
fi
k rollout status statefulset/vector-db --timeout=300s

for deployment in api-service rag-api frontend-react; do
    k rollout status "deployment/${deployment}" --timeout=420s
done

cat <<MSG

PalmPal deployed to kind-${cluster}: http://localhost:8090
  Watch:  kubectl get pods,hpa -w
  Load:   ./scripts/load.sh 100 8
MSG
