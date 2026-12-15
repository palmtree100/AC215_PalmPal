#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/../.." && pwd)"
compose_file="${repo_root}/docker-compose-full-local.yaml"

for command in docker uv curl; do
    command -v "${command}" >/dev/null 2>&1 || {
        echo "${command} is required." >&2
        exit 1
    }
done

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "Set OPENAI_API_KEY before starting the PalmPal agent." >&2
    exit 1
fi

export GCP_PROJECT="${GCP_PROJECT:-${GCP_PROJECT_ID:-}}"
if [[ -z "${GCP_PROJECT}" ]]; then
    echo "Set GCP_PROJECT (or GCP_PROJECT_ID) before starting PalmPal." >&2
    exit 1
fi

credential_file="${GOOGLE_APPLICATION_CREDENTIALS_HOST:-${repo_root}/secrets/palmpal-sa.json}"
if [[ ! -f "${credential_file}" ]]; then
    echo "Google credentials file not found: ${credential_file}" >&2
    echo "Set GOOGLE_APPLICATION_CREDENTIALS_HOST to a readable service-account JSON file." >&2
    exit 1
fi
if command -v cygpath >/dev/null 2>&1; then
    credential_file="$(cygpath -w "${credential_file}")"
fi
export GOOGLE_APPLICATION_CREDENTIALS_HOST="${credential_file}"
export BACKEND_PORT="${BACKEND_PORT:-8805}"
export PALMPAL_MCP_IMAGE="${PALMPAL_MCP_IMAGE:-palmpal-mcp:local}"

cd "${script_dir}"
uv sync --extra agent
docker build -t "${PALMPAL_MCP_IMAGE}" .

docker compose \
    --project-name palmpal \
    --project-directory "${repo_root}" \
    --file "${compose_file}" \
    up --build --detach

api_ready=0
for ((attempt = 1; attempt <= 60; attempt++)); do
    if curl --fail --silent --show-error --max-time 2 \
        "http://127.0.0.1:${BACKEND_PORT}/health" >/dev/null 2>&1; then
        api_ready=1
        break
    fi
    sleep 2
done
if [[ "${api_ready}" -ne 1 ]]; then
    echo "PalmPal API did not become ready on port ${BACKEND_PORT}." >&2
    docker compose \
        --project-name palmpal \
        --project-directory "${repo_root}" \
        --file "${compose_file}" \
        logs --tail=50 api-service rag-api
    exit 1
fi

exec uv run --extra agent python "${script_dir}/palmpal_agent.py" \
    --api-url "${PALMPAL_API_URL:-http://api-service:8000}" \
    --docker-network "${PALMPAL_DOCKER_NETWORK:-palmpal_default}" \
    --docker-image "${PALMPAL_MCP_IMAGE}" \
    "$@"
