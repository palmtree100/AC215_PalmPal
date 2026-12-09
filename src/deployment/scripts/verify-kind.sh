#!/usr/bin/env bash
# Recreate kind, deploy PalmPal, and verify palm identification plus grounded Gemini chat.
# Set SKIP_GEMINI=1 to skip the live chat request. The prebuilt Chroma snapshot needs no loading step.
set -uo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
page="${PALMPAL_URL:-http://localhost:8090}"
api="${PALMPAL_API_URL:-http://localhost:8000}"
passed=0
failed=0
k() { kubectl --context kind-palmpal-app -n palmpal-app "$@"; }

check() {
    local claim="$1"
    shift
    if "$@" >/dev/null 2>&1; then
        passed=$((passed + 1))
        echo "PASS  ${claim}"
    else
        failed=$((failed + 1))
        echo "FAIL  ${claim}"
    fi
}

chunks() {
    k exec deploy/rag-api -- python -c \
        "import chromadb; print(chromadb.HttpClient(host='vector-db', port=8000).get_collection('char-split-collection').count())"
}
has_palm_chunks() { [[ "$(chunks)" -gt 0 ]]; }
api_replicas() { [[ "$(k get deployment api-service -o jsonpath='{.status.readyReplicas}')" -ge 1 ]]; }

echo "=== Deploy PalmPal on a fresh kind cluster"
./scripts/delete-cluster-kind.sh
./scripts/create-cluster-kind.sh || exit 1
./scripts/deploy-kind.sh || exit 1

check "Streamlit page answers" curl -fsS -o /dev/null "${page}/"
check "PalmPal API health answers" curl -fsS -o /dev/null "${api}/health"
check "Palm text collection is populated" has_palm_chunks

photo="${PALMPAL_ROOT:-$(cd ../.. && pwd)}/src/rag-service/inputs_palm_images/Adonidia_merrillii___Manila_Palm_1.jpg"
identify_response=$(curl -fsS -m 120 -X POST "${api}/api/identify" \
    -F "file=@${photo};type=image/jpeg" || true)
check "Palm image returns a real top-5 prediction" \
    bash -c 'jq -e ".mock == false and (.top5 | length > 0) and (.species | length > 0)" <<< "$1"' _ "${identify_response}"

if [[ "${SKIP_GEMINI:-}" != 1 ]]; then
    chat_response=$(curl -fsS -m 120 -X POST "${api}/api/chat" \
        -H 'Content-Type: application/json' \
        -d '{"question":"What are common ways to propagate palms?"}' || true)
    check "Gemini answers a PalmPal RAG question" \
        bash -c 'jq -e ".mock == false and (.answer | length > 20)" <<< "$1"' _ "${chat_response}"
fi

check "PalmPal API has a ready replica" api_replicas
if [[ "${LOAD_REQUESTS:-0}" -gt 0 ]]; then
    check "Palm identification load test passes" ./scripts/load.sh \
        "${LOAD_REQUESTS}" "${LOAD_PARALLEL:-4}" "${api}"
fi

printf '\n%s passed, %s failed\n' "${passed}" "${failed}"
((failed == 0))
