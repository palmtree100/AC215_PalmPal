#!/usr/bin/env bash
# Send palm-photo identification requests, which exercise the deployed vision model.
#   ./scripts/load.sh 100 8
#   ./scripts/load.sh 100 8 http://<your GKE address>
set -euo pipefail
requests="${1:?How many requests?}"
parallel="${2:-8}"
page="${3:-http://localhost:8000}"
page="${page%/}"   # http://host/ would otherwise request //api/identify
repo="${PALMPAL_ROOT:-$(cd "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
photo="${PALM_IMAGE:-${repo}/src/rag-service/inputs_palm_images/Adonidia_merrillii___Manila_Palm_1.jpg}"

if [[ ! -s "${photo}" ]]; then
    echo "Palm image not found: ${photo}" >&2
    exit 1
fi

results=$(mktemp)
trap 'rm -f "${results}"' EXIT

echo "Sending ${requests} palm identification requests to ${page}, ${parallel} at a time..."
start=${SECONDS}
seq "${requests}" | xargs -P "${parallel}" -I{} \
    curl -s -o /dev/null -m 120 -w '%{http_code} %{time_total}\n' \
    -X POST "${page}/api/identify" -F "file=@${photo};type=image/jpeg" \
    >"${results}" || true
seconds=$((SECONDS - start))

ok=$(awk '$1 == 200' "${results}" | wc -l)
failed=$((requests - ok))
p95=$(awk '$1 == 200 { print $2 }' "${results}" | sort -n | awk '{ t[NR] = $1 } END { print NR ? t[int(NR * 0.95 + 0.5)] : "-" }')
echo "${ok} of ${requests} OK in ${seconds} s, 95% within ${p95} s"
if ((failed > 0)); then
    echo "Failed:"
    awk '$1 != 200 { print "  HTTP " $1 }' "${results}" | sort | uniq -c
fi
echo "requests=${requests} ok=${ok} failed=${failed} seconds=${seconds} p95=${p95}"
((failed == 0))
