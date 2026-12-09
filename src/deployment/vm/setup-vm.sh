#!/usr/bin/env bash
# Set up PalmPal on a VM, using its attached service account for Vertex AI access.
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
    exec sudo bash "$0" "$@"
fi
cd "$(dirname -- "${BASH_SOURCE[0]}")"

metadata() { curl -fs -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/$1"; }
export GCP_PROJECT="$(metadata project/project-id)"
export GCP_LOCATION=global
address="$(metadata instance/network-interfaces/0/access-configs/0/external-ip || true)"
printf 'GCP_PROJECT=%s\nGCP_LOCATION=%s\n' \
    "${GCP_PROJECT}" "${GCP_LOCATION}" >.env
started=${SECONDS}

echo "== 1/3 Docker"
if ! command -v docker >/dev/null; then
    curl -fsSL https://get.docker.com | sh
fi
docker --version

echo "== 2/3 Build PalmPal's images from local model and Chroma assets"
bash ../scripts/prepare-model.sh
docker compose build

echo "== 3/3 Start PalmPal"
docker compose up -d --wait
docker compose ps

echo
echo "PalmPal is running, after $((SECONDS - started)) s: http://${address:-<the VM external IP>}"
