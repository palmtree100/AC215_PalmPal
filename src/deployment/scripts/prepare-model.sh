#!/usr/bin/env bash
# Verify the selected local PalmPal checkpoint before building the API image.
set -euo pipefail
repo="${PALMPAL_ROOT:-$(cd "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)}"
selected_model="$(tr -d '\r\n' < "${repo}/selected_model/selected_model_name.txt")"

if [[ ! "${selected_model}" =~ ^v2/[A-Za-z0-9._-]+/model\.pt$ ]]; then
    echo "Invalid selected model path: ${selected_model}" >&2
    exit 1
fi

# expected_model="v2/vertex_ft_efficientnet_b0_uf16_n400_v2/model.pt"
expected_model="v2/vertex_arch_convnext_tiny_n400_v2/model.pt"
if [[ "${selected_model}" != "${expected_model}" ]]; then
    echo "The serving adapter currently expects ${expected_model}; selected ${selected_model}." >&2
    exit 1
fi

model_file="${repo}/models/${selected_model}"
if [[ ! -s "${model_file}" ]]; then
    echo "PalmPal model checkpoint is missing: ${model_file}" >&2
    echo "Place the selected model under models/ before building the API image." >&2
    exit 1
fi
if ! python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); bad = z.testzip(); z.close(); sys.exit(1 if bad else 0)' "${model_file}"; then
    echo "PalmPal model checkpoint is corrupt: ${model_file}" >&2
    exit 1
fi
echo "PalmPal checkpoint ready: ${selected_model}"
