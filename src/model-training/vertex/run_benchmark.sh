#!/bin/bash
# PalmPal MS3 vision benchmark on Vertex AI — the same experiments as ../benchmark.sh, run as
# Vertex custom jobs on dataset v2, up to MAX_PARALLEL at a time (one T4 GPU per job).
#
#   arch      : 5 architectures, frozen, ImageNet-1k weights, 400 train imgs/species
#   finetune  : EfficientNet-B0, unfreeze top 4 / 8 / 16 layers, 400 train imgs/species
#   datascale : EfficientNet-B0 frozen, 100 / 200 / 800 train imgs/species
#               (the 400 point is vertex_arch_efficientnet_b0_n400_v2 — the identical run)
#
# MAX_PARALLEL defaults to the project's T4 quota in the region (read from the quota API).
# A new job is submitted whenever fewer than MAX_PARALLEL jobs are active; finished runs are
# downloaded to models/v2/<run>/ for summarize_benchmark.py (3 tries). Safe to re-run: runs with
# results downloaded are skipped, runs already on Vertex are tracked (not resubmitted), and a
# failed run or download is reported at the end while the rest continue.
#
# Prereqs: dataset v2 uploaded (DATA_VERSION=v2 ./upload_data.sh) + code packaged
# (./package-trainer.sh).
#   ./src/model-training/vertex/run_benchmark.sh                  # all three experiments
#   ./src/model-training/vertex/run_benchmark.sh arch datascale   # just these
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
GCS_BUCKET_URI="${GCS_BUCKET_URI:-gs://palmpal-image-classifier}"
REGION="${GCP_REGION:-us-central1}"
PROJECT="$(gcloud config get-value project 2>/dev/null)"
SECTIONS="${*:-arch finetune datascale}"
B0=efficientnet_b0.ra_in1k

t4_quota() {  # current T4 custom-training quota in $REGION (falls back to 1)
  curl -s -H "Authorization: Bearer $(gcloud auth print-access-token)" \
    "https://serviceusage.googleapis.com/v1beta1/projects/${PROJECT}/services/aiplatform.googleapis.com/consumerQuotaMetrics?pageSize=500" \
  | python3 -c "
import json, sys
d = json.load(sys.stdin)
for m in d.get('metrics', []):
    if m.get('metric', '').endswith('custom_model_training_nvidia_t4_gpus'):
        for lim in m.get('consumerQuotaLimits', []):
            for b in lim.get('quotaBuckets', []):
                if b.get('dimensions', {}).get('region') == '${REGION}':
                    print(b.get('effectiveLimit', 0)); sys.exit()
print(1)" 2>/dev/null || echo 1
}
MAX_PARALLEL="${MAX_PARALLEL:-$(t4_quota)}"
[[ "$MAX_PARALLEL" -ge 1 ]] 2>/dev/null || MAX_PARALLEL=1

# ---- the run queue: "run_name model unfreeze samples_per_class wandb_tags" ----
# Naming: vertex_<experiment>_<model>_[uf<layers unfrozen>_]n<train imgs/species>_v2
# W&B: group v2-dataset; tags = dataset + experiment(s). The B0/400 run is shared by all three.
QUEUE=()
for s in $SECTIONS; do
  case "$s" in
    arch)
      for m in efficientnet_b0.ra_in1k efficientnet_b3.ra2_in1k densenet121.ra_in1k \
               convnext_tiny.fb_in1k resnet50.a1_in1k; do
        tags="v2+arch"; [[ "$m" == "$B0" ]] && tags="v2+arch+finetune+datascale"
        QUEUE+=("vertex_arch_${m%%.*}_n400_v2 $m 0 400 $tags")
      done ;;
    finetune)
      for uf in 4 8 16; do
        QUEUE+=("vertex_ft_efficientnet_b0_uf${uf}_n400_v2 $B0 $uf 400 v2+finetune")
      done ;;
    datascale)
      for n in 100 200 800; do
        QUEUE+=("vertex_ds_efficientnet_b0_n${n}_v2 $B0 0 $n v2+datascale")
      done ;;
    *) echo "Unknown section: $s (use arch, finetune, datascale)"; exit 1 ;;
  esac
done

active_jobs() {  # all custom jobs in the region still queued/pending/running (they share the GPU quota)
  gcloud ai custom-jobs list --region="$REGION" --format="value(state)" 2>/dev/null \
    | grep -c -E "QUEUED|PENDING|RUNNING" || true
}
job_state() { gcloud ai custom-jobs describe "$1" --region="$REGION" --format="value(state)" 2>/dev/null || true; }

existing_job() {  # newest job with this display name that isn't failed/cancelled: "<resource> <state>"
  gcloud ai custom-jobs list --region="$REGION" --filter="displayName=$1" \
    --sort-by=~createTime --format="value(name,state)" 2>/dev/null \
    | grep -v -E "FAILED|CANCELLED|EXPIRED" | head -1 || true
}

download_results() {  # copy a finished run's model/metrics from the bucket; 3 tries, never exits
  local run="$1" dest="${ROOT}/models/v2/$1" try
  mkdir -p "$dest"
  for try in 1 2 3; do
    if gcloud storage cp -r "${GCS_BUCKET_URI}/model/${run}/*" "${dest}/" >/dev/null 2>&1 \
       && [[ -s "${dest}/model.pt" && -s "${dest}/metrics.json" ]]; then
      echo "$(date '+%H:%M') DONE    ${run} -> models/v2/${run}/"; return 0
    fi
    sleep 15
  done
  rm -f "${dest}"/*.gstmp "${dest}"/*_.gstmp 2>/dev/null || true
  FAILED+=("${run} (succeeded on Vertex, but download failed — re-run this script to retry)")
  echo "$(date '+%H:%M') DOWNLOAD FAILED ${run}"
}

MINE_JOBS=(); MINE_NAMES=()   # jobs this script is waiting on (submitted now, or found already running)
FAILED=()

collect_finished() {  # check my jobs; download finished ones; keep the rest
  local keep_jobs=() keep_names=() i s
  for i in "${!MINE_JOBS[@]}"; do
    s=$(job_state "${MINE_JOBS[$i]}")
    case "$s" in
      *SUCCEEDED*) download_results "${MINE_NAMES[$i]}" ;;
      *FAILED*|*CANCELLED*|*EXPIRED*)
        FAILED+=("${MINE_NAMES[$i]} (${MINE_JOBS[$i]})")
        echo "$(date '+%H:%M') FAILED  ${MINE_NAMES[$i]}: $s (${MINE_JOBS[$i]})" ;;
      *) keep_jobs+=("${MINE_JOBS[$i]}"); keep_names+=("${MINE_NAMES[$i]}") ;;
    esac
  done
  MINE_JOBS=(${keep_jobs[@]+"${keep_jobs[@]}"}); MINE_NAMES=(${keep_names[@]+"${keep_names[@]}"})
}

echo "$(date '+%H:%M') ${#QUEUE[@]} runs queued; up to ${MAX_PARALLEL} at a time (T4 quota)"
for entry in "${QUEUE[@]}"; do
  read -r run model uf n tags <<< "$entry"
  if [[ -s "${ROOT}/models/v2/${run}/model.pt" && -s "${ROOT}/models/v2/${run}/metrics.json" ]]; then
    echo "$(date '+%H:%M') SKIP    ${run} (results already in models/v2/${run}/)"; continue
  fi
  read -r ejob estate <<< "$(existing_job "$run")"
  if [[ -n "$ejob" ]]; then     # already on Vertex (e.g. this script was restarted): don't resubmit
    if [[ "$estate" == *SUCCEEDED* ]]; then download_results "$run"
    else MINE_JOBS+=("$ejob"); MINE_NAMES+=("$run"); echo "$(date '+%H:%M') TRACK   ${run} (already ${estate#JOB_STATE_})"
    fi
    continue
  fi
  while [[ "$(active_jobs)" -ge "$MAX_PARALLEL" ]]; do sleep 60; collect_finished; done
  out=$(DATA_VERSION=v2 MODEL="$model" UNFREEZE="$uf" SAMPLES_PER_CLASS="$n" EPOCHS=25 \
        RUN_NAME="$run" WANDB_GROUP=v2-dataset WANDB_TAGS="$tags" "$HERE/cli.sh" 2>&1)
  job=$(echo "$out" | grep -o 'projects/[0-9]*/locations/[a-z0-9-]*/customJobs/[0-9]*' | head -1)
  if [[ -z "$job" ]]; then
    echo "$out"; FAILED+=("${run} (could not submit)"); continue
  fi
  MINE_JOBS+=("$job"); MINE_NAMES+=("$run")
  echo "$(date '+%H:%M') SUBMIT  ${run} (${job##*/})"
  sleep 20   # let the new job register before counting active jobs again
done
while [[ ${#MINE_JOBS[@]} -gt 0 ]]; do sleep 60; collect_finished; done

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "Finished with ${#FAILED[@]} failed run(s):"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
echo "$(date '+%H:%M') All runs complete. Results in models/v2/ — run summarize_benchmark.py."
