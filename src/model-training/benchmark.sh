#!/bin/bash
# PalmPal MS3 vision benchmark (PyTorch + timm), each run logged to W&B.
#
# Three experiments, each varying ONE thing, all on dataset v2 (100 val + 100 test images
# per species, ~850 training images per species to sample from):
#
#   arch      : 5 architectures, frozen backbone, ImageNet-1k weights, 400 train imgs/species
#   finetune  : EfficientNet-B0, unfreeze top 4 / 8 / 16 layers, 400 train imgs/species
#               ("head only" = the B0 run from arch)
#   datascale : EfficientNet-B0 frozen, 100 / 200 / 800 train imgs/species (400 = the B0 arch run)
#   repro     : the B0/400 run again, to compare Mac vs Vertex results
#
# The benchmark normally runs on Vertex AI (vertex/run_benchmark.sh); this is the local version.
#
# All runs: up to 25 epochs, early stopping on val loss (patience 3), seed 42.
# Run from anywhere:
#   ./src/model-training/benchmark.sh            # everything
#   ./src/model-training/benchmark.sh arch       # one experiment (arch|finetune|datascale|repro)
# Needs: the PyTorch env (uv sync in src/model-training) + a W&B login (wandb login).
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

export USE_WANDB="${USE_WANDB:-true}"
export WANDB_PROJECT="${WANDB_PROJECT:-palmpal}"
export EPOCHS="${EPOCHS:-25}"
export PATIENCE="${PATIENCE:-3}"
export WEIGHTS=imagenet
export PLATFORM=local
SECTION="${1:-all}"

run() {  # expects MODEL/UNFREEZE/SAMPLES_PER_CLASS/DATA_VERSION/RUN_NAME in env
  export PROCESSED_DIR="data/processed_${DATA_VERSION}"
  export OUTPUT_DIR="models/${DATA_VERSION}/${RUN_NAME}"
  if [[ -f "${OUTPUT_DIR}/metrics.json" ]]; then
    echo "=== ${RUN_NAME}: already done (${OUTPUT_DIR}/metrics.json) — skipping ==="
    return
  fi
  echo "=== ${RUN_NAME} === $(date '+%H:%M')"
  uv run --project src/model-training python src/model-training/train.py
}

# Naming: mac_<experiment>_<model>_[uf<layers unfrozen>_]n<train imgs/species>_v2
# W&B: group v2-dataset; tags = dataset + experiment(s). The B0/400 run is shared by all three.
export DATA_VERSION=v2 WANDB_GROUP=v2-dataset
B0=efficientnet_b0.ra_in1k

# 1) Architecture comparison. timm weight tags are pinned so every model is ImageNet-1k only.
if [[ "$SECTION" == "arch" || "$SECTION" == "all" ]]; then
  for m in efficientnet_b0.ra_in1k efficientnet_b3.ra2_in1k densenet121.ra_in1k \
           convnext_tiny.fb_in1k resnet50.a1_in1k; do
    tags="v2,arch"; [[ "$m" == "$B0" ]] && tags="v2,arch,finetune,datascale"
    MODEL=$m UNFREEZE=0 SAMPLES_PER_CLASS=400 WANDB_TAGS=$tags \
      RUN_NAME="mac_arch_${m%%.*}_n400_v2" run
  done
fi

# 2) Fine-tuning depth on EfficientNet-B0 (head-only = mac_arch_efficientnet_b0_n400_v2)
if [[ "$SECTION" == "finetune" || "$SECTION" == "all" ]]; then
  for uf in 4 8 16; do
    MODEL=$B0 UNFREEZE=$uf SAMPLES_PER_CLASS=400 WANDB_TAGS=v2,finetune \
      RUN_NAME="mac_ft_efficientnet_b0_uf${uf}_n400_v2" run
  done
fi

# 3) Data scaling on EfficientNet-B0, frozen (400 = mac_arch_efficientnet_b0_n400_v2)
if [[ "$SECTION" == "datascale" || "$SECTION" == "all" ]]; then
  for n in 100 200 800; do
    MODEL=$B0 UNFREEZE=0 SAMPLES_PER_CLASS=$n WANDB_TAGS=v2,datascale \
      RUN_NAME="mac_ds_efficientnet_b0_n${n}_v2" run
  done
fi

# 4) Reproducibility check (not part of "all"): the exact config of the Vertex run
#    vertex_arch_efficientnet_b0_n400_v2 (same data, images, seed), on this Mac instead.
if [[ "$SECTION" == "repro" ]]; then
  MODEL=$B0 UNFREEZE=0 SAMPLES_PER_CLASS=400 WANDB_TAGS=v2,repro \
    RUN_NAME="mac_repro_efficientnet_b0_n400_v2" run
fi

echo "All requested runs complete. Compare them in W&B (project ${WANDB_PROJECT}) or run summarize_benchmark.py."
