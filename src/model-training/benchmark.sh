#!/bin/bash
# PalmPal MS3 vision benchmark sweep (PyTorch + timm), each run logged to W&B.
#
# Runs a small, tractable set of experiments by varying ONE axis at a time from a
# baseline (not a full grid). Run from anywhere:
#   ./src/model-training/benchmark.sh            # everything
#   ./src/model-training/benchmark.sh arch       # architecture comparison only
#   ./src/model-training/benchmark.sh finetune   # frozen vs fine-tuned only
#   ./src/model-training/benchmark.sh datascale  # images-per-class scaling only
#
# Needs: the PyTorch env (uv sync in src/model-training) + a W&B login (wandb login).
# Override the "best" model after seeing the arch results:  BEST_MODEL=densenet121 ...
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

export USE_WANDB="${USE_WANDB:-true}"
export WANDB_PROJECT="${WANDB_PROJECT:-palmpal}"
export PROCESSED_DIR="${PROCESSED_DIR:-data/processed}"

SECTION="${1:-all}"
BEST="${BEST_MODEL:-efficientnetb0}"   # set this to the arch winner for sections 2 & 3

run() {  # expects MODEL/WEIGHTS/UNFREEZE/SAMPLES_PER_CLASS/RUN_NAME/OUTPUT_DIR in env
  echo "=== ${RUN_NAME} ==="
  uv run --project src/model-training python src/model-training/train.py
}

# 1) Architecture comparison — frozen backbone, all images, ImageNet weights
if [[ "$SECTION" == "arch" || "$SECTION" == "all" ]]; then
  for m in efficientnetb0 efficientnetb3 densenet121 convnext_tiny; do
    MODEL=$m WEIGHTS=imagenet UNFREEZE=0 SAMPLES_PER_CLASS=0 \
      RUN_NAME="${m}_imagenet_frozen" OUTPUT_DIR="models/${m}_imagenet_frozen" run
  done
fi

# 2) Fine-tuning — unfreeze top layers of the chosen best model (compare to its frozen run above)
if [[ "$SECTION" == "finetune" || "$SECTION" == "all" ]]; then
  MODEL=$BEST WEIGHTS=imagenet UNFREEZE=20 SAMPLES_PER_CLASS=0 \
    RUN_NAME="${BEST}_imagenet_ft20" OUTPUT_DIR="models/${BEST}_imagenet_ft20" run
fi

# 3) Data scaling — best model, frozen, fewer images/class (n=all is the frozen run in section 1)
if [[ "$SECTION" == "datascale" || "$SECTION" == "all" ]]; then
  for n in 100 250; do
    MODEL=$BEST WEIGHTS=imagenet UNFREEZE=0 SAMPLES_PER_CLASS=$n \
      RUN_NAME="${BEST}_imagenet_n${n}" OUTPUT_DIR="models/${BEST}_imagenet_n${n}" run
  done
fi

echo "All requested runs complete. Compare them in the W&B project: ${WANDB_PROJECT}"
