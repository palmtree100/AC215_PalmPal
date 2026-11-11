#!/bin/bash
# Submit ONE Vertex AI (now "Gemini Enterprise Agent Platform") custom training job.
# Every setting has a default, so the required MS3 run is just:
#   ./src/model-training/vertex/cli.sh
# Override any setting for other runs, e.g. a data-scaling point on dataset v2:
#   DATA_VERSION=v2 SAMPLES_PER_CLASS=800 EPOCHS=25 RUN_NAME=vertex_ds_efficientnet_b0_n800_v2 \
#   WANDB_TAGS=v2+datascale ./src/model-training/vertex/cli.sh
# (run_benchmark.sh submits the whole benchmark this way.)
set -e
GCS_BUCKET_URI="${GCS_BUCKET_URI:-gs://palmpal-image-classifier}"
GCP_REGION="${GCP_REGION:-us-central1}"
DATA_VERSION="${DATA_VERSION:-v1}"
MODEL="${MODEL:-efficientnet_b0.ra_in1k}"      # timm name (weights tag pinned)
EXPERIMENT="${EXPERIMENT:-smoke}"              # arch | finetune | datascale | smoke ...
EPOCHS="${EPOCHS:-5}"                          # default: a small, fast run
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-100}"  # default: 100 training images per species
UNFREEZE="${UNFREEZE:-0}"
SEED="${SEED:-42}"
MACHINE_TYPE="${MACHINE_TYPE:-n1-standard-8}"   # T4s attach to N1 machines; N1/E2 CPU quota = 42
ACCELERATOR_TYPE="${ACCELERATOR_TYPE:-NVIDIA_TESLA_T4}"  # GPU quota: 1 T4 in us-central1
ACCELERATOR_COUNT="${ACCELERATOR_COUNT:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-palmpal}"
# Naming: <platform>_<experiment>_<model>_[uf<layers unfrozen>_]n<train imgs/species>_<dataset>
UF_PART=""; [[ "$UNFREEZE" != "0" ]] && UF_PART="uf${UNFREEZE}_"
RUN_NAME="${RUN_NAME:-vertex_${EXPERIMENT}_${MODEL%%.*}_${UF_PART}n${SAMPLES_PER_CLASS}_${DATA_VERSION}}"
WANDB_GROUP="${WANDB_GROUP:-${DATA_VERSION}-dataset}"     # group = dataset
WANDB_TAGS="${WANDB_TAGS:-${DATA_VERSION}+${EXPERIMENT}}" # tags = dataset + experiment ("+"-separated)

# W&B key: use $WANDB_KEY if set, otherwise read the one `wandb login` saved in ~/.netrc.
# (It is passed to the job as an argument, so it is visible in the job's settings in the console.)
WANDB_KEY="${WANDB_KEY:-$(python3 -c "import netrc; print(netrc.netrc().authenticators('api.wandb.ai')[2])" 2>/dev/null || true)}"
[ -z "$WANDB_KEY" ] && echo "Warning: no W&B key found; the run will not log to W&B."

# Prebuilt PyTorch 2.4 GPU training image (Vertex requires a GPU attached for it).
# Google's only CPU-only PyTorch image is pytorch-cpu.1-4 (PyTorch 1.4, too old for
# timm), so training runs on a T4. Pinned to a dated tag for reproducibility.
# List images/tags with:
#   gcloud artifacts docker images list us-docker.pkg.dev/vertex-ai/training | grep pytorch
#   gcloud artifacts docker tags list us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310
EXECUTOR_IMAGE_URI="us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:vertex-training.ubuntu-pytorch-2-4-release_20250914.01_p0"

PYTHON_PACKAGE_URI="${GCS_BUCKET_URI}/palmpal-trainer.tar.gz"
DATA_URI="${GCS_BUCKET_URI}/data/${DATA_VERSION}/processed"
MODEL_OUT="${GCS_BUCKET_URI}/model/${RUN_NAME}"

CMDARGS="--data-uri=${DATA_URI},--model-out=${MODEL_OUT},--run-name=${RUN_NAME},--data-version=${DATA_VERSION}"
CMDARGS+=",--model=${MODEL},--epochs=${EPOCHS},--samples-per-class=${SAMPLES_PER_CLASS},--unfreeze=${UNFREEZE},--seed=${SEED}"
CMDARGS+=",--wandb-project=${WANDB_PROJECT},--wandb-group=${WANDB_GROUP},--wandb-tags=${WANDB_TAGS}"
CMDARGS+=",--wandb-key=${WANDB_KEY}"

gcloud ai custom-jobs create \
  --region="${GCP_REGION}" \
  --display-name="${RUN_NAME}" \
  --python-package-uris="${PYTHON_PACKAGE_URI}" \
  --worker-pool-spec="machine-type=${MACHINE_TYPE},replica-count=1,accelerator-type=${ACCELERATOR_TYPE},accelerator-count=${ACCELERATOR_COUNT},executor-image-uri=${EXECUTOR_IMAGE_URI},python-module=trainer.task" \
  --args="${CMDARGS}"

echo "Submitted ${RUN_NAME}. Watch it in the console: Agent Platform (Vertex AI) > Training > Custom jobs (${GCP_REGION})."
echo "Model artifacts will land in ${MODEL_OUT}"
