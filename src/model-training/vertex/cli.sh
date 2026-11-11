#!/bin/bash
# Submit ONE Vertex AI (now "Gemini Enterprise Agent Platform") custom training job.
# Every setting has a default, so the required MS3 run is just:
#   ./src/model-training/vertex/cli.sh
# Override any setting for other runs, e.g. a data-scaling point on dataset v2:
#   DATA_VERSION=v2 SAMPLES_PER_CLASS=800 EPOCHS=15 RUN_NAME=b0_v2_n800 \
#   MACHINE_TYPE=n1-standard-16 ./src/model-training/vertex/cli.sh
set -e
GCS_BUCKET_URI="${GCS_BUCKET_URI:-gs://palmpal-image-classifier}"
GCP_REGION="${GCP_REGION:-us-central1}"
DATA_VERSION="${DATA_VERSION:-v1}"
MODEL="${MODEL:-efficientnetb0}"
EPOCHS="${EPOCHS:-5}"                          # default: a small, fast run
SAMPLES_PER_CLASS="${SAMPLES_PER_CLASS:-100}"  # default: 100 training images per species
UNFREEZE="${UNFREEZE:-0}"
SEED="${SEED:-42}"
MACHINE_TYPE="${MACHINE_TYPE:-n1-standard-8}"  # CPU only (GPU quota is 0); N1/E2 quota = 42 CPUs
WANDB_PROJECT="${WANDB_PROJECT:-palmpal}"
RUN_NAME="${RUN_NAME:-vertex_${MODEL}_${DATA_VERSION}_n${SAMPLES_PER_CLASS}_uf${UNFREEZE}}"

# W&B key: use $WANDB_KEY if set, otherwise read the one `wandb login` saved in ~/.netrc.
# (It is passed to the job as an argument, so it is visible in the job's settings in the console.)
WANDB_KEY="${WANDB_KEY:-$(python3 -c "import netrc; print(netrc.netrc().authenticators('api.wandb.ai')[2])" 2>/dev/null || true)}"
[ -z "$WANDB_KEY" ] && echo "Warning: no W&B key found; the run will not log to W&B."

# Prebuilt PyTorch 2.4 training image. Google's only CPU-only PyTorch image is
# pytorch-cpu.1-4 (PyTorch 1.4, too old for timm), so we use the GPU image: it runs
# fine on a CPU-only machine (PyTorch falls back to CPU), and the same image works
# unchanged if a GPU is attached later. Pinned to a dated tag for reproducibility.
# List images/tags with:
#   gcloud artifacts docker images list us-docker.pkg.dev/vertex-ai/training | grep pytorch
#   gcloud artifacts docker tags list us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310
EXECUTOR_IMAGE_URI="us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:vertex-training.ubuntu-pytorch-2-4-release_20250914.01_p0"

PYTHON_PACKAGE_URI="${GCS_BUCKET_URI}/palmpal-trainer.tar.gz"
DATA_URI="${GCS_BUCKET_URI}/data/${DATA_VERSION}/processed"
MODEL_OUT="${GCS_BUCKET_URI}/model/${RUN_NAME}"

CMDARGS="--data-uri=${DATA_URI},--model-out=${MODEL_OUT},--run-name=${RUN_NAME},--data-version=${DATA_VERSION}"
CMDARGS+=",--model=${MODEL},--epochs=${EPOCHS},--samples-per-class=${SAMPLES_PER_CLASS},--unfreeze=${UNFREEZE},--seed=${SEED}"
CMDARGS+=",--wandb-project=${WANDB_PROJECT},--wandb-key=${WANDB_KEY}"

gcloud ai custom-jobs create \
  --region="${GCP_REGION}" \
  --display-name="${RUN_NAME}" \
  --python-package-uris="${PYTHON_PACKAGE_URI}" \
  --worker-pool-spec="machine-type=${MACHINE_TYPE},replica-count=1,executor-image-uri=${EXECUTOR_IMAGE_URI},python-module=trainer.task" \
  --args="${CMDARGS}"

echo "Submitted ${RUN_NAME}. Watch it in the console: Agent Platform (Vertex AI) > Training > Custom jobs (${GCP_REGION})."
echo "Model artifacts will land in ${MODEL_OUT}"
