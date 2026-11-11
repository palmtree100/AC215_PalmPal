# Vertex AI serverless training (MS3 Objective 1)

Runs PalmPal's **existing** `train.py` as serverless Vertex AI custom jobs, following the course
`dlops-io/model-training` pattern: tar the Python package → upload to GCS → run it on a
**prebuilt PyTorch container** (no custom Docker image needed). Every run logs to W&B.

> **Naming:** Vertex AI was renamed **Gemini Enterprise Agent Platform** in April 2026. The API
> now shows as **"Agent Platform API"** but is still `aiplatform.googleapis.com`, and the
> `gcloud ai` commands are unchanged.

Jobs run on an **NVIDIA T4** (`n1-standard-8` + 1 T4). Google's only CPU-only PyTorch training
image is PyTorch 1.4, too old for timm, and Vertex requires a GPU for its PyTorch 2.4 image.
The project's T4 quota in us-central1 is **4**, so up to 4 jobs run at once.

## One-time setup (done for project `palmpal`)
1. Install the Google Cloud SDK (provides `gcloud`) and sign in as the project service account:
   ```bash
   brew install --cask gcloud-cli
   gcloud auth activate-service-account --key-file=secrets/palmpal-40a94a40505a.json
   gcloud config set project palmpal
   ```
2. Enable the **Agent Platform API** (`aiplatform.googleapis.com`) — Cloud Console → APIs & Services.
3. Give the service account (`llm-service-account@palmpal.iam.gserviceaccount.com`) these roles
   in Cloud Console → IAM:
   - **Agent Platform User** (formerly "Vertex AI User") — submit training jobs and pipelines
   - **Storage Admin** — read/write the bucket
   - **Service Account User** — lets a pipeline run as the service account
4. Request GPU quota: IAM & Admin → Quotas → *Custom model training Nvidia T4 GPUs*, us-central1.
5. Create the bucket (same region as the jobs):
   ```bash
   gcloud storage buckets create gs://palmpal-image-classifier --location=us-central1 --uniform-bucket-level-access
   ```
6. Log in to W&B once (`uv run --project src/model-training wandb login`); the scripts read the
   saved key from `~/.netrc`.

## Bucket layout
```
gs://palmpal-image-classifier/
├── data/v1/processed/{train,val,test}/<class>/*.jpg   # dataset v1 (500 photos/species)
├── data/v2/processed/...                              # dataset v2 (100 val / 100 test, ~850 train per species)
├── data/raw/, data/manifest.csv, data/species.csv     # pipeline inputs (src/ml-workflow)
├── palmpal-trainer.tar.gz                             # the code package
├── model/<run name>/{model.pt,metrics.json,history.json}
└── pipeline_root/                                     # Vertex pipeline artifacts (Objective 3)
```

## Run names, W&B groups and tags
`<platform>_<experiment>_<model>_[uf<layers unfrozen>_]n<train imgs/species>_<dataset>`,
e.g. `vertex_ft_efficientnet_b0_uf8_n400_v2`. W&B **group** = dataset (`v1-dataset`,
`v2-dataset`); **tags** = dataset + experiment(s) (`v2`, `arch`, `finetune`, `datascale`, ...).

## Run it
```bash
./src/model-training/vertex/upload_data.sh                     # dataset v1 -> GCS (DATA_VERSION=v2 for v2)
./src/model-training/vertex/package-trainer.sh                 # code -> GCS
./src/model-training/vertex/cli.sh                             # one job (default: smoke test, B0, v1)
./src/model-training/vertex/run_benchmark.sh                   # the full v2 benchmark (11 jobs, 4 at a time)
```
`cli.sh` settings are environment variables, e.g.
`DATA_VERSION=v2 SAMPLES_PER_CLASS=800 EPOCHS=25 RUN_NAME=vertex_ds_efficientnet_b0_n800_v2 WANDB_TAGS=v2+datascale ./src/model-training/vertex/cli.sh`.

## Files
| File | Does |
|---|---|
| `upload_data.sh` | rsyncs a dataset version to `gs://.../data/<version>/processed` |
| `package/` | the trainer package (`setup.py` + `trainer/task.py`); `task.py` copies the data to local disk, runs `train.py`, uploads the model |
| `package-trainer.sh` | copies the shared `train.py` in, tars `package/`, uploads to GCS |
| `cli.sh` | `gcloud ai custom-jobs create` — submits one job on a T4 |
| `run_benchmark.sh` | the v2 benchmark (architecture / fine-tuning / data scaling) as 11 jobs, up to the T4 quota at once; downloads results to `models/v2/` |

The container is Google's prebuilt **PyTorch 2.4** training image, pinned to a dated tag.

## Evidence to capture
- Screenshot: a **custom job** showing **Succeeded** (Agent Platform → Training → Custom jobs).
- Screenshot: the **W&B run(s)** it produced.
