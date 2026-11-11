# Vertex AI serverless training (MS3 Objective 1)

Runs PalmPal's **existing** `train.py` as a serverless Vertex AI custom job, following the
course `dlops-io/model-training` pattern: tar the Python package → upload to GCS → run it on a
**prebuilt PyTorch container** (no custom Docker image, no Artifact Registry). W&B logs the run.

> **Naming:** Vertex AI was renamed **Gemini Enterprise Agent Platform** in April 2026. The API
> now shows as **"Agent Platform API"** but is still `aiplatform.googleapis.com`, and the
> `gcloud ai` commands are unchanged.

GPU quota for custom training starts at 0, so runs use a **CPU machine** (N1 CPU quota in
us-central1 is 42). "One successful run is sufficient" for MS3; the default run is small.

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
4. Create the bucket (same region as the jobs):
   ```bash
   gcloud storage buckets create gs://palmpal-image-classifier --location=us-central1 --uniform-bucket-level-access
   ```
5. Log in to W&B once (`uv run --project src/model-training wandb login`); `cli.sh` reads the
   saved key from `~/.netrc`.

## Bucket layout
```
gs://palmpal-image-classifier/
├── data/v1/processed/{train,val,test}/<class>/*.jpg   # dataset v1
├── data/v2/processed/...                              # dataset v2 (100 val / 100 test per class)
├── palmpal-trainer.tar.gz                             # the code package
├── model/<run name>/{model.pt,metrics.json,history.json}
└── pipeline_root/                                     # Vertex pipeline artifacts (Objective 3)
```

## Run it (three commands)
```bash
./src/model-training/vertex/upload_data.sh       # dataset v1 -> GCS (DATA_VERSION=v2 for v2)
./src/model-training/vertex/package-trainer.sh   # code -> GCS
./src/model-training/vertex/cli.sh               # submit the job (defaults: B0, v1, 100/class, 5 epochs)
```
Override any setting with environment variables, e.g.
`DATA_VERSION=v2 SAMPLES_PER_CLASS=800 EPOCHS=15 MACHINE_TYPE=n1-standard-16 ./src/model-training/vertex/cli.sh`.

## Files
| File | Does |
|---|---|
| `upload_data.sh` | rsyncs a dataset version to `gs://.../data/<version>/processed` |
| `package/` | the trainer package (`setup.py` + `trainer/task.py`); `task.py` copies the data to local disk, runs `train.py`, uploads the model |
| `package-trainer.sh` | copies the shared `train.py` in, tars `package/`, uploads to GCS |
| `cli.sh` | `gcloud ai custom-jobs create` — submits one CPU job |

The container is Google's prebuilt **PyTorch 2.4** training image, pinned to a dated tag (see
`cli.sh` for why it's the GPU image even for CPU runs).

## Evidence to capture
- Screenshot: the **custom job** showing **Succeeded** (Agent Platform → Training → Custom jobs).
- Screenshot: the **W&B run** it produced.
Both go in the MS3 evidence folder.
