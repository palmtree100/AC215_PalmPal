# Vertex AI serverless training (MS3 Objective 1)

Runs PalmPal's **existing** `train.py` as a serverless Vertex AI custom job, following the
course `dlops-io/model-training` pattern: tar the Python package → upload to GCS → run it on a
**prebuilt PyTorch container** (no custom Docker image, no Artifact Registry). W&B logs the run.

"One successful run is sufficient" for MS3, so this is a **small CPU run** — no GPU quota needed.

## One-time setup
1. Install the Google Cloud SDK (provides `gcloud` + `gsutil`) and sign in as the project
   service account (GCP project `palmpal`):
   ```bash
   brew install --cask gcloud-cli
   gcloud auth activate-service-account --key-file=secrets/palmpal-40a94a40505a.json
   gcloud config set project palmpal
   ```
2. Enable the **Vertex AI API** in the `palmpal` project (Cloud Console → APIs & Services).
3. Give the service account (`llm-service-account@palmpal.iam.gserviceaccount.com`)
   **Storage Admin** + **Vertex AI Administrator** (Cloud Console → IAM).
4. Create a bucket and export your keys (in your own terminal):
   ```bash
   gcloud storage buckets create gs://palmpal-trainer --location=us-central1
   export GCS_BUCKET_URI=gs://palmpal-trainer
   export WANDB_KEY=<your W&B API key>
   ```
5. ⚠️ Confirm the PyTorch container tag in `cli.sh` (one command, noted in that file).

## Run it (three commands)
```bash
./src/model-training/vertex/upload_data.sh        # data -> GCS
./src/model-training/vertex/package-trainer.sh    # code -> GCS
./src/model-training/vertex/cli.sh                # submit the job (uses GCS_BUCKET_URI + WANDB_KEY)
# then: screenshot the job in the Vertex AI console + the W&B run
```

## Files
| File | Does |
|---|---|
| `upload_data.sh` | copies `data/processed/` to `gs://.../processed` |
| `package/` | the trainer package (`setup.py` + `trainer/task.py`); `task.py` downloads data, runs `train.py`, uploads the model |
| `package-trainer.sh` | copies the shared `train.py` in, tars `package/`, uploads to GCS |
| `cli.sh` | `gcloud ai custom-jobs create` — submits one CPU job |

## Evidence to capture
- Screenshot: the **Vertex AI custom job** showing **Succeeded**.
- Screenshot: the **W&B run** it produced.
Both go in the MS3 evidence folder.
