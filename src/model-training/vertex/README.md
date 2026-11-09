# Vertex AI serverless training (MS3 Objective 1)

Runs PalmPal's **existing** `train.py` as a serverless Vertex AI custom job, following the
course `dlops-io/model-training` pattern: tar the Python package → upload to GCS → run it on a
**prebuilt PyTorch container** (no custom Docker image, no Artifact Registry). W&B logs the run.

"One successful run is sufficient" for MS3, so this is a **small CPU run** — no GPU quota needed.

## One-time setup
1. Enable the **Vertex AI API** in your GCP project.
2. Give the service account **Storage Admin** + **Vertex AI Administrator**.
3. Create a bucket and export it:
   ```bash
   gcloud storage buckets create gs://palmpal-trainer --location=us-central1
   export GCS_BUCKET_URI=gs://palmpal-trainer
   export WANDB_KEY=<your W&B API key>
   ```
4. ⚠️ Confirm the PyTorch container tag in `cli.sh` (one command, noted in that file).

## Run it (Tuesday — four commands)
```bash
GCS_BUCKET_URI=gs://palmpal-trainer ./src/model-training/vertex/upload_data.sh        # data -> GCS
GCS_BUCKET_URI=gs://palmpal-trainer ./src/model-training/vertex/package-trainer.sh    # code -> GCS
GCS_BUCKET_URI=gs://palmpal-trainer WANDB_KEY=$WANDB_KEY ./src/model-training/vertex/cli.sh   # submit job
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
