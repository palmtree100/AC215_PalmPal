# ML Workflow — Vertex AI Pipeline (MS3 Objective 3)

PalmPal's vision workflow as a **Vertex AI Pipeline** (Vertex AI was renamed **Gemini Enterprise
Agent Platform** in April 2026; console: *Agent Platform → Pipelines*). Following Lecture 15:
each step runs in a **callable container image** stored in Artifact Registry; the **Kubeflow
Pipelines (KFP) DSL** describes the steps and connects outputs to inputs; the **KFP compiler**
writes the pipeline as YAML; the **Vertex AI SDK** submits it to run on Google's machines.

```
 [1] preprocess  ──▶  [2] train  ──▶  [3] evaluate  ──▶  [4] report-metrics
 data-processor      model-training     model-training     lightweight Python step
 image               GPU image (T4)     GPU image
```

| Step | Container | What it does |
|---|---|---|
| **preprocess** | `data-processor` | Downloads the raw photos, manifest and species list from the bucket and builds the dataset with `extend.py`: validates images, drops duplicates, keeps dataset v1's val/test photos in place, fills val/test to 100 per species from new observations, puts the rest in train, then **verifies there is no observation leakage** (fails the run otherwise). Same code and inputs as the local build, so it reproduces dataset v2. |
| **train** | `model-training-gpu` | Runs the same `train.py` as local and Vertex custom-job runs, on an NVIDIA T4; logs to W&B (group `v2-dataset`, tag `pipeline`); outputs `model.pt` + metrics. |
| **evaluate** | `model-training-gpu` | `evaluate.py` rebuilds the model from `model.pt` alone and scores it on the test set (top-1, top-5, macro-F1). **Quality gate:** the run fails if macro-F1 < `min_macro_f1`. |
| **report-metrics** | `python:3.12-slim` | Records the test scores as pipeline metrics, visible in the Vertex run view. |

**Not a step — on purpose:** data collection. It calls the iNaturalist API (slow, and new photos
are posted daily), so each run would build a different dataset. Collection runs separately
(`src/data-collector`); the manifest committed in git is the snapshot the pipeline starts from.

## Files
| File | Does |
|---|---|
| `pipeline.py` | the 4 components, the pipeline, `compile` (→ `palmpal_pipeline.yaml`) and `run` (submit) |
| `build_images.sh` | builds both images for `linux/amd64` and pushes them to Artifact Registry |
| `upload_raw_data.sh` | uploads the pipeline's inputs (raw photos, manifest, species list, v1 split) |
| `../data-processor/pipeline_preprocess.py` | step 1 entry point (inside the data-processor image) |
| `../model-training/pipeline_train.py`, `pipeline_evaluate.py`, `evaluate.py` | steps 2–3 entry points |
| `../model-training/Dockerfile.gpu` | GPU training image, built on Google's PyTorch 2.4 training image |

## One-time setup (done for project `palmpal`)
Beyond the [Vertex training setup](../model-training/vertex/README.md):
1. Enable the **Artifact Registry API**; create a **Docker** repository `palmpal-classifier-pipeline` in `us-central1`.
2. Give the service account **Artifact Registry Writer** (it already has Agent Platform User,
   Storage Admin and Service Account User — the pipeline runs as this account).
3. Docker Desktop running.

## Run it (from the repo root)
```bash
./src/ml-workflow/upload_raw_data.sh                     # pipeline inputs -> bucket
./src/ml-workflow/build_images.sh                        # images -> Artifact Registry
uv run --project src/ml-workflow python src/ml-workflow/pipeline.py run          # quick test run
uv run --project src/ml-workflow python src/ml-workflow/pipeline.py run \
    --samples-per-class 400 --epochs 25                  # full run
```
Then open **Agent Platform → Pipelines** to watch the graph; each step's logs, inputs and
outputs are recorded there, and the run's artifacts land under `gs://palmpal-image-classifier/pipeline_root/`
(`gs://palmpal-image-training/pipeline_root/` for runs started by the retraining workflow).

All project-specific values (project, region, bucket, service account, image repo/tag) are
environment variables at the top of `pipeline.py` and `build_images.sh`, so the pipeline can
move to another GCP project without code changes.

## Design notes
- **Why not deploy as a step?** The app is deployed separately, to GKE in another project. The
  pipeline only produces and validates the model; GitHub Actions registers it for deployment
  (see *Automated retraining*).
- The W&B API key is passed as a pipeline parameter (visible in the run's parameters). Fine for a
  course project; a production setup would read it from Secret Manager.

## Automated retraining (Milestone 5)

[`.github/workflows/ml-pipeline.yml`](../../.github/workflows/ml-pipeline.yml) runs this pipeline
from GitHub Actions:

```
push to main that changes        ┐
  the training / preprocessing / ├─▶ build + push images ─▶ run pipeline, wait ─▶ gate passed? ─▶ register model
  pipeline code, or the dataset  │    (only if the code     preprocess ─▶ train    │ no: the run fails,
  snapshot (data/manifest.csv)   │     changed)             ─▶ evaluate ─▶ report  │ nothing is registered
"Run workflow" button (any settings) ┘
```

- **Triggers.** New code: a change to the files the two images are built from, or to
  `pipeline.py`. New data: a change to `data/manifest.csv` or `data/species.csv`. Upload the new
  photos first with `upload_raw_data.sh`, because the manifest only lists them. Each run uses the
  manifest committed in that commit, copied to `gs://palmpal-image-training/data/manifests/<commit>/`.
- **Images** are tagged with a hash of the files they are built from, so they are rebuilt only
  when that code changes, and every run uses images built from its own commit.
- **Recipe.** By default it trains the MS3 winner: EfficientNet-B0 with its top 16 layers
  fine-tuned, 400 photos per species, up to 25 epochs (roughly an hour of T4 time, by our
  estimate). The Run workflow form can change every setting.
- **Validation gate.** The evaluate step fails the run if test macro-F1 is below **0.58**. The
  current best model scores 0.614, and run-to-run noise is about 1 point, so a normal retrain
  passes and a broken one (wrong labels, a bug in training) does not. Only a run that passes the
  gate reaches the next job.
- **Registering.** A passing model is copied, with `metrics.json` and `eval_metrics.json`, to
  `gs://palmpal-bucket/model/<run>/`: the bucket the deploy job takes the served model from. The
  run page shows the test scores and the gate result.
- **Serving it.** Set `selected_model/selected_model_name.txt` to `v2/<run>/model.pt` and merge
  to `main`. The API image currently also has its model path written into four files (see the
  README, *Known issues*); until those follow `selected_model_name.txt`, change them too.

**Where it runs.** Automated retraining runs in the app's project, `palmpal-514210`, as the
deployment service account `palmpal-sa`. The workflow sets `GCP_PROJECT`, `GCS_BUCKET_URI`,
`IMAGE_REPO` and `GCP_SERVICE_ACCOUNT` for it; running `pipeline.py` from a laptop still uses the
MS3 defaults in project `palmpal`.

**One-time setup** (done for MS5), in `palmpal-514210`:
1. Vertex AI API and Artifact Registry API enabled; a Docker repository
   `palmpal-classifier-pipeline` in `us-central1` (the workflow builds and pushes the images there).
2. Quota for one Vertex AI training T4 in `us-central1` (`custom_model_training_nvidia_t4_gpus`).
3. A regional bucket `gs://palmpal-image-training` (`us-central1`) holding `data/raw/`,
   `data/manifest.csv`, `data/species.csv` and `data/v1/processed/splits.csv`, copied from
   `gs://palmpal-image-classifier`.
4. `palmpal-sa` with Vertex AI User, Storage Admin, Artifact Registry Writer and Service Account User.
5. Repository secrets (Settings → Secrets and variables → Actions): `GCP_DEPLOY_SA_KEY`, the same key
   the deploy job uses; optionally `WANDB_API_KEY` (without it, runs are not logged to W&B).

To test the whole loop cheaply, use Run workflow with `samples_per_class` 100, `epochs` 5,
`unfreeze` 0 and `min_macro_f1` 0.2. A run with `min_macro_f1` 0.9 shows the
gate stopping a model.
