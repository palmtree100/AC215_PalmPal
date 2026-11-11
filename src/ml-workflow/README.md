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
outputs are recorded there, and the run's artifacts land under `gs://palmpal-image-classifier/pipeline_root/`.

All project-specific values (project, region, bucket, service account, image repo/tag) are
environment variables at the top of `pipeline.py` and `build_images.sh`, so the pipeline can
move to another GCP project without code changes.

## Design notes
- **Why not deploy as a step?** The app's api-service is deployed separately (Cloud Run); serving
  the new PyTorch models is planned for the next milestone.
- The W&B API key is passed as a pipeline parameter (visible in the run's parameters). Fine for a
  course project; a production setup would read it from Secret Manager.
