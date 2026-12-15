# PalmPal 🌴

**AC215/E115 Final Project — Team PalmPal (group 64):** William Feng, Jonathan Bourne, Aljazi Al Maghlouth, Yankai (Musa) Su

Identify a palm tree from a photo and chat about it. PalmPal pairs a **computer-vision classifier** that
recognizes **32 palm species** with a **RAG chatbot** that answers questions grounded in curated palm
references — so the predicted species can seed a grounded, educational conversation.

---

## Architecture

The project has a **local build pipeline**, a **cloud ML workflow** (MS3), a **local app**, and the **deployed app on GKE** (MS5):

```
LOCAL BUILD PIPELINE  (./run-pipeline.sh — runs start-to-finish in containers, then exits)
  iNaturalist API ─▶ data-collector ─▶ data-processor ─▶ model-training ─▶ models/<run>/model.pt
                      (download/dedup)   (clean + split)    (PyTorch + timm)
  palm docs ───────▶ rag-cli: chunk ─▶ embed (Gemini/Vertex) ─▶ ChromaDB

CLOUD ML WORKFLOW  (MS3 — Vertex AI, now "Gemini Enterprise Agent Platform")
  Cloud Storage (raw photos, datasets v1/v2, models) ◀──▶ Vertex AI
    • custom training jobs on NVIDIA T4s  (benchmark: 11 runs, 4 in parallel)
    • Vertex AI Pipeline: preprocess ─▶ train (T4) ─▶ evaluate (quality gate) ─▶ report-metrics
  Weights & Biases ◀── every training run (local, Vertex job, or pipeline) logs here

APP  (docker compose up — stays running to serve users)
  frontend-app (Streamlit UI) ─▶ api-service (gateway) ─┬▶ vision model   (/api/identify, local)
                                                        └▶ rag-api ─▶ ChromaDB + Gemini/Vertex  (/api/chat)

DEPLOYED APP  (MS5 — Google Kubernetes Engine, namespace palmpal-app, infrastructure in Pulumi)
  browser ─▶ Gateway (load balancer, static IP) ─┬▶ frontend-react  (Streamlit UI, 2 pods)
                                                 └▶ /api/* ─▶ api-service (2–6 pods, autoscaled) ─▶ rag-api ─▶ vector-db (ChromaDB)

CI/CD  (GitHub Actions)
  every push / pull request ─▶ ci.yml: Flake8 + unit, integration and system tests (coverage ≥ 70%)
  merge to main ─────────────▶ deploy.yml: build the changed images (Pulumi) ─▶ roll out to GKE
  training code or data change on main ─▶ ml-pipeline.yml: Vertex AI pipeline ─▶ quality gate (macro-F1 ≥ 0.58) ─▶ register model
```

Each component is its own container (course `project-setup-template`), wired together locally by the root `docker-compose.yml`
(on GKE by the manifests in [`src/deployment/k8s`](src/deployment/k8s)),
with per-container dependencies managed by **`uv`**.

---

## Milestone 5: what's new

| Deliverable | Where |
|---|---|
| **Kubernetes deployment** on GKE: four services behind one load balancer, API autoscaling, infrastructure as code (Pulumi) | [Deploy to GKE](#deploy-to-gke), [src/deployment](src/deployment/README.md) |
| **CI/CD** with GitHub Actions: lint and tests on every push and pull request; deploy to GKE on every merge to `main` | [Continuous integration and deployment](#continuous-integration-and-deployment), [ci.yml](.github/workflows/ci.yml), [deploy.yml](.github/workflows/deploy.yml) |
| **Tests and coverage**: 377 tests across seven services, 93–100% line coverage (CI fails below 70%), and a list of what is not tested | [docs/ms4/TESTING.md](docs/ms4/TESTING.md) |
| **ML workflow**: Vertex AI pipeline (preprocess → train on a T4 → evaluate → report metrics), with its own tests | [src/ml-workflow](src/ml-workflow/README.md) |
| **Automated retraining with a validation gate**: new training code or a new dataset snapshot on `main` retrains the model on Vertex AI; only a model with test macro-F1 ≥ 0.58 is registered for deployment | [ml-pipeline.yml](.github/workflows/ml-pipeline.yml), [Automated retraining](src/ml-workflow/README.md#automated-retraining-milestone-5) |
| **One chat for photos and questions**: attach a palm photo, ask a question, or both; follow-up questions use the conversation and the identified species; light and dark themes | [docs/ms5/UI_IMPLEMENTATION.md](docs/ms5/UI_IMPLEMENTATION.md), [src/frontend-app](src/frontend-app/) |
| **Demo video** | [AC215_PalmPal_Milestone5_Final_Video.mp4](https://drive.google.com/file/d/15ymb4oh9rrNKPLT7kTdvVkR6kIui4Ate/view) |
| **Blog post** on the AC215 projects site | [PalmPal](https://harvard-iacs.github.io/AC215-Projects/projects/ac215-fall-2026/palmpal/) |

### Prerequisites

**To use the deployed app:** a web browser. The address is printed by `deploy-k8s.sh` and on
the summary page of every deploy run (Actions → *Deploy to GKE*).

**To deploy it yourself:**
- **Docker Desktop**, running. Everything else (gcloud, kubectl, kind, Pulumi) is bundled in
  the deployment container, `src/deployment/docker-shell.sh`.
- A Google Cloud project (ours is `palmpal-514210`) with the Vertex AI, Kubernetes Engine,
  Artifact Registry and Compute Engine APIs enabled.
- The **deployment service-account key** at `secrets/palmpal-sa.json` (gitignored; never
  commit it). The pods themselves use Workload Identity, so no key is stored in the cluster.
- Two inputs that are not in git:
  - the model checkpoint named in [`selected_model/selected_model_name.txt`](selected_model/selected_model_name.txt),
    under `models/` (download it from `gs://palmpal-bucket/model/<run>/model.pt`);
  - the ChromaDB snapshot in `src/rag-service/docker-volumes/chromadb` (build it with
    [Index the RAG corpus](#index-the-rag-corpus), or copy it from `gs://palmpal-bucket/chromadb`).

### Deploy to GKE

From the repository root:
```bash
cd src/deployment
./docker-shell.sh            # starts the deployment container; the commands below run inside it

cd /app/deploy_base   && pulumi stack select dev --create && pulumi up --stack dev -y   # static IP, Artifact Registry, chat bucket
cd /app/deploy_images && pulumi stack select dev --create && pulumi up --stack dev -y   # build + push images (only the changed ones)
cd /app/deploy_k8s    && pulumi stack select dev --create && pulumi up --stack dev -y   # GKE cluster, 3 × e2-standard-2 (about 11 min)
cd /app && ./scripts/deploy-k8s.sh                                                       # apply the manifests, wait, print the app URL
```
Pulumi keeps its state in `gs://pulumi-state-bucket-palmpal`. Image tags are a hash of each
service's files, so a redeploy only rebuilds and restarts the services that changed.
Local Kubernetes (kind), step-by-step notes and teardown: [src/deployment/README.md](src/deployment/README.md).

What runs in the cluster (namespace `palmpal-app`):

| Workload | Replicas | Does |
|---|---|---|
| `frontend-react` | 2 | Web UI (the Streamlit `frontend-app` image) |
| `api-service` | 2–6, autoscaled at 70% CPU | Vision model (`/api/identify`) and chat proxy (`/api/chat`) |
| `rag-api` | 1 | Retrieval from ChromaDB + answers from Gemini on Vertex AI |
| `vector-db` | 1 (StatefulSet with a persistent volume) | ChromaDB |

A Gateway (one Google Cloud load balancer on a static IP) sends `/api/*` to `api-service` and
everything else to the frontend.

**Scaling:**
```bash
kubectl -n palmpal-app get pods,hpa -w                                  # watch in a second terminal
kubectl -n palmpal-app scale deployment/frontend-react --replicas=4      # manual scaling
./scripts/load.sh 1000 8 http://<app-address>                           # load on /api/identify: the autoscaler adds api-service pods
```
Under 1,000 identification requests the autoscaler took `api-service` from 2 to 6 pods as CPU passed 70%,
then back to 2 when the load stopped ([HPA watch](docs/ms5/screenshots/auto_scaling_pods.png),
[scaling events](docs/ms5/screenshots/auto_scaling_event.png); details in
[the GKE notes](docs/ms5/GKE_deployment_palmpal_cluster.md#autoscaling)).

**Tear down** (the cluster and load balancer cost money while they exist):
`cd /app && ./scripts/destroy-k8s.sh`.

### Continuous integration and deployment

```
every push / pull request:  lint ─▶ tests for all 7 services (unit ─▶ integration ─▶ API system tests), ≥ 70% coverage
merge to main:              ... all of the above ─▶ build changed images (Pulumi) ─▶ roll out to GKE
new training code / data:   retrain on Vertex AI ─▶ validation gate ─▶ register the passing model (ml-pipeline.yml)
```
Details: [docs/ms4/TESTING.md](docs/ms4/TESTING.md), Section 5.

**Continuous deployment needs three things once:**
1. A repository secret `GCP_DEPLOY_SA_KEY` (Settings → Secrets and variables → Actions)
   holding a JSON key of the deployment service account, `palmpal-sa@palmpal-514210`. Make a
   separate key for GitHub so it can be revoked on its own.
2. The selected model at `gs://palmpal-bucket/model/<run>/model.pt`, where `<run>` is the
   folder named in `selected_model/selected_model_name.txt`.
3. The ChromaDB snapshot at `gs://palmpal-bucket/chromadb/`.

Automated retraining runs in the same project with the same secret; its setup is in
[Automated retraining](src/ml-workflow/README.md#automated-retraining-milestone-5).

### Usage

Open the app's address in a browser. Everything happens in one chat:
- **Attach a photo** (JPG or PNG, up to 5 MB): PalmPal shows the most likely species, its
  confidence and the top 5.
- **Ask a question** in plain language: the answer cites the reference documents it came from.
- **Do both, or follow up:** a photo with a question gets the identification and then an
  answer about that species; later questions take the conversation and the identified species
  into account. **Clear Conversation** in the sidebar starts over.

The API is served at the same address:
```bash
curl -X POST http://<app-address>/api/identify -F "file=@my_palm.jpg"
curl -X POST http://<app-address>/api/chat -H "Content-Type: application/json" \
  -d '{"question": "How cold-hardy is the Chusan palm?"}'
```
To run everything on a laptop instead, see [Run the app](#run-the-app) (Docker Compose) or
the kind instructions in [src/deployment/README.md](src/deployment/README.md).

### Known issues and limitations

- **HTTP only:** the app is served on the load balancer's IP address, without a domain name or HTTPS.
- **Served model:** the app serves the checkpoint named in `selected_model/selected_model_name.txt`,
  currently the best benchmark model: EfficientNet-B0 with its top 16 layers fine-tuned (test
  macro-F1 0.614). The API image and the deployment follow that file, so changing it and merging to
  `main` switches the served model.
- **32 species only:** the classifier always answers with one of its 32 species. It does not
  recognise other palms or photos that are not palms; check the confidence and the top 5.
- **Chat depends on Vertex AI:** if the RAG service or Gemini fails (for example, out of quota),
  `/api/chat` returns an error; photo identification keeps working.
- **Static RAG index:** the ChromaDB snapshot is packaged into its image. Updating the documents
  means rebuilding the index and redeploying.
- **Manual scaling of `api-service`:** the autoscaler owns its replica count, so `kubectl scale`
  on it is undone within a minute. Scale the frontend by hand instead, or change the HPA limits.
- **A retrained model is not served automatically:** it is registered in the model bucket; a
  person switches the app to it by editing `selected_model_name.txt` (one line) and merging.

## Milestone 4: what's new

| Deliverable | Where |
|---|---|
| **Application design** — wireframes, solution and technical architecture, data flow, sequence diagrams, code organization | [docs/ms4/DESIGN_DOCUMENT.md](docs/ms4/DESIGN_DOCUMENT.md) (also [.docx](docs/ms4/PalmPal_Design.docx)) |
| **API contract** — every endpoint, request/response format and error code | [docs/ms4/API_CONTRACT.md](docs/ms4/API_CONTRACT.md) |
| **APIs and frontend** — FastAPI gateway now serving the best MS3 model (PyTorch EfficientNet-B0, top 16 layers fine-tuned); Streamlit UI with photo identification (top-1 + top-5) and chat with retrieved sources | [src/api-service](src/api-service/), [src/frontend-app](src/frontend-app/), [run the app](#run-the-app) |
| **Continuous integration** — GitHub Actions on every push and pull request: Flake8 → Docker build → unit → integration → system tests, with coverage reports | [.github/workflows/ci.yml](.github/workflows/ci.yml) |
| **Automated tests** — 286 tests across six services at MS4 (now 377 across seven services, 93–100% coverage; see [Milestone 5](#milestone-5-whats-new)) | [docs/ms4/TESTING.md](docs/ms4/TESTING.md) |
| **Test documentation** — tools, test types, CI pipeline, how to run every suite | [docs/ms4/TESTING.md](docs/ms4/TESTING.md), [docs/ms4/FRONTEND_TESTING.md](docs/ms4/FRONTEND_TESTING.md) (manual UI tests) |

Run all tests for one service (from its folder): `uv sync --extra test && uv run --extra test python -m pytest --cov`.

## Milestone 3: what's new

### Changes since MS2
| Area | MS2 | MS3 |
|---|---|---|
| **Training framework** | TensorFlow / Keras | **PyTorch + [timm](https://github.com/huggingface/pytorch-image-models)** (`train.py` rewritten; checkpoint `model.pt` stores everything needed to rebuild the model) |
| **Dataset** | v1: 500 photos/species, 70/15/15 split | **v2: 1,050 photos/species collected; fixed 100 val + 100 test per species; ~850 train per species** — built by *extending* v1's split, never reshuffling it ([Dataset](#dataset)) |
| **Experiment tracking** | `metrics.json` only | **Weights & Biases** for every run (group = dataset version, tags = experiment) |
| **Cloud training** | — | **Vertex AI custom jobs** on NVIDIA T4s; 11-run benchmark, 4 jobs at a time |
| **ML workflow** | local `run-pipeline.sh` | **Vertex AI Pipeline**: preprocess → train → evaluate → report, each step a container in Artifact Registry |
| **Benchmark** | one baseline | **architecture × fine-tuning depth × data scaling** ([Results](#ms3-benchmark-results)) |
| **Evaluation** | inside training | standalone **`evaluate.py`** (rebuilds the model from `model.pt` alone) + a quality gate in the pipeline |
| **Deployment** | local | One Cloud Run service with all four containers (UI, vision API, RAG API, ChromaDB), plus the local `docker compose` app. *Retired in MS5: the app now runs on GKE ([Deploy to GKE](#deploy-to-gke)).* |

### MS3 objectives
1. **Advanced training workflows: experiment tracking + serverless training** — every run logged to
   the W&B project `palmpal`; Vertex AI custom training jobs on NVIDIA T4s
   ([`src/model-training/vertex/`](src/model-training/vertex/README.md)), including the full 11-run
   [benchmark](#ms3-benchmark-results); the same configuration trained on a Mac, as a Vertex job and in
   the Vertex pipeline gives macro-F1 0.5327 / 0.5326 / 0.5326.
2. **Serverless deployment** — in MS3 the full app ran on **Cloud Run** (retired in MS5; the app now runs on [GKE](#deploy-to-gke))
   (project `palmpal-514210`): one service, four containers (Streamlit UI, api-service, rag-api, ChromaDB).
   Config and deploy/redeploy steps: [Deployment](#deployment-cloud-run-ms3-retired).
3. **ML workflow: Vertex AI pipeline** — [`src/ml-workflow/`](src/ml-workflow/README.md):
   preprocess → train → evaluate → report-metrics, each step a container in Artifact Registry; the final
   run `vertex-pipeline-efficientnet-b0-n400-v2` succeeded, and its preprocess step rebuilt dataset v2
   identically from the raw photos.
4. **Production monitoring** — **Cloud Logging** on the deployed service (request status codes, latency,
   application output, container start-up/health checks) plus the Cloud Run metrics dashboard; what is
   monitored and how to open the logs (Logs Explorer queries): [`src/api-service/MONITORING.md`](src/api-service/MONITORING.md).
5. **Working API + tests** — FastAPI endpoints for identification (`/api/identify`) and chat (`/api/chat`),
   documented with input/output formats and example requests in
   [`src/api-service/API_DOCUMENTATION.md`](src/api-service/API_DOCUMENTATION.md) and the [API](#api)
   section; tests in [`src/api-service/tests/`](src/api-service/tests/) (3/3 passing).

**Evidence screenshots** are in [`docs/ms3/screenshots/`](docs/ms3/screenshots/README.md): the Vertex AI
custom jobs, a W&B training run, the pipeline graph and its metrics, the W&B benchmark view, and the
deployed service (a `curl` request, the app identifying a palm and answering a question, Cloud Run metrics).

### Reproduce the MS3 work
```bash
# 0) one-time cloud setup: see src/model-training/vertex/README.md (APIs, roles, bucket, GPU quota)

# 1) data: collect up to 1,050 photos/species, then build dataset v2 by extending v1's frozen split
MAX_PER_SPECIES=1050 uv run --project src/data-collector python src/data-collector/collect.py --download
FROZEN_SPLITS=data/processed/splits.csv OUT_DIR=data/processed_v2 \
  uv run --project src/data-processor python src/data-processor/extend.py

# 2) Vertex AI training: upload data + code, then run the whole benchmark (11 T4 jobs, 4 at a time)
DATA_VERSION=v2 ./src/model-training/vertex/upload_data.sh
./src/model-training/vertex/package-trainer.sh
./src/model-training/vertex/run_benchmark.sh

# 3) results table + plots (reads models/v2/*/metrics.json)
uv run --project src/model-training python src/model-training/summarize_benchmark.py --models-dir models/v2
uv run --project src/model-training --extra plots python src/model-training/plot_benchmark.py

# 4) Vertex AI pipeline: upload inputs, build/push the step images, run it
./src/ml-workflow/upload_raw_data.sh
./src/ml-workflow/build_images.sh
uv run --project src/ml-workflow python src/ml-workflow/pipeline.py run --samples-per-class 400 --epochs 25
```

### Notes
- **GCP projects:** MS3 training, the bucket (`gs://palmpal-image-classifier`), the image repo
  (`palmpal-classifier-pipeline`) and the pipeline live in project **`palmpal`**; the deployed app lives in
  a teammate's project. All project-specific values are environment variables in the scripts, so the
  training/pipeline work can move projects without code changes. In MS5 the automated retraining
  moved this way to the app's project, `palmpal-514210` (bucket `gs://palmpal-image-training`).
- **Serving now uses the best MS3 model (since MS4).** The api-service loads the PyTorch checkpoint
  `models/v2/vertex_ft_efficientnet_b0_uf16_n400_v2/model.pt` (EfficientNet-B0, top 16 layers fine-tuned,
  test macro-F1 0.614); the checkpoint carries its own architecture, class list and preprocessing settings.
- **Multi-GPU / distributed training: not used.** Each run fits comfortably on one NVIDIA T4 (an
  EfficientNet-B0 run takes about 20 minutes including startup), so instead of splitting one run across
  GPUs, the benchmark runs **4 independent jobs in parallel** (one T4 each). Data-parallel training would
  add complexity without a meaningful speed-up at this model and dataset size.
- **Naming:** Vertex AI was renamed **Gemini Enterprise Agent Platform** in April 2026; the API
  (`aiplatform.googleapis.com`) and `gcloud ai` commands are unchanged.

---

## Repository structure

```
PalmPal/
├── run-pipeline.sh          # one command (local, containers): collect → process → train (+ RAG indexing)
├── docker-compose.yml       # all services (pipeline jobs + app services)
├── .env.example             # copy to .env (gitignored) before running
├── data/                    # images gitignored; species.csv + manifest.csv committed (dataset snapshot)
├── docker-compose-full-local.yaml  # the four app services only (used by the MCP agent)
├── selected_model/          # selected_model_name.txt: the checkpoint the app serves (read by CI deploy)
├── models/                  # trained models + metrics (gitignored); models/v2/ = MS3 benchmark
├── docs/                    # ms3/ ms4/ ms5/: design document, testing, API contract, screenshots
├── .github/workflows/       # ci.yml (lint + tests), deploy.yml (GKE), ml-pipeline.yml (retraining)
└── src/
    ├── data-collector/      # iNaturalist image download
    ├── data-processor/      # validate/dedup + split (process.py) + versioned extension (extend.py)
    ├── model-training/      # PyTorch training, evaluation, benchmark; vertex/ = Vertex AI jobs
    ├── ml-workflow/         # Vertex AI pipeline (KFP): preprocess → train → evaluate → report
    ├── rag-service/         # RAG: index CLI (cli.py) + rag-api (api.py); Gemini/Vertex + ChromaDB
    ├── api-service/         # app gateway (FastAPI): vision /api/identify + /api/chat proxy → rag-api
    ├── frontend-app/        # Streamlit UI only
    ├── deployment/          # MS5: Pulumi (GKE, images, static IP) + Kubernetes manifests + deploy scripts
    ├── mcp-service/         # experimental MCP server + agent that call the API (not deployed, not in CI)
    └── model-deploy/        # placeholder from the course template (the API serves the model)
```

---

## Quickstart

### Prerequisites
- **Docker Desktop** running
- Copy the env template: `cp .env.example .env`
- (RAG / cloud) a GCP service-account key in `secrets/` (gitignored) — see the service READMEs

### Run the full local pipeline (one command)
```bash
./run-pipeline.sh
```
Runs **collect → process → train** in containers, start-to-finish. Override any knob via env:
```bash
MODEL=densenet121 EPOCHS=10 SAMPLES_PER_CLASS=150 ./run-pipeline.sh
```

### Run a single stage
```bash
docker compose run --rm data-collector --all   # download images + build manifest
docker compose run --rm data-processor         # clean + train/val/test split
docker compose run --rm model-training         # train (CPU in the container)
```

### Run the app

**One-time setup** (files that are deliberately kept out of git):

| What | Why | How |
|---|---|---|
| `.env` | Settings read by the containers; `docker compose` stops if it is missing | `cp .env.example .env`, then set `GCP_PROJECT_ID` |
| Vision model | The trained checkpoint is not stored in git (16 MB binary) | `gcloud storage cp -r gs://palmpal-bucket/model/vertex_ft_efficientnet_b0_uf16_n400_v2 models/v2/` (team members can also use the shared Drive copy) |
| GCP service-account key (chat only) | rag-api calls Gemini on Vertex AI | Put the JSON key in `secrets/` (gitignored) as `secrets/palmpal-sa.json`, or set `GOOGLE_APPLICATION_CREDENTIALS=/secrets/<file>.json` in `.env` |
| RAG index (chat only) | ChromaDB starts empty | Build it once: see [Index the RAG corpus](#index-the-rag-corpus) |

**Start everything with one command:**
```bash
docker compose up            # starts frontend-app (UI) + api-service + rag-api + ChromaDB
```
UI at **http://localhost:8501**, API at **http://localhost:8000** (interactive docs at
http://localhost:8000/docs). `/api/identify` runs the local vision model; `/api/chat` proxies to
**rag-api** (ChromaDB + Gemini/Vertex). Photo identification needs only the `.env` file and the model.

### Index the RAG corpus
Build the ChromaDB index once (needs the GCP key from the setup table; the embed step calls Vertex AI):
```bash
docker compose up -d chromadb
docker compose run --rm rag-cli python cli.py --chunk --chunk_type char-split   # split the palm documents
docker compose run --rm rag-cli python cli.py --embed --chunk_type char-split   # embed the chunks
docker compose run --rm rag-cli python cli.py --load  --chunk_type char-split   # load into ChromaDB
```
`docker compose run --rm rag-cli python cli.py --help` lists every option.

### Fast training (GPU)
The containers are CPU-only. On Apple Silicon, PyTorch uses the Mac GPU (**MPS**) automatically when
run with `uv` (see [`src/model-training/README.md`](src/model-training/README.md)); in the cloud, use
**Vertex AI** on a T4 ([`src/model-training/vertex/README.md`](src/model-training/vertex/README.md)).

---

## API

The **api-service** (FastAPI, [`src/api-service/backend.py`](src/api-service/backend.py)) exposes the
model. Full details (request formats, error codes, verified results): [`src/api-service/API_DOCUMENTATION.md`](src/api-service/API_DOCUMENTATION.md).

- **Local:** `docker compose up`, then `http://localhost:8000` — interactive docs at `http://localhost:8000/docs`
- **Deployed (GKE):** the load balancer sends `/api/*` to this API and everything else to the UI, so
  `http://<app-address>/api/identify` and `/api/chat` work from outside (see [Deploy to GKE](#deploy-to-gke))

| Method | Endpoint | Does |
|---|---|---|
| GET | `/health` | Health check → `{"status": "ok", ...}` |
| POST | `/api/identify` | Identify the palm in an uploaded JPG/PNG (`multipart/form-data`, field `file`) → top-1 species + confidence + top-5 |
| POST | `/api/chat` | Ask a palm question (`{"question": "..."}`); forwarded to the RAG service → `answer`, `sources` |
| GET | `/api/species` | A static list of 10 example species (placeholder) |

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/api/identify -F "file=@my_palm.jpg"
# {"species": "...", "confidence": 0.71, "top5": [{"species": "...", "confidence": 0.71}, ...], "mock": false}

curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How often should I water a date palm?"}'
```

Tests: `src/api-service/tests/` (pytest). Request logging / monitoring: [`src/api-service/MONITORING.md`](src/api-service/MONITORING.md).

---

## Deployment (Cloud Run, MS3, retired)

> **Retired in MS5.** The app now runs on GKE ([Deploy to GKE](#deploy-to-gke)) and this Cloud Run service is no
> longer maintained. This section documents the MS3 deployment: project `palmpal-514210`, region `us-central1`,
> service `palmpal`.

One Cloud Run service runs four containers that start together and talk to each other over `127.0.0.1`:
**frontend-app** (Streamlit — the only public port), **api-service** (vision model + chat proxy),
**rag-api** and **ChromaDB**. Config: [`src/rag-service/cloudrun-full-stack.yaml`](src/rag-service/cloudrun-full-stack.yaml);
build / deploy / redeploy steps: [below](#deploy-the-complete-minimal-palmpal-stack-to-cloud-run) and
[`src/rag-service/deploy_gcp_cloud_run_service_steps.sh`](src/rag-service/deploy_gcp_cloud_run_service_steps.sh).
Logs and monitoring: [`src/api-service/MONITORING.md`](src/api-service/MONITORING.md) (Cloud Logging) and the
[Cloud Run metrics screenshot](#cloud-run-service-monitoring).

> The api-service image needs the vision model **inside it** at `MODEL_DIR`. Model files are gitignored and
> the Dockerfile doesn't download them, so they must be in `src/api-service/` when the image is built.


## Deploy the complete minimal PalmPal stack to Cloud Run

For the current UI/backend setup, `cloudrun-full-stack.deploy.yaml` runs all four
containers in one Cloud Run service:  
* UI     
* Vision model API   
* RAG API   
* ChromaDB   

The containers communicate over `127.0.0.1`; only
Streamlit is exposed to Cloud Run ingress. They scale and deploy together.

Below steps are in `src/rag-service/deploy_gcp_cloud_run_service_steps.sh` 

From the repository root in a terminal window, set your project and region, enable the
required APIs, create an Artifact Registry repository once, and authenticate
Docker:

```bash
PROJECT_ID="palmpal-514210"
REGION="us-central1"
REPOSITORY="palmpal"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}"

gcloud services enable run.googleapis.com artifactregistry.googleapis.com aiplatform.googleapis.com \
  --project="$PROJECT_ID"
gcloud artifacts repositories create "$REPOSITORY" \
  --repository-format=docker \
  --location="$REGION" \
  --project="$PROJECT_ID"
gcloud auth configure-docker "${REGION}-docker.pkg.dev"
```

Build and push the four images:

```bash
docker build -f src/rag-service/Dockerfile.api \
  -t "${REGISTRY}/rag-api:latest" src/rag-service
docker build -f src/rag-service/Dockerfile.chroma \
  -t "${REGISTRY}/chromadb:latest" src/rag-service
docker build -f src/api-service/Dockerfile \
  -t "${REGISTRY}/api-service:latest" src/api-service
docker build -f src/frontend-app/Dockerfile \
  -t "${REGISTRY}/frontend-app:latest" src/frontend-app

docker push "${REGISTRY}/rag-api:latest"
docker push "${REGISTRY}/chromadb:latest"
docker push "${REGISTRY}/api-service:latest"
docker push "${REGISTRY}/frontend-app:latest"
```

In `src/rag-service/cloudrun-full-stack.yaml`, replace each image placeholder with
its full Artifact Registry image URI and replace `PROJECT_ID` with your
project ID. Grant the default Cloud Run runtime service account
`roles/aiplatform.user` (use your configured runtime service account instead
if you have one), then deploy from the repository root:

```bash
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_SERVICE_ACCOUNT="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${RUNTIME_SERVICE_ACCOUNT}" \
  --role=roles/aiplatform.user

gcloud run services replace src/rag-service/cloudrun-full-stack.yaml \
  --region="$REGION" \
  --project="$PROJECT_ID"
```

To make the Streamlit UI publicly accessible, grant the service's ingress
permission to all users (omit this if it should remain IAM-authenticated):

```bash
gcloud run services add-iam-policy-binding palmpal \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --member=allUsers \
  --role=roles/run.invoker
```

The `api-service` image serves vision inference and proxies chat requests to
`rag-api`. Its model files must be available at the configured `MODEL_DIR`
inside the container; the current Dockerfile only copies files from
`src/api-service`.

To redeploy the API service without rebuilding the other images, from the
repository root run. Ensure any changed model files are included in its build
context first:

```bash
TAG="$(date -u +%Y%m%d-%H%M%S)"
docker build -f src/api-service/Dockerfile \
  -t "${REGISTRY}/api-service:${TAG}" src/api-service
docker push "${REGISTRY}/api-service:${TAG}"

sed \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/rag-api:latest|${REGISTRY}/rag-api:latest|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/chromadb:latest|${REGISTRY}/chromadb:latest|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/api-service:latest|${REGISTRY}/api-service:${TAG}|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/frontend-app:latest|${REGISTRY}/frontend-app:latest|g" \
  -e "s|PROJECT_ID|${PROJECT_ID}|g" \
  src/rag-service/cloudrun-full-stack.yaml \
  > src/rag-service/cloudrun-full-stack.deploy.yaml
gcloud run services replace src/rag-service/cloudrun-full-stack.deploy.yaml \
  --region="$REGION" \
  --project="$PROJECT_ID"
```
### Test UI and API (MS3 screenshots)

![Deployed app: identify a palm](docs/ms3/screenshots/deployed_app_identify.png)
![Deployed app: ask PalmPal](docs/ms3/screenshots/deployed_app_chat.png)
---
### Cloud Run service monitoring  

![Cloud Run service metrics](docs/ms3/screenshots/cloud_run_metrics.png)

----

## Pipeline components

| Stage | Does | In → Out |
|---|---|---|
| **data-collector** | Downloads research-grade, **CC-licensed** iNaturalist photos for the top-32 palm species (selected: top 40 by observations → keep the 32 with the most CC photos); resizes to 512px; **content-deduped** and **idempotent** (re-running with a higher `MAX_PER_SPECIES` only adds photos) | API → `data/raw/`, `data/species.csv`, `data/manifest.csv` |
| **data-processor** | `process.py`: validates (drops corrupt), dedups, seeded **observation-grouped** split. `extend.py`: builds a **new dataset version from a frozen split** — keeps every earlier val/test photo in place, adds new observations, verifies there is no leakage | `data/raw/` → `data/processed[_v2]/{train,val,test}/<species>/` + `splits.csv` |
| **model-training** | PyTorch + timm training, `evaluate.py`, the benchmark (local `benchmark.sh` or Vertex `run_benchmark.sh`), results summary + plots | `data/processed*/` → `models/<run>/model.pt` + `metrics.json` + `history.json` |
| **ml-workflow** | Vertex AI pipeline: preprocess (data-processor image) → train (GPU image) → evaluate (quality gate) → report-metrics | raw photos in GCS → dataset, model, metrics in GCS |
| **RAG indexing** | chunk → embed (Gemini/Vertex) → load into ChromaDB | palm docs → populated vector DB |

Each service has its own `README.md` with full details.

---

## Dataset

- **32 palm species** (family Arecaceae), selected by Creative-Commons image availability.
- Photos are research-grade, CC-licensed iNaturalist images, **content-deduplicated**, resized to 512px.
- **Observation-grouped splits:** all photos of one iNaturalist observation (one plant, one person) stay
  in the same split, so near-duplicate photos can't leak between train and test.

| Version | Photos per species | Train | Val | Test | Used for |
|---|---|---|---|---|---|
| **v1** (MS2) | 500 | 11,214 (~350/species) | 2,339 (~73/species) | 2,447 (~76/species) | MS2 baseline, first MS3 runs |
| **v2** (MS3) | 1,050 collected | 27,142 (838–850/species) | **3,200 (100/species)** | **3,201 (100/species**¹**)** | MS3 benchmark + pipeline |

¹ One species keeps 101 test photos, because v1's test set already held 101 and v2 never drops a v1 photo.

**How v2 was built (data versioning):** re-running a random split after adding photos would reshuffle every
observation and produce a new test set, making old and new results incomparable — a fixed seed can't
prevent that. So `extend.py` treats v1's recorded `splits.csv` as **frozen**: v1's val/test photos stay put,
val and test are topped up to 100 per species with **new** observations, and everything else goes to train.
It then verifies that frozen photos kept their split and that **no observation appears in two splits**
(57 extra photos of already-split observations were dropped to guarantee this). The Vertex pipeline's
preprocess step rebuilds v2 in the cloud from the raw photos and produces the **identical** split
(all 33,543 photos assigned the same way).

**What's versioned in git:** images are gitignored (too large), but `data/species.csv` and
`data/manifest.csv` (one row per photo: photo ID, observation ID, license, source URL; 33,600 rows) are
committed, as are the processors that turn them into each version.

**Licensing:** only CC-licensed, research-grade photos are downloaded (`cc0, cc-by, cc-by-nc, cc-by-sa,
cc-by-nc-sa`); all-rights-reserved photos are skipped. Each image's license is recorded in the manifest.

---

## MS3 benchmark results

All runs: dataset **v2**, ImageNet-1k weights (timm, tags pinned), Adam, batch 32, dropout 0.2, head
learning rate 1e-3, unfrozen-backbone learning rate 1e-5, up to **25 epochs with early stopping** on
validation loss (patience 3), seed 42, scored on the **same test set** (100 photos/species).
Headline metric: **macro-F1** (every species counts equally). Trained on Vertex AI (NVIDIA T4);
logged to W&B (group `v2-dataset`).

![Fine-tuning beats a bigger model and twice the data](docs/ms3/figures/levers.png)

**Headline:** unfreezing EfficientNet-B0's top 16 layers (**macro-F1 0.614, +8.1 points**) beats both a
bigger frozen backbone (ConvNeXt-Tiny, +2.7) and doubling the training data (+2.0). For look-alike palm
species, adapting the pretrained features matters more than model size or more photos.

### 1. Architecture (frozen backbone, 400 train images/species)
| Model | Weights | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|---|
| ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | 56.5% | 87.4% | **0.560**\* |
| EfficientNet-B3 | `efficientnet_b3.ra2_in1k` | 55.8% | 86.8% | 0.557 |
| EfficientNet-B0 | `efficientnet_b0.ra_in1k` | 53.7% | 84.7% | 0.533 |
| ResNet-50 | `resnet50.a1_in1k` | 53.6% | 85.0% | 0.532\* |
| DenseNet-121 | `densenet121.ra_in1k` | 52.3% | 84.1% | 0.520 |

\* Still improving near the 25-epoch limit (best epoch 24 / 25), so slightly underestimated.
All weights are ImageNet-1k only, so architecture is the only difference.

### 2. Fine-tuning depth (EfficientNet-B0, 400 train images/species)
| Unfrozen | Share of weights trained | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|---|
| Head only (frozen) | 1% | 53.7% | 84.7% | 0.533 |
| Top 4 layers | 23% | 56.9% | 86.5% | 0.566 |
| Top 8 layers | 36% | 59.0% | 87.8% | 0.589 |
| **Top 16 layers** | 58% | **61.5%** | **89.2%** | **0.614** |

### 3. Data scaling (EfficientNet-B0 frozen; same val/test at every point)
| Train images/species | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|
| 100 | 44.2% | 77.8% | 0.440 |
| 200 | 47.1% | 81.4% | 0.467 |
| 400 | 53.7% | 84.7% | 0.533 |
| 800 | 55.6% | 86.6% | 0.553 |

<p>
  <img src="docs/ms3/figures/finetune.png" width="49%" alt="Fine-tuning curve">
  <img src="docs/ms3/figures/datascale.png" width="49%" alt="Data-scaling curve">
</p>

The B0 / frozen / 400-images run is shared by all three experiments (it is the head-only point and the
400 point). The plots and tables are generated from `models/v2/*/metrics.json` by
`plot_benchmark.py` and `summarize_benchmark.py`; see also [`arch.png`](docs/ms3/figures/arch.png).

### Reproducibility
The identical configuration (B0, frozen, 400/species, v2, seed 42) was trained three ways:

| Where | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|
| Mac (Apple GPU, PyTorch 2.15) | 53.70% | 84.32% | 0.5327 |
| Vertex AI custom job (T4, PyTorch 2.4) | 53.67% | 84.66% | 0.5326 |
| Vertex AI pipeline (T4, own container, dataset rebuilt in the cloud) | 53.67% | 84.66% | 0.5326 |

### Caveats
- **One run per configuration** (seed 42); small differences (about 1 point) are within run-to-run noise.
- **ConvNeXt-Tiny and ResNet-50** were still improving near the 25-epoch cap.
- **iNaturalist-pretrained backbones were deliberately excluded:** 11 of our 32 species are among
  iNaturalist 2021's 10,000 classes, and our photos come from iNaturalist, so those models may have
  seen our test photos (data leakage). All backbones use ImageNet-1k weights instead.
- Fine-tuning gains were still rising at 16 layers; deeper fine-tuning is a natural next step.

*MS2 baseline for reference (TensorFlow, v1, frozen EfficientNet-B0): top-1 51.9%, top-5 83.3%, macro-F1 0.51.*

---

## Milestone 2 status

- [x] Virtual env / containers (per-service `uv` + Dockerfile)
- [x] End-to-end **containerized pipeline, runnable with one command** (`./run-pipeline.sh`), verified
- [x] Data ingestion + preprocessing (vision)
- [x] Baseline model trained + experiment logs (`metrics.json`)
- [x] Data/version tracking (committed manifest; gitignored images)
- [x] RAG service (corpus → chunk → embed → ChromaDB); retrieval: `cli.py --query` ([`src/rag-service/README.md`](src/rag-service/README.md#4-query-the-text-collection)); an answer with its retrieved sources: [screenshot](docs/ms4/screenshots/retrieved_sources.png)
- [x] Minimal app skeleton — Streamlit UI ↔ FastAPI backend (mock responses at MS2; real models since MS3)
- [x] Screenshots of running instances: [Cloud Run (MS3)](docs/ms3/screenshots/cloud_run_metrics.png),
  [GKE cluster (MS5)](docs/ms5/screenshots/gke_palmpal_cluster_on_console.png),
  [GKE services (MS5)](docs/ms5/screenshots/gke_palmpal_services_on_console.png)

---

## Background & motivation

Palm trees (Arecaceae) are ecologically and economically important, but identifying species and finding
care information is hard for non-experts, who must navigate scattered, technical sources. PalmPal is an
educational tool that combines computer vision (species ID from a photo) with a RAG chatbot (grounded
botanical answers). Intended users include students and educators, hobbyist and professional growers,
landscapers and nursery staff, date farmers, and conservationists.

**Data sources:** iNaturalist (images), and authoritative references such as Palmweb (Palms of the World
Online) for the RAG corpus.

## Limitations & risks

- **Fine-grained identification:** many palms look alike; single-photo ID is error-prone without flowers,
  fruit, or scale cues.
- **Data quality/imbalance:** rare species have fewer observations; labels/taxonomy can conflict across sources.
- **LLM hallucination:** mitigated by grounding chatbot answers in retrieved, sourced documents (RAG).
- **Scope/resources:** training, hosting, and scaling are constrained by the course timeline and budget
  (GPU quota and cloud costs).

## References

1. Palmweb — Palms of the World Online: https://palmweb.org/
2. Palm Seedlings species archive: https://palmseedlings.com/species/
3. Ferreira et al. (2020). *Individual tree detection and species classification of Amazonian palms using
   UAV images and deep learning.* Forest Ecology and Management, 475, 118397.
4. Van Horn et al. (2021). *Benchmarking Representation Learning for Natural World Image Collections.* CVPR.

---

*Team PalmPal — AC215/E115.* Members are plant enthusiasts applying modern AI to a visually rich,
globally distributed domain. 🌴
