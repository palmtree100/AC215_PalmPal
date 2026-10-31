# PalmPal 🌴

**AC215/E115 Final Project — Team PalmPal**

This is a test change for demonstration purposes.

Identify a palm tree from a photo and chat about it. PalmPal pairs a **computer-vision classifier** that
recognizes **32 palm species** with a **RAG chatbot** that answers questions grounded in curated palm
references — so the predicted species can seed a grounded, educational conversation.

---

## Architecture

The project has two run modes — a **build-once pipeline** and a **long-running app**:

```
BUILD PIPELINE  (./run-pipeline.sh — runs start-to-finish, then exits)
  iNaturalist API ─▶ data-collector ─▶ data-processor ─▶ model-training ─▶ models/model.keras
                      (download/dedup)   (clean + split)    (EfficientNet)
  palm docs ───────▶ rag-cli: chunk ─▶ embed (Gemini/Vertex) ─▶ ChromaDB

APP  (docker compose up — stays running to serve users)
  frontend-app (Streamlit UI) ─▶ api-service (gateway) ─┬▶ vision model   (/api/identify, local)
                                                        └▶ rag-api ─▶ ChromaDB + Gemini/Vertex  (/api/chat)
```

Each component is its own container (course `project-setup-template`), wired via `docker-compose.yml`,
with per-container dependencies managed by **`uv`**.

---

## Repository structure

```
PalmPal/
├── run-pipeline.sh          # one command: collect → process → train (+ RAG indexing later)
├── docker-compose.yml       # all services (pipeline jobs + app services)
├── .env.example             # copy to .env (gitignored) before running
├── data/                    # images gitignored; species.csv + manifest.csv committed (snapshot)
├── models/                  # trained models + metrics (gitignored)
└── src/
    ├── data-collector/      # iNaturalist image download
    ├── data-processor/      # validate/dedup + train/val/test split
    ├── model-training/      # transfer-learning baseline + benchmark harness
    ├── rag-service/         # RAG: index CLI (cli.py) + rag-api (api.py); Gemini/Vertex + ChromaDB
    ├── api-service/         # app gateway (FastAPI): vision /api/identify + /api/chat proxy → rag-api
    ├── frontend-app/        # Streamlit UI only
    └── mcp-service/ ...      # stubs for later milestones
```

---

## Quickstart

### Prerequisites
- **Docker Desktop** running
- Copy the env template: `cp .env.example .env`
- (RAG only) a GCP service-account key at `secrets/llm-service-account.json` — see `src/data-collector/README.md` / the RAG service README

### Run the full pipeline (one command)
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
docker compose run --rm model-training         # train baseline
```

### Run the app
```bash
docker compose up            # starts frontend-app (UI) + api-service + rag-api + ChromaDB
```
UI at http://localhost:8501, API docs at http://localhost:8000/docs. `/api/identify` runs the
local vision model; `/api/chat` proxies to **rag-api** (ChromaDB + Gemini/Vertex). Chat needs a
GCP key in `secrets/` and an indexed corpus (`run-pipeline.sh` or the `rag-cli` index step).

### Index the RAG corpus
```bash
docker compose run --rm rag-cli python cli.py --help    # chunk → embed → load ChromaDB
```

### Local dev / GPU
The containers are CPU-only. For fast training use a GPU host — locally on Apple Silicon via
`tensorflow-metal` (see `src/model-training/README.md`), or Vertex AI (MS3). The baseline in this repo
was trained on a Mac GPU.

---

## Pipeline components

| Stage | Does | In → Out |
|---|---|---|
| **data-collector** | Downloads research-grade, **CC-licensed** iNaturalist photos for the top-32 palm species (selected: top 40 by observations → keep the 32 with the most CC photos); resizes to 512px; **content-deduped** and **idempotent** | API → `data/raw/`, `data/species.csv`, `data/manifest.csv` |
| **data-processor** | Validates (drops corrupt), dedups, seeded **70/15/15 stratified split** | `data/raw/` → `data/processed/{train,val,test}/<species>/` + `splits.csv` |
| **model-training** | Transfer-learning baseline **and** benchmark harness; every axis (`MODEL`, `WEIGHTS`, `SAMPLES_PER_CLASS`, `UNFREEZE`) is a config knob | `data/processed/` → `models/<run>/model.keras` + `metrics.json` |
| **RAG indexing** *(in progress)* | chunk → embed (Gemini/Vertex) → load into ChromaDB | palm docs → populated vector DB |

Each service has its own `README.md` with full details.

---

## Dataset

- **32 palm species** (family Arecaceae), selected by Creative-Commons image availability.
- **500 content-unique, CC-licensed images per species = 16,000 total** (~1.3 GB), resized to 512px.
- **Observation-grouped** split (uneven per class, by design — whole observations stay together):
  **~11,214 train / 2,339 val / 2,447 test**.

**Data versioning:** the images are too large for git (gitignored), but `data/species.csv` (the species
list) and `data/manifest.csv` (one row per image: photo ID, license, source URL) **are committed** — so
the exact dataset is reproducible from the repo by re-running the collector.

**Licensing:** only CC-licensed, research-grade photos are downloaded (`cc0, cc-by, cc-by-nc, cc-by-sa,
cc-by-nc-sa`); all-rights-reserved photos are skipped. Each image's license is recorded in the manifest.

---

## Model & baseline results

**Baseline:** EfficientNetB0, ImageNet weights, frozen backbone + trained head, 32 classes.

| Metric | Value |
|---|---|
| Top-1 accuracy | **51.9%** |
| Top-5 accuracy | **83.3%** |
| Macro-F1 | **0.51** |

Random guessing = 3.1% (1/32). Trained on a **leakage-free, observation-grouped split** (all photos of one
iNaturalist observation stay in a single split). This is a strong floor from a *frozen* backbone; per-class
F1 ranges 0.23–0.73, with look-alike palms (Trachycarpus, Phoenix) hardest — i.e. fine-grained *similarity*,
not data quantity, is the bottleneck. **Planned (MS3):** fine-tuning (unfreezing), **iNaturalist-pretrained**
backbones, and an architecture × pretraining × images-per-class benchmark (all already config knobs).

---

## Milestone 2 status

- [x] Virtual env / containers (per-service `uv` + Dockerfile)
- [x] End-to-end **containerized pipeline, runnable with one command** (`./run-pipeline.sh`), verified
- [x] Data ingestion + preprocessing (vision)
- [x] Baseline model trained + experiment logs (`metrics.json`)
- [x] Data/version tracking (committed manifest; gitignored images)
- [x] RAG service (corpus → chunk → embed → ChromaDB); retrieval example *(in progress)*
- [x] Minimal app skeleton — Streamlit UI ↔ FastAPI backend (mock responses; real models pending)
- [ ] Screenshot of running instances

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
- **Data quality/imbalance:** rare species have fewer images; labels/taxonomy can conflict across sources.
- **LLM hallucination:** mitigated by grounding chatbot answers in retrieved, sourced documents (RAG).
- **Scope/resources:** training, hosting, and scaling are constrained by the course timeline and budget.

## References

1. Palmweb — Palms of the World Online: https://palmweb.org/
2. Palm Seedlings species archive: https://palmseedlings.com/species/
3. Ferreira et al. (2020). *Individual tree detection and species classification of Amazonian palms using
   UAV images and deep learning.* Forest Ecology and Management, 475, 118397.

---

*Team PalmPal — AC215/E115.* Both members are plant enthusiasts applying modern AI to a visually rich,
globally distributed domain. 🌴
