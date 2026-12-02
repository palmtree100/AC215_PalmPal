# PalmPal — Testing and Continuous Integration

This document describes how PalmPal is tested: the tools we use, what each test suite
covers, how GitHub Actions runs the tests on every push, and how to run every suite by hand.
Manual (exploratory) testing of the user interface is documented separately in
[Frontend Testing](FRONTEND_TESTING.md).

## 1. Summary

| Service | Unit | Integration | System | Coverage | Runs in CI as |
|---|---:|---:|---:|---:|---|
| `api-service` (FastAPI gateway + vision model) | 36 | 5 | 6 | **100%** | inside its production Docker image |
| `frontend-app` (Streamlit UI) | 33 | 4 | — | **99%** | `uv` job |
| `data-collector` (iNaturalist download) | 46 | 1 | — | **99%** | `uv` job |
| `data-processor` (cleaning, splits, dataset versions) | 66 | 1 | — | **99%** | `uv` job |
| `model-training` (training, evaluation, pipeline steps) | 66 | 11 | — | **97%** | `uv` job |
| `rag-service` (RAG API, chunking, retrieval) | 57 | 1 | — | **93%** | `uv` job |
| **Total** | **304** | **23** | **6** | | **333 tests** |

Coverage is the share of each service's code lines executed by its tests (tests excluded).
The milestone requires **≥ 50% for API/backend code**; every suite except `rag-service`
enforces a 50% floor, so CI fails if coverage drops below it.

## 2. Tools

| Tool | What we use it for |
|---|---|
| **pytest** | Test runner for every service. Fixtures (`conftest.py`), `monkeypatch`, and `@pytest.mark.parametrize` to run one test over many inputs. |
| **pytest-cov** (coverage.py) | Coverage measurement and the 50% floor (`fail_under = 50` in each `pyproject.toml`). |
| **FastAPI `TestClient`** | Calls the API's routes in-process, without starting a server. |
| **Streamlit `AppTest`** | Runs `app.py` headless and drives it like a user: sidebar navigation, file upload, button clicks, chat input. |
| **Flake8** | Linting (style errors, unused imports, undefined names). Settings in [`.flake8`](../../.flake8). |
| **pre-commit** | Optional local hooks before each commit: YAML check, merge-conflict markers, large files, **private-key detection**, Flake8. Config: [`.pre-commit-config.yaml`](../../.pre-commit-config.yaml). |
| **GitHub Actions** | Runs lint, build and all test suites on every push and pull request. Workflow: [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml). |
| **Docker** | Builds the API's production image in CI and runs the system tests against it. |
| **uv** | Installs each service's exact locked dependencies (`uv.lock`) for local and CI test runs. |

## 3. Test types

Following the test pyramid, most tests are fast unit tests, fewer are integration tests,
and a small number are end-to-end system tests.

| Type | What runs | Example |
|---|---|---|
| **Unit** | One function or route on its own. Anything slow or external (the model, the RAG service, Cloud Storage, the iNaturalist API) is replaced by a stand-in. | `test_identify_rejects_wrong_file_type`: a text file sent to `/api/identify` returns 400 and the model is never called. |
| **Integration** | Several of our real components together, with only external services replaced. These tests are *hermetic*: no network, no credentials, so only our code can make them fail. | `test_identify_end_to_end_with_real_model`: a real (tiny) PyTorch checkpoint is loaded by the real `vision_adapter` and a real JPEG is uploaded through the FastAPI route. |
| **System (end-to-end)** | The built application, started as it is deployed, exercised over real HTTP the way the frontend uses it. | `test_user_uploads_photo_and_gets_species_with_top5`: CI starts the production API container and uploads a photo over HTTP. |

### Stand-ins (test doubles) and why we use them

The production model checkpoint (`models/v2/.../model.pt`, 16 MB) and the RAG index are not
stored in git, and the RAG service needs Google Cloud credentials. Tests therefore use small,
controllable stand-ins, so they run anywhere in seconds and give a known expected answer:

| Stand-in | Replaces | Where |
|---|---|---|
| **Tiny real checkpoint** (timm `test_efficientnet`, ~100K parameters, same file format as `train.py` writes) | The 4M-parameter production model | [`api-service/tests/tiny_model.py`](../../src/api-service/tests/tiny_model.py) |
| **Stand-in RAG server** (real HTTP, same JSON contract as `rag-api`) | `rag-service` (Gemini + ChromaDB) | [`api-service/tests/fake_rag_server.py`](../../src/api-service/tests/fake_rag_server.py) |
| **Stand-in API server** | `api-service`, for the frontend's integration tests | [`frontend-app/tests/integration/`](../../src/frontend-app/tests/integration/) |
| **Stand-in iNaturalist server** | The iNaturalist web API | [`data-collector/tests/integration/`](../../src/data-collector/tests/integration/) |
| **Fake Cloud Storage client** | Google Cloud Storage | [`data-processor/tests/unit/test_gcs_utils.py`](../../src/data-processor/tests/unit/test_gcs_utils.py) |

Software tests check that **the code** works (loading, preprocessing, top-5, API responses).
**Model quality** is measured separately by the training pipeline's evaluation step and its
quality gate, which fails the pipeline if test macro-F1 falls below a threshold.

## 4. What each suite covers

**api-service** ([`src/api-service/tests/`](../../src/api-service/tests/))
- Unit: every route (`/health`, `/api/identify`, `/api/chat`, `/api/species`), including wrong file type (400), empty file (400), invalid image (400), missing model (503), RAG unreachable (503) and RAG errors passed through; the request-ID and latency logging middleware; checkpoint loading and top-5 prediction in `vision_adapter.py`.
- Integration: real PyTorch/timm checkpoint → API route; API → stand-in RAG server over real HTTP.
- System: health, species list, upload → species + ranked top-5, non-image rejected, chat answer, unknown route → 404, against the running container.

**frontend-app** ([`src/frontend-app/tests/`](../../src/frontend-app/tests/))
- Unit: `api_client.py` (URLs, multipart upload and content types, timeouts, HTTP errors, `PALMPAL_API_URL`); every sidebar page renders; identify flow (valid photo → top-1, confidence and top-5; demo results flagged; no predictions; invalid image rejected before calling the API; backend down → friendly error); chat flow (answer, sources, history, blank question, backend down, clear conversation).
- Integration: the real page and `api_client` making real HTTP calls to a stand-in API.

**data-collector**: species discovery and ranking, CC-license filter, per-species cap, duplicate and broken photos, paging, manifest writing, command-line flags; integration: a full `collect.py --all` run against the stand-in iNaturalist server, plus an idempotent re-run.

**data-processor**: observation-grouped splits (no leakage, every file in exactly one split, correct fractions, deterministic per seed); image cleaning; `extend.py` (frozen photos never move, refuses to drop photos, val/test targets, `verify()` failure modes); Cloud Storage helpers; the pipeline step; integration: build dataset v1, add photos, build v2 from real image files, and check every guarantee.

**model-training**: data subsampling, transforms, layer unfreezing, the epoch loop's top-1/top-5, macro-F1, device choice, the benchmark table and plots, the Vertex pipeline and custom-job entrypoints; integration: real 2-epoch training runs, evaluation and its quality gate, and a **train/serve contract test** (a checkpoint written by `train.py` must load and predict in the API's `vision_adapter.py`).

**rag-service** (Musa): the RAG API routes, text and image retrieval helpers, and the semantic splitter; an integration test exercises the API-to-RAG chat flow.

Many tests are parametrized: one test function runs once per row of inputs, for example
the five `slugify` cases, four dataset sizes for every split guarantee, and the five ways
`extend.verify()` must fail.

## 5. Continuous integration (GitHub Actions)

The workflow runs on **every push and pull request, on every branch**, and can be started
by hand from the Actions tab. A newer push to the same branch cancels the older run.

```
lint (Flake8)
 ├─ api-service ─ build production image → unit → integration + coverage → system tests
 ├─ tests (frontend-app | data-collector | data-processor | model-training) ─ unit → integration + coverage
 └─ rag-service ─ unit → integration tests
```

- **Lint** runs first; every other job waits for it.
- **api-service** builds the production Docker image once and tests that same image. A copy of the image with pytest added runs the unit and integration tests. For the system tests, the **unmodified production image** is started next to a stand-in RAG container on a private Docker network, with the tiny checkpoint mounted, and the system tests call it over HTTP.
- The other services run in parallel (a matrix job), each installed from its own lockfile.
- The RAG service runs its unit and API-to-RAG integration tests in a separate `uv` job.
- Each step runs only if the previous one passed: unit, then integration, then system.
- **Coverage**: the API, frontend and pipeline jobs print a coverage report, fail below 50%, and add a coverage table to the run's summary page. RAG also reports combined unit/integration coverage (93%) without a coverage floor. The API's HTML/XML coverage report is uploaded as a downloadable artifact.
- Typical run time: about 2–3½ minutes.

Deployment (CD) is not part of this workflow.

## 6. Running the tests manually

Prerequisites: [uv](https://docs.astral.sh/uv/) and, for the API system tests, Docker. All
commands start from the repository root.

**Any service (unit + integration, with coverage):**
```bash
cd src/<service>          # api-service | frontend-app | data-collector | data-processor | model-training | rag-service
uv sync --extra test
uv run --extra test python -m pytest --cov
```

Useful variations:
```bash
uv run --extra test python -m pytest tests/unit          # unit tests only
uv run --extra test python -m pytest tests/integration   # integration tests only
uv run --extra test python -m pytest -k identify -v      # tests whose name matches "identify"
```

**API system tests against a running stack.** Without a running server these tests are
skipped automatically. Start the API and frontend (vision only, no Google Cloud needed;
requires the model checkpoint in `models/v2/`):
```bash
export GCP_PROJECT=unused GOOGLE_APPLICATION_CREDENTIALS_HOST=/dev/null
docker compose -f docker-compose-full-local.yaml up -d --build --no-deps api-service frontend-app
cd src/api-service
API_BASE_URL=http://localhost:8005 uv run --extra test python -m pytest tests/system -v -k "not question"
```
`-k "not question"` leaves out the chat test, which also needs `rag-api` running (full stack).

**Lint and pre-commit:**
```bash
uvx flake8@7.3.0 src/api-service src/frontend-app src/data-collector src/data-processor src/model-training
uvx pre-commit install            # once per clone: run the hooks before every commit
uvx pre-commit run --all-files    # run all hooks now
```

## 7. Problems the tests found

- **`evaluate.py` crashed for models with fewer than 5 species**: it always requested the top 5 predictions. Found by the model-training integration tests; fixed to `min(5, number of classes)`, matching `train.py`. (The production model has 32 species, so production was not affected.)
- **`torch` was commented out of `api-service/pyproject.toml`** by an editing slip, so re-locking pulled the multi-GB GPU build of PyTorch. Found while setting up CI and fixed.
- **Leftover imports** from the TensorFlow version of `vision_adapter.py`, found by Flake8 and removed.

## 8. Manual end-to-end check with the real model

On November 30, 2026 we ran the API and frontend containers locally with the production
checkpoint (`vertex_ft_efficientnet_b0_uf16_n400_v2`) and sent three photos from the
held-out test set:

| True species | Top-1 prediction | Confidence |
|---|---|---|
| *Cocos nucifera* | *Cocos nucifera* | 100% |
| *Sabal palmetto* | *Sabal palmetto* | 55% |
| *Washingtonia robusta* | *Washingtonia robusta* | 84% |

The first request took about 6 s (model loading); later requests took about 40–50 ms.

## 9. Known limitations

- **The real model is not used in CI**: its checkpoint is not stored in git. CI tests the same loading and prediction code with a tiny checkpoint; the real model is checked manually (Section 8).
- `AppTest` checks the page's content and behaviour, not its visual layout; layout and responsiveness are covered by the manual tests in [Frontend Testing](FRONTEND_TESTING.md).

---

PalmPal — Milestone 4
