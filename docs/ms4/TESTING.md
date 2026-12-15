# PalmPal — Testing, CI and CD

This document describes how PalmPal is tested: the tools we use, what each test suite
covers, how GitHub Actions runs the tests on every push and deploys to GKE on every merge to
`main`, which code is not tested, and how to run every suite by hand.
Manual (exploratory) testing of the user interface is documented separately in
[Frontend Testing](FRONTEND_TESTING.md).

## 1. Summary

| Service | Unit | Integration | System | Coverage | Runs in CI as |
|---|---:|---:|---:|---:|---|
| `api-service` (FastAPI gateway + vision model) | 41 | 5 | 6 | **100%** | inside its production Docker image |
| `frontend-app` (Streamlit UI) | 41 | 5 | — | **96%** | `uv` job |
| `data-collector` (iNaturalist download) | 46 | 1 | — | **99%** | `uv` job |
| `data-processor` (cleaning, splits, dataset versions) | 66 | 1 | — | **99%** | `uv` job |
| `model-training` (training, evaluation, pipeline steps) | 66 | 11 | — | **97%** | `uv` job |
| `rag-service` (RAG API, chunking, retrieval) | 57 | 1 | — | **93%** | `uv` job |
| `ml-workflow` (Vertex AI pipeline definition) | 26 | 4 | — | **99%** | `uv` job |
| **Total** | **343** | **28** | **6** | | **377 tests** |

Coverage is the share of each service's code lines executed by its tests (tests excluded).
Milestone 5 requires **≥ 70% line coverage for API/backend code**. Every suite, including
`rag-service`, enforces a 70% floor (`fail_under = 70`), so CI fails if coverage drops below
it. The code that is not covered is listed in [Section 10](#10-what-is-not-tested).

## 2. Tools

| Tool | What we use it for |
|---|---|
| **pytest** | Test runner for every service. Fixtures (`conftest.py`), `monkeypatch`, and `@pytest.mark.parametrize` to run one test over many inputs. |
| **pytest-cov** (coverage.py) | Coverage measurement and the 70% floor (`fail_under = 70` in each `pyproject.toml`). |
| **FastAPI `TestClient`** | Calls the API's routes in-process, without starting a server. |
| **Streamlit `AppTest`** | Runs `app.py` headless and drives it like a user: typing in the chat, attaching a photo, button clicks. |
| **Flake8** | Linting (style errors, unused imports, undefined names). Settings in [`.flake8`](../../.flake8). |
| **pre-commit** | Optional local hooks before each commit: YAML check, merge-conflict markers, large files, **private-key detection**, Flake8. Config: [`.pre-commit-config.yaml`](../../.pre-commit-config.yaml). |
| **GitHub Actions** | Runs lint, build and all test suites on every push and pull request, and deploys to GKE after a merge to `main`. Workflows: [`ci.yml`](../../.github/workflows/ci.yml), [`deploy.yml`](../../.github/workflows/deploy.yml). |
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
- Unit: every route (`/health`, `/api/identify`, `/api/chat`, `/api/species`), including wrong file type (400), empty file (400), invalid image (400), missing model (503), RAG unreachable (503) and RAG errors passed through; the request-ID and latency logging middleware; checkpoint loading and top-5 prediction in `vision_adapter.py`, and which model folder it uses (the one named in `selected_model_name.txt`, found from any folder depth; an invalid name is rejected; outside a checkout, as in the CI image, the API still starts).
- Integration: real PyTorch/timm checkpoint → API route; API → stand-in RAG server over real HTTP.
- System: health, species list, upload → species + ranked top-5, non-image rejected, chat answer, unknown route → 404, against the running container.

**frontend-app** ([`src/frontend-app/tests/`](../../src/frontend-app/tests/))
- Unit: `api_client.py` (URLs, multipart upload and content types, timeouts, HTTP errors, `PALMPAL_API_URL`); the chat page renders; a question alone → answer with sources; a photo alone → top-1, confidence and top-5, without calling the RAG API; a photo with a question → identification, then an answer about that species; a photo with "what is this?" → identification only; follow-up questions carry the conversation and the identified species to the RAG API; the photo's thumbnail stays in the conversation; answers with no sources or no text; invalid image rejected before calling the API; no predictions; demo results flagged; vision or RAG backend down → friendly error; blank input; clear conversation; the light and dark colour themes (a full palette for each, readable text contrast, no colours hard-coded in `app.py`).
- Integration: the real page and `api_client` making real HTTP calls to a stand-in API: identify, chat, photo followed by a question, and a backend error.

**data-collector**: species discovery and ranking, CC-license filter, per-species cap, duplicate and broken photos, paging, manifest writing, command-line flags; integration: a full `collect.py --all` run against the stand-in iNaturalist server, plus an idempotent re-run.

**data-processor**: observation-grouped splits (no leakage, every file in exactly one split, correct fractions, deterministic per seed); image cleaning; `extend.py` (frozen photos never move, refuses to drop photos, val/test targets, `verify()` failure modes); Cloud Storage helpers; the pipeline step; integration: build dataset v1, add photos, build v2 from real image files, and check every guarantee.

**model-training**: data subsampling, transforms, layer unfreezing, the epoch loop's top-1/top-5, macro-F1, device choice, the benchmark table and plots, the Vertex pipeline and custom-job entrypoints; integration: real 2-epoch training runs, evaluation and its quality gate, and a **train/serve contract test** (a checkpoint written by `train.py` must load and predict in the API's `vision_adapter.py`).

**rag-service** (Musa): the RAG API routes, text and image retrieval helpers, and the semantic splitter; an integration test exercises the API-to-RAG chat flow.

**ml-workflow**: the compiled Vertex AI pipeline (four steps in order, evaluate scores the trained model on the preprocessed dataset, the quality-gate threshold reaches the evaluate step, only training requests a T4, each step runs the configured image); settings from environment variables; the W&B key read from `~/.netrc`; submitting a run and waiting for it (with the Vertex AI SDK replaced by a fake): a passing run writes where its model and scores are, a failed run (e.g. the quality gate) makes the command fail; the command line; the report-metrics step (with Cloud Storage replaced by a fake); integration: KFP loads the pipeline it compiled, `pipeline.py compile` works end to end, and the committed `palmpal_pipeline.yaml` matches the code.

Many tests are parametrized: one test function runs once per row of inputs, for example
the five `slugify` cases, four dataset sizes for every split guarantee, and the five ways
`extend.verify()` must fail.

## 5. Continuous integration and deployment (GitHub Actions)

The workflow runs on **every push and pull request, on every branch**, and can be started
by hand from the Actions tab. A newer push to the same branch cancels the older run (except
on `main`, where a run may be deploying).

```
lint (Flake8)
 ├─ api-service ─ build production image → unit → integration + coverage → system tests ─┐
 └─ tests (frontend-app | data-collector | data-processor | model-training | rag-service | ml-workflow) ─┤
        unit → integration + coverage                                                     │
                                                    push to main only: deploy to GKE ◀────┘
```

- **Lint** runs first; every other job waits for it.
- **api-service** builds the production Docker image once and tests that same image. A copy of the image with pytest added runs the unit and integration tests. For the system tests, the **unmodified production image** is started next to a stand-in RAG container on a private Docker network, with the tiny checkpoint mounted, and the system tests call it over HTTP.
- The other services run in parallel (a matrix job), each installed from its own lockfile.
- Each step runs only if the previous one passed: unit, then integration, then system.
- **Coverage**: every job prints a coverage report, fails below 70%, and adds a coverage table to the run's summary page. The API's HTML/XML coverage report is uploaded as a downloadable artifact.
- **Integration tests on every pull request**: the workflow runs on `pull_request`, so every PR runs every unit and integration test, plus the API's system tests against its container.
- Typical run time: about 2½ minutes for CI; a deploy adds the image builds and the rollout.

### Continuous deployment

After lint and every test job pass on a **push to `main`** (i.e. a merged pull request),
`ci.yml` calls [`deploy.yml`](../../.github/workflows/deploy.yml), which runs the same tooling
as a manual deploy from [`src/deployment`](../../src/deployment/README.md):

1. Log in to Google Cloud as the deployment service account (repository secret `GCP_DEPLOY_SA_KEY`).
2. Fetch the inputs that are not in git: the selected model checkpoint and the ChromaDB snapshot.
3. Pulumi `deploy_images` builds and pushes every image whose inputs changed (images are
   content-tagged, so unchanged services keep their tag and their running pods).
4. `scripts/deploy-k8s.sh` pins those images, applies the Kubernetes manifests to the GKE
   cluster, and waits for every rollout and the load balancer.

Deploys never run in parallel and are never cancelled halfway. Once `deploy.yml` is on `main`,
a deploy can also be started by hand (Actions → *Deploy to GKE* → *Run workflow*).

## 6. Running the tests manually

Prerequisites: [uv](https://docs.astral.sh/uv/) and, for the API system tests, Docker. All
commands start from the repository root.

**Any service (unit + integration, with coverage):**
```bash
cd src/<service>          # api-service | frontend-app | data-collector | data-processor | model-training | rag-service | ml-workflow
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
uvx flake8@7.3.0 src/api-service src/frontend-app src/data-collector src/data-processor src/model-training src/ml-workflow src/rag-service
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


## 10. What is not tested

Coverage measures lines. Every function with logic is covered; the lines that are not are
listed below, grouped by why. Generated from the coverage reports of all seven suites.

| Service | Module | Not covered | Why |
|---|---|---|---|
| `api-service` | — | nothing (100%) | |
| `frontend-app` | `app.py` | `validate_image`'s three rejections (over 5 MB, not JPEG/PNG, too many pixels); the fallback for an unexpected vision error (2 lines); two demo-mode warnings (live answer and replayed history) | Rare error paths (the general invalid-image path is tested); the demo warnings only show for mock responses |
| `data-collector` | `collect.py` | `download_species`: early `break` when a page has no photos; the `__main__` entry point | Entry point; the early-exit branch needs an empty iNaturalist page |
| `data-processor` | `process.py`, `extend.py`, `pipeline_preprocess.py` | `main()`'s cleanup of an old output folder; the `__main__` entry points | Entry points (the logic they call is tested) |
| `model-training` | `train.py` | the "W&B / scikit-learn not installed" fallbacks; one branch in `set_trainability`; the `__main__` entry point | Optional-dependency fallbacks; both packages are always installed |
| | `plot_benchmark.py` | `baseline_line` and the script's top-level plot calls | Plot styling only; the data behind the plots is tested |
| | `evaluate.py`, `pipeline_train.py`, `pipeline_evaluate.py`, `summarize_benchmark.py`, `vertex/package/trainer/task.py` | the `__main__` entry points | Entry points |
| `rag-service` | `cli.py` | the command-line parser (`argparse` setup, ~50 lines); the recursive-split branch of `chunk`; the `GCP_PROJECT` check; one error path in `generate_text_embeddings`; the "collection deleted" message in `load` | The CLI is run by hand to build the index; its functions are tested directly |
| | `cli-images.py` | the command-line parser | Same as above |
| | `semantic_splitter.py` | rare branches of `_calculate_breakpoint_threshold`, `_threshold_from_clusters` and `split_text` | Edge cases of the breakpoint search |
| `ml-workflow` | `pipeline.py` | the `__main__` entry point | Entry point (`main()` is tested) |

**Not covered by a coverage floor at all:** `src/deployment` (Pulumi programs and shell
scripts; exercised by every deploy and by `scripts/verify-kind.sh`). The container code that
the pipeline steps run is tested in `data-processor` and `model-training`. `src/mcp-service`
is an experimental MCP server and agent (not deployed and not in CI; its own tests run with
`uv run --extra test pytest` in that folder).

---

PalmPal — Milestone 5
