# rag-service

PalmPal's **RAG** pipeline — a grounded palm-knowledge chatbot. Reference text about palm species is
chunked, embedded with **Gemini embeddings on Vertex AI**, stored in **ChromaDB**, and retrieved at
query time so answers are grounded in the corpus instead of free-associated.

This directory backs **two** services in the top-level `docker-compose.yml` (one image, two commands):

| Service | What it does | How it runs |
|---|---|---|
| `rag-cli` | batch indexer (`cli.py`): chunk → embed → load ChromaDB (+ query/chat from the CLI) | under the `pipeline` profile — via `run-pipeline.sh` or `docker compose run --rm rag-cli …` |
| `rag-api` | FastAPI (`api.py`) exposing `POST /api/chat` → `cli.chat_a` (retrieve + generate) | started by `docker compose up`; internal port 8001; the `api-service` gateway proxies chat to it |

## Files
- `cli.py` — index + query/chat CLI (`--chunk --embed --load --query --chat --chatting`).
- `api.py` — the `rag-api` FastAPI wrapper around `cli.chat_a`.
- `semantic_splitter.py` — semantic chunking helper.
- `cli-images.py` — optional/experimental image-RAG CLI (not wired into the app).
- `inputs_palm_info/`, `inputs_palm_info_univ/` — source corpus (`.txt`, committed).
- `outputs_palm_info*/` — generated chunks/embeddings (gitignored).

## Config (constants in `cli.py`; must match the gateway in `api-service`)
- Embedding `gemini-embedding-001` (256-dim); generation `gemini-3.1-flash-lite`; Vertex AI `location="global"`.
- Collection `char-split-collection`.
- ChromaDB = the shared `chromadb` service, reachable as `llm-rag-chromadb` via a compose network
  alias, port 8000, data persisted in the `chroma_data` volume at `/data`.

## Credentials
Needs a GCP project with **billing** + the **Vertex AI API** enabled, and the service account granted
**`roles/aiplatform.user`**. The key lives in the repo's gitignored `secrets/` dir; compose mounts it
read-only and passes `GCP_PROJECT` (from `.env`'s `GCP_PROJECT_ID`) + `GOOGLE_APPLICATION_CREDENTIALS`.

## Run (from the repo root)
```bash
# index the corpus (needs GCP creds + a running chromadb):
docker compose run --rm rag-cli python cli.py --chunk --embed --load --chunk_type char-split

# serve the chat API (also started by `docker compose up`):
docker compose up -d rag-api         # gateway reaches it at http://rag-api:8001/api/chat
```
`run-pipeline.sh` runs the indexing step automatically when a GCP key is present.
