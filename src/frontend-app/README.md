# frontend-app

PalmPal's **Streamlit UI** — this service is **UI only**. It talks to the `api-service` gateway over
HTTP and holds no model or credentials itself.

## Flow
```
Streamlit UI (:8501)  ──PALMPAL_API_URL──▶  api-service (:8000)
                                              ├─ POST /api/identify → vision model (local)
                                              └─ POST /api/chat     → rag-api → ChromaDB + Gemini
```

## Files
- `app.py` — the Streamlit app (Home / Identify a Palm / Ask PalmPal / Palm Library).
- `api_client.py` — thin HTTP client (`identify_palm`, `ask_palmpal`, `get_species`).

## Config
- `PALMPAL_API_URL` (default `http://api-service:8000`) — set by compose so the UI can reach the gateway.

## Run (from the repo root)
```bash
docker compose up            # starts frontend-app + api-service + rag-api + chromadb
```
Open the UI at <http://localhost:8501> (gateway API docs: <http://localhost:8000/docs>).
Upload a palm photo under **Identify a Palm** (top-1 + top-5 shortlist), or ask a question under
**Ask PalmPal** (grounded RAG answer with sources).
