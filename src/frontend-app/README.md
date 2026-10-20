
# PalmPal UI

PalmPal's user interface is built with Streamlit and connects
to a FastAPI backend over HTTP.

## Features

- Palm tree image upload
- Palm identification interface
- RAG chatbot interface
- Palm species library
- Separate API client for backend integration

## Architecture

Streamlit UI → PalmPal backend → PalmPal RAG API → ChromaDB + Gemini

The backend forwards chat requests to the RAG API on `llm-rag-network`.
GCP credentials and project configuration are owned by the RAG service.

## Run with Docker

Requirements:
- Docker Desktop
- Docker Compose

From the `palmpal-ui` directory:

```bash
docker compose up --build
```

Start the RAG service first from `palmpal-rag` with
`docker compose up -d rag-api`; its Compose project creates the shared
`llm-rag-network`.

Open:
- Streamlit UI: http://localhost:8501
- PalmPal API docs: http://localhost:8005/docs
- RAG API docs: http://localhost:8001/docs

Stop the services:

```bash
docker compose down
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Backend health check |
| GET | /api/species | List supported palm species |
| POST | /api/identify | Accept palm image uploads |
| POST | /api/chat | Accept botanical questions |

## Integration Plan

The UI uses `api_client.py` to communicate with the backend.

Chat responses come from the PalmPal RAG service; palm identification remains
dependent on the trained model and its configured model files.
