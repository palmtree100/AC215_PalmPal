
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

Streamlit UI → FastAPI → Mock Responses

The current backend provides placeholder responses.
The real Vision and RAG models are not yet connected.

## Run with Docker

Requirements:
- Docker Desktop
- Docker Compose

From the `palmpal-ui` directory:

```bash
docker compose up --build
```

Open:
- Streamlit UI: http://localhost:8501
- FastAPI docs: http://localhost:8000/docs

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

The mock backend in `mock_backend.py` should eventually
be replaced or extended to call the team's real Vision
and RAG pipelines while preserving the API contracts.

No real model predictions or RAG-generated answers
are currently provided by this module.
