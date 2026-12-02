
# PalmPal — API Contract

## 1. Overview

The PalmPal FastAPI gateway provides a unified HTTP
interface between the Streamlit frontend and the
underlying AI services.

The frontend communicates with the gateway using
the Python Requests library.

## 2. Base URLs

| Environment | Base URL |
|---|---|
| Docker internal network | http://api-service:8000 |
| Local host (`docker compose up`) | http://localhost:8000 |
| Interactive API documentation | http://localhost:8000/docs |
| OpenAPI specification | http://localhost:8000/openapi.json |

With `docker-compose-full-local.yaml` the API is published on
http://localhost:8005 instead (`BACKEND_PORT`).

## 3. Endpoint Summary

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Gateway health status |
| POST | /api/identify | Palm image classification |
| POST | /api/chat | RAG-based question answering |
| GET | /api/species | Available palm species |

## 4. Health Check

### Endpoint

GET /health

### Request

No request body is required.

### Example Response

HTTP 200 OK

```json
{
  "status": "ok",
  "mode": "vision-integration"
}
```

This endpoint confirms gateway availability.
It does not guarantee that all downstream services
or model artifacts are available.

## 5. Palm Image Identification

### Endpoint

POST /api/identify

### Content Type

multipart/form-data

### Request Parameters

| Field | Type | Required | Description |
|---|---|---|---|
| file | Binary file | Yes | JPG, JPEG, or PNG image |

### Example Request

```bash
curl -X POST http://localhost:8000/api/identify \
  -F "file=@palm.jpg"
```

### Example Response

A held-out test photo of *Washingtonia robusta*, classified by the deployed
checkpoint (`vertex_ft_efficientnet_b0_uf16_n400_v2`; confidences rounded):

```json
{
  "species": "washingtonia_robusta",
  "confidence": 0.84,
  "top5": [
    {"species": "washingtonia_robusta", "confidence": 0.84},
    {"species": "livistona_chinensis", "confidence": 0.06},
    {"species": "sabal_palmetto", "confidence": 0.06},
    {"species": "chamaerops_humilis", "confidence": 0.01},
    {"species": "sabal_minor", "confidence": 0.01}
  ],
  "mock": false
}
```

`species` and `confidence` repeat the top-1 entry of `top5`.

### Response Fields Used by the Frontend

| Field | Type | Description |
|---|---|---|
| species | String | Top-1 species identifier |
| confidence | Float | Top-1 softmax probability (0–1) |
| top5 | Array | Up to 5 `{species, confidence}` predictions, highest first |
| mock | Boolean | `true` only for demonstration results |

The frontend displays the first ranked prediction
as the primary result and visualizes the returned
confidence scores.

### Error Responses

| Status | Description |
|---|---|
| 400 | Invalid or empty image |
| 422 | Missing required request field |
| 503 | Required model artifact unavailable |

### Frontend Timeout

60 seconds.

## 6. RAG Chat

### Endpoint

POST /api/chat

### Content Type

application/json

### Request Schema

| Field | Type | Required |
|---|---|---|
| question | String | Yes |

### Example Request

```json
{
  "question": "What are the characteristics of a date palm?"
}
```

### Example cURL Request

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the characteristics of a date palm?"}'
```

### Illustrative Response

```json
{
  "answer": "The Spiny Date Palm has green leaves and can grow up to five meters.",
  "sources": [
    "Phoenix_loureiroi___Spiny_Date_Palm___Hong_Kong_identification"
  ],
  "mock": false
}
```

### Response Schema

| Field | Type | Description |
|---|---|---|
| answer | String | Generated response |
| sources | Array of strings | Retrieved document identifiers |
| mock | Boolean | Whether the response is simulated |

### Processing Flow

1. Receive the user's question.
2. Validate and forward the question to the RAG service.
3. Generate a query embedding.
4. Retrieve similar documents from ChromaDB.
5. Construct the LLM prompt using retrieved context.
6. Generate an answer using Gemini.
7. Extract and deduplicate document sources.
8. Return the JSON response to the frontend.
9. Display the answer progressively with its sources.

### Error Responses

| Status | Description |
|---|---|
| 400 | Empty or invalid question |
| 422 | Missing or invalid request field |
| 503 | RAG service unavailable |

### Timeouts

| Communication Layer | Timeout |
|---|---|
| Frontend to API gateway | 90 seconds |
| API gateway to RAG service | 60 seconds |

### Streaming Behavior

The backend returns a complete JSON response.

The frontend uses a Python generator and
Streamlit's write_stream function to progressively
render the received answer.

This is simulated typed rendering, not true
server-side token streaming.

## 7. Palm Species

### Endpoint

GET /api/species

### Request

No request body is required.

### Current Implementation

The endpoint returns a predefined list of palm
species and a mock flag.

It is not currently used by the dedicated Palm
Library page.

### Frontend Client Timeout

10 seconds.

## 8. Error Handling

FastAPI provides HTTP status codes to communicate
request failures.

The frontend uses response.raise_for_status()
to detect unsuccessful HTTP responses.

User-facing messages are displayed instead of raw
internal exceptions.

Example:

```json
{
  "detail": "RAG service is currently unavailable."
}
```

### Verified Failure Scenario

The API gateway was temporarily stopped during
manual integration testing.

When a chat request was submitted, the frontend
displayed the following user-friendly message:

"PalmPal is currently unavailable. Please try again later."

The frontend remained operational without
exposing internal exception details.

Test result: Passed.

![Backend Failure Handling](screenshots/backend_error.png)


## 9. Request Monitoring

The API gateway includes request logging middleware.

Request identifiers and execution duration support
debugging and request traceability.

The X-Request-ID response header allows requests
to be associated with corresponding backend logs.

## 10. API Design Decisions

| Decision | Rationale |
|---|---|
| REST API | Standard communication between services |
| JSON responses | Structured and interoperable data |
| Multipart upload | Supports binary image transfer |
| Pydantic validation | Validates incoming request structures |
| HTTP status codes | Standard error communication |
| Environment variables | Flexible service configuration |
| Separate HTTP client | Separates UI and communication logic |
| Request timeouts | Prevents indefinite waiting |
| Request identifiers | Supports debugging and monitoring |

## 11. Validation Status

| Endpoint | Status |
|---|---|
| POST /api/chat | Manually verified through the frontend |
| POST /api/identify | End-to-end inference verified through the frontend |
| GET /health | Verified by automated system tests against the running API container |
| GET /api/species | Verified by automated system tests against the running API container |

## 12. References

- ../../src/api-service/backend.py
- ../../src/api-service/vision_adapter.py
- ../../src/frontend-app/api_client.py
- ../../src/rag-service/api.py
- ../../src/rag-service/cli.py

The FastAPI OpenAPI specification provides
additional request schema documentation.

---

PalmPal — Milestone 4
Harvard Applied Data Science
