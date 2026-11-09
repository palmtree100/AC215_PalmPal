
# PalmPal — Working API Documentation

## 1. Overview

PalmPal provides a REST API built with FastAPI.

The API serves as a gateway between the PalmPal frontend, the palm species identification model, and the Retrieval-Augmented Generation (RAG) service.

The API supports:
- Palm species identification from uploaded images
- Question answering through the RAG service
- Health checks
- Species information endpoints

Interactive API documentation is automatically generated using FastAPI Swagger UI.

Local Swagger UI:
http://localhost:8001/docs

Note: Port 8001 is used in the local testing environment. The default Docker Compose configuration exposes port 8000.

## 2. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Check API availability |
| POST | /api/identify | Identify palm species from an image |
| POST | /api/chat | Forward a question to the RAG service |
| GET | /api/species | Retrieve species information |

The /api/species endpoint currently uses mock data and is not evidence of live model inference.

## 3. Health Check

### Endpoint

GET /health

### Example Request

    curl -i http://localhost:8001/health

### Observed Response

HTTP 200 OK

    {
      "status": "ok",
      "mode": "vision-integration"
    }

The response also includes an X-Request-ID header.

This endpoint confirms that the API process responds to requests. It does not independently verify the availability of the Vision model or RAG service.

## 4. Palm Species Identification API

### Endpoint

POST /api/identify

### Request Format

Content-Type: multipart/form-data

Required field:
- file: JPG or PNG image

### Example Request

    curl -X POST \
      http://localhost:8001/api/identify \
      -F "file=@sample_palm.jpg"

Replace sample_palm.jpg with the path to an existing image.

### Response Structure

The Vision API returns the following fields:

| Field | Type | Description |
|---|---|---|
| species | string | Top predicted palm species |
| confidence | number | Confidence score for the top prediction |
| top5 | array | Up to five species predictions, sorted by confidence |
| mock | boolean | False for predictions returned by the real model |

### Illustrative Response

The following is an example of the expected JSON structure, not an observed model prediction.

    {
      "species": "Example Palm Species",
      "confidence": 0.92,
      "top5": [
        {
          "species": "Example Palm Species",
          "confidence": 0.92
        },
        {
          "species": "Alternative Palm Species",
          "confidence": 0.05
        }
      ],
      "mock": false
    }

### Error Handling

| Status | Description |
|---|---|
| 400 | Unsupported file type, empty file, or invalid image |
| 422 | Required file field is missing |
| 503 | Vision model files are unavailable |

The endpoint calls predict_palm() from vision_adapter.py.

The model processes the uploaded image and returns the highest-ranked species predictions.

Successful inference requires the trained model artifacts to be available in the configured model directory.

## 5. RAG Chat API

### Endpoint

POST /api/chat

### Request Format

Content-Type: application/json

Required field:
- question: string

### Example Request

```bash
curl -X POST \
  http://localhost:8001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the characteristics of the Spiny Date Palm?"}'
```

### Verified Integration Results

Date: November 9, 2026

The API successfully forwarded requests to the running RAG service and returned responses generated through the real integration.

**Test 1: Date Palm Watering**

- Question: How often should I water a date palm?
- HTTP Status: 200 OK
- Mock Mode: false
- Result: The RAG service returned a response based on the available information, without inventing a specific watering frequency.

**Test 2: Spiny Date Palm Characteristics**

- Question: What are the characteristics of the Spiny Date Palm?
- Mock Mode: false
- Result: The RAG service returned a detailed answer describing the palm's growth habit, height, stem, leaves, habitat, and environmental adaptations.

The observed responses contained the fields `answer`, `sources`, and `mock`.

Both responses returned an empty `sources` array. Source attribution remains a verification limitation.

### Error Handling

| Status | Description |
|---|---|
| 422 | Required question field is missing |
| 503 | RAG service unavailable |
| Upstream status | Error returned by the RAG service |

The backend uses a 60-second timeout when communicating with the RAG service.

## 8. Local API Verification

The API and its dependent services were successfully started using Docker Compose.

### Verified Services

| Service | Status | Local Port |
|---|---|---|
| api-service | Running | 8001 |
| rag-api | Running | Internal Docker network |
| chromadb | Running | 8006 |

### Verified API Functionality

- GET /health returned HTTP 200.
- Invalid POST /api/identify returned HTTP 422.
- Valid POST /api/identify returned HTTP 200 using real model inference (`mock: false`).
- POST /api/chat returned HTTP 200 using the real RAG integration (`mock: false`).
- Request logging captured HTTP status codes and latency.
- X-Request-ID appeared in API response headers.
- All three automated API tests passed.

### Vision Model Verification

A real palm image was submitted to `/api/identify`.

The endpoint successfully loaded the trained model and returned a species prediction with confidence scores and five ranked predictions.

The successful inference demonstrates model execution and API integration, but does not independently establish prediction accuracy.

### RAG Integration Verification

The RAG service successfully processed palm-related questions and returned generated answers.

The integration used the configured Google Cloud project and the restored ChromaDB collections.

Source attribution requires further investigation because the responses contained empty source arrays.

## 9. Current Verification Limitations

The following items remain unverified:

- Cloud deployment availability and public endpoint accessibility
- Google Cloud Logging ingestion
- Automated end-to-end integration tests
- RAG source attribution in API responses
- Vision model prediction accuracy

Local integration testing is complete for the successful Vision and RAG request paths tested above.

## 10. Remaining Verification Steps

1. Confirm the deployed API URL is reachable.
2. Verify application logs in Google Cloud Logging.
3. Investigate empty RAG source arrays.
4. Add automated end-to-end integration tests if required.
5. Capture deployment and API testing evidence for Milestone 3.