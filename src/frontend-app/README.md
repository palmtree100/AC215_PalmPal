
# PalmPal Frontend

## 1. Overview

PalmPal's Streamlit frontend provides an interactive
interface for identifying palm trees and exploring
palm-related knowledge through a RAG-powered assistant.

The frontend communicates with the FastAPI gateway
over HTTP. It does not store model weights or cloud
credentials.

## 2. Features

### Palm Identification
- JPG, JPEG, and PNG image upload.
- Uploaded image preview.
- Top-1 species prediction.
- Top-5 classification results.
- Confidence scores and progress bars.
- Invalid image handling.
- Loading indicators and error messages.

### RAG Chat
- Interactive chat interface.
- Session-based conversation history; follow-up questions
  carry the identified species and recent messages.
- Retrieved document sources.
- Clear conversation functionality.
- Loading indicators.
- Empty and error states.

### User Interface
- Consistent PalmPal visual identity, light and dark themes.
- One chat page: attach a photo, ask a question, or both.
- Sidebar with tips and a Clear Conversation button.
- Wide desktop layout.

## 3. Architecture

```text
User Browser
     |
     v
Streamlit Frontend (:8501)
     |
     | HTTP Requests
     v
FastAPI Gateway (:8000)
     |
     +-- POST /api/identify
     |       |
     |       v
     |   PyTorch Vision Model
     |
     +-- POST /api/chat
             |
             v
         RAG Service
             |
             +-- ChromaDB
             +-- Gemini LLM
```

The frontend is separated from the backend and
machine learning components. All inference requests
are handled through the API gateway.

## 4. Project Structure

| File | Responsibility |
|---|---|
| app.py | UI, navigation, session state and result rendering |
| api_client.py | HTTP communication with the API gateway |
| Dockerfile | Frontend container configuration |
| pyproject.toml | Python dependencies |
| uv.lock | Locked dependency versions |
| README.md | Frontend documentation |

## 5. Technologies

- Python 3.11–3.12
- Streamlit
- Pillow
- Requests
- Docker
- Docker Compose
- uv

## 6. Configuration

The frontend uses the PALMPAL_API_URL environment
variable to locate the FastAPI gateway.

Within Docker Compose:

```text
PALMPAL_API_URL=http://api-service:8000
```

When running outside Docker, the HTTP client defaults
to http://localhost:8000.

The configured URL must match the running API service.

## 7. Running the Application

From the repository root, after completing the model,
credentials and data setup described in the project
documentation:

```bash
docker compose up --build
```

To rebuild only the frontend:

```bash
docker compose up -d --build --no-deps frontend-app
```

### Local URLs

| Service | URL |
|---|---|
| Frontend | http://localhost:8501 |
| API documentation | http://localhost:8000/docs |

With `docker-compose-full-local.yaml` the API is published on
http://localhost:8005 instead.

## 8. API Integration

| Endpoint | Method | Purpose |
|---|---|---|
| /api/identify | POST | Palm image classification |
| /api/chat | POST | RAG-based question answering |
| /api/species | GET | Available palm species |

The API client uses the following request timeouts:

- Image identification: 60 seconds.
- RAG chat: 90 seconds.
- Species retrieval: 10 seconds.

## 9. Error and Loading States

The frontend provides user-friendly feedback for:

- Invalid or missing images.
- Empty questions.
- Missing predictions.
- Unavailable backend services.
- Missing retrieved sources.
- Long-running inference requests.

Loading indicators are displayed while waiting for
API responses.

## 10. Testing

### Automated Tests

46 automated tests (96% coverage) run in GitHub Actions on every push:
unit tests for `api_client.py`, page tests that drive `app.py` with
Streamlit's `AppTest`, and an integration test against a stand-in API
over real HTTP. To run them locally:

```bash
cd src/frontend-app
uv sync --extra test
uv run --extra test python -m pytest --cov
```

See [docs/ms4/TESTING.md](../../docs/ms4/TESTING.md) for the full testing strategy.

### Syntax Validation

```bash
python -m py_compile src/frontend-app/app.py src/frontend-app/api_client.py
```

### Manual Functional Testing

| ID | Test Case | Expected Result | Status |
|---|---|---|---|
| FT-01 | Python syntax | No syntax errors | Passed |
| FT-02 | Docker build | Frontend image builds successfully | Passed |
| FT-03 | Application startup | UI loads in browser | Passed |
| FT-04 | Chat submission | Question reaches backend | Passed |
| FT-05 | RAG integration | Generated answer is returned | Passed |
| FT-06 | Chat history | Previous messages remain visible | Passed |
| FT-07 | Typed response | Answer appears progressively | Passed |
| FT-08 | Loading state | Spinner appears during API request | Passed |
| FT-09 | Retrieved sources | Document sources are displayed | Passed |
| FT-10 | Clear conversation | Chat history is removed | Passed |
| FT-11 | Image upload | Valid image is accepted | Passed |
| FT-12 | Image preview | Uploaded image is displayed | Passed |
| FT-13 | Vision inference | Species predictions are returned | Passed |
| FT-14 | Confidence scores | Prediction scores are displayed | Passed |
| FT-15 | Invalid image | User-friendly error is displayed | Passed |
| FT-16 | Empty state | Appropriate guidance is displayed | Passed |
| FT-17 | Backend failure | User-friendly error is displayed | Passed |
| FT-18 | Desktop responsiveness | Layout remains usable | Passed |

### Test Summary

- Total test cases: 18
- Passed: 18
- Failed: 0
- Pending: 0
- Manual test pass rate: 100%

All 18 manual functional test cases passed, including
vision inference and confidence score visualization.

This completion rate represents functional test
cases, not automated code coverage.

Vision inference was successfully verified using the updated PyTorch checkpoint.

[Vision prediction screenshot](../../docs/ms4/screenshots/vision_prediction.png)

### Additional Test Observations

- Clear conversation successfully removed chat history.
- Valid images were uploaded and previewed.
- A corrupted JPG file triggered the expected
  invalid image message.
- Removing the uploaded image displayed guidance.
- Stopping the API gateway triggered a user-friendly
  service unavailable message.
- The interface remained usable at different
  desktop browser widths.


## 11. Source Retrieval Fix

During integration testing, retrieved sources were
missing from RAG responses.

Inspection of ChromaDB metadata revealed that document
identifiers were stored under the "book" key, while
the RAG service expected the "source" key.

The extraction logic in src/rag-service/cli.py was
updated to support both metadata keys.

This resolved the missing source display without
rebuilding the vector database or regenerating
embeddings.

## 12. Known Limitations

- Typed responses are simulated at the frontend
  after receiving the complete API response.
  True backend token streaming is not implemented.
- Conversation history is session-based and is not
  passed to the LLM as conversational context.
- Retrieved sources represent retrieved documents,
  not necessarily sentence-level citations.
- The dedicated Palm Library is under development.

## 13. Future Improvements

- True token streaming.
- Context-aware multi-turn conversations.
- Improved retrieval relevance.
- Expanded botanical library.
- Browser-level end-to-end tests (e.g. Playwright).

---

PalmPal — Harvard Applied Data Science Project
