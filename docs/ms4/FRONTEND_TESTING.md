
# PalmPal — Frontend Testing

## 1. Testing Objectives

The objectives of frontend testing are to verify:

- Successful application startup.
- Frontend and backend communication.
- End-to-end AI functionality.
- Correct rendering of API responses.
- User interaction and session state.
- Loading, empty, and error states.
- Desktop usability.

## 2. Testing Environment

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | FastAPI |
| Vision Model | PyTorch |
| RAG | ChromaDB and Gemini |
| Containerization | Docker Compose |
| Testing Environment | Local macOS |
| Frontend URL | http://localhost:8501 |

## 3. Testing Methods

### 3.1 Syntax Validation

Python syntax validation was performed using:

```bash
python -m py_compile src/frontend-app/app.py src/frontend-app/api_client.py
```

Result: Passed.

### 3.2 Container Build Testing

The frontend Docker image was rebuilt using:

```bash
docker compose up -d --build --no-deps frontend-app
```

Result: Successfully built and started.

### 3.3 Manual Integration Testing

Manual browser-based testing was performed to
validate communication between the Streamlit
frontend, FastAPI gateway, and RAG service.

## 4. Functional Test Cases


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


## 5. End-to-End RAG Testing

### Test Question 1

What are the characteristics of a date palm?

Observed behavior:

- The question was submitted through the frontend.
- The backend returned a generated answer.
- The answer was displayed progressively.
- Retrieved sources were displayed after the
  metadata compatibility fix.

### Test Question 2

How often should I water a date palm?

Observed behavior:

- The backend returned an answer indicating
  insufficient information in the retrieved context.
- Previous conversation messages remained visible.

## 6. Defect Identification and Resolution

### Defect ID: RAG-001

Issue:
Retrieved sources were missing from chat responses.

### Root Cause

ChromaDB metadata contained document identifiers
under the "book" key, while the RAG service expected
the "source" key.

Inspection confirmed that the collection contained
2,393 document chunks.

### Resolution

The source extraction logic in
src/rag-service/cli.py was updated:

```python
sources = [
    item.get("source") or item.get("book")
    for item in metadata[0]
    if item and (item.get("source") or item.get("book"))
]
```

### Retesting

The RAG service was rebuilt:

```bash
docker compose up -d --build --no-deps rag-api
```

The original question was submitted again.

Result: Retrieved document sources were
successfully displayed in the frontend.

No vector database reconstruction or embedding
regeneration was required.

## 7. Vision Integration Testing

The updated vision model requires the following
checkpoint:

models/v2/vertex_ft_efficientnet_b0_uf16_n400_v2/model.pt

The updated checkpoint was obtained from the shared
Google Drive and installed locally. The API container
was rebuilt successfully.

End-to-end vision inference was verified through Streamlit.
The model returned five predictions, with a top prediction
of Chrysalidocarpus lutescens at 33.8% confidence.
Both FT-13 and FT-14 passed.

This verifies functional integration, not classification accuracy.

## 8. Automated Testing and CI

This document covers frontend syntax validation,
container build testing, and manual integration
testing.

The frontend also has an automated test suite
(37 tests, 99% coverage) that runs in GitHub Actions
on every push: unit tests for `api_client.py`, page
tests that drive `app.py` with Streamlit's `AppTest`,
and an integration test against a stand-in API over
real HTTP. See [Testing](TESTING.md) for details and
for how to run them.


## 9. Screenshot Evidence

The following screenshots provide visual evidence
of the implemented frontend features and manual
functional testing.

### 9.1 Home Page

![Home Page](screenshots/home.png)

### 9.2 Chat Interface

![Chat Interface](screenshots/chat_interface.png)

### 9.3 Retrieved Sources

![Retrieved Sources](screenshots/retrieved_sources.png)

### 9.4 Loading State

![Loading State](screenshots/loading_state.png)

### 9.5 Image Upload and Preview

![Image Preview](screenshots/image_preview.png)

### 9.6 Empty State

![Empty State](screenshots/empty_state.png)

### 9.7 Invalid Image Handling

![Invalid Image](screenshots/invalid_image.png)

### 9.8 Backend Failure Handling

![Backend Error](screenshots/backend_error.png)

### 9.9 Desktop Responsiveness

The interface was tested at different browser widths.

![Responsive Layout 1](screenshots/responsive_layout-1.png)

![Responsive Layout 2](screenshots/responsive_layout-2.png)

### 9.10 Vision Prediction

Vision inference and confidence visualization were successfully tested.

![Vision Prediction](screenshots/vision_prediction.png)

## 10. Testing Limitations

- Retrieved sources are document-level references.
- Progressive rendering is not true backend streaming.

---

PalmPal — Milestone 4
Harvard Applied Data Science
