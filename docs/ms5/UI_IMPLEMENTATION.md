# Milestone 5 — UI Implementation

## 1. Overview

The MS5 frontend extends the MS4 implementation by combining
palm species identification and RAG-based question answering
into a unified conversational interface.

## 2. Streamlit vs React

Streamlit was retained for MS5 following the successful
deployment of the application on Google Kubernetes Engine (GKE).

| Criteria | Streamlit | React |
|---|---|---|
| Kubernetes compatibility | Supported | Supported |
| Development effort | Low | Higher migration effort |
| Existing code reuse | High | Limited |
| Session management | Built-in | Requires implementation |
| Frontend memory overhead | Potentially higher | Typically lower for static clients |

The initial Kubernetes deployment revealed memory concerns.
However, migrating to React would require rebuilding and
retesting the frontend without confirmed evidence that
Streamlit is the primary system bottleneck.

The decision was therefore to retain Streamlit, introduce
memory-conscious improvements, and evaluate scalability
during Kubernetes testing.

## 3. Unified Chat Interface

The application now supports:

- Text questions through the RAG API.
- Image uploads through the Vision API.
- Combined image and text submissions.
- Species identification with confidence scores.
- Persistent compressed image previews.
- Retrieved document sources.
- Conversation history and follow-up questions.
- Clear conversation functionality.
- Loading indicators and user-friendly error messages.

## 4. Request Routing

| User Input | Processing |
|---|---|
| Text only | RAG API |
| Image only | Vision API |
| Image with a recognized identification request | Vision API |
| Image with an additional question | Vision API followed by RAG |
| Follow-up question | Context-aware RAG |

The existing API endpoints and request contracts remain unchanged.

## 5. Context-Aware RAG

Unlike MS4, conversation history is no longer used solely
for display purposes.

The frontend constructs contextual queries using recent
conversation messages or the tentatively identified palm species.

These queries are sent through the existing chat endpoint
and used by the RAG service for retrieval and answer generation.

Predicted species are treated as tentative rather than
verified facts.

## 6. Memory-Conscious Improvements

- Conversation history is limited to 20 messages.
- Context processing uses up to six recent messages.
- Uploaded images are limited to 5 MB.
- Image dimensions are validated.
- Stored image previews are compressed JPEG thumbnails.
- Thumbnail dimensions are limited to 320 x 320 pixels.
- Original image bytes are not retained in chat history.
- Unnecessary RAG requests are avoided for recognized
  identification-only prompts.

These measures are intended to reduce memory consumption.
Their actual impact on Kubernetes resource usage has not
yet been benchmarked.

## 7. Automated Testing

Testing tools:

- Pytest
- Pytest-cov
- Streamlit AppTest
- Mock API fixtures
- Local HTTP integration test server

### Test Results

| Metric | Result |
|---|---:|
| Total automated tests | 38 |
| Passed | 38 |
| Failed | 0 |
| Test pass rate | 100% |
| API client line coverage | 100% |
| Frontend application line coverage | 96% |
| Combined frontend line coverage | 96.20% |
| Execution time | 6.49 seconds |

All frontend tests passed in the local Docker environment.

The reported coverage applies to the frontend application
and API client, not the entire PalmPal system.

### Coverage Gaps

Seven executable statements remain uncovered in app.py.

These include selected rendering branches, image validation
limits, and alternative error-handling paths.

No executable statements remain uncovered in api_client.py.

### Running Tests

From the frontend service directory in an environment
with uv installed:

    uv sync --frozen --extra test
    uv run --extra test pytest --cov=. --cov-report=term-missing -q

## 8. Manual Functional Validation

The following behaviors were validated through the browser:

- Unified chat interface.
- Text-based RAG interaction.
- Image upload and species identification.
- Prediction confidence display.
- Persistent image thumbnail.
- Identification-only request routing.
- Conversation history.
- Species-aware follow-up questions.
- Handling of insufficient retrieved evidence.

## 9. Current Limitations

- Conversation history is session-based and is not shared
  across Kubernetes replicas.
- Conversation history may be lost when a session or pod
  is restarted.
- Identification-only routing uses predefined phrases.
- Species context may require refinement when users
  change conversation topics.
- RAG answer quality depends on the retrieved documents.
- Model predictions may be incorrect.
- Kubernetes memory consumption and multi-user scalability
  require further measurement.

## 10. Future Improvements

- External session storage for multi-replica deployments.
- More advanced conversational query rewriting.
- Improved intent detection.
- Memory and latency benchmarking under concurrent load.
- React migration if performance measurements justify it.

## 11. Implementation Summary

The MS5 UI delivers a unified, context-aware conversational
experience while preserving the existing backend architecture.

All 38 automated frontend tests passed, achieving 96.20%
combined frontend line coverage.

## 12. Screenshot Evidence

![Unified Chat Interface](screenshots/unified_chat.png)
