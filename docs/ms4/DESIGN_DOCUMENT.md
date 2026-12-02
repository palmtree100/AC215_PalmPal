
# PalmPal — Milestone 4 Design Document

## 1. System Overview

PalmPal is an AI-powered educational application
that enables users to identify palm tree species
from images and explore palm-related knowledge
through a Retrieval-Augmented Generation (RAG)
assistant.

The application separates the presentation layer,
API layer, machine learning components, and data
storage services.

## 2. Design Objectives

- Provide an intuitive user interface.
- Enable end-to-end model interaction.
- Separate frontend and backend responsibilities.
- Provide transparent prediction confidence.
- Display retrieved knowledge sources.
- Handle loading, empty, and error states.
- Support reproducible local execution using Docker.

## 3. UI Design and Wireframes

The current interface consists of four pages:

| Page | Purpose |
|---|---|
| Home | Introduce the application |
| Identify a Palm | Upload images and view predictions |
| Ask PalmPal | Ask questions and retrieve knowledge |
| Palm Library | Reserved for botanical information |

### 3.1 Current Chat Layout

```text
+-----------------------------------------------+
| PalmPal                                       |
+--------------+--------------------------------+
| Navigation   | Ask PalmPal                    |
|              |                                |
| Home         | User Question                  |
| Identify     |                                |
| Ask PalmPal  | Assistant Response             |
| Palm Library |                                |
|              | Retrieved Sources              |
| Clear Chat   |                                |
|              | [Enter your question...]       |
+--------------+--------------------------------+
```

### 3.2 Current Image Identification Layout

```text
+-----------------------------------------------+
| PalmPal                                       |
+--------------+--------------------------------+
| Navigation   | Identify a Palm Tree           |
|              |                                |
| Home         | [Upload Image]                 |
| Identify     |                                |
| Ask PalmPal  | Image Preview                  |
| Palm Library |                                |
|              | [Identify Palm]                |
|              |                                |
|              | Predicted Species              |
|              | Confidence Score               |
|              | Top-5 Predictions              |
+--------------+--------------------------------+
```

The original project proposal is available in
[MS1 Proposal](../ac215_ms1_proposal_palmpal_v2a.pdf).


### 3.3 Original MS1 Design

The original MS1 application mock-up proposed
three primary user interface components:

1. Capture Picture.
2. AI Assistant Bot.
3. Facilitating Panel.

![Original MS1 Application Mock-up](screenshots/ms1_original_mockup.png)

Source: [MS1 Project Proposal, Page 3](../ac215_ms1_proposal_palmpal_v2a.pdf).

### 3.4 Design Evolution: MS1 to MS4

| Original MS1 Design | MS4 Implementation | Status |
|---|---|---|
| Capture and upload images | Image upload and preview | Upload verified; camera capture not implemented |
| Palm species identification | Identify a Palm page | End-to-end inference verified |
| AI Assistant Bot | Interactive RAG chat | Implemented and tested |
| Facilitating Panel | Palm Library page | Placeholder |
| Species browsing and filtering | Dedicated library functionality | Not implemented |
| Web-based interface | Streamlit application | Implemented and tested |
| Docker-based development | Containerized frontend and backend | Implemented |

The MS4 interface retains the core objectives
of the original proposal while introducing
additional usability features:

- Dedicated Home page.
- Sidebar navigation.
- Prediction confidence visualization.
- Top-5 prediction display.
- Session-based chat history.
- Progressive typed responses.
- Retrieved document sources.
- Loading indicators.
- Empty and error states.

The original three-panel concept was adapted
into separate navigation pages to provide
a clearer separation of user tasks.

### 3.5 Original Preliminary Architecture

![Original MS1 Architecture](screenshots/ms1_original_architecture.png)

The original architecture proposed data collection,
preprocessing, vector storage, machine learning,
a web-based interface, a scalable backend,
and Docker-based deployment.

The current implementation refines this design
through dedicated Streamlit, FastAPI, PyTorch,
ChromaDB, and RAG service components.

This document focuses on frontend design,
API integration, and functional user flows.


## 4. Primary User Flows

### 4.1 Palm Identification

```mermaid
flowchart TD
    A[Open PalmPal] --> B[Select Identify a Palm]
    B --> C[Upload Image]
    C --> D{Valid Image?}
    D -->|No| E[Display Error]
    E --> C
    D -->|Yes| F[Preview Image]
    F --> G[Click Identify Palm]
    G --> H[Display Loading Indicator]
    H --> I[Call Vision API]
    I --> J{Successful Response?}
    J -->|Yes| K[Display Species and Confidence]
    J -->|No| L[Display Service Error]
```

### 4.2 RAG Chat

```mermaid
flowchart TD
    A[Open PalmPal] --> B[Select Ask PalmPal]
    B --> C[Enter Question]
    C --> D{Valid Question?}
    D -->|No| E[Display Warning]
    E --> C
    D -->|Yes| F[Display Loading Indicator]
    F --> G[Call Chat API]
    G --> H{Successful Response?}
    H -->|Yes| I[Display Typed Answer]
    I --> J[Display Retrieved Sources]
    J --> K[Save Message in Session State]
    K --> C
    H -->|No| L[Display Service Error]
    L --> C
```

## 5. Solution Architecture

```mermaid
flowchart TD
    U[User] --> UI[Presentation Layer]
    UI --> API[Application API Layer]
    API --> V[Image Classification]
    API --> R[Knowledge Retrieval and Generation]
    V --> M[Trained Vision Model]
    R --> DB[Vector Knowledge Base]
    R --> LLM[Generative AI]
```

The application provides two independent AI
capabilities through a shared API gateway.

The frontend does not directly access model weights,
vector databases, or cloud credentials.

## 6. Technical Architecture

```mermaid
flowchart TD
    U[User Browser]

    subgraph Docker Compose
        FE[Streamlit Frontend - 8501]
        API[FastAPI Gateway - 8000]
        V[PyTorch Vision Inference]
        RAG[FastAPI RAG Service]
        DB[(ChromaDB)]
        MODEL[(Local model.pt Checkpoint)]

        FE -->|HTTP| API
        API -->|Image Inference| V
        V --> MODEL
        API -->|HTTP Chat Request| RAG
        RAG <-->|Vector Search| DB
    end

    U <-->|Browser Interaction| FE
    RAG <-->|Cloud API| GCP[Google Cloud Gemini and Embeddings]
```

The frontend communicates with the API gateway
through the Docker network using:

    http://api-service:8000

The vision checkpoint is mounted from the local
models directory into the API container.

Google Cloud credentials are required by the
RAG service, not by the frontend.

### API Contract Summary

The frontend uses four endpoints on the API gateway
(`http://localhost:8000` locally). Full request/response
details and error codes are in the [API Contract](API_CONTRACT.md).

| Method | Endpoint | Request | Response |
|---|---|---|---|
| GET | `/health` | none | `{status, mode}` |
| POST | `/api/identify` | `multipart/form-data`, field `file` (JPG/PNG) | `{species, confidence, top5: [{species, confidence}], mock}` |
| POST | `/api/chat` | JSON `{question}` | `{answer, sources}` (forwarded from the RAG service) |
| GET | `/api/species` | none | `{species: [...], mock}` (static placeholder list) |

Errors: `400` invalid or empty image, `422` missing field,
`503` model or RAG service unavailable.

## 7. Data Flow Diagram

### 7.1 Vision Data Flow

```mermaid
flowchart TD
    A[Collected Palm Images]
    --> B[Data Processing]
    --> C[Model Training and Evaluation]
    --> D[Trained PyTorch Checkpoint]

    D --> E[Vision Inference]

    F[User Uploaded Image]
    --> G[Streamlit Frontend]
    --> H[FastAPI Gateway]
    --> I[Image Validation and Preprocessing]
    --> E

    E --> J[Class Predictions and Confidence]
    --> K[API JSON Response]
    --> L[Frontend Results]
```

### 7.2 RAG Data Flow

```mermaid
flowchart TD
    A[Palm Knowledge Documents]
    --> B[Text Processing and Chunking]
    --> C[Document Embeddings]
    --> D[(ChromaDB)]

    E[User Question]
    --> F[Streamlit Frontend]
    --> G[FastAPI Gateway]
    --> H[RAG Service]
    --> I[Query Embedding]

    I --> J[Similarity Search]
    D --> J

    J --> K[Retrieved Documents]
    J --> L[Retrieved Metadata]

    K --> M[Context Construction]
    M --> N[Gemini LLM]
    N --> O[Generated Answer]

    L --> P[Source Extraction]
    O --> Q[JSON Response]
    P --> Q

    Q --> R[FastAPI Gateway]
    R --> S[Typed Answer and Sources]
```

## 8. Runtime Sequence Diagrams

### 8.1 RAG Chat Sequence

```mermaid
sequenceDiagram
    actor U as User
    participant F as Streamlit
    participant A as FastAPI Gateway
    participant R as RAG Service
    participant C as ChromaDB
    participant G as Google Cloud AI

    U->>F: Submit question
    F->>F: Display loading indicator
    F->>A: POST /api/chat
    A->>R: Forward question
    R->>C: Check collection
    R->>G: Generate query embedding
    G-->>R: Query embedding
    R->>C: Retrieve similar documents
    C-->>R: Documents and metadata
    R->>G: Generate answer using context
    G-->>R: Generated answer
    R->>R: Extract and deduplicate sources
    R-->>A: Answer and sources
    A-->>F: JSON response
    F->>F: Render progressive typed answer
    F->>F: Save message in session state
    F-->>U: Display answer and sources
```

### 8.2 Image Identification Sequence

```mermaid
sequenceDiagram
    actor U as User
    participant F as Streamlit
    participant A as FastAPI Gateway
    participant V as Vision Adapter
    participant M as PyTorch Model

    U->>F: Upload palm image
    F->>F: Validate and preview image
    U->>F: Click Identify Palm
    F->>F: Display loading indicator
    F->>A: POST /api/identify
    A->>A: Validate uploaded file
    A->>V: Request prediction
    V->>V: Preprocess image
    V->>M: Run inference
    M-->>V: Prediction scores
    V-->>A: Ranked predictions
    A-->>F: JSON response
    F-->>U: Display species and confidence
```

## 9. Code Organization

```text
AC215_PalmPal/
|
+-- src/
|   +-- frontend-app/
|   |   +-- app.py
|   |   +-- api_client.py
|   |   +-- Dockerfile
|   |   +-- README.md
|   |
|   +-- api-service/
|   |   +-- backend.py
|   |   +-- vision_adapter.py
|   |
|   +-- rag-service/
|   |   +-- api.py
|   |   +-- cli.py
|   |
|   +-- data-collector/
|   +-- data-processor/
|   +-- model-training/
|   +-- ml-workflow/
|
+-- models/
+-- docs/
|   +-- ms3/
|   +-- ms4/
|
+-- docker-compose.yml
```

| Component | Responsibility |
|---|---|
| app.py | User interface and session state |
| api_client.py | HTTP requests |
| backend.py | API gateway and request handling |
| vision_adapter.py | Vision model inference |
| rag-service/api.py | RAG HTTP endpoints |
| rag-service/cli.py | Retrieval and answer generation |
| data-collector | Data collection |
| data-processor | Data preparation |
| model-training | Model training and evaluation |
| ml-workflow | ML workflow orchestration |

## 10. Design Decisions

| Decision | Rationale |
|---|---|
| Streamlit frontend | Rapid development of interactive ML interfaces |
| FastAPI gateway | Consistent HTTP interface for AI services |
| Separate API client | Decouples UI logic from HTTP communication |
| Docker Compose | Reproducible multi-service execution |
| ChromaDB | Embedding-based document retrieval |
| Session state | Preserves chat messages during the user session |
| Progressive rendering | Improves perceived responsiveness |
| Loading indicators | Provides feedback during long requests |
| Confidence scores | Communicates model prediction uncertainty |
| Source display | Provides visibility into retrieved documents |
| Metadata compatibility | Supports both source and book metadata keys |

## 11. Security and Configuration

- Cloud credentials are not stored in the frontend.
- API service URLs are configured through environment variables.
- Model artifacts are mounted into the API service.
- Image uploads are validated.
- User-facing error messages avoid exposing raw internal exceptions.

## 12. Implementation Status

The frontend and RAG integration have been
implemented and manually tested locally.

Verified functionality includes:

- Docker image build and container startup.
- Chat API communication.
- RAG answer generation.
- Session-based chat history.
- Progressive typed responses.
- Loading indicators.
- Retrieved source display.
- Clear conversation functionality.
- Image upload and preview.
- Invalid image handling.
- Empty state handling.
- Backend failure handling.
- Desktop responsiveness.

Additional verified features:

- Vision inference using the updated PyTorch checkpoint.
- Top-5 predictions and confidence score visualization.

All 18 manual functional test cases passed,
including both model-dependent vision tests.

Detailed results and screenshot evidence are
available in [Frontend Testing](FRONTEND_TESTING.md).

API specifications are available in
[API Contract](API_CONTRACT.md).


## 13. Known Limitations

- Progressive rendering is not true backend token streaming.
- Chat history is not included in subsequent LLM requests.
- Retrieved sources are document-level references.
- Retrieval relevance may vary across questions.
- The dedicated Palm Library remains under development.

---

PalmPal — Milestone 4
Harvard Applied Data Science
