# PalmPal

PalmPal is organized into modules for palm-tree knowledge, image identification,
and user-facing features. The module boundaries are provisional and may evolve.

```mermaid
flowchart TD
    PalmPal --> RAG["PalmPal RAG<br/>Retrieval and grounded answers"]
    PalmPal --> Vision["PalmPal Vision<br/>Palm image identification"]
    PalmPal --> UI["PalmPal UI<br/>User-facing interface"]
    PalmPal --> Extra["PalmPal Extra<br/>Additional capabilities"]
```

### Module folder layout

```text
PalmPal/
└── src/
    ├── rag-service/
    ├── api-service/
    └── frontend-app/
```

## PalmPal RAG

PalmPal RAG uses Retrieval-Augmented Generation (RAG) to answer questions
about palm trees. It has two command-line workflows:

- **Text RAG** reads palm reference documents, splits them into chunks, embeds
  the chunks, stores them in ChromaDB, and uses retrieved text to answer
  questions.
- **Image RAG (optional / under consideration)** has basic image embedding
  implemented. The team will decide in a later phase whether to proceed with
  the workflow, which can search for relevant palm photos and send retrieved
  images to the LLM as visual context.

## Requirements and credentials

- Docker with Docker Compose
- A Google Cloud project with Vertex AI enabled and permission to use the
  Gemini embedding and generative models
- A service-account key at `../secrets/llm-service-account.json`, relative to
  this directory

The Docker Compose CLI service mounts the sibling `secrets` directory at
`/secrets` and this project directory at `/app`. Before starting the container,
edit `docker-shell.sh` and set `GCP_PROJECT` to your Google Cloud project ID.
Keep `GOOGLE_APPLICATION_CREDENTIALS` set to
`/secrets/llm-service-account.json` and `IMAGE_NAME` set to `llm-rag-cli`.

## Start the services and CLI shell

From the `src/rag-service` directory, start Docker Desktop and run the shell script
from Git Bash or WSL:

```bash
bash docker-shell.sh
```

The script runs:

```bash
docker compose run --rm --build $IMAGE_NAME
```

With `IMAGE_NAME=llm-rag-cli`, Compose builds and starts the CLI container and
starts its `chromadb` dependency. The command opens a shell inside the CLI
container. Run the `python` commands in the steps below from that shell.
ChromaDB is available at `llm-rag-chromadb:8000`; its data is persisted in
`docker-volumes/chromadb`.

To run the RAG chat API for the PalmPal UI, set the RAG credentials in the
same Git Bash/WSL shell, then start the service:

```bash
export GCP_PROJECT="your-google-cloud-project"
export GOOGLE_APPLICATION_CREDENTIALS="/secrets/llm-service-account.json"
docker compose up -d rag-api
```

The API is available at `http://localhost:8001/api/chat` and accepts a JSON
body containing a `question`. The UI backend can reach it at
`http://rag-api:8001/api/chat` on the shared `llm-rag-network`.

## Deploy the minimal complete PalmPal stack to Cloud Run

For the current UI/backend setup, `cloudrun-full-stack.yaml` runs all four
containers in one Cloud Run service: ChromaDB, the RAG API, the PalmPal
backend, and Streamlit. The containers communicate over `127.0.0.1`; only
Streamlit is exposed to Cloud Run ingress. They scale and deploy together.

The deployment steps are also available in
[`src/rag-service/deploy_gcp_cloud_run_service_steps.sh`](src/rag-service/deploy_gcp_cloud_run_service_steps.sh).

From the repository root in a terminal window, set your project and region, enable the
required APIs, create an Artifact Registry repository once, and authenticate
Docker:

```bash
PROJECT_ID="palmpal-514210"
REGION="us-central1"
REPOSITORY="palmpal"
REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}"

gcloud services enable run.googleapis.com artifactregistry.googleapis.com aiplatform.googleapis.com \
  --project="$PROJECT_ID"
gcloud artifacts repositories create "$REPOSITORY" \
  --repository-format=docker \
  --location="$REGION" \
  --project="$PROJECT_ID"
gcloud auth configure-docker "${REGION}-docker.pkg.dev"
```

Build and push the four images:

```bash
docker build -f src/rag-service/Dockerfile.api \
  -t "${REGISTRY}/rag-api:latest" src/rag-service
docker build -f src/rag-service/Dockerfile.chroma \
  -t "${REGISTRY}/chromadb:latest" src/rag-service
docker build -f src/api-service/Dockerfile \
  -t "${REGISTRY}/api-service:latest" src/api-service
docker build -f src/frontend-app/Dockerfile \
  -t "${REGISTRY}/frontend-app:latest" src/frontend-app

docker push "${REGISTRY}/rag-api:latest"
docker push "${REGISTRY}/chromadb:latest"
docker push "${REGISTRY}/api-service:latest"
docker push "${REGISTRY}/frontend-app:latest"
```

In `src/rag-service/cloudrun-full-stack.yaml`, replace each image placeholder with
its full Artifact Registry image URI and replace `PROJECT_ID` with your
project ID. Grant the default Cloud Run runtime service account
`roles/aiplatform.user` (use your configured runtime service account instead
if you have one), then deploy from the repository root:

```bash
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_SERVICE_ACCOUNT="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${RUNTIME_SERVICE_ACCOUNT}" \
  --role=roles/aiplatform.user

gcloud run services replace src/rag-service/cloudrun-full-stack.yaml \
  --region="$REGION" \
  --project="$PROJECT_ID"
```

To make the Streamlit UI publicly accessible, grant the service's ingress
permission to all users (omit this if it should remain IAM-authenticated):

```bash
gcloud run services add-iam-policy-binding palmpal \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --member=allUsers \
  --role=roles/run.invoker
```

The `api-service` image serves vision inference and proxies chat requests to
`rag-api`. Its model files must be available at the configured `MODEL_DIR`
inside the container; the current Dockerfile only copies files from
`src/api-service`.

To redeploy the API service without rebuilding the other images, from the
repository root run. Ensure any changed model files are included in its build
context first:

```bash
TAG="$(date -u +%Y%m%d-%H%M%S)"
docker build -f src/api-service/Dockerfile \
  -t "${REGISTRY}/api-service:${TAG}" src/api-service
docker push "${REGISTRY}/api-service:${TAG}"

sed \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/rag-api:latest|${REGISTRY}/rag-api:latest|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/chromadb:latest|${REGISTRY}/chromadb:latest|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/api-service:latest|${REGISTRY}/api-service:${TAG}|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/frontend-app:latest|${REGISTRY}/frontend-app:latest|g" \
  -e "s|PROJECT_ID|${PROJECT_ID}|g" \
  src/rag-service/cloudrun-full-stack.yaml \
  > src/rag-service/cloudrun-full-stack.deploy.yaml
gcloud run services replace src/rag-service/cloudrun-full-stack.deploy.yaml \
  --region="$REGION" \
  --project="$PROJECT_ID"
```

## Text RAG flow

The text pipeline uses `inputs_palm_info` as its source and writes intermediate
files to `outputs_palm_info`.

### 1. Chunk the palm reference documents

Choose a splitting method. Character splitting is the default; recursive and
semantic splitting are also available.

```bash
python cli.py --chunk --chunk_type char-split
```

This creates JSONL chunk files in `outputs_palm_info`.

### 2. Generate text embeddings

```bash
python cli.py --embed --chunk_type char-split
```

The CLI embeds each chunk and saves the results in `outputs_palm_info`.

### 3. Load embeddings into ChromaDB

```bash
python cli.py --load --chunk_type char-split
```

The vectors and their document metadata are stored in the
`char-split-collection` collection. Use the same `--chunk_type` value for
chunking, embedding, loading, and querying.

### 4. Query the text collection

Run a vector search to inspect the most relevant chunks:

```bash
python cli.py --query --chunk_type char-split
```

### 5. Ask a single sample question

```bash
python cli.py --chat --chunk_type char-split
```

### 6. Chat interactively

Ask questions until entering `exit`:

```bash
python cli.py --chatting --chunk_type char-split
```

### 7. End-to-end process, and chat interactively
E2E process, and ask questions until entering `exit`:

```bash
python cli.py --e2e --chunk_type char-split
```

## Image RAG flow

The image pipeline uses JPEG or PNG photos in `inputs_palm_images`. The
`cli-images.py --chunk` action currently only reports that chunking is manual;
the manifest must be prepared before embedding.

### 1. Create or update the image manifest

Create `inputs_palm_images/chunks-images.jsonl` with one JSON object per line.
Each record needs an image path inside the container and a label:

```json
{"image": "/app/inputs_palm_images/Adonidia_merrillii___Manila_Palm_1.jpg", "label": "Adonidia_merrillii___Manila_Palm"}
```

Add one line for each photo. The path must point to a file mounted in the CLI
container.

### 2. Embed the images

```bash
python cli-images.py --embed
```

The CLI reads the manifest and writes image embeddings to
`outputs_palm_images/embeddings-images.jsonl`.

> **Embedding model note:** `cli-images.py` currently sets
> `EMBEDDING_MODEL` to `gemini-embedding-001`, which is a text embedding model.
> Image embedding requires a multimodal embedding model; configure an
> image-capable model, such as `gemini-embedding-2`, before running this step.

### 3. Load image embeddings into ChromaDB

```bash
python cli-images.py --load
```

The image vectors are stored in the `images-collection` collection.

### 4. Search images or chat about them

Use a natural-language description for image search:

```bash
python cli-images.py --query --prompt "Show images of the Moriche palm"
```

Ask the LLM to answer using retrieved photos:

```bash
python cli-images.py --chat --prompt "What can you identify in these palm photos?"
```

For repeated questions, start an interactive session and enter `exit` to stop:

```bash
python cli-images.py --chatting
```

## Inspect and stop

List a sample of stored image records:

```bash
python cli-images.py --get
```

When finished, leave the CLI container:

```bash
exit
```

Then, from the host terminal in the `src/rag-service` directory, stop the Compose
services:

```bash
docker compose down
```

## PalmPal Vision

Placeholder: module description and workflow to be added.

## PalmPal UI

Placeholder: module description and workflow to be added.

## PalmPal Extra

Placeholder: module description and workflow to be added.

> **Note:** Modules may be merged or changed in later phases.
