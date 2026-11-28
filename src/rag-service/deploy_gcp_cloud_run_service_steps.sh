# -------------------------------------------- deploy to gcp cloud run service ------------------------------------------

# This deploys one Cloud Run service named "palmpal" with four containers:
# ChromaDB, the RAG API, the API gateway, and the Streamlit frontend. Only Streamlit
# receives external requests. The other containers communicate over localhost.

# If "palmpal" already exists, this updates it with a new revision. Other
# Cloud Run services with different names are not removed.

# Run these commands from Git Bash or terminal windows at the repository root.

# --- 1. Set deployment variables and authenticate: ---

export PROJECT_ID="palmpal-514210"
export REGION="us-central1"
export REPOSITORY="palmpal"
export REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}"
export TAG="$(date -u +%Y%m%d-%H%M%S)"

# gcloud auth login
# gcloud config set project "$PROJECT_ID"

# --- 2. Enable required APIs, create the Artifact Registry repository if needed,
# and configure Docker authentication: ---

gcloud services enable \
  run.googleapis.com \
  artifactregistry.googleapis.com \
  aiplatform.googleapis.com \
  --project="$PROJECT_ID"

if ! gcloud artifacts repositories describe "$REPOSITORY" \
  --location="$REGION" --project="$PROJECT_ID" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPOSITORY" \
    --repository-format=docker \
    --location="$REGION" \
    --project="$PROJECT_ID"
fi

gcloud auth configure-docker "${REGION}-docker.pkg.dev"

# --- 3. Grant Vertex AI access to the Cloud Run runtime identity: ---

PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_SERVICE_ACCOUNT="palmpal-sa-runtime@palmpal-514210.iam.gserviceaccount.com"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${RUNTIME_SERVICE_ACCOUNT}" \
  --role=roles/aiplatform.user

# If using a
# custom runtime service account, set spec.template.spec.serviceAccountName in
# cloudrun-full-stack.yaml to that account and use it in the command above.
# Do not put a service-account key in any image.

# --- 4. Build and push all four uniquely tagged images: ---

docker build -f src/rag-service/Dockerfile.api \
  -t "${REGISTRY}/rag-api:${TAG}" src/rag-service
docker build -f src/rag-service/Dockerfile.chroma \
  -t "${REGISTRY}/chromadb:${TAG}" src/rag-service
# docker build -f src/api-service/Dockerfile \
#  -t "${REGISTRY}/api-service:${TAG}" src/api-service
docker build -f src/api-service/Dockerfile.cloud_run \
  -t "${REGISTRY}/api-service:${TAG}" .
docker build -f src/frontend-app/Dockerfile \
  -t "${REGISTRY}/frontend-app:${TAG}" src/frontend-app

docker push "${REGISTRY}/rag-api:${TAG}"
docker push "${REGISTRY}/chromadb:${TAG}"
docker push "${REGISTRY}/api-service:${TAG}"
docker push "${REGISTRY}/frontend-app:${TAG}"

# The API image uses the repository-root context and includes the selected v2 model.
# The ChromaDB image includes the current src/rag-service/docker-volumes/chromadb snapshot.

# --- 5. Render a deploy manifest with the new image tags: ---

sed \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/rag-api:latest|${REGISTRY}/rag-api:${TAG}|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/chromadb:latest|${REGISTRY}/chromadb:${TAG}|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/api-service:latest|${REGISTRY}/api-service:${TAG}|g" \
  -e "s|REGION-docker.pkg.dev/PROJECT_ID/REPOSITORY/frontend-app:latest|${REGISTRY}/frontend-app:${TAG}|g" \
  -e "s|value: PROJECT_ID|value: ${PROJECT_ID}|g" \
  src/rag-service/cloudrun-full-stack.yaml \
  > src/rag-service/cloudrun-full-stack.deploy.yaml

# --- 6. Deploy the service and retrieve its URL: ---

gcloud run services replace src/rag-service/cloudrun-full-stack.deploy.yaml \
  --region="$REGION" \
  --project="$PROJECT_ID"

gcloud run services describe palmpal \
  --region="$REGION" \
  --project="$PROJECT_ID" \
  --format='value(status.url)'

# --- 7. Optional: make the Streamlit UI publicly accessible. Skip this to keep
# Cloud Run IAM authentication enabled: ---

#gcloud run services add-iam-policy-binding palmpal \
#  --region="$REGION" \
#  --project="$PROJECT_ID" \
#  --member=allUsers \
#  --role=roles/run.invoker

# ChromaDB's data in Cloud Run is a snapshot; writes to its ephemeral container
# storage are not durable. Other existing Cloud Run services are not deleted by
# this deployment.
