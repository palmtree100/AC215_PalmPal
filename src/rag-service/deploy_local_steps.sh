# with vision model added:
# I added docker-compose-full-local.yaml at the repository root to build and run all four containers together. All four images built successfully. I haven’t started the stack because I don’t know your service-account key path; port 8080 is also already occupied, so the commands below use 18080 for the local RAG port.
# In Git Bash at the repository root, set your project and key path, then start the stack:

export GCP_PROJECT="palmpal-514210"
export SA_KEY="../../secrets/palmpal-514210-2ccb3012c3ad.json"
export GOOGLE_APPLICATION_CREDENTIALS_HOST="$(cygpath -w "$SA_KEY")"
export RAG_PORT=18080

docker compose -f docker-compose-full-local.yaml up --build -d

# -----
# To Open the UI at http://localhost:8501. To check status and logs:

docker compose -f docker-compose-full-local.yaml ps
docker compose -f docker-compose-full-local.yaml

# ------
# To Stop the stack with:

docker compose -f docker-compose-full-local.yaml down

# ------
# To Stop the stack with:

docker compose -f docker-compose-full-local.yaml down

# -------
# This uses your service-account key for Vertex AI; it doesn’t need gcloud auth application-default login.
# Keep the key outside the repo.
