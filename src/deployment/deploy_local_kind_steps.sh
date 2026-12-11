# You are at the root of the repo, in AC215_PalmPal.
# Docker desktop must be running, and you must have a working kubectl and kind on your laptop.

# go to the deployment folder, which has the scripts and Dockerfile for the deployment container
cd src/deployment

# Build and run the container:
# The container mounts the repo and your laptop's Docker socket, so it can build images and run containers on your laptop.
./docker-shell.sh

# Check the tools:
kind version
kubectl version --client

# kind runs a Kubernetes cluster as three containers on your laptop: one control plane and two workers.
# Everything in this local kind deployment runs inside the deployment container.
# The PalmPal App on kind: the browser, frontend-streamlit, api-service(vision model), rag-api, vector-db, chat-storage
# and the load-vector-db Job in the cluster, and Gemini on Vertex AI

# Create the cluster
# Create it, with metrics-server, which measures each pod's CPU for the autoscaler.
./scripts/create-cluster-kind.sh

# See the nodes. Each one is a Docker container:
kubectl get nodes

# Deploy the PalmPal App to the cluster. It builds the images, copies them into the nodes and starts everything.
./scripts/deploy-kind.sh

# Open http://localhost:8090 and try the three chat modes: Chat with Ask PalmPal, Identify with a photo, and Browse books.

# See what is running:
kubectl get pods -o wide
kubectl get deployments,statefulsets,jobs,services,hpa
# Two frontend-streamlit pods and two api-service pods, spread over the two workers
# vector-db-0, Chroma, with its own disk

# Delete the cluster when you are done and don't need it anymore. It deletes the three containers and all their data.
# ./scripts/delete-cluster-kind.sh