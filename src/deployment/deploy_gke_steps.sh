# You are at the root of the repo, in AC215_PalmPal.
# Docker desktop must be running, and you must have a working kubectl and kind on your laptop.

# go to the deployment folder, which has the scripts and Dockerfile for the deployment container
cd src/deployment

# Build and run the container:
# The container mounts the repo and your laptop's Docker socket, so it can build images and run containers on your laptop.
./docker-shell.sh

# Now inside the docker container and run everything below
# Create the shared pieces
# deploy_base holds what outlives a VM or a cluster: a static IP for GKE, an Artifact Registry repository for our images, and a bucket for the chats.
cd /app/deploy_base && pulumi stack select dev --create && pulumi up --stack dev -y

# Build and push the images
# deploy_images builds the three production images for linux/amd64 and pushes them to Artifact Registry.
cd /app/deploy_images && pulumi stack select dev --create && pulumi up --stack dev -y
# Each image's tag is a hash of its files, so an image is only rebuilt, and pods only replaced, when its code changes.

## Create the VM ## comment out since we are going to deploy onto GKE
#cd /app/deploy_vm && pulumi stack select dev --create && pulumi up --stack dev -y
## Pulumi finishes in about a minute, before the VM does: the VM still has to install Docker, pull the images and load the books, about 2 minutes more. Watch it, until you see Cheese App containers started:
#gcloud compute instances get-serial-port-output cheese-app-vm --zone us-central1-a | grep startup-script
## Then open the address Pulumi printed:
#pulumi stack output app_url
#
## Delete the VM
#cd /app/deploy_vm && pulumi destroy --stack dev -y

# Deploy onto Kubernetes on GKE
# The YAML from the laptop cluster, on a GKE cluster. Run everything in the deployment container,
# after deploy_base and deploy_images from the previous tutorial.
# The PalmPal App on GKE: the Gateway, frontend-streamlit, api-service, vector-db, with Cloud Storage and Gemini on Vertex AI

# Create the cluster
# deploy_k8s creates a network, a GKE cluster with three e2-standard-2 nodes, and Workload Identity, which lets the API's pods act as gcp-service with no key file. About 11 minutes:
cd /app/deploy_k8s && pulumi stack select dev --create && pulumi up --stack dev -y

# Deploy the app
cd /app && ./scripts/deploy-k8s.sh
# It applies k8s/gke: everything in k8s/base, plus a Gateway, which makes Google's load balancer. It also pins the images deploy_images pushed and fills in your project.

# Try it, better in another two shell windows
# kubectl -n cheese-app get pods,hpa -w
kubectl -n cheese-app get pods -w
kubectl -n cheese-app get hpa -w

# Intensive test
./scripts/load.sh 1000 8 http://<the app address>

# Delete the cluster after you are done
# Delete the workloads first, so that Google removes the load balancer, then the cluster. About 15 minutes: 6 for the workloads and the load balancer, 9 for the cluster:
cd /app && ./scripts/destroy-k8s.sh

# Cleanup
# On the laptop inside the container:
cd /app && ./scripts/delete-cluster-kind.sh

# On Google Cloud, delete what costs money first, then the shared pieces. Destroying deploy_images only forgets the images; they go with the repository:
# inside the container
cd /app && ./scripts/destroy-k8s.sh
cd /app/deploy_vm && pulumi destroy --stack dev -y
cd /app/deploy_images && pulumi destroy --stack dev -y
cd /app/deploy_base && pulumi destroy --stack dev -y

# The next command removes images and containers you are not using, across all your projects, so check the list it shows you first:
docker system prune
