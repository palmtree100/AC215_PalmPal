# PalmPal deployment to Kubernetes

The deployment tooling runs PalmPal's four services: the Streamlit frontend, the
FastAPI palm-identification API, the Gemini-backed RAG API, and ChromaDB. Existing
kind/GKE/VM resource names are retained where possible so updating the application
does not replace existing infrastructure.

## Requirements

- Docker, kubectl, kind, gcloud, and Pulumi (the deployment container bundles these tools).
- A Google Cloud project with Agent AI platform enabled and `roles/aiplatform.user` for
  the runtime service account.
- The selected checkpoint listed in
  `selected_model/selected_model_name.txt` (currently
  `v2/vertex_ft_efficientnet_b0_uf16_n400_v2/model.pt`).
- The Chroma snapshot under `src/rag-service/docker-volumes/chromadb`.
- For kind, `secrets/palmpal-sa.json` at the repository root with
  permission to use Agent AI platform.

`scripts/prepare-model.sh` verifies the selected local checkpoint before building
the API image. The API image packages it, and the Chroma image packages the
persisted database snapshot, including `char-split-collection`. Kubernetes copies
that snapshot into its persistent volume when the snapshot version changes, so
restarting Chroma does not overwrite new data. PalmPal's
RAG API still needs Agent AI platform credentials for query embeddings and Gemini answers;
deployment no longer chunks or embeds the source documents.

## Kubernetes cluster structure

![img.png](screenshots/kubernetes_cluster.png)

PalmPal runs in the `palmpal-app` namespace. 
On GKE the cluster has 3 worker nodes (e2-standard-2 VMs; Google runs the control plane),
and 4 services run inside pods:

- **Frontend (`frontend-react`)** — serves the Streamlit UI (despite the name, it runs the Streamlit `frontend-app` image).
- **API (`api-service`)** — handles palm-image predictions and forwards chat requests.
- **RAG API (`rag-api`)** — retrieves context from Chroma and uses Agent AI platform for embeddings and Gemini responses.
- **Chroma (`vector-db`)** — retrieve palm information and
  support chat; Chroma stores its data on a persistent volume.

The frontend sends requests to the API. 
For image identification, the API calls the model checkpoint from api-service.
For chat, the API calls the RAG service, which retrieves context from Chroma and uses Agent AI platform for embeddings and Gemini
responses.

GKE runs the Kubernetes cluster in Google Cloud. On GKE, a Gateway sends `/api` traffic to the API and
other traffic to the frontend. The api-service scales from two to six replicas according to the load; the frontend has two,
while the RAG API and Chroma each have one. 

## Deploy on Local - Kubernetes in Docker (kind)

[`deploy_local_kind_steps.sh`](deploy_local_kind_steps.sh) is the command-by-command
walkthrough for deploying PalmPal to a local kind cluster. Follow the steps in
order from a Bash shell at the repository root. Docker Desktop must be running;
the deployment container uses the laptop's Docker socket to create the kind node
containers and build images. The required model, Chroma snapshot, and
`secrets/palmpal-sa.json` must also be present as described in
[Requirements](#requirements).

### Start the deployment shell

Enter the deployment directory and start the bundled environment:

```bash
cd src/deployment
./docker-shell.sh
```

The container bundles the deployment tools and mounts the repository, the local
Docker socket, and the credentials directory. The scripts below run inside this
container; Docker and kind still create resources on the laptop. Confirm the
tools are available:

```bash
kind version
kubectl version --client
```

### Create the kind cluster

Create the cluster and inspect its nodes:

```bash
./scripts/create-cluster-kind.sh
kubectl get nodes
```

The script creates a three-node cluster named `palmpal-app` (one control plane
and two workers), installs metrics-server for the pod CPU metrics used by the
autoscaler, and configures kubectl to use the cluster's context and the
`palmpal-app` namespace. Each kind node is a Docker container. The cluster
creation step is separate from application deployment so you can inspect the
cluster before building and starting PalmPal.

### Build and deploy PalmPal

Run the deployment script after the cluster is ready:

```bash
./scripts/deploy-kind.sh
```

This checks for the Agent AI platform key, verifies the selected model checkpoint,
builds the API, RAG API, Chroma, and frontend images, and loads them into the
kind nodes. It then creates the local credential Secret and Google Cloud
settings, applies PalmPal's Kubernetes resources, and waits for Chroma and the
application deployments to become ready. The Chroma image includes the local
database snapshot; rebuild it after changing that snapshot.

Check the pods and other resources:

```bash
kubectl get pods -o wide
kubectl get deployments,statefulsets,jobs,services,hpa
```

Open the UI at `http://localhost:8090` and attach a palm photo to identify it
and ask PalmPal questions about it. The API endpoint is at `http://localhost:8000`.
`./scripts/verify-kind.sh` can be used for an end-to-end verification; it
recreates the kind cluster and checks the API, model prediction, and (unless
`SKIP_GEMINI=1`) RAG chat. To exercise palm-image prediction under load, run
`./scripts/load.sh 100 8`.

### Delete the local cluster

When you no longer need the local deployment, run:

```bash
./scripts/delete-cluster-kind.sh
```

This deletes the kind cluster's Docker containers and all data stored in the
cluster, including its persistent Chroma data. It does not delete Google Cloud
resources. A cluster created before the API port mapping was added must be
deleted and recreated with `delete-cluster-kind.sh` and
`create-cluster-kind.sh`.

The local kind cluster and Kubernetes namespace are named `palmpal-app`. Existing
resources from earlier deployments are not renamed automatically.

## Deploy on GKE using Pulumi

[`deploy_gke_steps.sh`](deploy_gke_steps.sh) is the step-by-step GKE checklist.
Use it as a guide and run the relevant commands in order; do not blindly run the
whole file, because it includes optional VM and cleanup commands as well as GKE
deployment steps.

### Start the deployment shell

Before deploying, satisfy the [requirements](#requirements), configure Google
Cloud authentication and a Pulumi backend, and ensure the project has the
required GKE, Artifact Registry, networking, and Agent AI platform access. From the
repository root, enter the deployment directory and start the bundled tools:

```bash
cd src/deployment
./docker-shell.sh
```

### Provision shared resources and images

In the container, create/update the shared infrastructure and build/push the
images. These stacks are reused by the GKE deployment:

```bash
cd /app/deploy_base
pulumi stack select dev --create
pulumi up --stack dev -y

cd /app/deploy_images
pulumi stack select dev --create
pulumi up --stack dev -y
```

The base stack manages shared resources such as the static IP, image repository,
and chat storage. The images stack builds and publishes the application images;
image tags are derived from their source files. The image deployment verifies
the selected model checkpoint.

### Create the cluster and deploy PalmPal

Create/update the GKE cluster, then deploy PalmPal's Kubernetes resources:

```bash
cd /app/deploy_k8s
pulumi stack select dev --create
pulumi up --stack dev -y

cd /app
./scripts/deploy-k8s.sh
```

The cluster uses Workload Identity for Agent AI platform access; no service-account key
is mounted in the GKE pods. The deployment script applies the generated
project-specific overlay, pins the images from `deploy_images`, and configures a
Gateway with the shared static IP. The cluster currently uses the physical name
`palmpal-app-cluster`; changing that name replaces the GKE cluster. Provisioning
can take several minutes, and the external load balancer may need additional time
after deployment before it responds. The script prints the app URL when the
Gateway is programmed.

### Observe PalmPal GKE cluster on console 
PalmPal cluster running on GKE:
![img_4.png](screenshots/gke_palmpal_cluster_on_console.png)

PalmPal services running on GKE:
![img_5.png](screenshots/gke_palmpal_services_on_console.png)

### Inspect and test the deployment

To inspect workloads (the namespace is `palmpal-app`) or optionally send
prediction load:

```bash
kubectl -n palmpal-app get pods,hpa -w
./scripts/load.sh 1000 8 http://<the-app-address>
```

Replace `<the-app-address>` with the Gateway IP printed by `deploy-k8s.sh`,
for example `http://136.68.199.252` (keep `http://`, no trailing slash).

### Delete GKE resources

When finished, remove the Kubernetes workloads and GKE cluster through the
provided teardown script. It removes the namespace first so Google Cloud can
release the Gateway load balancer and static IP cleanly:

```bash
cd /app
./scripts/destroy-k8s.sh
```

Only if you also intend to remove the shared infrastructure, destroy the image
stack and then the base stack:

```bash
cd /app/deploy_images
pulumi destroy --stack dev -y

cd /app/deploy_base
pulumi destroy --stack dev -y
```

Destroying the base stack also removes shared resources, including chat storage
and the static IP. The checklist's VM commands are optional and commented out;
its local kind cleanup is unrelated to GKE. Avoid the broad `docker system prune`
command unless you have checked what local Docker resources it would remove.

## Autoscaling
On GKE, the api-service deployment uses a HorizontalPodAutoscaler to scale from 2 to 6 replicas based on CPU usage. 
The frontend deployment has 2 replicas, while the RAG API and Chroma deployments each have 1 replica. The autoscaler monitors CPU usage and adjusts the number of replicas accordingly. You can view the current status of the autoscaler with:
```bash
kubectl -n palmpal-app get hpa -w
```
If the cpu usage exceeds the target threshold (70%), it will trigger the autoscaler to increase the number of replicas, and if it falls below the target threshold (70%), it will decrease the number of replicas. This ensures that the application can handle varying loads efficiently.

We tested the autoscaling by sending a load of 1000 requests, identifying palm species in the pictures, to the API endpoint in about 2 minutes. The autoscaler responded by increasing the number of replicas to handle the load, and then scaled back down when the load decreased. 
```bash
./scripts/load.sh 1000 8 http://136.68.199.252
```
We can observe the autoscaler in action by running the following command:
```bash
kubectl -n palmpal-app get hpa -w
```
![img_2.png](screenshots/auto_scaling_pods.png)

We can also monitor the number of replicas for the api-service deployment from gcp console service event log: 

![img_1.png](screenshots/auto_scaling_event.png)


## VM

### Deploy PalmPal on the VM

The VM startup script deploys the same four prebuilt images. For a VM that builds
images locally instead, run `src/deployment/vm/setup-vm.sh` from the repository;
it uses the local model and Chroma snapshot and the VM's attached service account
for Agent AI platform access.
