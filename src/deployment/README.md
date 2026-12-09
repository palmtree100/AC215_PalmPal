# PalmPal deployment

The deployment tooling runs PalmPal's four services: the Streamlit frontend, the
FastAPI palm-identification API, the Gemini-backed RAG API, and ChromaDB. Existing
kind/GKE/VM resource names are retained where possible so updating the application
does not replace existing infrastructure.

## Requirements

- Docker, kubectl, kind, gcloud, and Pulumi (the deployment container bundles these tools).
- A Google Cloud project with Vertex AI enabled and `roles/aiplatform.user` for
  the runtime service account.
- The selected checkpoint at
  `models/v2/vertex_ft_efficientnet_b0_uf16_n400_v2/model.pt`.
- The Chroma snapshot under `src/rag-service/docker-volumes/chromadb`.
- For kind, `secrets/palmpal-sa.json` at the repository root with
  permission to use Vertex AI.

`scripts/prepare-model.sh` verifies the selected local checkpoint before building
the API image. The API image packages it, and the Chroma image packages the
persisted database snapshot, including `char-split-collection`. Kubernetes copies
that snapshot into its persistent volume when the snapshot version changes, so
restarting Chroma does not overwrite new data. PalmPal's
RAG API still needs Vertex AI credentials for query embeddings and Gemini answers;
deployment no longer chunks or embeds the source documents.

## Local kind

From `src/deployment`, start the bundled tool shell with `bash docker-shell.sh`.
Inside the shell, run:

```bash
./scripts/create-cluster-kind.sh
./scripts/deploy-kind.sh
```

The UI is at `http://localhost:8090`; the FastAPI endpoint is at
`http://localhost:8000`. A kind cluster created before the API port mapping was
added must be recreated once with `delete-cluster-kind.sh` and
`create-cluster-kind.sh`. `deploy-kind.sh` builds and loads the PalmPal images,
creates the local Vertex credential Secret, and deploys the preloaded Chroma
snapshot. Rebuild the Chroma image after changing the local snapshot.
`./scripts/verify-kind.sh` recreates the kind cluster and verifies the API, model
prediction, and (unless `SKIP_GEMINI=1`) RAG chat. `./scripts/load.sh 100 8`
sends palm-image prediction requests to exercise the model.

The local kind cluster and Kubernetes namespace are named `palmpal-app`. Existing
resources from earlier deployments are not renamed automatically.

## GKE and VM

Use the existing Pulumi stacks in `deploy_base`, `deploy_images`, `deploy_k8s`,
and `deploy_vm`. The GKE cluster's physical name is `palmpal-app-cluster`;
applying the change replaces the existing GKE cluster because its name cannot be
renamed in place. Run `bash scripts/prepare-model.sh` before building images; the
`deploy_images` Pulumi program also verifies the checkpoint automatically.
Then update the appropriate stacks. For GKE, run `scripts/deploy-k8s.sh` after
the cluster and images are ready. GKE uses Workload Identity; kind uses the local
key Secret; the VM uses its attached service account.

The VM startup script deploys the same four prebuilt images. For a VM that builds
images locally instead, run `src/deployment/vm/setup-vm.sh` from the repository;
it uses the local model and Chroma snapshot and the VM's attached service account
for Vertex AI access.
