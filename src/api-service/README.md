# API Service

FastAPI gateway for the app: exposes HTTP endpoints for data, RAG (vector search over ChromaDB), and model inference. Runs on port 8000 in `docker-compose-rag-n-ui.yml`.

Follow the standard service layout described in the [root README](../../README.md#service-layout).

Vision inference uses the PyTorch checkpoint at
`models/v2/vertex_ft_efficientnet_b0_uf16_n400_v2/model.pt` by default.
Set `MODEL_DIR` to another compatible checkpoint directory to override it.
The checkpoint supplies the architecture, class order, and preprocessing settings.
Local Compose mounts the repository's models directory; the Cloud Run Dockerfile
(`Dockerfile.cloud_run`) packages the selected checkpoint using the repository-root
build context. Rebuild and redeploy the API image after changing the checkpoint.
