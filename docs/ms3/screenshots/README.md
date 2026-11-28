# MS3 evidence screenshots

| File | Shows |
|---|---|
| `vertex_custom_job.png` | Agent Platform (Vertex AI) → Training → Custom jobs: a training job **Succeeded** |
| `vertex_custom_job_wandb.png` | The W&B run that job produced (loss / accuracy / macro-F1 curves) |
| `pipeline_graph.png` | Agent Platform → Pipelines → `vertex-pipeline-efficientnet-b0-n400-v2`: all 4 steps green |
| `pipeline_metrics.png` | The pipeline's **report-metrics** output (test top-1 / top-5 / macro-F1) |
| `wandb_benchmark.png` | W&B project `palmpal`, group `v2-dataset` — the benchmark runs side by side |
| `deployed_app_identify.png` | The deployed app on Cloud Run (`palmpal-wfabokkqhq-uc.a.run.app`) identifying an uploaded palm |
| `deployed_app_chat.png` | The deployed app answering a question through the RAG chatbot ("Ask PalmPal") |
| `cloud_run_metrics.png` | Cloud Run → `palmpal` → Observability: request count and latency (monitoring) |
| `deployed_curl.png` | `curl -i https://palmpal-wfabokkqhq-uc.a.run.app/_stcore/health` → `HTTP/2 200`, body `ok`: the deployed Cloud Run service answering a request (Streamlit's health check — the only public container; the identify/chat screenshots above show real predictions through it) |
