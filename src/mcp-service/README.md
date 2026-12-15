# PalmPal MCP Service

The MCP server exposes two tools:

- `identify(image_base64, mime_type)` sends a JPEG or PNG to PalmPal's `/api/identify`.
- `chat(question)` sends a palm-tree question to `/api/chat`.

The server uses stdio transport, so no MCP port needs to be published. `docker-shell.sh` runs the agent on the host and starts the MCP server container on demand.

## Build and run the full app with the agent

From this directory, set the OpenAI key and GCP project, then run `docker-shell.sh` with a question or image. It builds the MCP image and the PalmPal API, RAG API, Chroma, and frontend images from `docker-compose-full-local.yaml`, starts the app containers, and launches the agent.

```bash
export OPENAI_API_KEY="your-key"
export GCP_PROJECT="your-gcp-project"
bash ./docker-shell.sh "How should I care for a majesty palm?"
```

By default, the script mounts `../../secrets/palmpal-sa.json` into the RAG container and publishes the API on host port `8805`. Override the credentials path with `GOOGLE_APPLICATION_CREDENTIALS_HOST` if needed.

Identify a local picture instead:

```bash
bash ./docker-shell.sh --image "/path/to/palm.jpg"
```

The agent needs Docker, `uv`, `curl`, an OpenAI API key, a GCP project, and a readable Google service-account JSON file. The MCP container forwards requests; PalmPal's API performs inference and RAG chat.

To run `palmpal_agent.py` inside Docker, with the MCP server as its stdio child process in the same container, use:

```bash
bash ./docker-shell-agent.sh "How should I care for a majesty palm?"
bash ./docker-shell-agent.sh --image "/path/to/palm.jpg"
```

This builds the agent image, starts the PalmPal app stack, then runs the agent container on the app's Docker network. Set `OPENAI_API_KEY` and `GCP_PROJECT` as above; the same credentials file and API port settings apply.

Run unit tests from this directory with:

```powershell
uv run --extra test pytest
```
