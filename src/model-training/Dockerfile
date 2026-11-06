# PalmPal model-training — follows the course uv/entrypoint pattern.
# NOTE: CPU-only in the container. For real benchmark runs use a GPU host — locally
# PyTorch uses the Apple-Silicon GPU (MPS) automatically, or Vertex AI training in MS3.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

COPY . .
RUN chmod +x docker-entrypoint.sh

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD []
