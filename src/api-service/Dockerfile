# PalmPal api-service — app gateway (vision inference + chat proxy to rag-api). uv pattern.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# uv for dependency management
RUN pip install --no-cache-dir uv

WORKDIR /app

# Install deps from the lockfile first (better layer caching)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

# App code (backend.py, vision_adapter.py, mock_backend.py)
COPY . .

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "8000"]
