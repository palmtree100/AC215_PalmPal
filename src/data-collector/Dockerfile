# PalmPal data-collector — follows the course uv/entrypoint pattern.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

# uv for dependency management
RUN pip install --no-cache-dir uv

WORKDIR /app

# Install deps from the lockfile first (better layer caching)
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

# App code
COPY . .
RUN chmod +x docker-entrypoint.sh

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["--all"]
