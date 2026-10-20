# PalmPal frontend-app (Streamlit UI only) — follows the course uv pattern.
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

# App code
COPY . .

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0"]
