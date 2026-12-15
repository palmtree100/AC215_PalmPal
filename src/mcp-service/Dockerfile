FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY palmpal_mcp_server.py ./

CMD ["uv", "run", "--no-sync", "python", "palmpal_mcp_server.py"]
