# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# uv is used for reproducible, lockfile-driven installs.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

# Dependency layer: only manifests, so app changes do not bust the cache.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Application layer.
COPY app ./app
COPY config ./config
COPY scripts ./scripts

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 gateway && chown -R gateway:gateway /app
USER gateway

ENV PATH="/app/.venv/bin:$PATH" \
    GATEWAY_ENVIRONMENT=production \
    GATEWAY_TENANTS_FILE=/app/config/tenants.yaml

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3).status == 200 else 1)"

# One worker per container; scale horizontally with replicas.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--proxy-headers", "--no-access-log"]
