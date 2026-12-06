# One image, two roles: `api` (default command) and `ui` (streamlit) - see docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/app \
    PAPILOT_HOME=/app

# Run as an unprivileged user: the service parses downloaded documents.
RUN useradd --create-home --uid 1000 app

# The `sqlite3` command-line shell, so an administrator inside the container can inspect
# the account database the usual way:  sqlite3 storage/auth.sqlite3
RUN apt-get update \
    && apt-get install -y --no-install-recommends sqlite3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

# Dependencies first, so editing source code does not invalidate this layer.
COPY pyproject.toml README.md ./
COPY src/papilot/__init__.py src/papilot/__init__.py
RUN pip install .

COPY src ./src
RUN pip install --no-deps .

COPY scripts ./scripts
COPY ui ./ui
COPY docker ./docker
COPY tests/e2e_data ./tests/e2e_data
COPY data/domains ./data/domains
COPY data/logs ./data/logs

RUN mkdir -p storage/certs models && chown -R app:app /app /home/app
USER app

# Bake the ~80 MB ONNX embedding model into the image: first start needs no download.
RUN python -c "from papilot.embeddings import get_embeddings; get_embeddings().embed_query('warm-up')"

EXPOSE 8000 8501
# start-period: the first start downloads the model and indexes documents (15-30 min);
# failed checks during that time do not mark the container "unhealthy".
HEALTHCHECK --interval=30s --timeout=5s --start-period=40m --retries=5 \
    CMD python -c "import httpx,ssl,sys; c=ssl.create_default_context(cafile='/app/storage/certs/ca.pem'); sys.exit(httpx.get('https://localhost:8000/health',verify=c).status_code != 200)"

CMD ["python", "docker/entrypoint.py"]
