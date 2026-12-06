# RAG service image. Models are not inside: the container calls Ollama on the host
# (no GPU in Docker on macOS) and Qdrant in its own container / pod.
#
# Multi-stage: the "build" stage installs the pinned dependencies into a virtualenv; the
# final stage copies only that venv + the code onto a fresh slim base.

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore \
    PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
# (long timeout + retries: a slow network timed out a 7 MB wheel at the default 15 s)
RUN python -m venv /opt/venv
# requirements.lock = pyproject.toml dependencies with every version pinned (pip-compile).
COPY requirements.lock .
RUN /opt/venv/bin/pip install --no-deps -r requirements.lock
# EXTRAS=rerank adds the cross-encoder reranker (fastembed, ~100 MB, not in the lock file).
ARG EXTRAS=""
RUN if [ "$EXTRAS" = "rerank" ]; then /opt/venv/bin/pip install fastembed; fi


FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH
# Debian security fixes released after the base image was built (trivy found OpenSSL and
# zstd fixes missing even in the newest python:3.12-slim). Rebuild regularly to pick up more.
# Fixed numeric UID/GID: Kubernetes runAsNonRoot can verify a number, not a name.
RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY app ./app
# model_cache holds the reranker download (a volume); the only path the app writes to.
RUN mkdir model_cache && chown 10001:10001 model_cache
USER 10001

EXPOSE 8001
# Exec form: uvicorn is PID 1 and receives SIGTERM directly -> graceful shutdown.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
