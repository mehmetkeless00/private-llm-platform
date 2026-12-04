# RAG service image. Models are not inside: the container calls Ollama on the host
# (no GPU in Docker on macOS) and Qdrant in its own container (docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Dependencies first, in their own layer: code changes then rebuild in seconds.
# They are read from pyproject.toml so the list lives in one place.
# EXTRAS=rerank adds the cross-encoder reranker (fastembed, ~100 MB more).
ARG EXTRAS=""
COPY pyproject.toml .
# (One-line python, no heredoc: the classic builder without BuildKit does not support it.)
RUN python -c "import os, tomllib; \
p = tomllib.load(open('pyproject.toml', 'rb'))['project']; \
extras = [e for e in os.environ.get('EXTRAS', '').split(',') if e]; \
deps = p['dependencies'] + [d for e in extras for d in p['optional-dependencies'][e]]; \
print('\n'.join(deps))" > requirements.txt
RUN pip install -r requirements.txt

COPY app ./app

# Run as a normal user, not root. model_cache holds the reranker download (a volume).
RUN useradd --create-home --uid 1000 rag && mkdir model_cache && chown rag model_cache
USER rag

EXPOSE 8001
# Exec form: uvicorn is PID 1 and gets SIGTERM directly -> clean shutdown on `docker stop`.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
