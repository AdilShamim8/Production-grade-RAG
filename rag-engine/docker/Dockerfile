# docker/Dockerfile
FROM python:3.12-slim AS base

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps: copy the packaging metadata AND the source before installing
# (G-025: the previous file installed the package before copying src/,
# building an empty wheel — the container could never import rag_engine).
COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

# NLTK corpora for the sentence splitter; when unavailable the loader
# degrades to fixed-window chunking (logged), so this is a best-effort
# quality layer rather than a hard requirement.
RUN python -c "import nltk; nltk.download('stopwords', quiet=True) || True" || true

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "rag_engine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
