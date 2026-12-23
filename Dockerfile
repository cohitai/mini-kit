# The API image for the Azure VM: FastAPI + help-center embeddings on CPU (no GPU extras).
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_SYSTEM_PYTHON=1 \
    HF_HOME=/models/hf
RUN pip install --no-cache-dir uv
WORKDIR /srv
COPY pyproject.toml uv.lock README.md ./
COPY app ./app
# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA wheel.
RUN uv pip install --system --no-cache --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      "torch>=2.4" ".[rag]"
COPY kb ./kb
COPY scripts ./scripts
COPY db ./db
# Download the embedder at build time so the first request is not a 130 MB download.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5')"
RUN useradd -r -u 10001 app && chown -R app /srv /models
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
