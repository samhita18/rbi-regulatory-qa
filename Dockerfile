# RBI Regulatory Q&A - CPU image.
# By default the RBI documents are downloaded from rbi.org.in and indexed on first start
# (scripts/bootstrap.sh). Build with --build-arg BAKE_DATA=1 to do it at build time instead.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface PORT=7860

WORKDIR /app
# CPU-only torch keeps the image ~1.5 GB smaller than the default CUDA build
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch && \
    useradd -m -u 1000 user
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
# pre-download the embedding model at build time so start-up does not depend on it
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
# BAKE_DATA=1 downloads the RBI directions and builds the index at image-build time, so a host
# without persistent disk (e.g. a free Hugging Face Space) starts in seconds instead of ~40 minutes.
ARG BAKE_DATA=0
RUN if [ "$BAKE_DATA" = "1" ]; then python scripts/fetch_rbi.py && python src/ingest.py && python src/index.py; fi && \
    chown -R user /app
USER user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:7860/health')"
CMD ["bash", "scripts/bootstrap.sh"]
