#!/usr/bin/env bash
# Build the data on first start (download -> chunk -> index), then serve.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -f data/index/embeddings.npy ]; then
  echo "First start: downloading RBI Master Directions and building the index (~30-40 min on CPU)..."
  python scripts/fetch_rbi.py
  python src/ingest.py
  python src/index.py
fi
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-7860}"
