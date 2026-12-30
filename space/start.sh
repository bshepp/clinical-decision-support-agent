#!/bin/bash
set -e

echo "=== CDS Agent — Starting services ==="

# ── 0. Reference sources (DDInter index, RxNav cache) ───────────
# They are not in the image. If SOURCES_ARCHIVE_URL is set, one archive is fetched,
# checked against SOURCES_ARCHIVE_SHA256 and unpacked before the backend starts.
# A failure never stops the start-up: the app then reports every check as "not checked".
echo "[0/3] Reference sources ..."
cd /app/backend
python -m app.sources.archive install \
    || echo "[0/3] Sources were not installed; medication checks will read 'not checked'."

# ── 1. Start FastAPI backend ────────────────────────────────────
echo "[1/3] Starting FastAPI backend on :8002 ..."
cd /app/backend
uvicorn app.main:app \
    --host 0.0.0.0 \
    --port 8002 \
    --workers 1 \
    --timeout-keep-alive 300 \
    &

# ── 2. Start Next.js frontend (standalone mode) ────────────────
echo "[2/3] Starting Next.js frontend on :3000 ..."
cd /app/frontend
PORT=3000 HOSTNAME=0.0.0.0 node server.js &

# ── 3. Start nginx reverse proxy ───────────────────────────────
echo "[3/3] Starting nginx on :7860 ..."
sleep 3  # Give backend/frontend a moment to bind
nginx -g 'daemon off;'
