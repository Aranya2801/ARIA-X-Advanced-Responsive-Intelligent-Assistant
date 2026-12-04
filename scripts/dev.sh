#!/usr/bin/env bash
# Backend on :8000 with reload, frontend on :3000. Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")/.."

(cd backend && .venv/bin/uvicorn main:app --reload --port 8000) &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT
cd frontend && npm run dev
