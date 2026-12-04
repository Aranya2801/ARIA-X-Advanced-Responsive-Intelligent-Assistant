#!/usr/bin/env bash
# One-time setup: python venv, backend deps, frontend deps, .env
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || { cp .env.example .env; echo "created .env (add your API keys there, or leave them empty for offline mode)"; }

python3 -m venv backend/.venv
backend/.venv/bin/pip install -q --upgrade pip
backend/.venv/bin/pip install -q -r backend/requirements-dev.txt

if [ "${WITH_WORDVEC:-0}" = "1" ]; then
  # optional: offline word vectors for EMBEDDING_BACKEND=hybrid (~40 MB)
  backend/.venv/bin/pip install -q spacy
  backend/.venv/bin/python -m spacy download en_core_web_md
fi

(cd frontend && npm install --no-fund --no-audit)
echo "done. run ./scripts/dev.sh"
