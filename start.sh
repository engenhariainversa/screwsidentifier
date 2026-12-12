#!/usr/bin/env bash
# Sobe backend (FastAPI + OpenCV) e frontend (Next.js) e abre o navegador.
set -euo pipefail
cd "$(dirname "$0")"

API_PORT="${API_PORT:-8787}"
# 127.0.0.1 = só este computador. API_HOST=0.0.0.0 (make lan) abre na rede local para o app mobile.
API_HOST="${API_HOST:-127.0.0.1}"
WEB_PORT="${WEB_PORT:-3000}"

if [ ! -x .venv/bin/python ]; then
  echo "→ criando ambiente Python (.venv)"
  python3 -m venv .venv
fi
if ! .venv/bin/python -c "import cv2, fastapi, sklearn, multipart" 2>/dev/null; then
  echo "→ instalando dependências Python"
  .venv/bin/pip install -q -r backend/requirements.txt
fi
if [ ! -d web/node_modules ]; then
  echo "→ instalando dependências do front"
  (cd web && pnpm install)
fi

cleanup() { kill 0 2>/dev/null || true; }
trap cleanup EXIT INT TERM

echo "→ backend em http://127.0.0.1:$API_PORT"
if [ "$API_HOST" != "127.0.0.1" ]; then
  LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || true)"
  echo "→ backend na rede local: http://${LAN_IP:-<ip-deste-computador>}:$API_PORT (app mobile)"
fi
(cd backend && ../.venv/bin/uvicorn app.server:app --host "$API_HOST" --port "$API_PORT") &

echo "→ frontend em http://localhost:$WEB_PORT"
(cd web && NEXT_PUBLIC_API_URL="http://127.0.0.1:$API_PORT" pnpm dev --port "$WEB_PORT") &

# abre o navegador quando o front responder
(
  for _ in $(seq 1 60); do
    if curl -s -o /dev/null "http://localhost:$WEB_PORT"; then
      command -v open >/dev/null && open "http://localhost:$WEB_PORT" || xdg-open "http://localhost:$WEB_PORT" 2>/dev/null || true
      break
    fi
    sleep 1
  done
) &

wait
