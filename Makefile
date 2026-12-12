.PHONY: setup backend backend-lan web mobile test start lan

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r backend/requirements.txt pytest
	cd web && pnpm install
	cd mobile && yarn install

backend:
	cd backend && ../.venv/bin/uvicorn app.server:app --reload --timeout-graceful-shutdown 2 --host 127.0.0.1 --port 8787

# backend aberto na rede local (para o app mobile)
backend-lan:
	cd backend && ../.venv/bin/uvicorn app.server:app --reload --timeout-graceful-shutdown 2 --host 0.0.0.0 --port 8787

web:
	cd web && pnpm dev

# app Android: build de debug instalado no celular conectado por USB (ou no emulador)
mobile:
	cd mobile && yarn android

test:
	cd backend && ../.venv/bin/python -m pytest -q

start:
	./start.sh

# backend + web, com o backend aberto na rede local para o app mobile
lan:
	API_HOST=0.0.0.0 ./start.sh
