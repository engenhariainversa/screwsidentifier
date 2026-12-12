.PHONY: setup backend web test start

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r backend/requirements.txt pytest
	cd web && pnpm install

backend:
	cd backend && ../.venv/bin/uvicorn app.server:app --reload --host 127.0.0.1 --port 8787

web:
	cd web && pnpm dev

test:
	cd backend && ../.venv/bin/python -m pytest -q

start:
	./start.sh
