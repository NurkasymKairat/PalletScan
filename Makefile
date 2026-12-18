# PalletScan - one-command local workflow (macOS / Linux).
# Windows: see "Quick start" in README.md for the equivalent PowerShell commands.
#
#   make setup   create backend/.venv and ml/.venv, install frontend packages
#   make dev     backend on :8000 + frontend on :5173 (Ctrl-C stops both)
#   make test    backend, ml and frontend test suites
#   make eval    evaluation report -> ml/eval/results/report.md
#   make baseline LIMIT=10   zero-shot vision-LLM baseline (needs OPENAI_API_KEY)
#
# Overridable: PYTHON, BACKEND_VENV, ML_VENV, BACKEND_PORT, LIMIT.

PYTHON       ?= python3
BACKEND_VENV ?= backend/.venv
ML_VENV      ?= ml/.venv
BACKEND_PORT ?= 8000
LIMIT        ?=

# Absolute paths so recipes can `cd` into a subfolder.
BACKEND_PY := $(abspath $(BACKEND_VENV))/bin/python
ML_PY      := $(abspath $(ML_VENV))/bin/python
ENV_FILE   := $(if $(wildcard backend/.env),--env-file .env,)

.PHONY: help setup setup-backend setup-ml setup-frontend dev test test-backend test-ml test-frontend eval baseline

help:
	@sed -n '2,10p' Makefile

setup: setup-backend setup-ml setup-frontend
	@echo "Setup done. Run 'make dev' and open http://localhost:5173"

setup-backend:
	$(PYTHON) -m venv $(BACKEND_VENV)
	$(BACKEND_PY) -m pip install -q --upgrade pip
	$(BACKEND_PY) -m pip install -q -e 'backend[dev,llm]'
	@test -f backend/.env || { cp backend/.env.example backend/.env && echo "Created backend/.env from .env.example"; }

setup-ml:
	$(PYTHON) -m venv $(ML_VENV)
	$(ML_PY) -m pip install -q --upgrade pip
	$(ML_PY) -m pip install -q -r ml/requirements-eval.txt openai

setup-frontend:
	cd frontend && npm ci

# Both servers run in the background of one shell; any exit (Ctrl-C included) stops both.
dev:
	@test -x $(BACKEND_PY) || { echo "Run 'make setup' first."; exit 1; }
	@trap 'kill $$BE $$FE 2>/dev/null; wait' INT TERM EXIT; \
	(cd backend && exec $(BACKEND_PY) -m uvicorn app.main:app --reload --port $(BACKEND_PORT) $(ENV_FILE)) & BE=$$!; \
	(cd frontend && VITE_PROXY_TARGET=http://localhost:$(BACKEND_PORT) exec node_modules/.bin/vite --port 5173 --strictPort) & FE=$$!; \
	echo "Backend  http://localhost:$(BACKEND_PORT)/docs"; \
	echo "Frontend http://localhost:5173  (Ctrl-C to stop)"; \
	wait $$BE $$FE

test: test-backend test-ml test-frontend

test-backend:
	cd backend && $(BACKEND_PY) -m pytest

test-ml:
	$(ML_PY) -m pytest ml/tests

test-frontend:
	cd frontend && npm test

eval:
	$(ML_PY) ml/eval/run_all.py

baseline:
	$(ML_PY) ml/baseline/zero_shot.py $(if $(LIMIT),--limit $(LIMIT),) --out ml/eval/results/llm_baseline.json
	$(ML_PY) ml/eval/eval_detection.py --source predictions ml/eval/results/llm_baseline.json --name llm_baseline
