# Makefile
.PHONY: help install dev test lint typecheck run docker-up docker-down

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install dependencies
	pip install -e ".[dev]"

dev:  ## Install everything incl. providers and UI extras
	pip install -e ".[dev,llm-providers,ui]"

test:  ## Run tests (offline: local providers + embedded Qdrant)
	pytest tests/ -v --cov=src/rag_engine --cov-report=term-missing

lint:  ## Lint (ruff). Type checking is a separate opt-in target.
	ruff check src tests/

typecheck:  ## Optional static type check (not enforced in CI)
	mypy src/ || true

run:  ## Run API locally
	uvicorn rag_engine.api.app:app --reload --port 8000

docker-up:  ## Start all services (requires a Docker daemon)
	docker compose -f docker/docker-compose.yml up --build -d

docker-down:  ## Stop all services
	docker compose -f docker/docker-compose.yml down
