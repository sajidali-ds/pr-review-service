
.PHONY: check-repo ci test-live docker-build worker migrate db-up install run test lint format preview review-preview up down eval eval-dry eval-report eval-label

install:
	pip install -r requirements.txt -e ".[dev]"

run:
	uvicorn app.main:create_app --factory --reload --port 8000

test:
	pytest

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

check-repo:
	python scripts/check_repo.py

ci: lint check-repo test

test-live:
	RUN_LIVE_TESTS=1 pytest tests/live -v

docker-build:
	docker build -t ai-pr-reviewer .

up:
	docker compose up --build

down:
	docker compose down

preview:
	python scripts/preview_diff.py $(FILE)

review-preview:
	python scripts/review_diff.py $(FILE) --dry-run

migrate:
	alembic upgrade head

db-up:
	docker compose up -d postgres redis

worker:
	python -m app.workers.worker

VERSIONS ?= v2 v3
MODEL ?= openai/gpt-oss-120b

eval-dry:
	python -m evals run --prompt-versions $(VERSIONS) --model $(MODEL) --dry-run

eval:
	python -m evals run --prompt-versions $(VERSIONS) --model $(MODEL)

eval-label:
	python -m evals label

eval-report:
	python -m evals report --latest $(words $(VERSIONS))