PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

.PHONY: help install lint format typecheck test coverage build clean

help: ## Show available make targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-14s %s\n", $$1, $$2}'

install: ## Install package in editable mode with dev dependencies
	$(PYTHON) -m pip install -e ".[dev]"

lint: ## Run ruff linter checks
	ruff check src tests

format: ## Format code and organize imports with ruff
	ruff format src tests
	ruff check --select I --fix src tests

typecheck: ## Run strict mypy type checks
	mypy src

test: ## Run unit test suite
	pytest

coverage: ## Run tests with terminal coverage report
	pytest --cov=hirelens --cov-report=term-missing

build: ## Build source and wheel distributions
	$(PYTHON) -m build

clean: ## Remove build, test, and lint caches
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage src/*.egg-info
