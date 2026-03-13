.PHONY: install test lint format clean

install:
	uv sync --all-extras

test:
	pytest -v

test-cov:
	pytest --cov=investigator --cov-report=term-missing -v

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/

clean:
	rm -rf .venv .pytest_cache .ruff_cache *.egg-info dist build
	find . -type d -name __pycache__ -exec rm -rf {} +
