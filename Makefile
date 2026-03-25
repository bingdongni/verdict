.PHONY: install dev lint format type test test-fast cov docs clean build publish

install:
	pip install -e .

dev:
	pip install -e ".[all]"
	pre-commit install

lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

type:
	mypy src/verdict/

test:
	pytest tests/ -v --tb=short

test-fast:
	pytest tests/ -x -q --ignore=tests/test_integration

cov:
	pytest tests/ --cov=verdict --cov-report=term-missing --cov-report=html

docs:
	mkdocs build

docs-serve:
	mkdocs serve

clean:
	rm -rf dist/ build/ *.egg-info .mypy_cache .pytest_cache .ruff_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

build: clean
	python -m build

publish: build
	twine upload dist/*

check: lint type test
	@echo "All checks passed."
