#!/usr/bin/env bash
set -euo pipefail

echo "=== Verdict Quality Gate ==="

echo "--- Ruff lint ---"
ruff check src/ tests/

echo "--- Ruff format ---"
ruff format --check src/ tests/

echo "--- Mypy ---"
mypy src/verdict/

echo "--- Pytest ---"
pytest tests/ -v --tb=short -m "not llm" --ignore=tests/test_integration

echo ""
echo "All checks passed."
