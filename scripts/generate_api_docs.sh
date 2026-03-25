#!/usr/bin/env bash
set -euo pipefail

echo "Generating API documentation..."
mkdocs build --strict
echo "Documentation built at site/"
