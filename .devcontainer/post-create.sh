#!/usr/bin/env bash
# Installs both projects, with their dev groups (pytest, ruff), into their own .venv.
set -euo pipefail
cd "$(dirname "$0")/.."

for project in darc-el-backend darc-el-ui; do
  # The .venv is a named volume (see devcontainer.json), which Docker creates as root.
  sudo chown "$(id -u):$(id -g)" "$project/.venv"
  uv sync --project "$project"
done

if [ ! -f .env ]; then
  echo "No .env yet: copy .env.example to .env, fill it in and run 'make langfuse-env' before using compose."
fi
