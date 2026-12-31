#!/usr/bin/env bash
# Installs both projects, with their dev groups (pytest, ruff, ty, the notebook kernel), into their own .venv.
set -euo pipefail
cd "$(dirname "$0")/.."

for project in darc-el-backend darc-el-ui; do
  # The .venv is a named volume (see devcontainer.json), which Docker creates as root.
  sudo chown "$(id -u):$(id -g)" "$project/.venv"
  uv sync --project "$project"
done

# .vscode/settings.json names the UI's packages by their Windows path (`ty.configuration`).
mkdir -p darc-el-ui/.venv/Lib
ln -sfn "$(realpath darc-el-ui/.venv/lib/python3.*/site-packages)" darc-el-ui/.venv/Lib/site-packages

if [ ! -f .env ]; then
  echo "No .env yet: copy .env.example to .env, fill it in and run 'make langfuse-env' before using compose."
fi
