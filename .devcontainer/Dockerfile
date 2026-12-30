# Development tools for the whole repo. The services' own images are built from
# darc-el-backend/Dockerfile and darc-el-ui/Dockerfile (same Python and uv versions).
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM mcr.microsoft.com/devcontainers/python:3.15-bookworm

COPY --from=uv /uv /uvx /usr/local/bin/

# chromium: `make test-ui-browser` (Node comes from a feature in devcontainer.json).
RUN apt-get update \
    && apt-get install -y --no-install-recommends chromium make \
    && rm -rf /var/lib/apt/lists/*

# hatch: `make build`. ipykernel and polars: the kernel for darc-el-analysis/*.ipynb.
# The services' dependencies are not here: post-create.sh syncs each project's .venv.
RUN UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin uv tool install --no-cache hatch \
    && uv pip install --system --no-cache ipykernel polars

# Docker shows every file of a Windows checkout as executable, so EXE002 would flag files that
# are not. Ruff reads this file only where the repo has no Ruff config (scripts/).
RUN install -d -o vscode -g vscode /home/vscode/.config /home/vscode/.config/ruff \
    && printf '[lint]\nignore = ["EXE002"]\n' > /home/vscode/.config/ruff/ruff.toml
