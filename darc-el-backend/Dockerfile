FROM python:3.14.10-slim

# Keep the base image's Debian packages patched with the latest security updates.
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade the Python build tooling to current releases (also covers
# CVE-2025-47273: setuptools <78.1.1 path traversal / arbitrary file write).
RUN pip install --no-cache-dir --upgrade "pip>=26.3" "setuptools>=84.2.1" \
    && pip install --no-cache-dir uv

COPY darc-el-backend/pyproject.toml ./pyproject.toml
COPY darc-el-backend/README.md ./README.md
COPY LICENSE ./LICENSE
COPY config ./config
COPY darc-el-backend/src ./src

RUN uv pip install --system --no-cache .

# Upgrade to the patched urllib3 (fix version 2.8.0, CVSS 8.9).
RUN uv pip install --system --no-cache --upgrade "urllib3>=2.8.0"

# pip vendors an old setuptools (70.3.0, listed in pip/_vendor/bom.cdx.json),
# which scanners flag for CVE-2025-47273. Everything is installed with uv, so
# pip is not needed at runtime: remove it.
RUN uv pip uninstall --system pip

CMD ["python", "src/main.py", "--llm-config-path", "/app/config/llm_models.yaml"]


