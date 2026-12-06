FROM python:3.14.10-slim

# Keep the base image's Debian packages patched with the latest security updates.
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CVE-2025-47273: setuptools <78.1.1 allows path traversal / arbitrary file write.
RUN pip install --no-cache-dir --upgrade pip "setuptools>=78.1.1" \
    && pip install --no-cache-dir uv

COPY darc-el-backend/pyproject.toml ./pyproject.toml
COPY darc-el-backend/README.md ./README.md
COPY LICENSE ./LICENSE
COPY config ./config
COPY darc-el-backend/src ./src

RUN uv pip install --system --no-cache .

# Upgrade to the patched urllib3 (fix version 2.8.0, CVSS 8.9).
RUN uv pip install --system --no-cache --upgrade "urllib3>=2.8.0"

CMD ["python", "src/main.py", "--llm-config-path", "/app/config/llm_models.yaml"]


