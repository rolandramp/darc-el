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

COPY darc-el-ui/pyproject.toml ./pyproject.toml
COPY darc-el-ui/README.md ./README.md
COPY darc-el-ui/manage.py ./manage.py
COPY darc-el-ui/darc_el_ui ./darc_el_ui
COPY darc-el-ui/webapp ./webapp
COPY LICENSE ./LICENSE

RUN uv pip install --system --no-cache .

# Upgrade to the patched urllib3 (fix version 2.8.0, CVSS 8.9).
RUN uv pip install --system --no-cache --upgrade "urllib3>=2.8.0"

RUN python manage.py migrate --noinput

CMD ["python", "manage.py", "runserver", "0.0.0.0:8081"]
