# Same uv version in .devcontainer/Dockerfile and both service Dockerfiles.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.15.3-slim

# Keep the base image's Debian packages patched with the latest security updates.
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=uv /uv /usr/local/bin/

COPY darc-el-ui/pyproject.toml ./pyproject.toml
COPY darc-el-ui/README.md ./README.md
COPY darc-el-ui/manage.py ./manage.py
COPY darc-el-ui/darc_el_ui ./darc_el_ui
COPY darc-el-ui/webapp ./webapp
COPY LICENSE ./LICENSE

RUN uv pip install --system --no-cache .

# Upgrade to the patched urllib3 (fix version 2.8.0, CVSS 8.9).
RUN uv pip install --system --no-cache --upgrade "urllib3>=2.8.0"

# The base image has no setuptools of its own, but its pip vendors an old one
# (70.3.0, listed in pip/_vendor/bom.cdx.json), which scanners flag for
# CVE-2025-47273 (setuptools <78.1.1: path traversal / arbitrary file write).
# Everything is installed with uv, so pip is not needed at runtime: remove it,
# with ensurepip's bundled wheel of the same pip and the `pip` link uv leaves behind.
RUN uv pip uninstall --system pip \
    && rm /usr/local/lib/python3.*/ensurepip/_bundled/pip-*.whl \
    && rm -f /usr/local/bin/pip

RUN python manage.py migrate --noinput

# Pages wait on the backend, a prompt trial for up to 10 minutes. With gthread such a request holds one
# thread: the others answer meanwhile, and --timeout ends only a worker that hangs as a whole. A worker with no
# free thread still takes requests and lets them wait, so there are many; they mostly wait themselves.
# --limit-request-line 0: the benchmark CSV links name every run, more than the 4094 bytes Gunicorn allows.
# 0 is no limit at all (the highest one is 8190): a client that sends an endless address keeps a worker busy and
# fills its memory. Put a proxy with a limit in front before the port is open to a network you do not trust.
CMD ["gunicorn", "darc_el_ui.wsgi:application", \
     "--bind", "0.0.0.0:8081", \
     "--worker-class", "gthread", "--workers", "2", "--threads", "32", \
     "--limit-request-line", "0", \
     "--access-logfile", "-", "--error-logfile", "-"]
