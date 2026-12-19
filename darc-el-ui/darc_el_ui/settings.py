from __future__ import annotations

import os
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _ui_version() -> str:
    """pyproject.toml wins over installed metadata, which can be stale in a dev checkout."""
    try:
        with (BASE_DIR / "pyproject.toml").open("rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    try:
        return version("darc-el-ui")
    except PackageNotFoundError:
        return "unknown"


UI_VERSION = _ui_version()

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "django-insecure-darc-el-ui-local")
DEBUG = os.getenv("DJANGO_DEBUG", "true").lower() == "true"
ALLOWED_HOSTS = os.getenv("DJANGO_ALLOWED_HOSTS", "*").split(",")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "webapp",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "darc_el_ui.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "darc_el_ui.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", "http://localhost:8000").rstrip("/")

# Health endpoints probed by the Monitor page. Defaults use the host ports that
# docker-compose publishes; the UI container overrides them with service names.
SERVICE_HEALTH_URLS = {
    "backend": os.getenv("BACKEND_HEALTH_URL", f"{BACKEND_BASE_URL}/health"),
    "neo4j": os.getenv("NEO4J_HEALTH_URL", "http://localhost:7474/"),
    "embed": os.getenv("EMBED_HEALTH_URL", "http://localhost:8201/health"),
    "llm": os.getenv("LLM_HEALTH_URL", "http://localhost:1235/health"),
    "ocr": os.getenv("OCR_HEALTH_URL", "http://localhost:8200/health"),
    "ollama": os.getenv("OLLAMA_HEALTH_URL", "http://localhost:6543/"),
    "strata": os.getenv("STRATA_HEALTH_URL", "http://localhost:1236/health"),
    "langfuse": os.getenv("LANGFUSE_HEALTH_URL", "http://localhost:3000/api/public/health"),
}
# Opened by the browser, so it stays the host URL even inside compose.
LANGFUSE_UI_URL = os.getenv("LANGFUSE_UI_URL", "http://localhost:3000")
