from __future__ import annotations

import os
import sys
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from django.core.management.utils import get_random_secret_key
from dotenv import load_dotenv

from darc_el_ui.logs import is_unreadable_request

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _ui_version() -> str:
    """pyproject.toml wins over installed metadata, which can be stale in a dev checkout."""
    try:
        with (BASE_DIR / "pyproject.toml").open("rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except OSError, KeyError, tomllib.TOMLDecodeError:
        pass
    try:
        return version("darc-el-ui")
    except PackageNotFoundError:
        return "unknown"


UI_VERSION = _ui_version()

# Without one (tests, CI, image build, local run) every start gets another key. compose.yml requires one.
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY") or get_random_secret_key()
DEBUG = os.getenv("DJANGO_DEBUG", "false").lower() == "true"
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
    "whitenoise.middleware.WhiteNoiseMiddleware",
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
# Serve the files from the app folders, where versioned_static finds them too: no collectstatic.
WHITENOISE_USE_FINDERS = True
# With debug off WhiteNoise reads the files' sizes once, at the start, and then cuts off a file that is edited.
# Local work edits them while `runserver` runs, so look at the file on every request there.
WHITENOISE_AUTOREFRESH = DEBUG or "runserver" in sys.argv
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# With debug on, Django's own handler already writes a crash and its traceback to the console. With debug off that
# handler is silent, so these take over: a crash with its traceback, a refused request (a form without its CSRF cookie,
# a bad Host header, a broken upload) with only the reason. Django reports the last of these as a warning on
# django.request, where every unknown address is one too, hence its own handler with a filter. Django's handler or one
# of these writes, never both.
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "filters": {
        "debug_off": {"()": "django.utils.log.RequireDebugFalse"},
        "unreadable": {
            "()": "django.utils.log.CallbackFilter",
            "callback": is_unreadable_request,
        },
    },
    "formatters": {"reason_only": {"()": "darc_el_ui.logs.ReasonOnly"}},
    "handlers": {
        "crashes": {
            "class": "logging.StreamHandler",
            "level": "ERROR",
            "filters": ["debug_off"],
        },
        "refusals": {
            "class": "logging.StreamHandler",
            "level": "WARNING",
            "filters": ["debug_off"],
            "formatter": "reason_only",
        },
        "unreadable_requests": {
            "class": "logging.StreamHandler",
            "level": "WARNING",
            "filters": ["debug_off", "unreadable"],
            "formatter": "reason_only",
        },
    },
    "loggers": {
        "django.request": {"handlers": ["crashes", "unreadable_requests"]},
        "django.security": {"handlers": ["refusals"]},
    },
}

BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", "http://localhost:8000").rstrip("/")

# Opened by the browser, so it stays the host URL even inside compose.
LANGFUSE_UI_URL = os.getenv("LANGFUSE_UI_URL", "http://localhost:3000")
