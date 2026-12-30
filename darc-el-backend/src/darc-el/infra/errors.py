"""Base errors and how the HTTP interface answers them: one table from error type to status code.

Modules raise these base errors, or their own subclasses of them, and let them through;
nothing else decides a status code. Besides these, modules raise `ValueError` for a request
that cannot be met as given and `FileNotFoundError` for a file that should be there and is
not. A failure of something outside the backend (Neo4j, a model server) that is none of these
is wrapped by `upstream` and answers 502. A service that cannot be reached at all raises
`ServiceUnavailable` and answers 503.

The answer is `{"detail": <message>}`; an error that says more about what is wrong gives the
extra fields of its answer in `response_fields` (a zip upload's bad entries, for one).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse


class NotFound(LookupError):
    """The thing the request names (an Analysis Run, a Rendition, a Prompt Set) does not exist."""


class NotConfigured(ValueError):
    """A model or store the request needs is not set up on this server."""


class Conflict(Exception):
    """The request clashes with the current state (a running operation, a changed file)."""


class Unavailable(Exception):
    """Something the backend depends on failed while answering the request."""


class ServiceUnavailable(Exception):
    """A service the request needs (Neo4j) cannot be reached now; try again once it is up."""


class TooLarge(Exception):
    """What the request sends (an uploaded file) is over its size cap."""


# Only base errors belong here; a module's own errors subclass one of them. Starlette picks
# the handler of the closest class in the exception's MRO, so NotConfigured (a ValueError)
# gets its own answer.
STATUS_BY_ERROR: dict[type[Exception], int] = {
    ValueError: 400,
    FileNotFoundError: 404,
    NotFound: 404,
    Conflict: 409,
    TooLarge: 413,
    NotConfigured: 502,
    Unavailable: 502,
    ServiceUnavailable: 503,
}

DOMAIN_ERRORS: tuple[type[Exception], ...] = (*STATUS_BY_ERROR, HTTPException)


def _respond_with(status_code: int):
    async def handler(_request: Request, exc: Exception) -> JSONResponse:
        body = {"detail": str(exc)} | getattr(exc, "response_fields", {})
        return JSONResponse(body, status_code=status_code)

    return handler


def install_error_handlers(app: FastAPI) -> None:
    """Answer every error in STATUS_BY_ERROR with its status code and its message as detail."""
    for error, status_code in STATUS_BY_ERROR.items():
        app.add_exception_handler(error, _respond_with(status_code))


# Errors that already say what the answer is, wherever they come from.
_DECIDED = tuple(e for e in DOMAIN_ERRORS if e is not ValueError) + (NotConfigured,)


@contextmanager
def upstream(label: str, *, invalid_request: bool = False) -> Generator[None]:
    """Any failure in the block that is not already decided becomes
    `Unavailable("<label> failed: …")`.

    A plain ValueError from Neo4j or a model server is that system failing, so it is wrapped
    too, unless `invalid_request`: then the block checks the request itself, and a ValueError
    means the request was invalid (400).
    """
    let_through = (*_DECIDED, ValueError) if invalid_request else _DECIDED
    try:
        yield
    except let_through:
        raise
    except Exception as exc:
        raise Unavailable(f"{label} failed: {exc}") from exc
