"""Errors that say what went wrong in the domain, so each entry point can answer them its own way.

Besides these, modules raise `ValueError` for a request that cannot be met as given and
`FileNotFoundError` for a file that should be there and is not.
"""

from __future__ import annotations


class NotFound(LookupError):
    """The thing the request names (an Analysis Run, a Rendition, a Prompt Set) does not exist."""


class NotConfigured(ValueError):
    """A model or store the request needs is not set up on this server."""
