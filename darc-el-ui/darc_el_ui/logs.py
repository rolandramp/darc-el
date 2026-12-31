from __future__ import annotations

import logging


class ReasonOnly(logging.Formatter):
    """The message without the traceback, so a scanner's bad requests do not fill the log."""

    def formatException(self, ei) -> str:
        return ""


def is_unreadable_request(record: logging.LogRecord) -> bool:
    """Whether Django refused a request it could not read, such as a broken upload.

    A 400 that a page answers itself, and Django's second line for a bad Host header, come without an exception.
    """
    return getattr(record, "status_code", None) == 400 and bool(record.exc_info)
