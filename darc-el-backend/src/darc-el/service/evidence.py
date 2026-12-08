"""Check that an evidence quote really occurs in the text the model was shown.

The comparison ignores what differs between Renditions and model output but not
in meaning: whitespace and line breaks, hyphenation, dashes and minus signs,
quotes, commas/semicolons/colons/brackets (models drop them), case, Unicode
variants (₂ vs 2, ﬁ vs fi) and LaTeX markup ($^{-2}$).
"""

from __future__ import annotations

import re
import unicodedata

_LATEX_COMMAND = re.compile(r"\\[a-zA-Z]+")
_DROP = re.compile(r"[\s$^_{}\\\-‐‑‒–—−'\"‘’“”`*,;:()\[\]]")


def comparable(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _LATEX_COMMAND.sub("", text)
    return _DROP.sub("", text).casefold()


def quote_in_text(quote: str, text: str) -> bool:
    needle = comparable(quote)
    return bool(needle) and needle in comparable(text)


class EvidenceChecker:
    """Checks many quotes against one text, normalizing the text once."""

    def __init__(self, text: str) -> None:
        self._haystack = comparable(text)

    def contains(self, quote: str) -> bool:
        needle = comparable(quote)
        return bool(needle) and needle in self._haystack
