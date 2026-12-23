"""Ways to retrieve more than the closest Chunks. The retrieval check can try each; the Retrieval
Method offers keyword search, off by default."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from indexing import RetrievedChunk

RetrievalOption = Literal["keyword", "neighbours"]

# Raise when a code change alters how `with_keywords` ranks: it is part of a run's settings, so that
# Findings made before are not reused.
KEYWORD_REVISION = 1

# The `keyword_search` field of the requests that search Chunks.
KEYWORD_SEARCH_FIELD = (
    "Rank the Chunks by keyword as well (BM25, with the words of the Property's queries), fused "
    "with the vector ranking. The Prompted Method ignores it."
)

# The usual BM25 constants, and the usual one of reciprocal rank fusion.
_K1, _B = 1.5, 0.75
_FUSION = 60

_SCRIPT_TAG = re.compile(r"</?su[bp]>")  # η<sub>10</sub> is one word
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_LATEX_SPACE = re.compile(r"\\(?:cdot|times|[^a-zA-Z])|~")
_LATEX_SYNTAX = re.compile(r"\\[a-zA-Z]+\s*|[$^_{}]")
_MINUS = re.compile(r"[‐‑‒–—−]|/C0(?=\d)")  # pypdf gives some fonts' minus sign as /C0
_EXPONENT = re.compile(r"(?<=[^\W\d_])\s*-\s*(?=[123](?!\d))")  # cm -2
_PER_AREA = re.compile(r"/\s*cm\s*([23])(?!\d)")
_WORD = re.compile(r"[^\W_]+(?:-[123](?!\d))?")


def _words(text: str) -> list[str]:
    """The words of a text, with "η10" and "cm-2" as one word each in whatever spelling."""
    text = _TAG.sub(" ", _SCRIPT_TAG.sub("", text)).replace(r"\eta", "η")
    text = _LATEX_SYNTAX.sub("", _LATEX_SPACE.sub(" ", text))
    text = _MINUS.sub("-", unicodedata.normalize("NFKC", text))
    text = _PER_AREA.sub(r" cm-\1", text)
    return _WORD.findall(_EXPONENT.sub("-", text).casefold())


def with_keywords(ranked: Sequence[RetrievedChunk], queries: Sequence[str]) -> list[RetrievedChunk]:
    """The Chunks ranked by vector and by keyword (BM25 over the Document's Chunks, for the words
    of all queries), fused by their ranks. `ranked` holds every Chunk of the Document."""
    counts = [Counter(_words(chunk.text)) for chunk in ranked]
    average = sum(count.total() for count in counts) / len(counts) if counts else 0
    scores = [0.0] * len(ranked)
    for word in sorted({word for query in queries for word in _words(query)}):
        containing = sum(word in count for count in counts)
        rarity = math.log(1 + (len(counts) - containing + 0.5) / (containing + 0.5))
        for position, count in enumerate(counts):
            if count[word]:
                length = 1 - _B + _B * count.total() / average
                scores[position] += rarity * count[word] * (_K1 + 1) / (count[word] + _K1 * length)
    fused = [1 / (_FUSION + rank) for rank in range(1, len(ranked) + 1)]
    matching = [position for position, score in enumerate(scores) if score > 0]
    for rank, position in enumerate(sorted(matching, key=lambda n: -scores[n]), 1):
        fused[position] += 1 / (_FUSION + rank)
    return [ranked[position] for position in sorted(range(len(ranked)), key=lambda n: -fused[n])]


def retrieve_with(
    option: RetrievalOption | None, ranked: Sequence[RetrievedChunk], queries: Sequence[str]
) -> list[list[RetrievedChunk]]:
    """The Chunks each rank gives with this option, from every Chunk of the Document as the
    Retrieval Method ranks them; without one, each Chunk by itself."""
    if option == "neighbours":
        return with_neighbours(ranked)
    if option == "keyword":
        ranked = with_keywords(ranked, queries)
    return [[chunk] for chunk in ranked]


def with_neighbours(ranked: Sequence[RetrievedChunk]) -> list[list[RetrievedChunk]]:
    """What each rank adds: its Chunk, then the ones before and after it in the Document. A Chunk
    is added once, at its best rank. `ranked` holds every Chunk of the Document."""
    by_index = {chunk.index: chunk for chunk in ranked}
    added: set[int] = set()
    sent = []
    for chunk in ranked:
        new = [
            index
            for index in (chunk.index, chunk.index - 1, chunk.index + 1)
            if index in by_index and index not in added
        ]
        added.update(new)
        sent.append([by_index[index] for index in new])
    return sent
