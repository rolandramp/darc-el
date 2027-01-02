"""The Langfuse prompts of an Analysis Run or Prompt Trial: a copy of each Prompt Set Version."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping

from infra import tracing
from vocabulary import Property

from .asker import build_messages
from .prompt_sets import PromptSetRepository, PromptSetVersion

logger = logging.getLogger(__name__)

# What a copy has in place of the text asked about, as a Langfuse variable.
PASSAGE = "{{passage}}"


class PromptLinks:
    """The links from the calls of one Analysis Run or Prompt Trial to the Prompt Set Versions it
    uses, by `numbers`. Langfuse is asked once, when the first link is needed, for all Properties."""

    def __init__(self, prompt_sets: PromptSetRepository, numbers: Mapping[Property, int]) -> None:
        self._prompt_sets = prompt_sets
        self._numbers = numbers
        self._links: dict[str, tracing.PromptLink] | None = None

    def get(self, prop: Property) -> tuple[tracing.PromptLink | None, float]:
        """The link for a Property (None when its calls stay unlinked), and the seconds spent
        waiting for it, which are no part of a Finding's duration. Never raises. The first call
        copies what Langfuse lacks: make it where waiting is fine, before the Trace opens."""
        started = time.monotonic()
        if self._links is None:
            self._links = self._ask()
        return self._links.get(prop.value), time.monotonic() - started

    def _ask(self) -> dict[str, tracing.PromptLink]:
        if not tracing.calls_are_traced():
            return {}
        try:
            prompts = {
                prop.value: [
                    _copy(version)
                    for version in reversed(self._prompt_sets.history(prop))
                    if version.number <= number
                ]
                for prop, number in self._numbers.items()
            }
        # The run itself needs only the versions it uses, which it has already.
        except Exception as error:
            logger.warning("The prompt history can't be read, so calls go unlinked: %s", error)
            return {}
        for prop, number in self._numbers.items():
            copies = prompts[prop.value]
            if not copies or copies[-1].number != number:
                logger.warning(
                    "Calls for %s go unlinked: version %s is no longer stored", prop.value, number
                )
                del prompts[prop.value]
        return tracing.link_prompts(prompts)


def _copy(version: PromptSetVersion) -> tracing.PromptCopy:
    return tracing.PromptCopy(
        number=version.number,
        tag=version.tag,
        text_hash=hashlib.sha256(version.text.encode("utf-8")).hexdigest(),
        messages=build_messages(version.prompt_set, PASSAGE),
        config={"retrieval_queries": version.prompt_set.retrieval_queries, "note": version.note},
    )
