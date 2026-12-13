"""Analysis: finding Properties in Documents with the chat model (GLOSSARY.md).

The Prompt Sets (loading, editing with revision conflicts, their few-shot DOIs), asking the chat
model about one Property, the Prompted and Retrieval Methods and the `MethodBuilder` that builds
them, checking that evidence is Verified, unit normalisation, and Prompt Trials. Its HTTP routes
are in `analysis.routes`. Renditions are read only through the Corpus, Chunks only through
Indexing.
"""

from __future__ import annotations

from .asker import AskError, PropertyAsker, answer_schema, build_messages, parse_answer
from .evidence import EvidenceChecker, comparable, quote_in_text
from .methods import PROMPTED_SETTINGS, MethodBuilder
from .prompt_sets import (
    DEFAULT_PROMPTS_DIR,
    PROMPTS_DIR_ENV,
    FewShotExample,
    PromptSet,
    PromptSetConflict,
    PromptSetFile,
    excluded_dois,
    load_prompt_set,
    load_prompt_sets,
    parse_prompt_set,
    prompt_set_path,
    read_prompt_set_file,
    resolve_prompts_dir,
    save_prompt_set_file,
    text_revision,
)
from .prompted import (
    MethodResult,
    PageOutcome,
    PromptedMethod,
    answer_to_finding,
    merge_findings,
)
from .retrieval import DEFAULT_TOP_K, RetrievalMethod, passage, retrieval_settings
from .trial import PromptTrialRequest, PromptTrialResult, PromptTrialService, format_trial
from .units import normalize_unit, normalize_value

__all__ = [
    "DEFAULT_PROMPTS_DIR",
    "DEFAULT_TOP_K",
    "PROMPTED_SETTINGS",
    "PROMPTS_DIR_ENV",
    "AskError",
    "EvidenceChecker",
    "FewShotExample",
    "MethodBuilder",
    "MethodResult",
    "PageOutcome",
    "PromptSet",
    "PromptSetConflict",
    "PromptSetFile",
    "PromptTrialRequest",
    "PromptTrialResult",
    "PromptTrialService",
    "PromptedMethod",
    "PropertyAsker",
    "RetrievalMethod",
    "answer_schema",
    "answer_to_finding",
    "build_messages",
    "comparable",
    "excluded_dois",
    "format_trial",
    "load_prompt_set",
    "load_prompt_sets",
    "merge_findings",
    "normalize_unit",
    "normalize_value",
    "parse_answer",
    "parse_prompt_set",
    "passage",
    "prompt_set_path",
    "quote_in_text",
    "read_prompt_set_file",
    "resolve_prompts_dir",
    "retrieval_settings",
    "save_prompt_set_file",
    "text_revision",
]
