"""Analysis: finding Properties in Documents with the chat model (GLOSSARY.md).

The Prompt Sets (loading, editing with revision conflicts, their few-shot DOIs, and their
version history: the `PromptSetRepository` and its Neo4j implementation), asking the chat
model about one Property, the Prompted and Retrieval Methods and the `MethodBuilder` that builds
them, checking that evidence is Verified, unit normalisation, Prompt Trials, and Analysis Runs:
planning and executing them (reusing stored Findings), the analysis store (its interface, its
Neo4j implementation and its in-memory implementation) and Finding export. `start(request)` is
the Analysis Run's Background Operation. Its HTTP routes are in `analysis.routes`. Renditions
are read only through the Corpus, Chunks only through Indexing.
"""

from __future__ import annotations

from .asker import AskError, PropertyAsker, answer_schema, build_messages, parse_answer
from .evidence import EvidenceChecker, comparable, quote_in_text
from .export import CSV_COLUMNS, finding_rows, findings_to_csv
from .methods import PROMPTED_SETTINGS, MethodBuilder
from .models import (
    ANSWER_FORMAT,
    ECONOMIC_ASSESSMENTS,
    NO_ASSESSMENT,
    NOT_SENT,
    NULLABLE_PARAMETERS,
    AnalysisRun,
    AnalysisRunRequest,
    AnswerValue,
    Evidence,
    FindingOutcome,
    FindingStatus,
    PropertyAnswer,
    PropertyFinding,
    PropertyValue,
    RunScope,
    RunState,
    Statement,
    StoredFinding,
    finding_key,
    parameter_display,
    parameters_recorded,
)
from .neo4j_store import (
    Neo4jAnalysisStore,
    finding_to_node,
    node_to_finding,
    node_to_run,
    run_to_node,
)
from .operation import KIND, AnalysisWorkspace, run_payload, start
from .prompt_sets import (
    DEFAULT_PROMPTS_DIR,
    PROMPTS_DIR_ENV,
    FewShotExample,
    PromptSet,
    PromptSetConflict,
    PromptSetFile,
    PromptSetNotFound,
    PromptSetRepository,
    PromptSetVersion,
    SaveResult,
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
from .prompt_store import Neo4jPromptSetRepository
from .prompted import (
    MethodResult,
    PageOutcome,
    PromptedMethod,
    answer_to_finding,
    merge_findings,
)
from .retrieval import DEFAULT_TOP_K, RetrievalMethod, passage, retrieval_settings
from .runs import FINDING_ERRORS, AnalysisRunService, RunCancelled
from .store import AnalysisStore, InMemoryAnalysisStore
from .trial import PromptTrialRequest, PromptTrialResult, PromptTrialService, format_trial
from .units import normalize_unit, normalize_value

__all__ = [
    "ANSWER_FORMAT",
    "CSV_COLUMNS",
    "DEFAULT_PROMPTS_DIR",
    "DEFAULT_TOP_K",
    "ECONOMIC_ASSESSMENTS",
    "FINDING_ERRORS",
    "KIND",
    "NO_ASSESSMENT",
    "NOT_SENT",
    "NULLABLE_PARAMETERS",
    "PROMPTED_SETTINGS",
    "PROMPTS_DIR_ENV",
    "AnalysisRun",
    "AnalysisRunRequest",
    "AnalysisRunService",
    "AnalysisStore",
    "AnalysisWorkspace",
    "AnswerValue",
    "AskError",
    "Evidence",
    "EvidenceChecker",
    "FewShotExample",
    "FindingOutcome",
    "FindingStatus",
    "InMemoryAnalysisStore",
    "MethodBuilder",
    "MethodResult",
    "Neo4jAnalysisStore",
    "Neo4jPromptSetRepository",
    "PageOutcome",
    "PromptSet",
    "PromptSetConflict",
    "PromptSetFile",
    "PromptSetNotFound",
    "PromptSetRepository",
    "PromptSetVersion",
    "PromptTrialRequest",
    "PromptTrialResult",
    "PromptTrialService",
    "PromptedMethod",
    "PropertyAnswer",
    "PropertyAsker",
    "PropertyFinding",
    "PropertyValue",
    "RetrievalMethod",
    "RunCancelled",
    "RunScope",
    "RunState",
    "SaveResult",
    "Statement",
    "StoredFinding",
    "answer_schema",
    "answer_to_finding",
    "build_messages",
    "comparable",
    "excluded_dois",
    "finding_key",
    "finding_rows",
    "finding_to_node",
    "findings_to_csv",
    "format_trial",
    "load_prompt_set",
    "load_prompt_sets",
    "merge_findings",
    "node_to_finding",
    "node_to_run",
    "normalize_unit",
    "normalize_value",
    "parameter_display",
    "parameters_recorded",
    "parse_answer",
    "parse_prompt_set",
    "passage",
    "prompt_set_path",
    "quote_in_text",
    "read_prompt_set_file",
    "resolve_prompts_dir",
    "retrieval_settings",
    "run_payload",
    "run_to_node",
    "save_prompt_set_file",
    "start",
    "text_revision",
]
