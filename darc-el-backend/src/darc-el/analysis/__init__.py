"""Analysis: finding Properties in Documents with the chat model.

The Prompt Sets (loading, editing with version conflicts, their few-shot DOIs, and their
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
from .history_zip import (
    ExportRefused,
    HistoryZipInvalid,
    NothingToExport,
    export_history,
    read_history_file,
    read_seed,
)
from .methods import PROMPTED_SETTINGS, MethodBuilder, TextChanges
from .models import (
    ANSWER_FORMAT,
    ASK_AGAIN_FIELD,
    ECONOMIC_ASSESSMENTS,
    NO_ASSESSMENT,
    NOT_SENT,
    NULLABLE_PARAMETERS,
    PROMPT_NUMBERS_FIELD,
    RECORDED_PARAMETERS,
    AnalysisRun,
    AnalysisRunRequest,
    AnswerValue,
    Evidence,
    FindingOutcome,
    FindingStatus,
    ParameterOverrides,
    PromptNumbers,
    PropertyAnswer,
    PropertyFinding,
    PropertyValue,
    RecordedParameters,
    RunScope,
    RunState,
    Statement,
    StoredFinding,
    StoredFindingsChoice,
    check_ask_again,
    finding_key,
    json_schema_display,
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
    FewShotExample,
    ImportConflict,
    ImportResult,
    PromptSet,
    PromptSetConflict,
    PromptSetNotFound,
    PromptSetRepository,
    PromptSetVersion,
    SaveResult,
    excluded_dois,
    parse_prompt_set,
    versions_used,
)
from .prompt_store import SEED_ZIP, Neo4jPromptSetRepository
from .prompted import (
    MethodResult,
    PageOutcome,
    PromptedMethod,
    answer_to_finding,
    merge_findings,
)
from .retrieval import DEFAULT_TOP_K, RetrievalMethod, RetrievalSettings, passage
from .retrieval_check import (
    RetrievalCheck,
    RetrievalCheckReport,
    format_retrieval_check,
    prompted_findings,
)
from .retrieval_options import KEYWORD_SEARCH_FIELD, RetrievalOption
from .runs import FINDING_ERRORS, AnalysisRunService, RunCancelled, seed_in_use
from .store import AnalysisStore, FindingRef, InMemoryAnalysisStore
from .trial import PromptTrialRequest, PromptTrialResult, PromptTrialService, format_trial
from .units import normalize_unit, normalize_value
from .value_text import ValueFinder, value_in_text

__all__ = [
    "ANSWER_FORMAT",
    "ASK_AGAIN_FIELD",
    "CSV_COLUMNS",
    "DEFAULT_TOP_K",
    "ECONOMIC_ASSESSMENTS",
    "FINDING_ERRORS",
    "KEYWORD_SEARCH_FIELD",
    "KIND",
    "NO_ASSESSMENT",
    "NOT_SENT",
    "NULLABLE_PARAMETERS",
    "PROMPTED_SETTINGS",
    "PROMPT_NUMBERS_FIELD",
    "RECORDED_PARAMETERS",
    "SEED_ZIP",
    "AnalysisRun",
    "AnalysisRunRequest",
    "AnalysisRunService",
    "AnalysisStore",
    "AnalysisWorkspace",
    "AnswerValue",
    "AskError",
    "Evidence",
    "EvidenceChecker",
    "ExportRefused",
    "FewShotExample",
    "FindingOutcome",
    "FindingRef",
    "FindingStatus",
    "HistoryZipInvalid",
    "ImportConflict",
    "ImportResult",
    "InMemoryAnalysisStore",
    "MethodBuilder",
    "MethodResult",
    "Neo4jAnalysisStore",
    "Neo4jPromptSetRepository",
    "NothingToExport",
    "PageOutcome",
    "ParameterOverrides",
    "PromptNumbers",
    "PromptSet",
    "PromptSetConflict",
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
    "RecordedParameters",
    "RetrievalCheck",
    "RetrievalCheckReport",
    "RetrievalMethod",
    "RetrievalSettings",
    "RetrievalOption",
    "RunCancelled",
    "RunScope",
    "RunState",
    "SaveResult",
    "Statement",
    "StoredFinding",
    "StoredFindingsChoice",
    "TextChanges",
    "ValueFinder",
    "answer_schema",
    "answer_to_finding",
    "build_messages",
    "check_ask_again",
    "comparable",
    "excluded_dois",
    "export_history",
    "finding_key",
    "finding_rows",
    "finding_to_node",
    "findings_to_csv",
    "format_retrieval_check",
    "format_trial",
    "json_schema_display",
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
    "prompted_findings",
    "quote_in_text",
    "read_history_file",
    "read_seed",
    "run_payload",
    "run_to_node",
    "seed_in_use",
    "start",
    "value_in_text",
    "versions_used",
]
