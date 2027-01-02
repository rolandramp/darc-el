"""The models of Analysis: model answers, Property Findings and Analysis Runs."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Annotated, Any, Literal, TypeGuard

from indexing import CHUNKING_FIELD
from infra.llm import ReasoningEffort
from pydantic import BaseModel, Field, computed_field, model_validator
from vocabulary import PROPERTY_QUANTITIES, AnalysisMethod, Property, Quantity, Rendition

from .retrieval_options import KEYWORD_SEARCH_FIELD

# Version of how a Prompt Set is put to the model (message layout, JSON schema, field
# order). It is part of every Prompt Set's fingerprint, so changing the format gives
# new Findings instead of reusing ones asked the old way.
# 2: `reported` moved after the evidence; Economic Viability answers classify the
#    assessment first (ECONOMIC_ASSESSMENTS).
ANSWER_FORMAT = 2

# What an Economic Viability answer rests on. "none" means not reported, whatever
# else the answer says: small models otherwise call any good result "viable".
NO_ASSESSMENT = "none"
ECONOMIC_ASSESSMENTS = (
    "cost or price figure",
    "cost comparison",
    "precious-metal saving",
    NO_ASSESSMENT,
)


def _check_quantities(prop: Property, quantities: list[Quantity]) -> None:
    allowed = PROPERTY_QUANTITIES[prop]
    wrong = [q.value for q in quantities if q not in allowed]
    if wrong:
        raise ValueError(
            f"quantities {wrong} do not belong to property {prop.value}; "
            f"allowed: {[q.value for q in allowed]}"
        )


# --- What the chat model answers (also the shape of few-shot example answers) ---


class AnswerValue(BaseModel):
    quantity: Quantity
    value: float | None = None
    unit: str | None = None
    material: str | None = None
    conditions: str | None = None
    evidence: str = Field(min_length=1, description="Exact quote from the text.")


class PropertyAnswer(BaseModel):
    """One model answer about one Property for one piece of text."""

    reported: bool
    values: list[AnswerValue] = Field(default_factory=list)
    statement: str | None = None
    statement_evidence: str | None = None
    assessment: str | None = Field(
        default=None,
        description="Economic Viability only: what the statement rests on (ECONOMIC_ASSESSMENTS).",
    )

    @model_validator(mode="after")
    def _consistent(self) -> "PropertyAnswer":
        if self.assessment is not None and self.assessment not in ECONOMIC_ASSESSMENTS:
            raise ValueError(f"assessment must be one of {', '.join(ECONOMIC_ASSESSMENTS)}")
        if self.reported and self.assessment == NO_ASSESSMENT:
            raise ValueError(f"a reported answer cannot have assessment {NO_ASSESSMENT!r}")
        if not self.reported and (self.values or self.statement):
            raise ValueError("an answer that is not reported must not carry values or a statement")
        if self.statement and not self.statement_evidence:
            raise ValueError("a statement needs statement_evidence")
        return self

    def check_for(self, prop: Property) -> None:
        _check_quantities(prop, [v.quantity for v in self.values])

    def evidence_quotes(self) -> list[str]:
        quotes = [v.evidence for v in self.values]
        if self.statement_evidence:
            quotes.append(self.statement_evidence)
        return quotes


# --- What the system keeps after checking the answers ---


class Evidence(BaseModel):
    quote: str
    page: int | None = None
    verified: bool = Field(
        default=False, description="The quote was found verbatim in the text the model was shown."
    )
    from_figure: bool = Field(
        default=False,
        description=(
            "Verified, but only among the values read from a figure: a model read that text from "
            "the image."
        ),
    )


class PropertyValue(BaseModel):
    quantity: Quantity
    value: float | None = None
    unit: str | None = None
    normalized_value: float | None = Field(
        default=None, description="value converted to the quantity's normalized unit."
    )
    material: str | None = None
    conditions: str | None = None
    evidence: Evidence


class Statement(BaseModel):
    text: str
    evidence: Evidence


class PropertyFinding(BaseModel):
    """The result for one Property in one Document."""

    doi: str
    property: Property
    reported: bool
    values: list[PropertyValue] = Field(default_factory=list)
    statement: Statement | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "PropertyFinding":
        if not self.reported and (self.values or self.statement):
            raise ValueError("a finding that is not reported must not carry values or a statement")
        _check_quantities(self.property, [v.quantity for v in self.values])
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def verified(self) -> bool:
        """Every evidence quote was found in the source text."""
        evidences = [v.evidence for v in self.values]
        if self.statement:
            evidences.append(self.statement.evidence)
        return all(e.verified for e in evidences)


# --- Analysis Runs ---


def finding_key(
    doi: str,
    prop: Property,
    method: AnalysisMethod,
    rendition: Rendition,
    model: str,
    prompt_version: str,
    settings: str = "",
    *,
    temperature: float | None,
    max_tokens: int,
    top_p: float | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    seed: int | None = None,
    presence_penalty: float | None = None,
    top_k: int | None = None,
    use_json_schema: bool | None = True,
    text_hash: str | None = None,
) -> str:
    """Identity of a stored Finding: the same inputs give the same answer, so an Analysis Run
    reuses a stored Finding with this key instead of asking again.
    `settings` holds the method's own inputs, e.g. the embedding model and how many Chunks to
    retrieve (its own top_k); the argument `top_k` is the chat model's sampling parameter.
    The keyword arguments are the requested Model Parameters; a raised retry budget does not
    change them. A nullable parameter is hashed only when it is sent (not None), and
    `use_json_schema` only when it is off (None, not recorded, counts as on), so the keys of
    Findings stored before they were part of it stay valid. For the same reason `text_hash`, the
    hash of the text the answer comes from, is left out for a text that has none."""
    parts = [doi, prop.value, method.value, rendition.value, model, prompt_version, settings]
    if temperature is not None:
        parts.append(repr(float(temperature)))
    parts.append(str(max_tokens))
    if top_p is not None:
        parts.append(f"top_p={float(top_p)!r}")
    if reasoning_effort is not None:
        parts.append(f"reasoning_effort={reasoning_effort}")
    if seed is not None:
        parts.append(f"seed={seed}")
    if presence_penalty is not None:
        parts.append(f"presence_penalty={float(presence_penalty)!r}")
    if top_k is not None:
        parts.append(f"top_k={top_k}")
    if use_json_schema is False:
        parts.append("use_json_schema=False")
    if text_hash is not None:
        parts.append(f"text={text_hash}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


NOT_SENT = "–"


def parameters_recorded(max_tokens: int | None) -> TypeGuard[int]:
    """Whether a stored run, Finding or Benchmark group recorded its Model Parameters.
    Records stored before Model Parameters were recorded have `max_tokens` None: all their
    parameters are "not recorded". Otherwise a None in one of NULLABLE_PARAMETERS means
    "not sent"."""
    return max_tokens is not None


def parameter_display(value: object, *, max_tokens: int | None, not_recorded: str) -> object:
    """A Model Parameter for display: `not_recorded` when the record has no recorded
    parameters, NOT_SENT for a None that was not sent, otherwise the value."""
    if not parameters_recorded(max_tokens):
        return not_recorded
    return NOT_SENT if value is None else value


def json_schema_display(use_json_schema: bool | None, *, not_recorded: str) -> object:
    """`use_json_schema` for display. It is always sent or not by our own choice, so None only
    ever means `not_recorded`, never NOT_SENT, whatever else the record holds."""
    return not_recorded if use_json_schema is None else use_json_schema


class RecordedParameters(BaseModel):
    """The requested Model Parameters, as Analysis Runs, Findings and Benchmark rows record them."""

    temperature: float | None = Field(
        default=None,
        description=(
            "None when not sent, or for records stored before temperature was recorded "
            "(max_tokens None)."
        ),
    )
    max_tokens: int | None = Field(
        default=None,
        description=(
            "The requested token budget, not a raised retry budget; None for records stored "
            "before max_tokens was recorded."
        ),
    )
    top_p: float | None = Field(
        default=None, description="None when not sent, or for records stored before top_p."
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None,
        description="None when not sent, or for records stored before reasoning_effort.",
    )
    seed: int | None = Field(
        default=None, description="None when not sent, or for records stored before seed."
    )
    presence_penalty: float | None = Field(
        default=None,
        description="None when not sent, or for records stored before presence_penalty.",
    )
    top_k: int | None = Field(
        default=None, description="None when not sent, or for records stored before top_k."
    )
    use_json_schema: bool | None = Field(
        default=None,
        description=(
            "Whether the answer's JSON schema was sent; None (not recorded) for records stored "
            "before use_json_schema."
        ),
    )

    def recorded_parameters(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in RECORDED_PARAMETERS}


RECORDED_PARAMETERS = tuple(RecordedParameters.model_fields)


class StoredFinding(RecordedParameters, PropertyFinding):
    """A Property Finding with the inputs that produced it."""

    key: str
    file_name: str = Field(default="", description="PDF file name of the Document.")
    method: AnalysisMethod
    rendition: Rendition
    model: str
    prompt_version: str
    settings: str = ""
    text_hash: str | None = Field(
        default=None,
        description=(
            "Hash of the Rendition's text the answer comes from (for the Retrieval Method, the "
            "text its Chunks were cut from); None for a text without text_version."
        ),
    )
    pages_asked: int = Field(default=0, description="Model calls made for this Finding.")
    pages_failed: int = 0
    duration_s: float = 0.0
    created_at: str = ""
    trace_id: str | None = Field(
        default=None,
        description=(
            "The Langfuse Trace whose calls produced this Finding; None when untraced, or for "
            "Findings stored before Trace ids were."
        ),
    )
    own_trace: bool = Field(
        default=False,
        description=(
            "Whether that Trace holds this Finding only. False when untraced, and for Findings "
            "from when one Trace held every Property of a Document."
        ),
    )
    shown_text: str | None = Field(
        default=None,
        exclude=True,  # about 10,000 characters: only the store writes it, no API answer holds it
        description=(
            "Retrieval Method: the passage the model was shown. None for the Prompted Method, "
            "which is shown every page, and for Findings stored before it was kept."
        ),
    )


# Which Documents a run was asked to cover: the whole Corpus, the Ground Truth
# Documents, or a list of DOIs given by hand.
RunScope = Literal["corpus", "ground_truth", "custom"]


class ParameterOverrides(BaseModel):
    """The Model Parameters a request may override; every request that starts runs takes them."""

    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Missing = the chat model's registry value; null = not sent.",
    )
    max_tokens: int | None = Field(
        default=None, ge=1, description="Missing or null = the chat model's registry value."
    )
    top_p: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Missing = the chat model's registry value; null = not sent.",
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None, description="Missing = the chat model's registry value; null = not sent."
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Tells repeated runs apart; identical output is not promised. "
            "Missing = the chat model's registry value; null = not sent."
        ),
    )
    presence_penalty: float | None = Field(
        default=None,
        ge=-2.0,
        le=2.0,
        description=(
            "Missing = the chat model's registry value; null = not sent. 0 is a sent value."
        ),
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        description="Missing = the chat model's registry value; null = not sent.",
    )

    def nullable_overrides(self) -> dict[str, Any]:
        """The overrides of NULLABLE_PARAMETERS given: a field present as null is an override
        to "not sent", a missing field is no override."""
        return {
            name: getattr(self, name)
            for name in NULLABLE_PARAMETERS
            if name in self.model_fields_set
        }


# The Model Parameters that may be None, "not sent".
NULLABLE_PARAMETERS = tuple(
    name for name in ParameterOverrides.model_fields if name != "max_tokens"
)


# The Prompt Set Version numbers chosen in a run or pipeline request.
PromptNumbers = dict[Property, Annotated[int, Field(ge=1)]]
PROMPT_NUMBERS_FIELD = (
    'Prompt Set Version number per Property, for example {"stability": 2}; a Property that is '
    "left out uses its latest version."
)


ASK_AGAIN_FIELD = (
    "Ask the model again and keep the stored Findings: the run gets a `seed` that no stored run or "
    "Finding has. A `seed` given as well is used instead, and refused when a stored Finding that "
    "the run would reuse has it. Not together with overwriting Findings."
)


class StoredFindingsChoice(Enum):
    """What a run does with a stored Finding that has its inputs."""

    REUSE = "reuse"
    KEEP = "keep"  # ask again with another seed, and never touch it
    REPLACE = "replace"


def check_ask_again(request: ParameterOverrides, *, ask_again: bool, overwrite: bool) -> None:
    """ValueError when asking again contradicts the rest of the request."""
    if not ask_again:
        return
    if overwrite:
        raise ValueError(
            "asking again and keeping the stored Findings cannot be combined with overwriting them"
        )
    if "seed" in request.model_fields_set and request.seed is None:
        raise ValueError(
            "asking again and keeping the stored Findings needs a seed, but the request says that "
            "the seed is not sent"
        )


class AnalysisRunRequest(ParameterOverrides):
    method: AnalysisMethod = AnalysisMethod.PROMPTED
    rendition: Rendition = Rendition.OCR
    model: str | None = Field(default=None, description="Chat model; empty = the default model.")
    properties: list[Property] = Field(default_factory=lambda: list(Property), min_length=1)
    dois: list[str] | None = Field(
        default=None,
        description=(
            "Documents to analyse; empty = every Document with this Rendition in the scope."
        ),
    )
    scope: RunScope | None = Field(
        default=None,
        description=(
            "corpus: every Document; ground_truth: the Ground Truth Documents; custom: the DOIs "
            "given. Empty = custom when DOIs are given, otherwise ground_truth."
        ),
    )
    overwrite: bool = Field(
        default=False,
        description=(
            "Ask the model again even when a matching Finding is stored. The new answer replaces "
            "that Finding, also in the older runs that include it."
        ),
    )
    ask_again: bool = Field(default=False, description=ASK_AGAIN_FIELD)
    chunking: str | None = Field(
        default=None, description=f"{CHUNKING_FIELD} The Prompted Method ignores it."
    )
    keyword_search: bool = Field(default=False, description=KEYWORD_SEARCH_FIELD)
    prompt_numbers: PromptNumbers = Field(default_factory=dict, description=PROMPT_NUMBERS_FIELD)

    @model_validator(mode="after")
    def _ask_again_possible(self) -> AnalysisRunRequest:
        check_ask_again(self, ask_again=self.ask_again, overwrite=self.overwrite)
        return self

    @property
    def stored_findings(self) -> StoredFindingsChoice:
        if self.ask_again:
            return StoredFindingsChoice.KEEP
        return StoredFindingsChoice.REPLACE if self.overwrite else StoredFindingsChoice.REUSE


FindingStatus = Literal["analysed", "reused", "failed"]
RunState = Literal["running", "completed", "failed", "cancelled"]


class FindingOutcome(BaseModel):
    doi: str
    property: Property
    status: FindingStatus
    key: str | None = None
    reported: bool | None = None
    verified: bool | None = None
    error: str | None = None
    duration_s: float = 0.0
    figure_values: bool = Field(
        default=False, description="The text used holds values read from figures."
    )


class AnalysisRun(RecordedParameters):
    id: str
    method: AnalysisMethod
    rendition: Rendition
    model: str
    settings: str = ""
    chunk_version: str | None = Field(
        default=None,
        description=(
            "Name of the Chunk version searched, when the run was planned; None for the "
            "Prompted Method, or for runs stored before it was recorded."
        ),
    )
    keyword_search: bool = Field(
        default=False,
        description="Retrieval Method: whether the Chunks were also ranked by keyword.",
    )
    properties: list[Property]
    prompt_versions: dict[Property, str]
    prompt_numbers: dict[Property, int] = Field(
        default_factory=dict,
        description=(
            "The number of the Prompt Set Version each Property used; empty for runs stored "
            "before Prompt Sets were versioned in Neo4j."
        ),
    )
    dois: list[str]
    scope: RunScope | None = Field(
        default=None, description="None for runs recorded before scopes were stored."
    )
    state: RunState = "running"
    message: str = ""
    started_at: str
    finished_at: str | None = None
    traced: bool | None = Field(
        default=None,
        description=(
            "Whether the run's model calls were traced in Langfuse: set when the run is "
            "planned; None for runs stored before it was recorded."
        ),
    )
    outcomes: list[FindingOutcome] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def figure_documents(self) -> int:
        """In how many Documents the text used held values read from figures; 0 for older runs."""
        return len({outcome.doi for outcome in self.outcomes if outcome.figure_values})

    @property
    def group(self) -> str:
        """The same for runs that are repeats of each other, of which only the newest counts as
        the latest: same method, Rendition, model, Model Parameters, settings (for the Retrieval
        Method: Chunk version values, number of Chunks, embedding model and keyword search) and
        Prompt Set Version tags of all their Properties (the tags, not the numbers, which old
        runs lack), so a run over fewer Properties is in a group of its own.

        Runs stored before the Model Parameters were recorded (max_tokens None) form their own
        group; a None in a later nullable parameter is "not sent", whether the run predates it or
        not. A None use_json_schema (not recorded) counts as on, as in `finding_key`.
        """
        parameters = self.recorded_parameters()
        parameters["use_json_schema"] = self.use_json_schema is not False
        parts = [
            self.method.value,
            self.rendition.value,
            self.model,
            parameters,
            self.settings,
            sorted((prop.value, tag) for prop, tag in self.prompt_versions.items()),
        ]
        return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:24]

    @property
    def total(self) -> int:
        return len(self.dois) * len(self.properties)

    def summary(self) -> dict[str, int]:
        counts = {"total": self.total, "analysed": 0, "reused": 0, "failed": 0}
        for outcome in self.outcomes:
            counts[outcome.status] += 1
        return counts
