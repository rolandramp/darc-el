"""Benchmark: score the Property Findings of Analysis Runs against the Ground Truth.

Runs are grouped by method x Rendition x model x temperature x max_tokens x top_p x
reasoning_effort x seed x presence_penalty x top_k x use_json_schema x settings (for the
Retrieval Method: Chunk version values, number of Chunks, embedding model and keyword search) x whether the text of
any Document held values read from figures. Runs stored before the
Model Parameters were recorded (max_tokens None) form their own group, with every parameter
"not recorded". Otherwise a None in a nullable parameter was not sent, so runs stored before
that parameter existed group with new runs that do not send it. A None use_json_schema is "not
recorded" and groups with True.

Per run x Property, over the scored Documents (in the run and in the Ground Truth,
minus few-shot example sources):
- Reported: confusion counts, precision, recall, F1, accuracy;
- values (Overpotential, Stability only): a found value matches when it is within
  the tolerance of any Ground Truth value of the same quantity. Value precision is
  over found values with a normalized value; value recall over the distinct Ground
  Truth values per Document and quantity;
- the share of evidence quotes not found verbatim in the text (unverified rate).
A Document x Property without a Finding in the run (it failed) counts as missing,
not as "not reported". A Property without a Ground Truth column only gets a found rate.
A run with no scored Documents gets no rows; when none of the runs has any, there is nothing
to benchmark (`NoGroundTruthInScope`).
"""

from __future__ import annotations

from datetime import datetime, timezone

from analysis import AnalysisRun, AnalysisStore, StoredFinding
from ground_truth import ExpectedFinding, GroundTruth
from infra.llm import ReasoningEffort
from pydantic import BaseModel, Field
from vocabulary import Property, Quantity

# Properties whose reported values are scored against the Ground Truth; the
# others are scored on whether they are Reported only.
VALUE_SCORED_PROPERTIES = frozenset({Property.OVERPOTENTIAL, Property.STABILITY})

VALUE_TOLERANCE = 0.05


class NoGroundTruthInScope(ValueError):
    """None of the runs to benchmark covers a Ground Truth Document that is scored."""

    def __init__(self) -> None:
        super().__init__("No Ground Truth Documents in scope")


def value_matches(found: float, expected: float, tolerance: float = VALUE_TOLERANCE) -> bool:
    return abs(found - expected) <= max(tolerance * abs(expected), 1e-9)


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


class DocumentScore(BaseModel):
    """One Document x Property of one run: the raw material for every metric."""

    run_id: str
    method: str
    rendition: str
    model: str
    temperature: float | None = Field(
        default=None,
        description="None when not sent, or for runs stored before it was recorded.",
    )
    max_tokens: int | None = Field(
        default=None, description="None for runs stored before max_tokens was recorded."
    )
    top_p: float | None = Field(
        default=None, description="None when not sent, or for runs stored before top_p."
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None, description="None when not sent, or for runs stored before reasoning_effort."
    )
    seed: int | None = Field(
        default=None, description="None when not sent, or for runs stored before seed."
    )
    presence_penalty: float | None = Field(
        default=None,
        description="None when not sent, or for runs stored before presence_penalty.",
    )
    top_k: int | None = Field(
        default=None, description="None when not sent, or for runs stored before top_k."
    )
    use_json_schema: bool | None = Field(
        default=None, description="None (not recorded) for runs stored before use_json_schema."
    )
    property: Property
    doi: str
    chunk_version: str | None = Field(
        default=None,
        description="None for the Prompted Method, or for runs stored before it was recorded.",
    )
    settings: str = ""
    figure_documents: int = Field(
        default=0, description="The run's Documents whose text held values read from figures."
    )
    status: str = Field(description="scored, missing (no Finding in the run) or no_ground_truth")
    expected_reported: bool | None = None
    found_reported: bool | None = None
    expected_values: int = 0
    expected_matched: int = 0
    found_values: int = 0
    found_matched: int = 0
    found_unscorable: int = Field(default=0, description="Found values without a normalized value.")
    evidence: int = 0
    evidence_unverified: int = 0


class BenchmarkRow(BaseModel):
    """Metrics for one run x Property."""

    run_id: str
    method: str
    rendition: str
    model: str
    temperature: float | None = Field(
        default=None,
        description="None when not sent, or for runs stored before it was recorded.",
    )
    max_tokens: int | None = Field(
        default=None, description="None for runs stored before max_tokens was recorded."
    )
    top_p: float | None = Field(
        default=None, description="None when not sent, or for runs stored before top_p."
    )
    reasoning_effort: ReasoningEffort | None = Field(
        default=None, description="None when not sent, or for runs stored before reasoning_effort."
    )
    seed: int | None = Field(
        default=None, description="None when not sent, or for runs stored before seed."
    )
    presence_penalty: float | None = Field(
        default=None,
        description="None when not sent, or for runs stored before presence_penalty.",
    )
    top_k: int | None = Field(
        default=None, description="None when not sent, or for runs stored before top_k."
    )
    use_json_schema: bool | None = Field(
        default=None, description="None (not recorded) for runs stored before use_json_schema."
    )
    settings: str
    chunk_version: str | None = Field(
        default=None,
        description="None for the Prompted Method, or for runs stored before it was recorded.",
    )
    figure_documents: int = Field(
        default=0, description="The run's Documents whose text held values read from figures."
    )
    prompt_version: str
    property: Property
    ground_truth: bool = Field(description="The Ground Truth has a column for the Property.")
    documents: int
    missing: int
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    accuracy: float | None = None
    found_rate: float | None = None
    values_found: int = 0
    values_matched: int = 0
    value_precision: float | None = None
    values_expected: int = 0
    values_expected_found: int = 0
    value_recall: float | None = None
    values_unscorable: int = 0
    evidence: int = 0
    evidence_unverified: int = 0
    unverified_rate: float | None = None


class BenchmarkReport(BaseModel):
    created_at: str
    ground_truth: str
    tolerance: float
    excluded_dois: list[str]
    possibly_incomplete: list[str] = Field(
        description="The scored Documents whose PDF has only one page, so may be just a preview: "
        "what they are said not to report may be on the missing pages."
    )
    rows: list[BenchmarkRow]
    documents: list[DocumentScore]


def score_document(
    run: AnalysisRun,
    prop: Property,
    doi: str,
    expected: ExpectedFinding,
    finding: StoredFinding | None,
) -> DocumentScore:
    score = DocumentScore(
        run_id=run.id,
        method=run.method.value,
        rendition=run.rendition.value,
        model=run.model,
        chunk_version=run.chunk_version,
        figure_documents=run.figure_documents,
        temperature=run.temperature,
        max_tokens=run.max_tokens,
        top_p=run.top_p,
        reasoning_effort=run.reasoning_effort,
        seed=run.seed,
        presence_penalty=run.presence_penalty,
        top_k=run.top_k,
        use_json_schema=run.use_json_schema,
        settings=run.settings,
        property=prop,
        doi=doi,
        status="scored" if expected.known else "no_ground_truth",
        expected_reported=expected.reported,
    )
    if finding is None:
        score.status = "missing"
        return score

    score.found_reported = finding.reported
    evidences = [v.evidence for v in finding.values]
    if finding.statement:
        evidences.append(finding.statement.evidence)
    score.evidence = len(evidences)
    score.evidence_unverified = sum(1 for e in evidences if not e.verified)

    if expected.known and prop in VALUE_SCORED_PROPERTIES:
        found_by_quantity: dict[Quantity, list[float]] = {}
        for value in finding.values:
            score.found_values += 1
            if value.normalized_value is None:
                score.found_unscorable += 1
                continue
            found_by_quantity.setdefault(value.quantity, []).append(value.normalized_value)
            targets = expected.values.get(value.quantity, [])
            if any(value_matches(value.normalized_value, e) for e in targets):
                score.found_matched += 1
        for quantity, numbers in expected.values.items():
            found = found_by_quantity.get(quantity, [])
            for number in sorted(set(numbers)):
                score.expected_values += 1
                if any(value_matches(f, number) for f in found):
                    score.expected_matched += 1
    return score


def summarize(
    run: AnalysisRun, prop: Property, scores: list[DocumentScore], known: bool
) -> BenchmarkRow:
    present = [s for s in scores if s.status != "missing"]
    row = BenchmarkRow(
        run_id=run.id,
        method=run.method.value,
        rendition=run.rendition.value,
        model=run.model,
        chunk_version=run.chunk_version,
        figure_documents=run.figure_documents,
        temperature=run.temperature,
        max_tokens=run.max_tokens,
        top_p=run.top_p,
        reasoning_effort=run.reasoning_effort,
        seed=run.seed,
        presence_penalty=run.presence_penalty,
        top_k=run.top_k,
        use_json_schema=run.use_json_schema,
        settings=run.settings,
        prompt_version=run.prompt_versions.get(prop, ""),
        property=prop,
        ground_truth=known,
        documents=len(scores),
        missing=len(scores) - len(present),
    )
    row.found_rate = _ratio(sum(1 for s in present if s.found_reported), len(present))
    if known:
        for s in present:
            if s.found_reported and s.expected_reported:
                row.tp += 1
            elif s.found_reported:
                row.fp += 1
            elif s.expected_reported:
                row.fn += 1
            else:
                row.tn += 1
        row.precision = _ratio(row.tp, row.tp + row.fp)
        row.recall = _ratio(row.tp, row.tp + row.fn)
        if row.precision is not None and row.recall is not None and row.precision + row.recall:
            row.f1 = round(2 * row.precision * row.recall / (row.precision + row.recall), 4)
        row.accuracy = _ratio(row.tp + row.tn, len(present))
    if known and prop in VALUE_SCORED_PROPERTIES:
        row.values_found = sum(s.found_values for s in present)
        row.values_unscorable = sum(s.found_unscorable for s in present)
        row.values_matched = sum(s.found_matched for s in present)
        row.value_precision = _ratio(row.values_matched, row.values_found - row.values_unscorable)
        row.values_expected = sum(s.expected_values for s in present)
        row.values_expected_found = sum(s.expected_matched for s in present)
        row.value_recall = _ratio(row.values_expected_found, row.values_expected)
    row.evidence = sum(s.evidence for s in present)
    row.evidence_unverified = sum(s.evidence_unverified for s in present)
    row.unverified_rate = _ratio(row.evidence_unverified, row.evidence)
    return row


class BenchmarkService:
    def __init__(
        self,
        store: AnalysisStore,
        ground_truth: GroundTruth,
        excluded_dois: set[str] | None = None,
        possibly_incomplete: set[str] | None = None,
    ) -> None:
        self.store = store
        self.ground_truth = ground_truth
        self.excluded_dois = excluded_dois or set()
        self.possibly_incomplete = possibly_incomplete or set()

    def latest_run_ids(self) -> list[str]:
        """The newest completed run per method x Rendition x model x temperature x max_tokens
        x top_p x reasoning_effort x seed x presence_penalty x top_k x use_json_schema x settings
        x whether any Document had figure values.

        Runs stored before the Model Parameters were recorded (None) form their own group; a
        None in a later nullable parameter is "not sent", whether the run predates it or not.
        A None use_json_schema (not recorded) counts as on, as in `finding_key`. Runs stored before
        figure values existed count as without.
        """
        chosen: dict[tuple[object, ...], str] = {}
        for run in self.store.list_runs():  # newest first
            group = (
                run.method.value,
                run.rendition.value,
                run.model,
                run.temperature,
                run.max_tokens,
                run.top_p,
                run.reasoning_effort,
                run.seed,
                run.presence_penalty,
                run.top_k,
                run.use_json_schema is not False,
                run.settings,
                run.figure_documents > 0,
            )
            if run.state == "completed" and group not in chosen:
                chosen[group] = run.id
        return list(chosen.values())

    def benchmark(self, run_ids: list[str]) -> BenchmarkReport:
        if not run_ids:
            raise ValueError("no Analysis Runs to benchmark")
        rows: list[BenchmarkRow] = []
        documents: list[DocumentScore] = []
        in_scope = False
        for run_id in run_ids:
            run = self.store.get_run(run_id)
            if run is None:
                raise ValueError(f"no Analysis Run with id {run_id}")
            findings = {(f.doi, f.property): f for f in self.store.run_findings(run_id)}
            scored = [
                doi
                for doi in run.dois
                if doi in self.ground_truth.papers and doi not in self.excluded_dois
            ]
            if not scored:
                continue
            in_scope = True
            for prop in run.properties:
                known = prop in self.ground_truth.covered_properties
                scores = [
                    score_document(
                        run,
                        prop,
                        doi,
                        self.ground_truth.expected(doi, prop),
                        findings.get((doi, prop)),
                    )
                    for doi in scored
                ]
                documents.extend(scores)
                rows.append(summarize(run, prop, scores, known))
        if not in_scope:
            raise NoGroundTruthInScope()
        return BenchmarkReport(
            created_at=datetime.now(timezone.utc).isoformat(),
            ground_truth=self.ground_truth.source,
            tolerance=VALUE_TOLERANCE,
            excluded_dois=sorted(self.excluded_dois),
            possibly_incomplete=sorted(self.possibly_incomplete & {d.doi for d in documents}),
            rows=rows,
            documents=documents,
        )
