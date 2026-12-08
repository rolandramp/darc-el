"""Benchmark: score the Property Findings of Analysis Runs against the Ground Truth.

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
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from core.property_analysis import (
    VALUE_SCORED_PROPERTIES,
    AnalysisRun,
    Property,
    Quantity,
    StoredFinding,
)
from pydantic import BaseModel, Field
from service.analysis_store import AnalysisStore
from service.ground_truth_service import ExpectedFinding, GroundTruth

VALUE_TOLERANCE = 0.05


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
    property: Property
    doi: str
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
    settings: str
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
        self, store: AnalysisStore, ground_truth: GroundTruth, excluded_dois: set[str] | None = None
    ) -> None:
        self.store = store
        self.ground_truth = ground_truth
        self.excluded_dois = excluded_dois or set()

    def latest_run_ids(self) -> list[str]:
        """The newest completed run per method x Rendition x model."""
        chosen: dict[tuple[str, str, str], str] = {}
        for run in self.store.list_runs():  # newest first
            group = (run.method.value, run.rendition.value, run.model)
            if run.state == "completed" and group not in chosen:
                chosen[group] = run.id
        return list(chosen.values())

    def benchmark(self, run_ids: list[str]) -> BenchmarkReport:
        if not run_ids:
            raise ValueError("no Analysis Runs to benchmark")
        rows: list[BenchmarkRow] = []
        documents: list[DocumentScore] = []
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
        return BenchmarkReport(
            created_at=datetime.now(timezone.utc).isoformat(),
            ground_truth=self.ground_truth.source,
            tolerance=VALUE_TOLERANCE,
            excluded_dois=sorted(self.excluded_dois),
            rows=rows,
            documents=documents,
        )


def _csv(models: list[BaseModel], columns: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for item in models:
        data = item.model_dump(mode="json")
        writer.writerow({c: "" if data.get(c) is None else data[c] for c in columns})
    return buffer.getvalue()


def rows_to_csv(report: BenchmarkReport) -> str:
    return _csv(report.rows, list(BenchmarkRow.model_fields))


def documents_to_csv(report: BenchmarkReport) -> str:
    return _csv(report.documents, list(DocumentScore.model_fields))


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def format_report(report: BenchmarkReport) -> str:
    """A compact table for the CLI."""
    header = (
        f"{'method/rendition':18} {'property':19} {'docs':>4} {'miss':>4} "
        f"{'P':>5} {'R':>5} {'F1':>5} {'acc':>5} {'found':>5} "
        f"{'valP':>5} {'valR':>5} {'unver':>5}"
    )
    lines = [header, "-" * len(header)]
    for row in report.rows:
        lines.append(
            f"{row.method + '/' + row.rendition:18} {row.property.value:19} "
            f"{row.documents:>4} {row.missing:>4} "
            f"{_cell(row.precision):>5} {_cell(row.recall):>5} {_cell(row.f1):>5} "
            f"{_cell(row.accuracy):>5} {_cell(row.found_rate):>5} "
            f"{_cell(row.value_precision):>5} {_cell(row.value_recall):>5} "
            f"{_cell(row.unverified_rate):>5}"
        )
    models = sorted({row.model for row in report.rows})
    lines.append("")
    lines.append(f"model: {', '.join(models)} · value tolerance ±{report.tolerance:.0%}")
    if report.excluded_dois:
        lines.append(f"excluded (few-shot sources): {', '.join(report.excluded_dois)}")
    return "\n".join(lines)
