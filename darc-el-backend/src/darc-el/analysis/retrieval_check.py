"""The retrieval check: how often retrieval finds a value or quote we know, without a chat model.

It looks for two kinds of target, per Document and Property: Ground Truth values, written with
their unit, and the Verified quotes of stored Prompted Findings of the same Rendition. A target is
found when one retrieved Chunk contains it, so one cut in two by a Chunk border is missed. A
target the Rendition doesn't contain is counted apart: no Chunk could hold it. "The Rendition" is
the text both Analysis Methods read, without its back matter.

Chunks are cut and embedded in memory, and ranked by the Retrieval Method's own code. An option from
`retrieval_options` can be tried on top of that ranking.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from corpus import RenditionStore, fingerprint, pdf_page_count
from ground_truth import GroundTruth
from indexing import (
    ChunkVersion,
    InMemoryChunkStore,
    RenditionIndexService,
    RetrievedChunk,
)
from infra.doi import normalize_doi
from infra.errors import Unavailable
from pydantic import BaseModel, Field
from vocabulary import AnalysisMethod, Property, Quantity, Rendition

from .evidence import EvidenceChecker, comparable
from .models import StoredFinding
from .prompt_sets import PromptSetVersion
from .retrieval import DEFAULT_TOP_K, query_vectors, rank_chunks
from .retrieval_options import RetrievalOption, retrieve_with
from .store import AnalysisStore
from .value_text import ValueFinder

TOP_KS = (4, 8, 12, 16)
# 8 Chunks of 1,200 characters. The same for every Chunk version, so that they compare.
BUDGET_CHARACTERS = 9600

TargetKind = Literal["value", "quote"]

_UNIT_LABELS = {
    Quantity.OVERPOTENTIAL_MV: "mV",
    Quantity.ACTIVATION_ENERGY_KJ_MOL: "kJ/mol",
    Quantity.DURATION_H: "h",
    Quantity.CYCLES: "cycles",
    Quantity.PERFORMANCE_LOSS_PCT: "% performance loss",
    Quantity.CATALYST_LOSS_PCT: "% catalyst loss",
}


class Target(BaseModel):
    """What retrieval should find, and where it was found."""

    rendition: Rendition
    doi: str
    property: Property
    kind: TargetKind
    quantity: Quantity | None = None
    value: float | None = Field(default=None, description="In the Quantity's normalized unit.")
    quote: str | None = None
    pages: list[int] = Field(
        default_factory=list, description="Pages with the target; empty = not in the text."
    )
    rank: int | None = Field(
        default=None, description="Best rank that gives a Chunk containing it; None = in no Chunk."
    )
    in_budget: bool = False

    def describe(self) -> str:
        if self.kind == "quote":
            return f'"{" ".join((self.quote or "").split())}"'
        return f"{self.value:g} {_UNIT_LABELS[self.quantity]}"

    def found_in_top(self, top_k: int) -> bool:
        return self.rank is not None and self.rank <= top_k


class CheckRow(BaseModel):
    rendition: Rendition
    property: Property
    kind: TargetKind
    targets: int
    not_in_text: int
    in_text: int
    found_in_top: dict[int, int]
    found_in_budget: int


class CheckedDocument(BaseModel):
    rendition: Rendition
    doi: str
    fingerprint: str = Field(description="Of the Markdown Rendition the Chunks were cut from.")
    chunks: int


class RetrievalCheckReport(BaseModel):
    """The result, with everything it depends on. It holds no time: the same inputs give the
    same report."""

    chunk_version: str
    chunks: str = Field(description="The Chunk version's effective values.")
    cleanup: bool = Field(description="Whether the version's cleanup was on.")
    option: RetrievalOption | None = Field(
        default=None, description="What was tried on top of the Retrieval Method's own ranking."
    )
    embedding_model: str
    prompt_versions: dict[Property, str]
    queries: dict[Property, list[str]]
    budget_characters: int = BUDGET_CHARACTERS
    without_neo4j: str | None = Field(
        default=None, description="Why Neo4j could not be read; the targets then have no quotes."
    )
    seeded_prompt_sets: list[Property] = Field(
        description="Properties whose queries come from config/prompts, not from Neo4j."
    )
    left_out: dict[Rendition, list[str]] = Field(
        description="Ground Truth Documents, and Documents with quotes, without the Rendition."
    )
    one_page_pdfs: list[str] = Field(
        description="Among the Ground Truth Documents and the checked ones, left out or not."
    )
    documents: list[CheckedDocument]
    rows: list[CheckRow]
    targets: list[Target]


def prompted_findings(store: AnalysisStore) -> list[StoredFinding]:
    """Every Finding of the stored Prompted Method runs, once."""
    findings: dict[str, StoredFinding] = {}
    for run in store.list_runs():
        if run.method is AnalysisMethod.PROMPTED:
            findings.update((finding.key, finding) for finding in store.run_findings(run.id))
    return list(findings.values())


def value_targets(truth: GroundTruth, rendition: Rendition) -> list[Target]:
    """Each distinct Ground Truth value per Document and Quantity."""
    return [
        Target(
            rendition=rendition,
            doi=doi,
            property=prop,
            kind="value",
            quantity=quantity,
            value=value,
        )
        for doi in truth.dois()
        for prop in Property
        for quantity, values in truth.expected(doi, prop).values.items()
        for value in sorted(set(values))
    ]


def quote_targets(findings: Sequence[StoredFinding], rendition: Rendition) -> list[Target]:
    """Each Verified quote per Document and Property; quotes that compare equal are one."""
    quotes: dict[tuple[str, Property, str], str] = {}
    for finding in findings:
        if finding.method is not AnalysisMethod.PROMPTED or finding.rendition is not rendition:
            continue
        evidences = [value.evidence for value in finding.values]
        if finding.statement:
            evidences.append(finding.statement.evidence)
        for evidence in evidences:
            if evidence.verified:
                key = (normalize_doi(finding.doi), finding.property, comparable(evidence.quote))
                # The same spelling whatever order the Findings come in.
                quotes[key] = min(quotes.get(key, evidence.quote), evidence.quote)
    return [
        Target(rendition=rendition, doi=doi, property=prop, kind="quote", quote=quote)
        for (doi, prop, _), quote in sorted(quotes.items())
    ]


class _Text:
    """A piece of text targets are looked for in."""

    def __init__(self, text: str) -> None:
        self._values = ValueFinder(text)
        self._quotes = EvidenceChecker(text)

    def contains(self, target: Target) -> bool:
        if target.kind == "quote":
            return self._quotes.contains(target.quote)
        return self._values.contains(target.quantity, target.value)


class _OneAtATime:
    """Embeds every Chunk in a request of its own. Texts the embedding server works on together
    change each other's vectors slightly, differently each time, and that swaps close ranks."""

    def __init__(self, embedder: Any) -> None:
        self._embedder = embedder
        self.model_name = embedder.model_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embedder.embed_documents([text])[0] for text in texts]


def within_budget(ranked: Sequence[RetrievedChunk], characters: int) -> list[str]:
    """The best Chunks' text up to `characters`, the last one cut off there, so that every
    Chunk size gets exactly the same amount of text."""
    texts: list[str] = []
    for chunk in ranked:
        if characters <= 0:
            break
        texts.append(chunk.text[:characters])
        characters -= len(chunk.text)
    return texts


class RetrievalCheck:
    def __init__(
        self,
        renditions: RenditionStore,
        embedder: Any,
        ground_truth: GroundTruth | None,
        prompt_sets: Mapping[Property, PromptSetVersion],
        version: ChunkVersion,
        findings: Sequence[StoredFinding] = (),
        pdfs: Mapping[str, Path] | None = None,
        without_neo4j: str | None = None,
        seeded: Collection[Property] = (),
        option: RetrievalOption | None = None,
    ) -> None:
        self.renditions = renditions
        self.embedder = embedder
        self.ground_truth = ground_truth
        self.prompt_sets = prompt_sets
        self.version = version
        self.findings = findings
        self.pdfs = pdfs or {}
        self.without_neo4j = without_neo4j
        self.seeded = seeded
        self.option = option
        self._vectors: dict[Property, list[list[float]]] = {}

    def run(
        self,
        renditions: Sequence[Rendition] = tuple(Rendition),
        dois: Sequence[str] | None = None,
        on_progress: Callable[[CheckedDocument, int, int], None] | None = None,
    ) -> RetrievalCheckReport:
        """ValueError when there is nothing to look for, Unavailable when the embedding model
        can't be reached: a partial result could not be compared with another."""
        chosen = {normalize_doi(doi) for doi in dois} if dois else None
        work: list[tuple[Rendition, str, list[Target]]] = []
        left_out: dict[Rendition, list[str]] = {}
        considered: set[str] = set()
        for rendition in renditions:
            by_document: dict[str, list[Target]] = {}
            if self.ground_truth:
                by_document = {doi: [] for doi in self.ground_truth.dois()}
                for target in value_targets(self.ground_truth, rendition):
                    by_document[target.doi].append(target)
            for target in quote_targets(self.findings, rendition):
                by_document.setdefault(target.doi, []).append(target)
            available = self.renditions.available(rendition)
            wanted = sorted(d for d in by_document if chosen is None or d in chosen)
            considered.update(wanted)
            left_out[rendition] = [doi for doi in wanted if doi not in available]
            work += [
                (rendition, doi, by_document[doi])
                for doi in wanted
                if doi in available and by_document[doi]
            ]
        if not work:
            raise ValueError(
                "nothing to look for: no Ground Truth value and no Verified quote of a stored "
                "Prompted Finding belongs to a Document with the Rendition"
            )

        documents: list[CheckedDocument] = []
        for rendition, doi, targets in work:
            documents.append(self._check(rendition, doi, targets))
            if on_progress:
                on_progress(documents[-1], len(documents), len(work))
        targets = [target for _, _, found in work for target in found]
        used = [prop for prop in Property if any(t.property is prop for t in targets)]
        return RetrievalCheckReport(
            chunk_version=self.version.name,
            chunks=self.version.settings,
            cleanup=self.version.cleanup,
            option=self.option,
            embedding_model=self.embedder.model_name,
            prompt_versions={prop: self._prompt_set(prop).tag for prop in used},
            queries={prop: self._prompt_set(prop).prompt_set.retrieval_queries for prop in used},
            without_neo4j=self.without_neo4j,
            seeded_prompt_sets=[prop for prop in used if prop in self.seeded],
            left_out=left_out,
            one_page_pdfs=[
                doi
                for doi in sorted(considered)
                if doi in self.pdfs and pdf_page_count(self.pdfs[doi]) == 1
            ],
            documents=documents,
            rows=_rows(targets),
            targets=targets,
        )

    def _check(self, rendition: Rendition, doi: str, targets: list[Target]) -> CheckedDocument:
        """Fill in where each target of this Document is and was retrieved."""
        document = self.renditions.read(doi, rendition)
        source = fingerprint(Path(document.path))
        store = InMemoryChunkStore()
        indexer = RenditionIndexService(
            self.renditions, _OneAtATime(self.embedder), store, self.version
        )
        outcome = indexer.index(doi, rendition)
        if outcome.status == "failed":
            raise Unavailable(f"{doi}: {outcome.error}")
        pages = [(page.number, _Text(page.text)) for page in document.pages]
        for prop in Property:
            looked_for = [target for target in targets if target.property is prop]
            for target in looked_for:
                target.pages = [number for number, text in pages if text.contains(target)]
            looked_for = [target for target in looked_for if target.pages]
            if not looked_for:
                continue
            ranked = rank_chunks(
                store,
                doi,
                rendition,
                indexer.chunk_set,
                self._query_vectors(prop),
                top_k=outcome.chunk_count,
            )
            queries = self._prompt_set(prop).prompt_set.retrieval_queries
            sent = retrieve_with(self.option, ranked, queries)
            texts = [[_Text(chunk.text) for chunk in chunks] for chunks in sent]
            in_order = [chunk for chunks in sent for chunk in chunks]
            budget = [_Text(text) for text in within_budget(in_order, BUDGET_CHARACTERS)]
            for target in looked_for:
                target.rank = next(
                    (
                        rank
                        for rank, chunks in enumerate(texts, 1)
                        if any(chunk.contains(target) for chunk in chunks)
                    ),
                    None,
                )
                target.in_budget = any(text.contains(target) for text in budget)
        return CheckedDocument(
            rendition=rendition, doi=doi, fingerprint=source, chunks=outcome.chunk_count
        )

    def _prompt_set(self, prop: Property) -> PromptSetVersion:
        if prop not in self.prompt_sets:
            raise ValueError(f"there is no {prop.value} Prompt Set to take the queries from")
        return self.prompt_sets[prop]

    def _query_vectors(self, prop: Property) -> list[list[float]]:
        if prop not in self._vectors:
            prompt_set = self._prompt_set(prop).prompt_set
            try:
                self._vectors[prop] = query_vectors(self.embedder, prompt_set)
            except ValueError:  # no queries
                raise
            except Exception as exc:
                raise Unavailable(f"embedding the queries failed: {exc}") from exc
        return self._vectors[prop]


def _rows(targets: Sequence[Target]) -> list[CheckRow]:
    groups: dict[tuple[Rendition, Property, TargetKind], list[Target]] = {}
    for target in targets:
        groups.setdefault((target.rendition, target.property, target.kind), []).append(target)
    order = {prop: number for number, prop in enumerate(Property)}
    rows = []
    for (rendition, prop, kind), group in sorted(
        groups.items(),
        key=lambda item: (item[0][0].value, order[item[0][1]], item[0][2] != "value"),
    ):
        in_text = [target for target in group if target.pages]
        rows.append(
            CheckRow(
                rendition=rendition,
                property=prop,
                kind=kind,
                targets=len(group),
                not_in_text=len(group) - len(in_text),
                in_text=len(in_text),
                found_in_top={k: sum(t.found_in_top(k) for t in in_text) for k in TOP_KS},
                found_in_budget=sum(t.in_budget for t in in_text),
            )
        )
    return rows


def format_retrieval_check(report: RetrievalCheckReport) -> str:
    """The table, what it leaves out, and the targets missed at the Retrieval Method's top k."""
    lines = [f"Chunks {report.chunk_version} ({report.chunks}), {report.embedding_model}"]
    if report.option:
        lines[0] += f", with {report.option}"
    if report.without_neo4j:
        lines.append(f"Ground Truth only: Neo4j could not be read ({report.without_neo4j})")
    if report.seeded_prompt_sets:
        names = ", ".join(prop.value for prop in report.seeded_prompt_sets)
        lines.append(f"Queries from config/prompts, not from Neo4j: {names}")
    header = f"{'rendition':13}{'property':20}{'kind':7}{'in text':>8}"
    header += "".join(f"{f'top {k}':>8}" for k in TOP_KS)
    lines += ["", header + f"{f'{report.budget_characters} chars':>12}{'not in text':>13}"]
    for row in report.rows:
        line = f"{row.rendition.value:13}{row.property.value:20}{row.kind:7}{row.in_text:8}"
        line += "".join(f"{row.found_in_top[k]:8}" for k in TOP_KS)
        lines.append(line + f"{row.found_in_budget:12}{row.not_in_text:13}")
    lines.append("")
    for rendition, dois in report.left_out.items():
        if dois:
            lines.append(f"Left out, no {rendition.value} Rendition: {', '.join(dois)}")
    if report.one_page_pdfs:
        lines.append(f"With a one-page PDF: {', '.join(report.one_page_pdfs)}")
    missed = [t for t in report.targets if t.pages and not t.found_in_top(DEFAULT_TOP_K)]
    lines += ["", f"Missed in the top {DEFAULT_TOP_K}: {len(missed)}"]
    in_no_chunk = "cut by a Chunk border"
    if report.cleanup:
        in_no_chunk += " or removed by cleanup"
    for target in missed:
        why = f"rank {target.rank}" if target.rank else in_no_chunk
        pages = ", ".join(str(page) for page in target.pages)
        lines.append(
            f"  {target.rendition.value:13}{target.doi}  p. {pages}  "
            f"{target.property.value}: {target.describe()}  ({why})"
        )
    return "\n".join(lines)
