import csv
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from analysis import (
    AnalysisRun,
    AnalysisRunRequest,
    Evidence,
    FindingOutcome,
    InMemoryAnalysisStore,
    PropertyValue,
    StoredFinding,
)
from corpus import (
    CorpusDocument,
    ExtractionStatus,
    IndexingStatus,
    RenditionStatus,
    SourceText,
    fingerprint,
)
from corpus_analysis import (
    combined_findings_csv,
    latest_corpus_run_ids,
    matrix_to_csv,
    not_covered,
    readiness,
    reporting_matrix,
)
from fastapi.testclient import TestClient
from ground_truth import read_ground_truth_file
from indexing import InMemoryChunkStore, RenditionChunk
from infra.errors import ServiceUnavailable
from pipeline import PipelineRequest
from vocabulary import AnalysisMethod, Property, Quantity, Rendition
from workspace import MemoryStorage, Workspace

import main
from tests import test_pipeline
from tests.fakes import (
    CHUNK_VERSIONS,
    WINDOW_SET,
    ClosingGroundTruth,
    FakeModels,
    InMemoryPromptSetRepository,
    markdown,
    prompts_with_few_shot,
)
from tests.paths import REPO_ROOT
from tests.test_analysis_run_service import RunFixture
from tests.test_pipeline import PROPERTIES, PipelineFixture, stages
from tests.test_retrieval import FakeEmbedder
from tests.typed import present

A, B, C = "10.1000/a", "10.1000/b", "10.1000/c"
OP, ST = Property.OVERPOTENTIAL, Property.STABILITY


def make_run(run_id, method=AnalysisMethod.PROMPTED, model="m", scope="corpus", **extra):
    data: dict[str, Any] = {
        "id": run_id,
        "method": method,
        "rendition": Rendition.OCR,
        "model": model,
        "properties": [OP, ST],
        "prompt_versions": {OP: "v1", ST: "v1"},
        "dois": [A, B],
        "scope": scope,
        "state": "completed",
        "started_at": "2026-12-01T00:00:00",
        **extra,
    }
    return AnalysisRun(**data)


def make_finding(doi, prop, reported, verified=True, method=AnalysisMethod.PROMPTED):
    values = []
    if reported:
        values = [
            PropertyValue(
                quantity=Quantity.OVERPOTENTIAL_MV if prop is OP else Quantity.DURATION_H,
                value=310,
                unit="mV" if prop is OP else "h",
                evidence=Evidence(quote="η = 310 mV", page=2, verified=verified),
            )
        ]
    return StoredFinding(
        doi=doi,
        property=prop,
        reported=reported,
        values=values,
        key=f"{doi}|{prop.value}|{method.value}",
        method=method,
        rendition=Rendition.OCR,
        model="m",
        prompt_version="v1",
    )


def read_csv(text):
    return list(csv.DictReader(io.StringIO(text)))


class RunSelectionTest(unittest.TestCase):
    def test_latest_corpus_runs_skip_other_scopes_and_unfinished(self):
        runs = [  # newest first
            make_run("gt", scope="ground_truth"),
            make_run("running", state="running"),
            make_run("new"),
            make_run("old"),
            make_run("rag", method=AnalysisMethod.RETRIEVAL),
            make_run("legacy", scope=None, method=AnalysisMethod.RETRIEVAL, model="x"),
        ]
        self.assertEqual(latest_corpus_run_ids(runs), ["new", "rag"])

    def test_not_covered_lists_documents_added_after_the_run(self):
        self.assertEqual(not_covered(make_run("r"), [A, B, C]), [C])


class ReportingMatrixTest(unittest.TestCase):
    def setUp(self):
        self.prompted = make_run(
            "p",
            outcomes=[FindingOutcome(doi=B, property=ST, status="failed", error="model down")],
        )
        self.retrieval = make_run("r", method=AnalysisMethod.RETRIEVAL, dois=[A])
        self.runs = [
            (
                self.prompted,
                [
                    make_finding(A, OP, True),
                    make_finding(A, ST, True, verified=False),
                    make_finding(B, OP, False),
                ],
            ),
            (self.retrieval, [make_finding(A, OP, False, method=AnalysisMethod.RETRIEVAL)]),
        ]

    def test_cells_and_flags(self):
        matrix = reporting_matrix(self.runs, [A, B, C], ground_truth={A}, few_shot={B})
        self.assertEqual(
            matrix.columns,
            [
                "doi",
                "in_ground_truth",
                "few_shot_example",
                "overpotential:prompted:ocr",
                "overpotential:retrieval:ocr",
                "stability:prompted:ocr",
                "stability:retrieval:ocr",
            ],
        )
        rows = {str(row["doi"]): row for row in matrix.rows}
        self.assertEqual(sorted(rows), [A, B, C])
        self.assertEqual(rows[A]["overpotential:prompted:ocr"], "yes")
        self.assertEqual(rows[A]["stability:prompted:ocr"], "unverified")
        self.assertEqual(rows[A]["overpotential:retrieval:ocr"], "no")
        self.assertEqual(rows[B]["overpotential:prompted:ocr"], "no")
        self.assertEqual(rows[B]["stability:prompted:ocr"], "failed")
        self.assertEqual(rows[B]["overpotential:retrieval:ocr"], "")  # not in that run
        self.assertEqual(rows[C]["overpotential:prompted:ocr"], "")  # never analysed
        self.assertEqual((rows[A]["in_ground_truth"], rows[A]["few_shot_example"]), (True, False))
        self.assertEqual((rows[B]["in_ground_truth"], rows[B]["few_shot_example"]), (False, True))

        rows = read_csv(matrix_to_csv(matrix))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["stability:prompted:ocr"], "unverified")

    def test_rows_are_the_documents_of_a_custom_run(self):
        custom = make_run("x", scope="custom", dois=[B])
        matrix = reporting_matrix([(custom, [])], [A, B, C], set(), set())
        self.assertEqual([row["doi"] for row in matrix.rows], [B])

    def test_rows_are_the_documents_of_a_ground_truth_run(self):
        gt = make_run("g", scope="ground_truth", dois=[A])
        matrix = reporting_matrix([(gt, [])], [A, B, C], {A}, set())
        self.assertEqual([row["doi"] for row in matrix.rows], [A])

    def test_a_corpus_run_adds_the_whole_corpus_and_deleted_documents_stay(self):
        custom = make_run("x", scope="custom", dois=[B])
        corpus = make_run("c", dois=[A])
        matrix = reporting_matrix([(custom, []), (corpus, [])], [A, C], set(), set())
        # B is no longer in the Corpus but was analysed, so it stays.
        self.assertEqual([row["doi"] for row in matrix.rows], [A, B, C])

    def test_labels_name_the_model_or_run_when_needed(self):
        other_model = make_run("o", model="big")
        matrix = reporting_matrix(
            [self.runs[0], (other_model, [])], [A], ground_truth=set(), few_shot=set()
        )
        self.assertIn("overpotential:prompted:ocr:m", matrix.columns)
        self.assertIn("overpotential:prompted:ocr:big", matrix.columns)

        same = make_run("p2")
        matrix = reporting_matrix([self.runs[0], (same, [])], [A], set(), set())
        self.assertIn("overpotential:prompted:ocr:p", matrix.columns)
        self.assertIn("overpotential:prompted:ocr:p2", matrix.columns)

    def test_labels_tell_ocr_with_figures_apart_by_the_rendition_alone(self):
        outcome = FindingOutcome(doi=A, property=OP, status="analysed", figure_values=True)
        figures = make_run("f", rendition=Rendition.OCR_FIGURES, outcomes=[outcome])
        matrix = reporting_matrix([(make_run("p"), []), (figures, [])], [A], set(), set())
        labels = [name for name in matrix.columns if name.startswith("overpotential:")]
        self.assertEqual(
            labels, ["overpotential:prompted:ocr", "overpotential:prompted:ocr_figures"]
        )

    def test_combined_csv_has_every_run_and_the_flags(self):
        rows = read_csv(combined_findings_csv(self.runs, ground_truth={A}, few_shot={B}))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["run_id"] for row in rows}, {"p", "r"})
        self.assertEqual(
            list(rows[0])[:5], ["run_id", "doi", "file_name", "in_ground_truth", "few_shot_example"]
        )
        by_key = {(r["run_id"], r["doi"], r["property"]): r for r in rows}
        self.assertEqual(by_key[("p", A, "overpotential")]["in_ground_truth"], "True")
        self.assertEqual(by_key[("p", B, "overpotential")]["few_shot_example"], "True")
        self.assertEqual(by_key[("p", A, "overpotential")]["value"], "310.0")


def document(doi, extraction="exists", indexing="indexed", error=None):
    return CorpusDocument(
        doi=doi,
        file_name=f"{doi}.pdf",
        size_bytes=1,
        added_at="",
        in_ground_truth=False,
        renditions={
            "ocr": RenditionStatus(
                extraction=ExtractionStatus(state=extraction, error=error),
                indexing=IndexingStatus(state=indexing, error=error),
            )
        },
    )


class ReadinessTest(unittest.TestCase):
    def test_counts_and_problems(self):
        counts, problems = readiness(
            [
                document(A),
                document(B, extraction="failed", indexing="not_indexed", error="OCR down"),
                document(C, indexing="stale"),
                document("10.1/d", extraction="missing", indexing="not_indexed"),
            ]
        )
        self.assertEqual(counts["ocr"].model_dump(), {"extracted": 2, "indexed": 1})
        self.assertEqual(
            [(p.doi, p.stage, p.state, p.error) for p in problems],
            [(B, "extraction", "failed", "OCR down"), (C, "indexing", "stale", None)],
        )


class RunScopeTest(RunFixture):
    def test_scope_is_recorded(self):
        service = self.service()
        run, _, _ = service.plan(AnalysisRunRequest())
        self.assertEqual(run.scope, "ground_truth")
        run, _, _ = service.plan(AnalysisRunRequest(dois=["10.1039/D3MH02090H"]))
        self.assertEqual(run.scope, "custom")

    def test_corpus_scope_takes_every_document_with_the_rendition(self):
        extra = self.root / "extracted" / "ocr" / "plain" / "10.1000_not-in-truth.md"
        extra.write_text(
            "---\nsource: 10.1000_not-in-truth.pdf\n---\n## Page 1\nx", encoding="utf-8"
        )
        run, _, _ = self.service().plan(AnalysisRunRequest(scope="corpus"))
        self.assertEqual(run.scope, "corpus")
        self.assertIn("10.1000/not-in-truth", run.dois)
        self.assertEqual(len(run.dois), 3)


EXTRA = "10.1000_extra.pdf"


class CorpusPipelineTest(PipelineFixture):
    def setUp(self):
        super().setUp()
        (self.source / EXTRA).write_bytes(b"%PDF-1.4 fake")
        target = patch.dict(test_pipeline.OCR_TEXT, {EXTRA: ["η = 310 mV here."]})
        target.start()
        self.addCleanup(target.stop)

    def test_corpus_scope_covers_every_pdf_without_benchmark(self):
        report = self.service().run(
            PipelineRequest(
                scope="corpus",
                benchmark=False,
                methods=[AnalysisMethod.PROMPTED],
                properties=PROPERTIES,
            )
        )
        self.assertEqual(report.state, "completed", report.model_dump_json(indent=2))
        self.assertEqual(report.scope, "corpus")
        self.assertEqual(len(report.dois), 3)
        self.assertEqual(report.missing_pdfs, [])
        self.assertEqual(stages(report)["benchmark"].state, "skipped")
        run = present(self.store.get_run(report.run_ids[0]))
        self.assertEqual((run.scope, len(run.dois)), ("corpus", 3))

    def test_default_scope_stays_ground_truth(self):
        report = self.service().run(
            PipelineRequest(methods=[AnalysisMethod.PROMPTED], properties=PROPERTIES)
        )
        self.assertEqual(report.scope, "ground_truth")
        self.assertEqual(len(report.dois), 2)
        self.assertEqual(present(self.store.get_run(report.run_ids[0])).scope, "ground_truth")


class CorpusRouteTest(unittest.TestCase):
    def setUp(self):
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source, ocr = root / "data", root / "extracted" / "ocr" / "plain"
        source.mkdir()
        ocr.mkdir(parents=True)
        chunks = InMemoryChunkStore()
        for doi in (A, B, C):
            stem = doi.replace("/", "_")
            (source / f"{stem}.pdf").write_bytes(b"%PDF-1.4 fake")
            text = ocr / f"{stem}.md"
            text.write_text(markdown({1: "text"}, stem), encoding="utf-8")
            chunk = RenditionChunk(
                doi=doi, rendition=Rendition.OCR, index=0, page=1, text="text", embedding=[1.0]
            )
            chunks.replace(doi, text.name, Rendition.OCR, WINDOW_SET, [chunk], SourceText())
            chunks.record_index(
                doi, text.name, Rendition.OCR, WINDOW_SET, "indexed", 1, fingerprint(text)
            )
        self.store = InMemoryAnalysisStore()
        self.truth = ClosingGroundTruth()
        self.truth.import_file(read_ground_truth_file("a.csv", f"doi,material\n{A},Pt".encode()))
        prompts = prompts_with_few_shot(root / "prompts.zip", B)
        self.prompt_sets = InMemoryPromptSetRepository(seed_zip=prompts)
        main.app.state.workspace = lambda: Workspace(
            source_root=source,
            extracted_root=root / "extracted",
            prompt_sets=self.prompt_sets,
            ground_truth="stored",
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(client=None, embedder=FakeEmbedder()),
            storage=MemoryStorage(self.store, chunks, ground_truth=lambda: self.truth),
        )
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def add_run(self, run, findings):
        self.store.save_run(run)
        for finding in findings:
            self.store.save_finding(run.id, finding)

    def test_overview_lists_only_corpus_runs(self):
        self.add_run(make_run("gt", scope="ground_truth"), [])
        self.add_run(make_run("c"), [make_finding(A, OP, True)])
        body = self.http.get("/corpus").json()
        self.assertEqual(body["documents"], 3)
        self.assertEqual([run["id"] for run in body["runs"]], ["c"])
        self.assertEqual(body["runs"][0]["not_covered"], [C])
        self.assertEqual(body["latest_run_ids"], ["c"])
        self.assertEqual(body["readiness"]["ocr"], {"extracted": 3, "indexed": 3})

    def test_exports_flag_the_examples_of_the_versions_the_runs_used(self):
        # As the Benchmark of the same runs leaves them out: B is an example in the older
        # version only.
        older = self.prompt_sets.latest(Property.ACTIVATION_ENERGY)
        latest = self.prompt_sets.save(
            Property.ACTIVATION_ENERGY, older.text.replace(B, "10.1000/other")
        ).version
        for run_id, version, flag in (("new", latest, "False"), ("old", older, "True")):
            run = make_run(run_id)
            run.prompt_versions = {Property.ACTIVATION_ENERGY: version.tag}
            run.prompt_numbers = {Property.ACTIVATION_ENERGY: version.number}
            self.add_run(run, [make_finding(B, OP, True)])
            for export in ("findings.csv", "matrix.csv"):
                with self.subTest(run=run_id, export=export):
                    response = self.http.post(
                        f"/corpus/export?format={export}", json={"run_ids": [run_id]}
                    )
                    rows = {row["doi"]: row for row in read_csv(response.text)}
                    self.assertEqual(rows[B]["few_shot_example"], flag)

    def test_exports(self):
        self.add_run(make_run("c"), [make_finding(A, OP, True), make_finding(B, OP, False)])
        response = self.http.post("/corpus/export?format=findings.csv", json={})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("corpus_findings.csv", response.headers["content-disposition"])
        self.assertEqual(len(read_csv(response.text)), 2)

        response = self.http.post("/corpus/export?format=matrix.csv", json={"run_ids": ["c"]})
        rows = {row["doi"]: row for row in read_csv(response.text)}
        self.assertEqual(rows[A]["overpotential:prompted:ocr"], "yes")
        self.assertEqual([rows[doi]["in_ground_truth"] for doi in (A, B)], ["True", "False"])
        self.assertEqual(rows[B]["few_shot_example"], "True")
        self.assertEqual(rows[C]["overpotential:prompted:ocr"], "")

        matrix = self.http.post("/corpus/export?format=matrix", json={}).json()
        self.assertEqual(len(matrix["rows"]), 3)

    def test_an_export_fails_rather_than_flag_no_document_as_ground_truth(self):
        self.add_run(make_run("c"), [make_finding(A, OP, True)])
        for error, status in ((ServiceUnavailable("no Neo4j"), 503), (ValueError("bad node"), 502)):
            for export in ("findings.csv", "matrix.csv", "matrix"):
                with self.subTest(export=export, status=status):
                    self.truth.error = error
                    response = self.http.post(f"/corpus/export?format={export}", json={})
                    self.assertEqual(response.status_code, status, response.text)

    def test_export_errors(self):
        self.assertEqual(self.http.post("/corpus/export", json={}).status_code, 400)
        self.assertEqual(
            self.http.post("/corpus/export", json={"run_ids": ["nope"]}).status_code, 400
        )
        self.assertEqual(self.http.post("/corpus/export?format=xls", json={}).status_code, 400)
