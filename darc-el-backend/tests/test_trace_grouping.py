"""Langfuse grouping, seen through a recording `trace_scope`: one Trace per Document of an
Analysis Run or a Text Extraction, grouped in a Session, and one Trace per Prompt Trial."""

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import analysis
import text_extraction
from analysis import AnalysisRunRequest, PromptTrialRequest
from infra.background_operations import BackgroundOperations
from text_extraction import BatchExtractionRequest, OcrService
from vocabulary import Property
from workspace import MemoryStorage, Workspace

from tests.fakes import (
    CHUNK_VERSIONS,
    OCR_PARAMETERS,
    FakeModels,
    RecordingOperation,
    last_passage,
    recording_traces,
)
from tests.test_analysis_run_service import GROUND_TRUTH, A, B, RunFixture
from tests.test_markdown_extraction_service import build_pdf
from tests.test_prompt_trial import TrialFixture

PROMPT_VERSION = r"^v\d+\+[0-9a-f]{12}$"


class AnalysisRunGroupingTest(RunFixture):
    def setUp(self):
        super().setUp()
        self.traces = recording_traces(self, self.client)

    def test_each_document_is_one_trace_in_the_run_session(self):
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.ECONOMIC_VIABILITY])
        )

        self.assertEqual([s.name for s in self.traces.scopes], ["analysis", "analysis"])
        self.assertEqual([s.session_id for s in self.traces.scopes], [run.id, run.id])
        self.assertEqual([s.metadata["doi"] for s in self.traces.scopes], [A, B])
        first = self.traces.scopes[0]
        versions = first.metadata.pop("prompt_versions")
        self.assertEqual(
            first.metadata,
            {
                "run_id": run.id,
                "doi": A,
                "method": "prompted",
                "rendition": "ocr",
                "model": "m",
                "temperature": 0.0,
                "max_tokens": 2048,
                "use_json_schema": True,
                "top_p": None,
                "reasoning_effort": None,
                "seed": None,
                "presence_penalty": None,
                "top_k": None,
            },
        )
        self.assertEqual(set(versions), {"overpotential", "economic_viability"})
        for version in versions.values():
            self.assertRegex(version, PROMPT_VERSION)
        self.assertEqual(first.tags, ["prompted", "m"])

    def test_every_call_for_a_document_is_inside_its_trace(self):
        self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.ECONOMIC_VIABILITY])
        )

        first, second = self.traces.scopes
        # Two pages x two Properties for A, one page x two Properties for B.
        self.assertEqual((len(first.calls), len(second.calls)), (4, 2))
        self.assertEqual(len(first.calls) + len(second.calls), len(self.client.calls))
        self.assertTrue(all("nothing here" in last_passage(c["messages"]) for c in second.calls))
        self.assertFalse(any("nothing here" in last_passage(c["messages"]) for c in first.calls))

    def test_the_trace_carries_the_run_overrides(self):
        self.service().run(
            AnalysisRunRequest(
                properties=[Property.OVERPOTENTIAL],
                temperature=0.7,
                max_tokens=900,
                top_p=0.9,
                reasoning_effort="low",
                seed=3,
                presence_penalty=0.5,
                top_k=20,
            )
        )

        metadata = self.traces.scopes[0].metadata
        self.assertEqual(
            (metadata["temperature"], metadata["max_tokens"], metadata["top_p"]), (0.7, 900, 0.9)
        )
        self.assertEqual(metadata["reasoning_effort"], "low")
        self.assertEqual(
            (metadata["seed"], metadata["presence_penalty"], metadata["top_k"]), (3, 0.5, 20)
        )

    def trace_ids(self, run_id):
        return {(f.doi, f.property): f.trace_id for f in self.store.run_findings(run_id)}

    def test_each_finding_stores_the_trace_of_its_document(self):
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.ECONOMIC_VIABILITY])
        )

        first, second = (scope.trace_id for scope in self.traces.scopes)
        self.assertNotEqual(first, second)
        self.assertEqual(
            self.trace_ids(run.id),
            {
                (A, Property.OVERPOTENTIAL): first,
                (A, Property.ECONOMIC_VIABILITY): first,
                (B, Property.OVERPOTENTIAL): second,
                (B, Property.ECONOMIC_VIABILITY): second,
            },
        )

    def test_a_reused_finding_keeps_the_trace_that_produced_it(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        first = self.service().run(request)
        second = self.service().run(request)

        self.assertEqual(second.summary()["reused"], 2)
        self.assertEqual(len(self.traces.scopes), 4)
        self.assertEqual(self.trace_ids(second.id), self.trace_ids(first.id))
        self.assertEqual(
            set(self.trace_ids(second.id).values()),
            {scope.trace_id for scope in self.traces.scopes[:2]},
        )

    def test_an_overwritten_finding_stores_the_new_trace(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        self.service().run(request)
        run = self.service().run(request.model_copy(update={"overwrite": True}))

        self.assertEqual(run.summary()["analysed"], 2)
        self.assertEqual(
            self.trace_ids(run.id),
            {
                (A, Property.OVERPOTENTIAL): self.traces.scopes[2].trace_id,
                (B, Property.OVERPOTENTIAL): self.traces.scopes[3].trace_id,
            },
        )


class UntracedAnalysisRunTest(RunFixture):
    def test_findings_of_an_untraced_run_have_no_trace_id(self):
        # The real trace_scope, with tracing off.
        with patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": ""}):
            run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))

        self.assertEqual([f.trace_id for f in self.store.run_findings(run.id)], [None, None])


class BackgroundAnalysisRunGroupingTest(RunFixture, unittest.IsolatedAsyncioTestCase):
    async def test_traces_are_opened_in_the_worker_thread_and_hold_its_calls(self):
        traces = recording_traces(self, self.client)
        workspace = Workspace(
            source_root=self.root / "data",
            extracted_root=self.root / "extracted",
            prompt_sets=self.prompt_sets,
            ground_truth=GROUND_TRUTH,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(self.client),
            storage=MemoryStorage(self.store),
        )
        launch = analysis.start(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))(workspace)
        operations = BackgroundOperations()
        with operations.reserve("analysis") as slot:
            task = slot.start(launch.work, fields=launch.fields, message=launch.message)
        await task

        self.assertEqual(operations.status("analysis")["state"], "completed")
        self.assertEqual(len(traces.scopes), 2)
        for scope in traces.scopes:
            self.assertNotEqual(scope.thread, threading.get_ident())
            self.assertEqual(scope.session_id, launch.fields["run_id"])
        self.assertEqual(sum(len(s.calls) for s in traces.scopes), len(self.client.calls))


class PromptTrialGroupingTest(TrialFixture):
    def test_a_trial_is_one_trace_without_a_session(self):
        traces = recording_traces(self, self.client)

        self.service().run(
            PromptTrialRequest(doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL)
        )

        (scope,) = traces.scopes
        self.assertEqual(scope.name, "prompt-trial")
        self.assertIsNone(scope.session_id)
        self.assertIn("prompt-trial", scope.tags)
        versions = scope.metadata.pop("prompt_versions")
        self.assertEqual(
            scope.metadata,
            {
                "doi": "10.1039/d3mh02090h",
                "method": "prompted",
                "rendition": "ocr",
                "model": "default-model",
                "temperature": 0.0,
                "max_tokens": 2048,
                "use_json_schema": True,
                "top_p": None,
                "reasoning_effort": None,
                "seed": None,
                "presence_penalty": None,
                "top_k": None,
            },
        )
        self.assertEqual(list(versions), ["overpotential"])
        self.assertRegex(versions["overpotential"], PROMPT_VERSION)
        self.assertEqual(len(scope.calls), len(self.client.calls))
        self.assertEqual(len(scope.calls), 3)  # pages 1-3; the back matter is cut

    def test_a_trial_traces_the_version_it_used(self):
        chosen = self.save_marked("CHOSEN")
        self.save_marked("LATER")
        traces = recording_traces(self, self.client)

        self.service().run(
            PromptTrialRequest(
                doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL, version=chosen.number
            )
        )

        (scope,) = traces.scopes
        self.assertEqual(scope.metadata["prompt_versions"], {"overpotential": chosen.tag})


class TextExtractionGroupingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = root / "data"
        source.mkdir()
        (source / "10.1002_adfm.202107862.pdf").write_bytes(build_pdf(["One", "Two"]))
        (source / "not-a-doi.pdf").write_bytes(build_pdf(["Three"]))
        self.client = MagicMock()
        self.client.chat.completions.create.return_value = {
            "choices": [{"message": {"content": "text"}, "finish_reason": "stop"}]
        }
        ocr = OcrService(client=self.client, model_name="ocr-a", **OCR_PARAMETERS)
        self.workspace = Workspace(
            source_root=source,
            extracted_root=root / "extracted",
            ground_truth=None,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(client=None, ocr=ocr),
            storage=MemoryStorage(),
        )
        self.traces = recording_traces(self, self.client)

    def extract(self, methods, **overrides):
        request = BatchExtractionRequest(methods=methods, **overrides)
        return text_extraction.start(request)(self.workspace).work(RecordingOperation())

    def test_each_ocr_document_is_one_trace_in_the_operation_session(self):
        self.extract(["ocr"], max_tokens=900)

        self.assertEqual(
            [(s.name, s.session_id) for s in self.traces.scopes],
            [("text-extraction", RecordingOperation.id)] * 2,
        )
        self.assertEqual(
            [s.metadata for s in self.traces.scopes],
            [
                {
                    "doi": "10.1002/adfm.202107862",
                    "model": "ocr-a",
                    "temperature": 0.0,
                    "max_tokens": 900,
                    "request_timeout": 600,
                },
                {
                    "doi": "not-a-doi.pdf",
                    "model": "ocr-a",
                    "temperature": 0.0,
                    "max_tokens": 900,
                    "request_timeout": 600,
                },
            ],
        )
        # One OCR call per page, each under its Document's Trace.
        self.assertEqual([len(s.calls) for s in self.traces.scopes], [2, 1])

    def test_pypdf_extraction_opens_no_trace(self):
        self.extract(["pypdf"])

        self.assertEqual(self.traces.scopes, [])
