"""Langfuse grouping, seen through a recording `trace_scope`: one Trace per Document
and Property of an Analysis Run, or per Document of a Text Extraction, grouped in a Session, and
one Trace per Prompt Trial."""

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import analysis
import text_extraction
from analysis import (
    AnalysisRunRequest,
    AnalysisRunService,
    AskError,
    InMemoryAnalysisStore,
    PromptTrialRequest,
    PromptTrialService,
)
from infra.background_operations import BackgroundOperations
from text_extraction import BatchExtractionRequest, OcrService
from vocabulary import AnalysisMethod, Property
from workspace import MemoryStorage, Workspace

from tests.fakes import (
    CHUNK_VERSIONS,
    OCR_PARAMETERS,
    FakeChatClient,
    FakeModels,
    RecordingOperation,
    config_prompt_set_map,
    config_prompt_sets,
    last_passage,
    markdown,
    recording_traces,
)
from tests.test_analysis_run_service import GROUND_TRUTH, A, B, RunFixture, reply, save_stricter
from tests.test_markdown_extraction_service import build_pdf
from tests.test_prompt_trial import TrialFixture
from tests.test_retrieval import DOI, PAGES, RetrievalFixture
from tests.typed import present

PROMPT_VERSION = r"^v\d+\+[0-9a-f]{12}$"
BOTH = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.ECONOMIC_VIABILITY])


class AnalysisRunGroupingTest(RunFixture):
    def setUp(self):
        super().setUp()
        self.traces = recording_traces(self, self.client)

    def test_each_document_and_property_is_one_trace_in_the_run_session(self):
        run = self.service().run(BOTH)

        self.assertEqual([s.name for s in self.traces.scopes], ["analysis"] * 4)
        self.assertEqual([s.session_id for s in self.traces.scopes], [run.id] * 4)
        self.assertEqual(
            [s.input for s in self.traces.scopes],
            [
                {"doi": A, "property": "overpotential"},
                {"doi": A, "property": "economic_viability"},
                {"doi": B, "property": "overpotential"},
                {"doi": B, "property": "economic_viability"},
            ],
        )

    def test_a_trace_carries_the_run_its_settings_and_the_prompt_set_version(self):
        chosen = save_stricter(self.prompt_sets, Property.ECONOMIC_VIABILITY)
        run = self.service().run(BOTH)

        first, second = self.traces.scopes[:2]
        self.assertEqual(
            second.metadata,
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
                "prompt_version": chosen.tag,
            },
        )
        self.assertEqual(second.version, f"v{chosen.number}")
        self.assertNotEqual(first.version, second.version)
        self.assertRegex(first.metadata["prompt_version"], PROMPT_VERSION)
        self.assertEqual(first.tags, ["prompted", "m", "overpotential"])
        self.assertEqual(second.tags, ["prompted", "m", "economic_viability"])

    def test_a_trace_holds_the_calls_for_its_property_only(self):
        self.service().run(BOTH)

        # Two pages for A, one for B.
        self.assertEqual([len(s.calls) for s in self.traces.scopes], [2, 2, 1, 1])
        self.assertEqual(sum(len(s.calls) for s in self.traces.scopes), len(self.client.calls))
        for scope in self.traces.scopes:
            economic = scope.input["property"] == "economic_viability"
            for call in scope.calls:
                self.assertEqual("statement_evidence" in call["messages"][0]["content"], economic)
                self.assertEqual(
                    "nothing here" in last_passage(call["messages"]), scope.input["doi"] == B
                )

    def test_the_calls_of_a_trace_show_their_property_and_page(self):
        self.service().run(BOTH)

        shown = [
            [(c["name"], c["metadata"].get("page")) for c in s.calls] for s in self.traces.scopes
        ]
        self.assertEqual(
            shown,
            [
                [("overpotential", 1), ("overpotential", 2)],
                [("economic_viability", 1), ("economic_viability", 2)],
                [("overpotential", 1)],
                [("economic_viability", 1)],
            ],
        )

    def test_the_output_of_a_trace_is_its_finding(self):
        self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))

        found, not_reported = (scope.output for scope in self.traces.scopes)
        self.assertEqual((found["doi"], found["property"]), (A, "overpotential"))
        self.assertEqual((found["reported"], found["verified"]), (True, True))
        self.assertEqual([v["value"] for v in found["values"]], [310.0])
        self.assertEqual((not_reported["doi"], not_reported["reported"]), (B, False))

    def test_unusable_answers_mark_only_their_own_trace_and_the_run_goes_on(self):
        def broken_for_economic_viability(messages, n):
            economic = "statement_evidence" in messages[0]["content"]
            return "not json" if economic else reply(messages, n)

        self.client = FakeChatClient(broken_for_economic_viability)
        self.traces = recording_traces(self, self.client)
        run = self.service().run(BOTH)

        self.assertEqual(run.state, "completed")
        self.assertEqual(
            [o.status for o in run.outcomes], ["analysed", "failed", "analysed", "failed"]
        )
        errors = [scope.error for scope in self.traces.scopes]
        self.assertEqual(errors, [None, run.outcomes[1].error, None, run.outcomes[3].error])
        self.assertIn("gave a usable answer", present(errors[1]))
        self.assertIsNone(self.traces.scopes[1].output)

    def test_cancelling_a_run_marks_no_trace_as_an_error(self):
        seen = []
        run = self.service().run(
            BOTH,
            on_progress=lambda current, outcome: seen.append(outcome),
            should_stop=lambda: len(seen) >= 1,
        )

        self.assertEqual(run.state, "cancelled")
        self.assertEqual([scope.error for scope in self.traces.scopes], [None])

    def test_a_document_without_a_rendition_opens_no_trace(self):
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=["10.1000/none"])
        )

        self.assertEqual([o.status for o in run.outcomes], ["failed"])
        self.assertEqual(self.traces.scopes, [])

    def test_a_document_without_text_fails_unasked_and_opens_no_trace(self):
        ocr = self.root / "extracted" / "ocr" / "plain"
        (ocr / "10.1039_D3MH02090H.md").write_text(markdown({1: "", 2: ""}), encoding="utf-8")
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))

        self.assertEqual(run.state, "completed")
        self.assertEqual([o.status for o in run.outcomes], ["failed", "analysed"])
        self.assertIn("no page with text", present(run.outcomes[0].error))
        self.assertEqual([scope.input["doi"] for scope in self.traces.scopes], [B])
        self.assertEqual([f.doi for f in self.store.run_findings(run.id)], [B])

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

    def test_each_finding_stores_its_own_trace(self):
        run = self.service().run(BOTH)

        ids = [scope.trace_id for scope in self.traces.scopes]
        self.assertEqual(len(set(ids)), 4)
        self.assertEqual(
            self.trace_ids(run.id),
            {
                (A, Property.OVERPOTENTIAL): ids[0],
                (A, Property.ECONOMIC_VIABILITY): ids[1],
                (B, Property.OVERPOTENTIAL): ids[2],
                (B, Property.ECONOMIC_VIABILITY): ids[3],
            },
        )
        self.assertEqual([f.own_trace for f in self.store.run_findings(run.id)], [True] * 4)

    def test_a_reused_finding_opens_no_trace_and_keeps_the_one_that_produced_it(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        first = self.service().run(request)
        second = self.service().run(request)

        self.assertEqual(second.summary()["reused"], 2)
        self.assertEqual(len(self.traces.scopes), 2)
        self.assertEqual(self.trace_ids(second.id), self.trace_ids(first.id))
        self.assertEqual(
            set(self.trace_ids(second.id).values()),
            {scope.trace_id for scope in self.traces.scopes},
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


class RetrievalGroupingTest(RetrievalFixture):
    def setUp(self):
        super().setUp()
        self.traces = recording_traces(self, self.client)

    def run_retrieval(self, **changes):
        AnalysisRunService(
            self.renditions,
            config_prompt_sets(),
            self.asker,
            InMemoryAnalysisStore(),
            methods=self.methods,
        ).run(
            AnalysisRunRequest(
                method=AnalysisMethod.RETRIEVAL,
                properties=[Property.OVERPOTENTIAL],
                dois=[DOI],
                **changes,
            )
        )
        return self.traces.scopes[-1]

    def test_a_trace_carries_the_retrieval_settings(self):
        scope = self.run_retrieval(chunking="small", keyword_search=True, top_k=20)

        self.assertEqual(
            scope.tags,
            ["retrieval", "m", "overpotential", "chunks:small", "top_k:8", "keywords:on"],
        )
        shown = (
            "chunk_version",
            "chunk_settings",
            "retrieval_top_k",
            "keyword_search",
            "embedding_model",
            "top_k",  # the chat model's, not the number of Chunks
        )
        self.assertEqual(
            {name: scope.metadata.get(name) for name in shown},
            {
                "chunk_version": "small",
                "chunk_settings": "600/150",
                "retrieval_top_k": 8,
                "keyword_search": True,
                "embedding_model": "fake-embed",
                "top_k": 20,
            },
        )

    def test_runs_that_differ_in_one_retrieval_setting_can_be_told_apart(self):
        first = self.run_retrieval()
        for change in ({"chunking": "small"}, {"keyword_search": True}):
            with self.subTest(**change):
                other = self.run_retrieval(**change)
                self.assertNotEqual(other.tags, first.tags)
                self.assertNotEqual(
                    other.metadata | {"run_id": ""}, first.metadata | {"run_id": ""}
                )

    def test_a_step_before_the_chat_call_shows_the_queries_and_the_ranked_chunks(self):
        self.methods.top_k = 2
        self.run_retrieval()

        (step,) = self.traces.steps
        self.assertEqual((step.name, step.kind), ("retrieval", "retriever"))
        self.assertEqual((step.calls_before, len(self.client.calls)), (0, 1))
        self.assertEqual(
            step.input, config_prompt_set_map()[Property.OVERPOTENTIAL].retrieval_queries
        )
        # Best first, though the model gets them in reading order.
        self.assertEqual(
            [(c["rank"], c["index"], c["page"], c["text"]) for c in step.output],
            [(1, 1, 2, PAGES[2]), (2, 0, 1, PAGES[1])],
        )
        self.assertGreater(step.output[0]["score"], step.output[1]["score"])
        self.assertEqual(
            step.metadata,
            {
                "chunk_version": "window-1200-150",
                "chunk_settings": "1200/150",
                "retrieval_top_k": 2,
                "keyword_search": False,
                "embedding_model": "fake-embed",
                "chunks_ranked": 3,
            },
        )

    def test_with_keyword_search_a_lower_score_can_rank_higher(self):
        # The embedder finds the first page closer; only the second has the queries' words.
        pages = {1: "Overpotentials.", 2: "Overpotential and stability: 10 mA cm-2, 310 mV."}
        path = self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md"
        path.write_text(markdown(pages), encoding="utf-8")
        self.methods.top_k = 1
        self.run_retrieval()
        self.run_retrieval(keyword_search=True)

        by_vector, fused = self.traces.steps
        self.assertEqual([(c["rank"], c["page"]) for c in by_vector.output], [(1, 1)])
        self.assertEqual([(c["rank"], c["page"]) for c in fused.output], [(1, 2)])
        self.assertLess(fused.output[0]["score"], by_vector.output[0]["score"])
        self.assertEqual(
            [
                (s.metadata["keyword_search"], s.metadata["chunks_ranked"])
                for s in self.traces.steps
            ],
            [(False, 2), (True, 2)],
        )

    def test_a_search_that_fails_marks_the_step_and_its_trace_as_errors(self):
        for part, method in ((self.embedder, "embed_query"), (self.chunks, "search")):
            with self.subTest(method):
                with patch.object(part, method, side_effect=ValueError(f"{method} failed")):
                    scope = self.run_retrieval()
                self.assertEqual(self.traces.steps[-1].error, f"{method} failed")
                self.assertEqual(scope.error, f"{method} failed")
        self.assertEqual(self.client.calls, [])

    def test_a_trial_carries_the_retrieval_settings(self):
        PromptTrialService(
            self.renditions, config_prompt_sets(), self.asker, methods=self.methods
        ).run(
            PromptTrialRequest(
                doi=DOI, property=Property.OVERPOTENTIAL, method=AnalysisMethod.RETRIEVAL
            )
        )

        (scope,) = self.traces.scopes
        self.assertEqual(
            scope.tags,
            [
                "prompt-trial",
                "retrieval",
                "m",
                "overpotential",
                "chunks:window-1200-150",
                "top_k:8",
                "keywords:off",
            ],
        )
        self.assertEqual(scope.metadata.get("chunk_settings"), "1200/150")
        self.assertIs(scope.metadata.get("keyword_search"), False)


class EmptyRenditionGroupingTest(RetrievalFixture):
    def test_a_document_without_chunks_opens_no_trace(self):
        path = self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md"
        path.write_text(markdown({1: ""}), encoding="utf-8")
        traces = recording_traces(self, self.client)
        run = AnalysisRunService(
            self.renditions,
            config_prompt_sets(),
            self.asker,
            InMemoryAnalysisStore(),
            methods=self.methods,
        ).run(
            AnalysisRunRequest(
                method=AnalysisMethod.RETRIEVAL, properties=[Property.OVERPOTENTIAL], dois=[DOI]
            )
        )

        self.assertEqual([o.status for o in run.outcomes], ["failed"])
        self.assertIn("no ocr Chunks to search", present(run.outcomes[0].error))
        self.assertEqual(traces.scopes, [])


class UntracedAnalysisRunTest(RunFixture):
    def test_findings_of_an_untraced_run_have_no_trace_id(self):
        # The real trace_scope, with tracing off.
        with patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": ""}):
            run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))

        findings = self.store.run_findings(run.id)
        self.assertEqual([(f.trace_id, f.own_trace) for f in findings], [(None, False)] * 2)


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
        self.assertEqual(scope.tags, ["prompt-trial", "prompted", "default-model", "overpotential"])
        version = self.prompt_sets.latest(Property.OVERPOTENTIAL)
        self.assertEqual(scope.input, {"doi": "10.1039/d3mh02090h", "property": "overpotential"})
        self.assertEqual(scope.version, f"v{version.number}")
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
                "prompt_version": version.tag,
            },
        )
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
        self.assertEqual(scope.metadata["prompt_version"], chosen.tag)
        self.assertEqual(scope.version, f"v{chosen.number}")

    def test_the_output_of_a_trial_trace_is_its_finding(self):
        traces = recording_traces(self, self.client)

        result = self.service().run(
            PromptTrialRequest(doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL)
        )

        output = traces.scopes[0].output
        self.assertEqual([v["value"] for v in output["values"]], [310.0])
        self.assertEqual(output, result.finding.model_dump(mode="json"))

    def test_a_failed_trial_marks_its_trace_as_an_error(self):
        self.client = FakeChatClient(lambda messages, n: "not json")
        traces = recording_traces(self, self.client)

        with self.assertRaises(AskError) as caught:
            self.service().run(
                PromptTrialRequest(doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL)
            )

        self.assertEqual(traces.scopes[0].error, str(caught.exception))


class EmptyRenditionTrialTest(RetrievalFixture):
    def test_a_trial_on_a_document_without_text_fails_unasked_and_opens_no_trace(self):
        path = self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md"
        path.write_text(markdown({1: ""}), encoding="utf-8")
        traces = recording_traces(self, self.client)
        trials = PromptTrialService(
            self.renditions, config_prompt_sets(), self.asker, methods=self.methods
        )
        for method in AnalysisMethod:
            with self.subTest(method=method), self.assertRaises(FileNotFoundError):
                trials.run(
                    PromptTrialRequest(doi=DOI, property=Property.OVERPOTENTIAL, method=method)
                )
            self.assertEqual((self.client.calls, traces.scopes), ([], []))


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
