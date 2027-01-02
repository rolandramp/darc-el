import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml
from analysis import (
    ANSWER_FORMAT,
    CSV_COLUMNS,
    AnalysisRun,
    AnalysisRunRequest,
    AnalysisRunService,
    AnalysisStore,
    InMemoryAnalysisStore,
    PromptSetNotFound,
    PromptSetRepository,
    PropertyAsker,
    StoredFindingsChoice,
    finding_key,
    finding_to_node,
    findings_to_csv,
    node_to_finding,
    node_to_run,
    run_to_node,
)
from corpus import RenditionStore
from ground_truth import parse_ground_truth_rows
from infra import tracing
from vocabulary import AnalysisMethod, Property, Rendition

from tests.fakes import (
    CHAT_PARAMETERS,
    FakeChatClient,
    InMemoryPromptSetRepository,
    answer_timeout,
    connect_timeout,
    last_passage,
    markdown,
    recording_traces,
    unreachable,
)
from tests.paths import SEED_ZIP
from tests.typed import present

GROUND_TRUTH = parse_ground_truth_rows(
    [
        ("doi", "Material", "Overpotential (mV)"),
        ("10.1039/D3MH02090H", "A", 310),
        ("10.1002/adfm.202204086", "B", 195),
        ("10.1038/s41563-019-0535-9", "C", 1),  # no Rendition
    ]
)
A = "10.1039/d3mh02090h"
B = "10.1002/adfm.202204086"


def reply(messages, _):
    passage = last_passage(messages)
    economic = "statement_evidence" in messages[0]["content"]  # schema in the system prompt
    if "BROKEN" in passage:
        return "not json"
    if "η = 310 mV" in passage and not economic:
        return {
            "reported": True,
            "values": [
                {
                    "evidence": "η = 310 mV",
                    "quantity": "overpotential_mV",
                    "value": 310,
                    "unit": "mV",
                    "material": "A",
                    "conditions": None,
                }
            ],
        }
    if "noble-metal-free" in passage and economic:
        return {
            "reported": True,
            "statement": "No noble metals.",
            "statement_evidence": "noble-metal-free",
        }
    return {"reported": False, "values": [], "statement": None, "statement_evidence": None}


def save_stricter(prompt_sets, prop):
    """Save a new version of prop's Prompt Set with an extra instruction; returns it."""
    data = yaml.safe_load(prompt_sets.latest(prop).text)
    data["instructions"] += "\nBe strict."
    return prompt_sets.save(prop, yaml.safe_dump(data, allow_unicode=True)).version


def first_csv_row(run, findings):
    """The first data row of the run's Findings CSV, by column."""
    header, first, *_ = findings_to_csv(run, findings).splitlines()
    return dict(zip(header.split(","), first.split(","), strict=True))


class RunFixture(unittest.TestCase):
    store: AnalysisStore
    prompt_sets: PromptSetRepository

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ocr = self.root / "extracted" / "ocr" / "plain"
        ocr.mkdir(parents=True)
        (ocr / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "intro", 2: "S-FeCo η = 310 mV, noble-metal-free"}), encoding="utf-8"
        )
        (ocr / "10.1002_adfm.202204086.md").write_text(
            markdown({1: "nothing here"}), encoding="utf-8"
        )
        self.prompt_sets = InMemoryPromptSetRepository(seed_zip=SEED_ZIP)
        self.client = FakeChatClient(reply)
        self.store = InMemoryAnalysisStore()

    def service(self):
        return AnalysisRunService(
            renditions=RenditionStore(root=self.root / "extracted"),
            prompt_sets=self.prompt_sets,
            asker_factory=lambda model: PropertyAsker(
                self.client, model or "m", **CHAT_PARAMETERS, retries=0
            ),
            store=self.store,
            ground_truth=GROUND_TRUTH,
        )


class AnalysisRunServiceTest(RunFixture):
    def test_plan_uses_ground_truth_documents_with_rendition(self):
        run, prompt_sets, _ = self.service().plan(AnalysisRunRequest())
        self.assertEqual(run.dois, [A, B])
        self.assertEqual(run.properties, list(Property))
        self.assertEqual(set(prompt_sets), set(Property))
        self.assertEqual(run.total, 8)
        self.assertEqual(run.model, "m")

    def test_plan_rejects_unavailable_method_and_empty_scope(self):
        with self.assertRaises(ValueError):
            self.service().plan(AnalysisRunRequest(method=AnalysisMethod.RETRIEVAL))
        with self.assertRaises(ValueError):
            self.service().plan(AnalysisRunRequest(rendition=Rendition.PYPDF))

    def test_run_analyses_and_stores(self):
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.ECONOMIC_VIABILITY])
        )
        self.assertEqual(run.state, "completed")
        self.assertEqual(run.summary(), {"total": 4, "analysed": 4, "reused": 0, "failed": 0})
        findings = {(f.doi, f.property): f for f in self.store.run_findings(run.id)}
        overpotential = findings[(A, Property.OVERPOTENTIAL)]
        self.assertTrue(overpotential.reported)
        self.assertEqual(overpotential.file_name, "10.1039_D3MH02090H.pdf")
        self.assertEqual(overpotential.pages_asked, 2)
        self.assertEqual(
            present(findings[(A, Property.ECONOMIC_VIABILITY)].statement).text, "No noble metals."
        )
        self.assertFalse(findings[(B, Property.OVERPOTENTIAL)].reported)
        self.assertEqual(present(self.store.get_run(run.id)).state, "completed")

    def test_second_run_reuses_findings(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        first = self.service().run(request)
        calls = len(self.client.calls)
        second = self.service().run(request)
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(second.summary()["reused"], 2)
        self.assertEqual(len(self.client.calls), calls)
        self.assertEqual(len(self.store.run_findings(second.id)), 2)

    def write(self, stem, text, *frontmatter):
        """Write an ocr Rendition; with frontmatter lines, as Text Extraction does."""
        head = "\n".join(["---", *frontmatter, "---", "", ""]) if frontmatter else ""
        path = self.root / "extracted" / "ocr" / "plain" / f"{stem}.md"
        path.write_text(head + markdown({1: text}), encoding="utf-8")

    def test_a_changed_text_asks_again_and_the_older_run_keeps_its_findings(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        old = self.service().run(request)  # texts from before text versions
        before = self.store.run_findings(old.id)
        self.write("10.1039_D3MH02090H", "nothing now", "text_version: 2")
        new = self.service().run(request)
        # Only A's text changed: B is still reused.
        self.assertEqual([o.status for o in new.outcomes], ["analysed", "reused"])
        self.assertEqual(self.store.run_findings(old.id), before)
        self.assertEqual([f.reported for f in before], [True, False])
        found = self.store.run_findings(new.id)
        self.assertEqual([f.reported for f in found], [False, False])
        self.assertIsNotNone(found[0].text_hash)
        self.assertIsNone(found[1].text_hash)

    def test_extracting_the_same_text_again_reuses_its_findings(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A])
        for day, status in (("monday", "analysed"), ("tuesday", "reused")):
            self.write("10.1039_D3MH02090H", "same", "text_version: 2", f'extracted_at: "{day}"')
            self.assertEqual(self.service().run(request).outcomes[0].status, status)

    def test_a_run_counts_the_documents_whose_text_had_figure_values(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY])
        self.assertEqual(self.service().run(request).figure_documents, 0)
        self.write("10.1039_D3MH02090H", "bar chart", "text_version: 2", "figure_values: 8")
        for _ in range(2):  # reused Findings count too
            run = self.service().run(request)
            self.assertEqual(run.figure_documents, 1)
            self.assertEqual(node_to_run(run_to_node(run)).figure_documents, 1)

    def test_a_different_temperature_asks_again_instead_of_reusing(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        self.service().run(request)
        warmer = self.service().run(request.model_copy(update={"temperature": 0.5}))
        self.assertEqual(warmer.summary()["analysed"], 2)
        again = self.service().run(request.model_copy(update={"temperature": 0.5}))
        self.assertEqual(again.summary()["reused"], 2)

    def test_a_different_max_tokens_asks_again_but_a_raised_retry_budget_does_not(self):
        replies = iter([("", "length")])  # the first call uses up its budget

        def cut_off_once(messages, n):
            return next(replies, None) or reply(messages, n)

        self.client = FakeChatClient(cut_off_once)
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[B])
        service = self.service()
        service.asker_factory = lambda model: PropertyAsker(
            self.client, "m", **CHAT_PARAMETERS, retries=1
        )
        first = service.run(request)
        self.assertEqual([call["max_tokens"] for call in self.client.calls], [2048, 8192])
        self.assertEqual(self.store.run_findings(first.id)[0].max_tokens, 2048)
        self.assertEqual(service.run(request).summary()["reused"], 1)
        bigger = service.run(request.model_copy(update={"max_tokens": 4096}))
        self.assertEqual(bigger.summary()["analysed"], 1)

    def test_a_timed_out_page_fails_alone_and_the_run_completes(self):
        def slow_intro(messages, n):
            return answer_timeout() if "intro" in last_passage(messages) else reply(messages, n)

        self.client = FakeChatClient(slow_intro)
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A, B])
        )
        self.assertEqual(run.state, "completed")
        self.assertEqual(run.summary()["analysed"], 2)
        self.assertEqual(len(self.client.calls), 3)  # A's two pages and B's one, each once
        finding = next(f for f in self.store.run_findings(run.id) if f.doi == A)
        self.assertEqual((finding.pages_asked, finding.pages_failed), (2, 1))
        self.assertTrue(finding.reported)

    def test_a_provider_that_cannot_be_reached_fails_the_run_after_its_retries(self):
        for name, error in {"refused": unreachable(), "connect timeout": connect_timeout()}.items():
            with self.subTest(name):
                self.client = FakeChatClient(lambda messages, n: error)
                service = self.service()
                service.asker_factory = lambda model: PropertyAsker(
                    self.client, "m", **CHAT_PARAMETERS, sleep=lambda seconds: None
                )
                run = service.run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
                self.assertEqual((run.state, run.outcomes), ("failed", []))
                self.assertEqual(len(self.client.calls), 3)

    def test_overwrite_asks_again(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        self.service().run(request)
        calls = len(self.client.calls)
        run = self.service().run(request.model_copy(update={"overwrite": True}))
        self.assertEqual(run.summary()["analysed"], 2)
        self.assertGreater(len(self.client.calls), calls)

    def test_ask_again_asks_for_everything_with_a_new_seed_and_changes_no_stored_finding(self):
        old = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        before = self.store.run_findings(old.id)
        self.client = FakeChatClient(lambda messages, n: {"reported": False, "values": []})
        again = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], ask_again=True)

        runs = [self.service().run(again) for _ in range(3)]

        for run in runs:
            self.assertEqual(run.summary(), {"total": 2, "analysed": 2, "reused": 0, "failed": 0})
            self.assertGreaterEqual(present(run.seed), 1)
            self.assertEqual({f.seed for f in self.store.run_findings(run.id)}, {run.seed})
        self.assertEqual(len({run.seed for run in runs}), 3)
        self.assertEqual({call["seed"] for call in self.client.calls}, {run.seed for run in runs})
        self.assertEqual(self.store.run_findings(old.id), before)

    def test_ask_again_never_picks_a_seed_that_a_stored_run_has(self):
        # Also one of a run whose Findings all failed, which leaves no Finding with its seed.
        self.client = FakeChatClient(lambda messages, n: "not json")
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A], ask_again=True)
        with patch("analysis.runs.SEEDS", range(1, 4)):
            seeds = {self.service().run(request).seed for _ in range(3)}
            self.assertEqual(seeds, {1, 2, 3})
            with self.assertRaisesRegex(ValueError, "no unused seed"):
                self.service().plan(request)

    def test_ask_again_uses_a_seed_given_by_hand_unless_a_finding_it_would_reuse_has_it(self):
        def request(seed, prop=Property.OVERPOTENTIAL, ask_again=True):
            return AnalysisRunRequest(properties=[prop], seed=seed, ask_again=ask_again)

        self.assertEqual(self.service().run(request(7)).seed, 7)
        calls = len(self.client.calls)
        with self.assertRaisesRegex(ValueError, "seed 7 "):
            self.service().run(request(7))
        self.assertEqual(len(self.client.calls), calls)
        self.assertEqual(len(self.store.list_runs()), 1)

        # The same seed is free for another Property and for a changed text.
        self.assertEqual(
            self.service().run(request(7, Property.STABILITY)).summary()["analysed"], 2
        )
        self.write("10.1039_D3MH02090H", "nothing now", "text_version: 2")
        self.write("10.1002_adfm.202204086", "nor here", "text_version: 2")
        self.assertEqual(self.service().run(request(7)).summary()["analysed"], 2)
        # Without ask_again, a used seed still means reuse.
        self.assertEqual(self.service().run(request(7, ask_again=False)).summary()["reused"], 2)

    def test_ask_again_may_use_the_seed_of_a_finding_whose_text_is_gone(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A, B], seed=7)
        self.service().run(request.model_copy(update={"dois": [A]}))
        (self.root / "extracted" / "ocr" / "plain" / "10.1039_D3MH02090H.md").unlink()
        run = self.service().run(request.model_copy(update={"ask_again": True}))
        self.assertEqual([o.status for o in run.outcomes], ["failed", "analysed"])

    def test_ask_again_fails_a_finding_rather_than_touch_one_stored_since_the_run_was_planned(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A], seed=7)
        planned = self.service().plan(request.model_copy(update={"ask_again": True}))
        other = self.service().run(request)
        before = self.store.run_findings(other.id)

        run = self.service().execute(*planned, StoredFindingsChoice.KEEP)

        self.assertEqual([o.status for o in run.outcomes], ["failed"])
        self.assertIn("seed 7", present(run.outcomes[0].error))
        self.assertEqual(self.store.run_findings(other.id), before)
        self.assertEqual(self.store.run_findings(run.id), [])

    def test_ask_again_contradicts_overwriting_and_a_seed_that_is_not_sent(self):
        contradictions: list[tuple[dict[str, Any], str]] = [
            ({"overwrite": True}, "overwrit"),
            ({"seed": None}, "not sent"),
        ]
        for contradiction, message in contradictions:
            with self.subTest(contradiction), self.assertRaisesRegex(ValueError, message):
                AnalysisRunRequest(ask_again=True, **contradiction)

    def test_changed_prompt_set_only_recomputes_its_property(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY])
        self.service().run(request)
        save_stricter(self.prompt_sets, Property.STABILITY)
        run = self.service().run(request)
        statuses = {(o.doi, o.property): o.status for o in run.outcomes}
        self.assertEqual(statuses[(A, Property.OVERPOTENTIAL)], "reused")
        self.assertEqual(statuses[(A, Property.STABILITY)], "analysed")

    def test_raising_the_answer_format_asks_again_and_keeps_the_recorded_tags(self):
        request = AnalysisRunRequest(properties=[Property.STABILITY])
        first = self.service().run(request)
        recorded = first.prompt_versions[Property.STABILITY]

        with patch("analysis.prompt_sets.ANSWER_FORMAT", ANSWER_FORMAT + 1):
            second = self.service().run(request)
            self.assertEqual(self.service().run(request).summary()["reused"], 2)

        self.assertEqual(second.summary()["analysed"], 2)
        self.assertEqual(second.prompt_numbers, first.prompt_numbers)
        self.assertNotEqual(second.prompt_versions[Property.STABILITY], recorded)
        self.assertEqual(
            present(self.store.get_run(first.id)).prompt_versions, {Property.STABILITY: recorded}
        )
        self.assertEqual({f.prompt_version for f in self.store.run_findings(first.id)}, {recorded})
        self.assertEqual(self.service().run(request).summary()["reused"], 2)

    def test_a_run_records_the_latest_version_of_every_property(self):
        before = self.prompt_sets.latest(Property.STABILITY).number
        saved = save_stricter(self.prompt_sets, Property.STABILITY)
        self.assertEqual(saved.number, before + 1)
        overpotential = self.prompt_sets.latest(Property.OVERPOTENTIAL)

        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY])
        )

        self.assertEqual(
            run.prompt_versions,
            {Property.OVERPOTENTIAL: overpotential.tag, Property.STABILITY: saved.tag},
        )
        self.assertRegex(saved.tag, rf"^v{before + 1}\+[0-9a-f]{{12}}$")
        self.assertEqual(
            run.prompt_numbers,
            {Property.OVERPOTENTIAL: overpotential.number, Property.STABILITY: before + 1},
        )
        self.assertEqual(present(self.store.get_run(run.id)).prompt_numbers, run.prompt_numbers)

    def test_a_run_uses_records_and_links_the_chosen_version_and_the_latest_of_the_others(self):
        chosen = self.prompt_sets.latest(Property.STABILITY)
        save_stricter(self.prompt_sets, Property.STABILITY)
        overpotential = save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)

        run = self.service().run(
            AnalysisRunRequest(
                properties=[Property.OVERPOTENTIAL, Property.STABILITY],
                dois=[B],
                prompt_numbers={"stability": chosen.number},  # ty: ignore[invalid-argument-type]  # a string, as JSON has it
            )
        )

        self.assertEqual(
            run.prompt_versions,
            {Property.OVERPOTENTIAL: overpotential.tag, Property.STABILITY: chosen.tag},
        )
        self.assertEqual(
            present(self.store.get_run(run.id)).prompt_numbers,  # USED_PROMPT is made from it
            {Property.OVERPOTENTIAL: overpotential.number, Property.STABILITY: chosen.number},
        )
        asked = [call["messages"][0]["content"] for call in self.client.calls]
        self.assertEqual(["Be strict." in text for text in asked], [True, False])

    def test_a_version_for_a_property_outside_the_run_is_refused(self):
        latest = self.prompt_sets.latest(Property.STABILITY)
        request = AnalysisRunRequest(
            properties=[Property.OVERPOTENTIAL],
            prompt_numbers={"stability": latest.number},  # ty: ignore[invalid-argument-type]  # a string, as JSON has it
        )
        with self.assertRaisesRegex(ValueError, "stability"):
            self.service().plan(request)
        self.assertEqual(self.store.list_runs(), [])

    def test_an_unknown_version_is_refused(self):
        request = AnalysisRunRequest(
            prompt_numbers={"stability": 99},  # ty: ignore[invalid-argument-type]  # a string, as JSON has it
        )
        with self.assertRaisesRegex(PromptSetNotFound, "no version 99 of the stability"):
            self.service().plan(request)
        self.assertEqual(self.store.list_runs(), [])

    def test_switching_back_to_an_older_version_reuses_its_findings(self):
        older = self.prompt_sets.latest(Property.STABILITY).number
        latest = AnalysisRunRequest(properties=[Property.STABILITY])
        self.service().run(latest)
        save_stricter(self.prompt_sets, Property.STABILITY)
        self.assertEqual(self.service().run(latest).summary()["analysed"], 2)

        back = latest.model_copy(update={"prompt_numbers": {Property.STABILITY: older}})
        self.assertEqual(self.service().run(back).summary()["reused"], 2)

    def test_a_save_during_a_run_does_not_change_the_prompt_set_it_uses(self):
        service = self.service()
        run, prompt_sets, asker = service.plan(
            AnalysisRunRequest(properties=[Property.STABILITY], dois=[A])
        )
        planned = run.prompt_versions[Property.STABILITY]
        save_stricter(self.prompt_sets, Property.STABILITY)

        service.execute(run, prompt_sets, asker)

        self.assertEqual(run.prompt_versions[Property.STABILITY], planned)
        self.assertEqual(self.store.run_findings(run.id)[0].prompt_version, planned)
        self.assertTrue(self.client.calls)
        self.assertTrue(
            all("Be strict." not in call["messages"][0]["content"] for call in self.client.calls)
        )

    def test_a_property_without_a_prompt_set_is_refused_when_the_run_starts(self):
        self.prompt_sets = InMemoryPromptSetRepository()
        with self.assertRaises(PromptSetNotFound):
            self.service().plan(AnalysisRunRequest(properties=[Property.STABILITY]))
        self.assertEqual(self.store.list_runs(), [])

    def test_missing_rendition_and_unusable_answers_fail_per_finding(self):
        (self.root / "extracted" / "ocr" / "plain" / "10.1002_adfm.202204086.md").write_text(
            markdown({1: "BROKEN"}), encoding="utf-8"
        )
        run = self.service().run(
            AnalysisRunRequest(
                properties=[Property.OVERPOTENTIAL],
                dois=[A, B, "10.1038/s41563-019-0535-9"],
            )
        )
        self.assertEqual(run.state, "completed")
        statuses = [o.status for o in run.outcomes]
        self.assertEqual(statuses, ["analysed", "failed", "failed"])
        self.assertIn("gave a usable answer", run.outcomes[1].error)
        self.assertIn("no ocr Rendition", run.outcomes[2].error)

    def test_a_run_records_the_registry_parameters_unless_overridden(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A])
        run = self.service().run(request)
        self.assertEqual((run.temperature, run.max_tokens), (0.0, 2048))
        self.assertEqual(self.client.calls[-1]["temperature"], 0.0)

        overridden = self.service().run(request.model_copy(update={"temperature": 0.7}))
        self.assertEqual((overridden.temperature, overridden.max_tokens), (0.7, 2048))
        self.assertEqual(self.client.calls[-1]["temperature"], 0.7)
        self.assertEqual(self.client.calls[-1]["max_tokens"], 2048)
        finding = self.store.run_findings(overridden.id)[0]
        self.assertEqual((finding.temperature, finding.max_tokens), (0.7, 2048))

        limited = self.service().run(request.model_copy(update={"max_tokens": 512}))
        self.assertEqual((limited.temperature, limited.max_tokens), (0.0, 512))
        self.assertEqual(self.client.calls[-1]["max_tokens"], 512)

    def test_overrides_have_the_registry_bounds(self):
        for bad in ({"temperature": -0.1}, {"temperature": 2.1}, {"max_tokens": 0}):
            with self.assertRaises(ValueError):
                AnalysisRunRequest(**bad)  # ty: ignore[invalid-argument-type]  # bad on purpose
        AnalysisRunRequest(temperature=2, max_tokens=1)

    def test_a_model_without_chat_parameters_is_refused_when_the_run_starts(self):
        from workspace import LlmModels

        from tests.fakes import parameter_registry

        registry, clients = parameter_registry()
        service = self.service()
        service.asker_factory = LlmModels(lambda: registry).asker
        with self.assertRaisesRegex(ValueError, "model 'bare' has no chat parameters"):
            service.plan(AnalysisRunRequest(model="bare"))
        self.assertEqual(self.store.list_runs(), [])
        self.assertEqual(clients, [])

    def test_unreachable_model_fails_the_run(self):
        def unreachable(messages, n):
            raise ConnectionError("connection refused")

        self.client = FakeChatClient(unreachable)
        run = self.service().run(AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]))
        self.assertEqual(run.state, "failed")
        self.assertIn("connection refused", run.message)
        self.assertIsNotNone(present(self.store.get_run(run.id)).finished_at)

    def test_cancel_stops_between_findings(self):
        seen = []
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]),
            on_progress=lambda current, outcome: seen.append(outcome),
            should_stop=lambda: len(seen) >= 1,
        )
        self.assertEqual(run.state, "cancelled")
        self.assertEqual(len(run.outcomes), 1)

    def test_a_run_records_whether_it_is_traced(self):
        recording_traces(self)  # the real trace_scope would send to Langfuse's cloud
        for active in (True, False):
            with self.subTest(active=active):
                with patch.object(tracing, "calls_are_traced", return_value=active):
                    run = self.service().run(
                        AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
                    )
                self.assertIs(run.traced, active)
                self.assertIs(present(self.store.get_run(run.id)).traced, active)

    def test_a_running_run_is_already_stored_with_its_traced_flag(self):
        stored = []
        recording_traces(self)  # the real trace_scope would send to Langfuse's cloud
        with patch.object(tracing, "calls_are_traced", return_value=True):
            self.service().run(
                AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]),
                on_progress=lambda current, outcome: stored.append(self.store.get_run(current.id)),
            )
        self.assertEqual(stored[0].state, "running")
        self.assertIs(stored[0].traced, True)


# A registry entry that sends every nullable parameter, so "no override" and "not sent" differ.
SENDING_EVERYTHING: dict[str, Any] = {
    **CHAT_PARAMETERS,
    "temperature": 0.2,
    "top_p": 0.9,
    "reasoning_effort": "high",
    "seed": 1,
    "presence_penalty": 1.5,
    "top_k": 20,
}
NULLABLE = {
    "temperature": 0.7,
    "top_p": 0.5,
    "reasoning_effort": "low",
    "seed": 0,
    "presence_penalty": 0.0,
    "top_k": 5,
}


def sent(call):
    """The fields of a request as the provider sees them: `extra_body` is merged into the body."""
    return {**call, **call.get("extra_body", {})}


class NullableOverridesTest(RunFixture):
    def service(self):
        service = super().service()
        service.asker_factory = lambda model: PropertyAsker(
            self.client, "m", **SENDING_EVERYTHING, retries=0
        )
        return service

    def run_with(self, **overrides):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A], **overrides)
        run = self.service().run(request)
        self.assertEqual(run.state, "completed")
        return run, sent(self.client.calls[-1]), self.store.run_findings(run.id)[0]

    def test_a_missing_field_keeps_the_registry_value(self):
        run, call, finding = self.run_with()
        for name in NULLABLE:
            with self.subTest(name):
                self.assertEqual(call[name], SENDING_EVERYTHING[name])
                self.assertEqual(getattr(run, name), SENDING_EVERYTHING[name])
                self.assertEqual(getattr(finding, name), SENDING_EVERYTHING[name])

    def test_an_explicit_null_overrides_to_not_sent(self):
        for name in NULLABLE:
            with self.subTest(name):
                run, call, finding = self.run_with(**{name: None})
                self.assertNotIn(name, call)
                self.assertIsNone(getattr(run, name))
                self.assertIsNone(getattr(finding, name))
                others = [other for other in NULLABLE if other != name]
                self.assertEqual(
                    [call[other] for other in others],
                    [SENDING_EVERYTHING[other] for other in others],
                )

    def test_a_value_overrides(self):
        for name, value in NULLABLE.items():
            with self.subTest(name):
                run, call, finding = self.run_with(**{name: value})
                self.assertEqual(call[name], value)
                self.assertEqual(getattr(run, name), value)
                self.assertEqual(getattr(finding, name), value)

    def test_an_override_set_by_model_copy_counts_as_given(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A])
        run = self.service().run(request.model_copy(update={"top_p": None}))
        self.assertIsNone(run.top_p)

    def test_a_null_max_tokens_is_no_override(self):
        run, call, _ = self.run_with(max_tokens=None)
        self.assertEqual((run.max_tokens, call["max_tokens"]), (2048, 2048))

    def test_a_run_that_sends_no_temperature_reuses_its_findings(self):
        self.run_with(temperature=None)
        calls = len(self.client.calls)
        again = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], dois=[A], temperature=None)
        )
        self.assertEqual(again.summary()["reused"], 1)
        self.assertEqual(len(self.client.calls), calls)

    def test_a_different_top_p_or_effort_asks_again(self):
        self.run_with()
        for update in ({"top_p": 0.5}, {"top_p": None}, {"reasoning_effort": "low"}):
            with self.subTest(update):
                calls = len(self.client.calls)
                run, _, _ = self.run_with(**update)
                self.assertEqual(run.summary()["analysed"], 1)
                self.assertGreater(len(self.client.calls), calls)

    def test_runs_that_differ_only_in_seed_share_no_findings_and_the_same_seed_reuses(self):
        first, _, _ = self.run_with(seed=1)
        second, _, _ = self.run_with(seed=2)
        self.assertEqual(second.summary()["analysed"], 1)
        keys = [{f.key for f in self.store.run_findings(run.id)} for run in (first, second)]
        self.assertTrue(keys[0].isdisjoint(keys[1]))
        calls = len(self.client.calls)
        again, _, _ = self.run_with(seed=1)
        self.assertEqual(again.summary()["reused"], 1)
        self.assertEqual({f.key for f in self.store.run_findings(again.id)}, keys[0])
        self.assertEqual(len(self.client.calls), calls)

    def test_a_different_presence_penalty_or_top_k_asks_again(self):
        self.run_with()
        for update in ({"presence_penalty": 0}, {"presence_penalty": None}, {"top_k": 5}):
            with self.subTest(update):
                run, _, _ = self.run_with(**update)
                self.assertEqual(run.summary()["analysed"], 1)

    def test_switching_the_json_schema_off_in_the_registry_asks_again(self):
        run, _, finding = self.run_with()
        self.assertIs(run.use_json_schema, True)
        self.assertIs(finding.use_json_schema, True)
        with patch.dict(SENDING_EVERYTHING, use_json_schema=False):
            run, call, finding = self.run_with()
        self.assertEqual(run.summary()["analysed"], 1)
        self.assertNotIn("response_format", call)
        self.assertIs(run.use_json_schema, False)
        self.assertIs(finding.use_json_schema, False)

    def test_overrides_have_the_registry_bounds(self):
        for bad in (
            {"top_p": 0},
            {"top_p": 1.1},
            {"reasoning_effort": "extreme"},
            {"seed": -1},
            {"seed": 1.5},
            {"presence_penalty": -2.1},
            {"presence_penalty": 2.1},
            {"top_k": 0},
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                AnalysisRunRequest(**bad)  # ty: ignore[invalid-argument-type]  # bad on purpose
        AnalysisRunRequest(top_p=1, reasoning_effort="max", seed=0, presence_penalty=-2, top_k=1)
        AnalysisRunRequest(presence_penalty=2)


class FindingKeyTest(unittest.TestCase):
    INPUTS = (A, Property.OVERPOTENTIAL, AnalysisMethod.PROMPTED, Rendition.OCR, "m", "v1", "")

    def key(self, **parameters: Any):
        sent: dict[str, Any] = {"temperature": 0.0, "max_tokens": 2048, **parameters}
        return finding_key(*self.INPUTS, **sent)

    def test_a_finding_that_sends_no_top_p_or_effort_keeps_its_old_key(self):
        # Pinned before top_p and reasoning_effort existed: stored Findings must stay valid.
        self.assertEqual(self.key(), "582f679294cde465c878efee")
        self.assertEqual(self.key(temperature=1), "24737227de19cc3ed803bb0d")
        self.assertEqual(self.key(top_p=None, reasoning_effort=None), self.key())

    def test_each_parameter_value_gives_its_own_key(self):
        keys = {
            self.key(),
            self.key(temperature=None),
            self.key(top_p=0.9),
            self.key(top_p=0.5),
            self.key(reasoning_effort="high"),
            self.key(reasoning_effort="low"),
            self.key(top_p=0.9, reasoning_effort="high"),
        }
        self.assertEqual(len(keys), 7)

    def test_a_finding_that_sends_no_new_parameter_with_the_schema_on_keeps_its_old_key(self):
        # Pinned before seed, presence_penalty, top_k and use_json_schema were part of the key.
        not_sent = {"seed": None, "presence_penalty": None, "top_k": None}
        for schema in (True, None):  # None: not recorded, counts as on
            with self.subTest(schema):
                self.assertEqual(
                    self.key(**not_sent, use_json_schema=schema), "582f679294cde465c878efee"
                )
        self.assertEqual(
            self.key(top_p=0.9, reasoning_effort="high", **not_sent, use_json_schema=True),
            "5d349eb25ae1680cbf635cd5",
        )

    def test_a_text_without_a_hash_keeps_the_old_key(self):
        self.assertEqual(self.key(text_hash=None), "582f679294cde465c878efee")
        retrieval = finding_key(
            A,
            Property.STABILITY,
            AnalysisMethod.RETRIEVAL,
            Rendition.PYPDF,
            "m",
            "v1",
            "top_k=8;chunks=1200/150;embedding=nomic",
            temperature=0.0,
            max_tokens=2048,
        )
        self.assertEqual(retrieval, "a5c0bb0d1670ea3bdbe17c10")

    def test_each_text_hash_gives_its_own_key(self):
        keys = {self.key(), self.key(text_hash="a"), self.key(text_hash="b")}
        self.assertEqual(len(keys), 3)

    def test_each_new_parameter_and_the_schema_being_off_give_their_own_key(self):
        keys = {
            self.key(),
            self.key(seed=0),
            self.key(seed=1),
            self.key(presence_penalty=0.0),
            self.key(presence_penalty=1.5),
            self.key(top_k=1),
            self.key(top_k=20),
            self.key(use_json_schema=False),
        }
        self.assertEqual(len(keys), 8)
        self.assertEqual(self.key(presence_penalty=0), self.key(presence_penalty=0.0))


class ExportAndNodesTest(RunFixture):
    def setUp(self):
        super().setUp()
        self.run_ = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.ECONOMIC_VIABILITY])
        )
        self.findings = self.store.run_findings(self.run_.id)

    def test_csv_has_a_row_per_value_statement_or_finding(self):
        lines = findings_to_csv(self.run_, self.findings).splitlines()
        self.assertEqual(lines[0].split(","), list(CSV_COLUMNS))
        # A: one value + one statement; B: two Findings without values.
        self.assertEqual(len(lines) - 1, 4)
        value_row = next(line for line in lines if "overpotential_mV" in line)
        self.assertIn(",310.0,mV,310.0,A,", value_row)

    def test_finding_node_round_trip(self):
        for finding in self.findings:
            node = finding_to_node(finding)
            self.assertTrue(all(not isinstance(v, (dict, list)) for v in node.values()))
            self.assertEqual(node_to_finding(node), finding)

    def test_records_stored_before_parameters_load_as_not_recorded(self):
        old_run = run_to_node(self.run_)
        del old_run["temperature"], old_run["max_tokens"]
        self.assertEqual(
            (node_to_run(old_run).temperature, node_to_run(old_run).max_tokens), (None, None)
        )
        old_finding = finding_to_node(self.findings[0])
        del old_finding["temperature"], old_finding["max_tokens"]
        finding = node_to_finding(old_finding)
        self.assertEqual((finding.temperature, finding.max_tokens), (None, None))
        # Kept as JSON, as the CLI writes a run (and the in-memory store copies it).
        dumped = self.run_.model_dump(mode="json")
        del dumped["temperature"], dumped["max_tokens"]
        self.assertIsNone(AnalysisRun.model_validate(dumped).temperature)
        cells = first_csv_row(node_to_run(old_run), [finding])
        self.assertEqual((cells["temperature"], cells["max_tokens"]), ("", ""))

    def test_runs_stored_before_prompt_set_versions_load_with_their_old_tags(self):
        old_run = run_to_node(self.run_)
        del old_run["prompt_numbers_json"]
        old_run["prompt_versions_json"] = '{"overpotential": "v3+0123456789ab"}'
        run = node_to_run(old_run)
        self.assertEqual(run.prompt_numbers, {})
        self.assertEqual(run.prompt_versions, {Property.OVERPOTENTIAL: "v3+0123456789ab"})

    def test_runs_stored_before_the_traced_flag_load_it_as_unknown(self):
        old_run = run_to_node(self.run_.model_copy(update={"traced": True}))
        del old_run["traced"]
        self.assertIsNone(node_to_run(old_run).traced)

    def test_the_traced_flag_round_trips_through_nodes(self):
        for traced in (True, False, None):
            run = self.run_.model_copy(update={"traced": traced})
            self.assertIs(node_to_run(run_to_node(run)).traced, traced)

    def test_the_trace_id_round_trips_through_nodes(self):
        finding = self.findings[0].model_copy(update={"trace_id": "abc123"})
        self.assertEqual(node_to_finding(finding_to_node(finding)).trace_id, "abc123")

    def test_findings_stored_before_trace_ids_load_without_one(self):
        old_finding = finding_to_node(self.findings[0].model_copy(update={"trace_id": "abc123"}))
        del old_finding["trace_id"]
        self.assertIsNone(node_to_finding(old_finding).trace_id)

    def test_the_shown_text_round_trips_through_nodes(self):
        finding = self.findings[0].model_copy(update={"shown_text": "[page 2]\nη = 310 mV"})
        loaded = node_to_finding(finding_to_node(finding))
        self.assertEqual(loaded.shown_text, "[page 2]\nη = 310 mV")

    def test_a_finding_stored_before_it_kept_the_shown_text_loads_without_and_is_reused(self):
        for finding in self.findings:
            node = finding_to_node(finding.model_copy(update={"shown_text": "[page 1]\nx"}))
            node.pop("shown_text", None)
            self.store.save_finding(self.run_.id, node_to_finding(node))

        again = self.service().run(AnalysisRunRequest(properties=self.run_.properties))

        self.assertEqual(again.summary()["reused"], len(self.findings))
        self.assertEqual({f.shown_text for f in self.store.run_findings(again.id)}, {None})

    def test_the_own_trace_flag_round_trips_through_nodes(self):
        finding = self.findings[0].model_copy(update={"trace_id": "abc123", "own_trace": True})
        self.assertIs(node_to_finding(finding_to_node(finding)).own_trace, True)

    def test_a_finding_stored_before_it_had_its_own_trace_is_reused_and_keeps_its_trace(self):
        for finding in self.findings:
            node = finding_to_node(finding.model_copy(update={"trace_id": "document-trace"}))
            node.pop("own_trace", None)
            self.store.save_finding(self.run_.id, node_to_finding(node))

        again = self.service().run(AnalysisRunRequest(properties=self.run_.properties))

        self.assertEqual(again.summary()["reused"], len(self.findings))
        self.assertEqual(
            {(f.trace_id, f.own_trace) for f in self.store.run_findings(again.id)},
            {("document-trace", False)},
        )

    def test_records_stored_before_top_p_and_effort_load_them_as_null(self):
        old_run = run_to_node(self.run_)
        del old_run["top_p"], old_run["reasoning_effort"]
        run = node_to_run(old_run)
        self.assertEqual((run.top_p, run.reasoning_effort), (None, None))
        old_finding = finding_to_node(self.findings[0])
        del old_finding["top_p"], old_finding["reasoning_effort"]
        finding = node_to_finding(old_finding)
        self.assertEqual((finding.top_p, finding.reasoning_effort), (None, None))

    def test_records_stored_before_the_new_parameters_load_the_schema_as_not_recorded(self):
        new = ("seed", "presence_penalty", "top_k", "use_json_schema")
        old_run = run_to_node(self.run_)
        old_finding = finding_to_node(self.findings[0])
        for name in new:
            del old_run[name], old_finding[name]
        for record in (node_to_run(old_run), node_to_finding(old_finding)):
            self.assertEqual([getattr(record, name) for name in new], [None] * 4)
            self.assertEqual(record.max_tokens, 2048)

    def test_the_new_parameters_round_trip_through_nodes(self):
        update = {"seed": 0, "presence_penalty": 0.0, "top_k": 20, "use_json_schema": False}
        finding = self.findings[0].model_copy(update=update)
        self.assertEqual(node_to_finding(finding_to_node(finding)), finding)
        run = self.run_.model_copy(update=update)
        self.assertEqual(node_to_run(run_to_node(run)), run)

    def test_csv_carries_the_parameters(self):
        cells = first_csv_row(self.run_, self.findings)
        self.assertEqual((cells["temperature"], cells["max_tokens"]), ("0.0", "2048"))
        self.assertIn("top_p", CSV_COLUMNS)
        self.assertIn("reasoning_effort", CSV_COLUMNS)

    def test_csv_writes_not_sent_as_a_dash_and_not_recorded_as_empty(self):
        sent = self.findings[0].model_copy(update={"top_p": 0.9, "reasoning_effort": "high"})
        cells = first_csv_row(self.run_, [sent])
        self.assertEqual((cells["top_p"], cells["reasoning_effort"]), ("0.9", "high"))
        not_sent = self.findings[0].model_copy(update={"temperature": None})
        cells = first_csv_row(self.run_, [not_sent])
        self.assertEqual(
            (cells["temperature"], cells["top_p"], cells["reasoning_effort"]), ("–", "–", "–")
        )
        not_recorded = not_sent.model_copy(update={"max_tokens": None})
        cells = first_csv_row(self.run_, [not_recorded])
        self.assertEqual(
            (cells["temperature"], cells["max_tokens"], cells["top_p"], cells["reasoning_effort"]),
            ("", "", "", ""),
        )

    def test_csv_writes_the_new_parameters_and_an_unrecorded_schema_as_empty(self):
        names = ("seed", "presence_penalty", "top_k", "use_json_schema")

        def cells(**update):
            row = first_csv_row(self.run_, [self.findings[0].model_copy(update=update)])
            return tuple(row[name] for name in names)

        self.assertEqual(cells(), ("–", "–", "–", "True"))
        self.assertEqual(
            cells(seed=0, presence_penalty=0.0, top_k=20, use_json_schema=False),
            ("0", "0.0", "20", "False"),
        )
        # Stored after max_tokens but before the schema was: not sent, and not recorded.
        self.assertEqual(cells(use_json_schema=None), ("–", "–", "–", ""))
        self.assertEqual(cells(max_tokens=None, use_json_schema=None), ("", "", "", ""))

    def test_top_p_and_effort_round_trip_through_nodes(self):
        finding = self.findings[0].model_copy(update={"top_p": 0.9, "reasoning_effort": "high"})
        self.assertEqual(node_to_finding(finding_to_node(finding)), finding)
        run = self.run_.model_copy(update={"top_p": 0.9, "reasoning_effort": "high"})
        self.assertEqual(node_to_run(run_to_node(run)), run)

    def test_run_node_round_trip(self):
        node = run_to_node(self.run_)
        self.assertIsInstance(node["outcomes_json"], str)
        self.assertEqual(node_to_run(node), self.run_)


if __name__ == "__main__":
    unittest.main()
