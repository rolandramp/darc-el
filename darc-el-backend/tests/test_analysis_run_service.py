import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from analysis import (
    CSV_COLUMNS,
    AnalysisRunRequest,
    AnalysisRunService,
    InMemoryAnalysisStore,
    PropertyAsker,
    finding_to_node,
    findings_to_csv,
    node_to_finding,
    node_to_run,
    run_to_node,
)
from corpus import RenditionStore
from ground_truth import parse_ground_truth_rows
from vocabulary import AnalysisMethod, Property, Rendition

from tests.fakes import CHAT_PARAMETERS, FakeChatClient, last_passage, markdown
from tests.paths import REPO_ROOT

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


class RunFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ocr = self.root / "extracted" / "ocr"
        ocr.mkdir(parents=True)
        (ocr / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "intro", 2: "S-FeCo η = 310 mV, noble-metal-free"}), encoding="utf-8"
        )
        (ocr / "10.1002_adfm.202204086.md").write_text(
            markdown({1: "nothing here"}), encoding="utf-8"
        )
        self.prompts = self.root / "prompts"
        shutil.copytree(REPO_ROOT / "config" / "prompts", self.prompts)
        self.client = FakeChatClient(reply)
        self.store = InMemoryAnalysisStore()

    def service(self):
        return AnalysisRunService(
            renditions=RenditionStore(root=self.root / "extracted"),
            prompts_dir=self.prompts,
            asker_factory=lambda model: PropertyAsker(self.client, model or "m", **CHAT_PARAMETERS, retries=0),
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
            findings[(A, Property.ECONOMIC_VIABILITY)].statement.text, "No noble metals."
        )
        self.assertFalse(findings[(B, Property.OVERPOTENTIAL)].reported)
        self.assertEqual(self.store.get_run(run.id).state, "completed")

    def test_second_run_reuses_findings(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        first = self.service().run(request)
        calls = len(self.client.calls)
        second = self.service().run(request)
        self.assertNotEqual(first.id, second.id)
        self.assertEqual(second.summary()["reused"], 2)
        self.assertEqual(len(self.client.calls), calls)
        self.assertEqual(len(self.store.run_findings(second.id)), 2)

    def test_overwrite_asks_again(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        self.service().run(request)
        calls = len(self.client.calls)
        run = self.service().run(request.model_copy(update={"overwrite": True}))
        self.assertEqual(run.summary()["analysed"], 2)
        self.assertGreater(len(self.client.calls), calls)

    def test_changed_prompt_set_only_recomputes_its_property(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY])
        self.service().run(request)
        path = self.prompts / "stability.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        data["instructions"] += "\nBe strict."
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        run = self.service().run(request)
        statuses = {(o.doi, o.property): o.status for o in run.outcomes}
        self.assertEqual(statuses[(A, Property.OVERPOTENTIAL)], "reused")
        self.assertEqual(statuses[(A, Property.STABILITY)], "analysed")

    def test_missing_rendition_and_unusable_answers_fail_per_finding(self):
        (self.root / "extracted" / "ocr" / "10.1002_adfm.202204086.md").write_text(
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
        self.assertIsNotNone(self.store.get_run(run.id).finished_at)

    def test_cancel_stops_between_findings(self):
        seen = []
        run = self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL]),
            on_progress=lambda current, outcome: seen.append(outcome),
            should_stop=lambda: len(seen) >= 1,
        )
        self.assertEqual(run.state, "cancelled")
        self.assertEqual(len(run.outcomes), 1)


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

    def test_run_node_round_trip(self):
        node = run_to_node(self.run_)
        self.assertIsInstance(node["outcomes_json"], str)
        self.assertEqual(node_to_run(node), self.run_)


if __name__ == "__main__":
    unittest.main()
