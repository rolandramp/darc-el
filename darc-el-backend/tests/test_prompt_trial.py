import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from analysis import (
    PromptTrialRequest,
    PromptTrialService,
    PropertyAsker,
    format_trial,
)
from analysis.prompt_sets import PromptSetNotFound
from corpus import RenditionStore, rendition_file
from fastapi.testclient import TestClient
from ground_truth import parse_ground_truth_rows
from vocabulary import AnalysisMethod, Property, Rendition
from workspace import MemoryStorage, Workspace

import analyze_cli
import main
from tests.fakes import (
    CHAT_PARAMETERS,
    CHUNK_VERSIONS,
    FakeChatClient,
    FakeModels,
    cli_workspace,
    config_prompt_sets,
    last_passage,
    markdown,
    recording_traces,
)
from tests.paths import REPO_ROOT

LLM_CONFIG_PATH = REPO_ROOT / "config" / "llm_models.yaml"
LINKS = {"LANGFUSE_UI_URL": "http://localhost:3000", "LANGFUSE_PROJECT_ID": "darc-el"}
NO_LINKS = {"LANGFUSE_UI_URL": "", "LANGFUSE_BASE_URL": "", "LANGFUSE_PROJECT_ID": ""}

GROUND_TRUTH = parse_ground_truth_rows(
    [
        ("doi", "Material", "Overpotential (mV)", "Stability test (h)", "Economic Viability"),
        ("10.1039/D3MH02090H", "S-FeCo", 310, 275, None),
        (None, "S-Co", 333, None, None),
    ]
)


def reply(messages, _):
    if "PAGE-2" in last_passage(messages):
        return {
            "reported": True,
            "values": [
                {
                    "evidence": "overpotential of 310 mV",
                    "quantity": "overpotential_mV",
                    "value": 310,
                    "unit": "mV",
                    "material": "S-FeCo",
                    "conditions": "10 mA cm-2",
                }
            ],
        }
    return {"reported": False, "values": []}


class TrialFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "ocr" / "plain").mkdir(parents=True)
        (self.root / "ocr" / "plain" / "10.1039_D3MH02090H.md").write_text(
            markdown(
                {
                    1: "PAGE-1 introduction",
                    2: "PAGE-2 S-FeCo shows an overpotential of 310 mV at 10 mA cm-2.",
                    3: "PAGE-3 conclusion",
                    4: "References\n[1] someone",
                }
            ),
            encoding="utf-8",
        )
        self.client = FakeChatClient(reply)
        self.prompt_sets = config_prompt_sets()

    def save_marked(self, marker):
        """Save a new overpotential version whose instructions and first example carry marker."""
        data = yaml.safe_load(self.prompt_sets.latest(Property.OVERPOTENTIAL).text)
        data["instructions"] += f"\n{marker}-INSTRUCTIONS"
        data["examples"][0]["text"] += f" {marker}-EXAMPLE"
        return self.prompt_sets.save(Property.OVERPOTENTIAL, yaml.safe_dump(data)).version

    def link_variables(self, variables):
        # Empty, not absent: the CLI takes an absent variable from the developer's .env.
        env = patch.dict(os.environ, {**NO_LINKS, **variables})
        env.start()
        self.addCleanup(env.stop)

    def service(self):
        return PromptTrialService(
            store=RenditionStore(root=self.root),
            prompt_sets=self.prompt_sets,
            asker_factory=lambda model: PropertyAsker(
                self.client, model or "default-model", **CHAT_PARAMETERS
            ),
            ground_truth=GROUND_TRUTH,
        )


class PromptTrialServiceTest(TrialFixture):
    def test_trial_compares_with_ground_truth(self):
        result = self.service().run(
            PromptTrialRequest(doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL)
        )
        self.assertEqual(result.doi, "10.1039/d3mh02090h")
        self.assertEqual(result.model, "default-model")
        self.assertEqual(result.prompt_version, self.prompt_sets.latest(Property.OVERPOTENTIAL).tag)
        self.assertEqual(result.back_matter_from, 4)
        self.assertEqual([p.page for p in result.pages], [1, 2, 3])
        self.assertTrue(result.finding.reported)
        self.assertTrue(result.finding.verified)
        self.assertEqual(result.expected.values, {"overpotential_mV": [310.0, 333.0]})
        self.assertFalse(result.used_as_example)

        report = format_trial(result)
        self.assertIn("✓ p2 overpotential_mV = 310 mV", report)
        self.assertIn("overpotential_mV: 310, 333", report)

    def test_trial_uses_the_latest_version(self):
        latest = self.prompt_sets.latest(Property.OVERPOTENTIAL)
        data = yaml.safe_load(latest.text)
        data["instructions"] += "\nTRIAL-MARKER"
        saved = self.prompt_sets.save(Property.OVERPOTENTIAL, yaml.safe_dump(data)).version

        result = self.service().run(
            PromptTrialRequest(doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL)
        )

        self.assertEqual(result.prompt_version, saved.tag)
        self.assertIn("TRIAL-MARKER", self.client.calls[0]["messages"][0]["content"])

    def test_trial_uses_the_version_it_names(self):
        chosen = self.save_marked("CHOSEN")
        self.save_marked("LATER")

        result = self.service().run(
            PromptTrialRequest(
                doi="10.1039/D3MH02090H",
                property=Property.OVERPOTENTIAL,
                version=chosen.number,
            )
        )

        self.assertEqual(result.prompt_version, chosen.tag)
        prompt = "\n".join(m["content"] for m in self.client.calls[0]["messages"])
        self.assertIn("CHOSEN-INSTRUCTIONS", prompt)
        self.assertIn("CHOSEN-EXAMPLE", prompt)
        self.assertNotIn("LATER", prompt)

    def test_unknown_version_does_not_call_the_model(self):
        with self.assertRaises(PromptSetNotFound):
            self.service().run(
                PromptTrialRequest(
                    doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL, version=999
                )
            )
        self.assertEqual(self.client.calls, [])

    def test_property_not_assessed_for_the_document(self):
        result = self.service().run(
            PromptTrialRequest(doi="10.1039/d3mh02090h", property=Property.ACTIVATION_ENERGY)
        )
        self.assertFalse(result.expected.known)
        self.assertIn("not assessed for this Document", format_trial(result))

    def test_retrieval_not_available_yet(self):
        with self.assertRaises(ValueError):
            self.service().run(
                PromptTrialRequest(
                    doi="10.1039/d3mh02090h",
                    property=Property.OVERPOTENTIAL,
                    method=AnalysisMethod.RETRIEVAL,
                )
            )

    def test_missing_rendition(self):
        with self.assertRaises(FileNotFoundError):
            self.service().run(
                PromptTrialRequest(
                    doi="10.1039/d3mh02090h",
                    property=Property.OVERPOTENTIAL,
                    rendition=Rendition.PYPDF,
                )
            )

    def test_trial_reads_the_rendition_with_figures(self):
        path = rendition_file(self.root, Rendition.OCR_FIGURES, "10.1039_D3MH02090H")
        path.parent.mkdir(parents=True)
        block = "<figure-values>\n- S-FeCo: overpotential of 310 mV\n</figure-values>"
        path.write_text(markdown({1: f"PAGE-2\n\n{block}"}), encoding="utf-8")
        result = self.service().run(
            PromptTrialRequest(
                doi="10.1039/d3mh02090h",
                property=Property.OVERPOTENTIAL,
                rendition=Rendition.OCR_FIGURES,
            )
        )
        [value] = result.finding.values
        self.assertTrue(value.evidence.from_figure)


class PromptTrialRouteTest(TrialFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(main.app, main.load_llm_registry_config(str(LLM_CONFIG_PATH)))
        main.app.state.workspace = lambda: Workspace(
            source_root=self.root / "data",
            extracted_root=self.root,
            ground_truth=GROUND_TRUTH,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(self.client, default_model="default-model"),
            storage=MemoryStorage(),
            prompt_sets=self.prompt_sets,
        )
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def test_trial_endpoint(self):
        response = self.http.post(
            "/analysis/trial", json={"doi": "10.1039/D3MH02090H", "property": "overpotential"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertTrue(body["finding"]["reported"])
        self.assertTrue(body["finding"]["verified"])
        self.assertEqual(body["expected"]["values"], {"overpotential_mV": [310.0, 333.0]})

    def trial_link(self):
        response = self.http.post(
            "/analysis/trial", json={"doi": "10.1039/D3MH02090H", "property": "overpotential"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        return body["trace_id"], body["langfuse_trace_url"]

    def test_a_traced_trial_links_to_its_trace(self):
        self.link_variables(LINKS)
        traces = recording_traces(self)
        link = self.trial_link()
        (scope,) = traces.scopes
        url = f"http://localhost:3000/project/darc-el/traces/{scope.trace_id}"
        self.assertEqual(link, (scope.trace_id, url))

    def test_an_untraced_trial_has_no_link(self):
        self.link_variables(LINKS)
        self.assertEqual(self.trial_link(), (None, None))

    def test_a_traced_trial_has_no_link_without_the_link_variables(self):
        self.link_variables(NO_LINKS)
        traces = recording_traces(self)
        link = self.trial_link()
        self.assertEqual(link, (traces.scopes[0].trace_id, None))

    def test_trial_endpoint_with_a_version(self):
        chosen = self.save_marked("CHOSEN")
        self.save_marked("LATER")
        response = self.http.post(
            "/analysis/trial",
            json={
                "doi": "10.1039/D3MH02090H",
                "property": "overpotential",
                "version": chosen.number,
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["prompt_version"], chosen.tag)

    def test_unknown_version_is_404(self):
        response = self.http.post(
            "/analysis/trial",
            json={"doi": "10.1039/D3MH02090H", "property": "overpotential", "version": 999},
        )
        self.assertEqual(response.status_code, 404, response.text)
        self.assertIn("version 999", response.json()["detail"])
        self.assertEqual(self.client.calls, [])

    def test_missing_rendition_is_404(self):
        response = self.http.post(
            "/analysis/trial",
            json={"doi": "10.1039/D3MH02090H", "property": "overpotential", "rendition": "pypdf"},
        )
        self.assertEqual(response.status_code, 404)

    def test_unknown_property_is_422(self):
        response = self.http.post(
            "/analysis/trial", json={"doi": "10.1039/D3MH02090H", "property": "activity"}
        )
        self.assertEqual(response.status_code, 422)

    def test_model_failure_is_502(self):
        self.client = FakeChatClient(lambda messages, n: "not json")
        response = self.http.post(
            "/analysis/trial", json={"doi": "10.1039/D3MH02090H", "property": "overpotential"}
        )
        self.assertEqual(response.status_code, 502)


class AnalyzeCliTest(TrialFixture):
    def printed_trial(self, *options):
        with (
            cli_workspace(
                models=FakeModels(self.client, default_model="cli-model"),
                ground_truth=GROUND_TRUTH,
                prompt_sets=self.prompt_sets,
            ),
            patch("builtins.print") as printed,
        ):
            code = analyze_cli.main(
                [
                    "trial",
                    "--doi",
                    "10.1039/D3MH02090H",
                    "--property",
                    "overpotential",
                    "--extracted-root",
                    str(self.root),
                    *options,
                ]
            )
        self.assertEqual(code, 0)
        (output,) = [c.args[0] for c in printed.call_args_list if "file" not in c.kwargs]
        return output

    def test_trial_command(self):
        output = self.printed_trial()
        self.assertIn("cli-model", output)
        self.assertIn("overpotential_mV: 310, 333", output)

    def test_a_traced_trial_prints_its_trace_link_last(self):
        self.link_variables(LINKS)
        traces = recording_traces(self)
        last_line = self.printed_trial().splitlines()[-1]
        (scope,) = traces.scopes
        self.assertEqual(
            last_line, f"Trace: http://localhost:3000/project/darc-el/traces/{scope.trace_id}"
        )

    def test_a_trial_without_a_link_prints_none(self):
        self.link_variables(LINKS)
        self.assertNotIn("Trace", self.printed_trial())  # untraced
        self.link_variables(NO_LINKS)
        recording_traces(self)
        self.assertNotIn("Trace", self.printed_trial())

    def test_the_json_of_a_traced_trial_has_its_trace_link(self):
        self.link_variables(LINKS)
        traces = recording_traces(self)
        result = json.loads(self.printed_trial("--json"))
        (scope,) = traces.scopes
        self.assertEqual(
            result["langfuse_trace_url"],
            f"http://localhost:3000/project/darc-el/traces/{scope.trace_id}",
        )

    def test_trial_command_with_a_version(self):
        chosen = self.save_marked("CHOSEN")
        self.save_marked("LATER")
        output = self.printed_trial("--version", str(chosen.number))
        self.assertIn(f"prompt {chosen.tag}", output)

    def test_trial_command_with_an_unknown_version(self):
        with (
            cli_workspace(
                models=FakeModels(self.client, default_model="cli-model"),
                ground_truth=GROUND_TRUTH,
                prompt_sets=self.prompt_sets,
            ),
            patch("builtins.print") as printed,
        ):
            code = analyze_cli.main(
                [
                    "trial",
                    "--doi",
                    "10.1039/D3MH02090H",
                    "--property",
                    "overpotential",
                    "--version",
                    "999",
                    "--extracted-root",
                    str(self.root),
                ]
            )
        self.assertEqual(code, 2)
        errors = [str(c.args[0]) for c in printed.call_args_list if c.kwargs.get("file")]
        self.assertIn("no version 999 of the overpotential Prompt Set", errors)
        self.assertEqual(self.client.calls, [])

    def test_documents_command(self):
        with (
            cli_workspace(ground_truth=GROUND_TRUTH),
            patch("builtins.print") as printed,
        ):
            code = analyze_cli.main(["documents", "--extracted-root", str(self.root)])
        self.assertEqual(code, 0)
        rows = [
            str(call.args[0])
            for call in printed.call_args_list
            if call.args and "file" not in call.kwargs
        ]
        self.assertTrue(rows[1].startswith("10.1039/d3mh02090h"))
        self.assertIn("yes", rows[1])
        self.assertTrue(rows[0].endswith("materials"))
        self.assertEqual(rows[1].split()[-1], "2")


if __name__ == "__main__":
    unittest.main()
