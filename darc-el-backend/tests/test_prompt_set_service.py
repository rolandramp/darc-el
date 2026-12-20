import tempfile
import unittest
from pathlib import Path

import yaml
from analysis import (
    PromptSet,
    PromptSetConflict,
    excluded_dois,
    load_prompt_set,
    load_prompt_sets,
    parse_prompt_set,
    read_prompt_set_file,
    save_prompt_set_file,
)
from pydantic import ValidationError
from vocabulary import Property

from tests.paths import REPO_ROOT

REPO_PROMPTS = REPO_ROOT / "config" / "prompts"


def prompt_set_data(**overrides):
    data = {
        "property": "overpotential",
        "instructions": "Report overpotentials.",
        "examples": [
            {
                "source_doi": "10.1039/D5TA00331H",
                "text": "The electrode exhibited 1 A cm⁻² at an\n  overpotential of 347 mV.",
                "answer": {
                    "reported": True,
                    "values": [
                        {
                            "quantity": "overpotential_mV",
                            "value": 347,
                            "unit": "mV",
                            "evidence": "at an overpotential of 347 mV",
                        }
                    ],
                },
            }
        ],
        "retrieval_queries": ["overpotential mV"],
    }
    data.update(overrides)
    return data


class PromptSetTest(unittest.TestCase):
    def test_valid_prompt_set(self):
        prompt_set = PromptSet.model_validate(prompt_set_data())
        self.assertEqual(prompt_set.excluded_dois(), {"10.1039/d5ta00331h"})
        self.assertRegex(prompt_set.version_tag(), r"^v1\+[0-9a-f]{12}$")

    def test_constructed_example_needs_explicit_null_doi(self):
        data = prompt_set_data()
        data["examples"][0]["source_doi"] = None
        self.assertEqual(PromptSet.model_validate(data).excluded_dois(), set())
        del data["examples"][0]["source_doi"]
        with self.assertRaises(ValidationError):
            PromptSet.model_validate(data)

    def test_evidence_must_be_quoted_from_example_text(self):
        data = prompt_set_data()
        data["examples"][0]["answer"]["values"][0]["evidence"] = "overpotential of 350 mV"
        with self.assertRaises(ValidationError):
            PromptSet.model_validate(data)

    def test_example_quantities_must_fit_property(self):
        data = prompt_set_data(property="stability")
        with self.assertRaises(ValidationError):
            PromptSet.model_validate(data)

    def test_fingerprint_follows_content(self):
        first = PromptSet.model_validate(prompt_set_data())
        same = PromptSet.model_validate(prompt_set_data())
        changed = PromptSet.model_validate(prompt_set_data(instructions="Report η."))
        self.assertEqual(first.fingerprint(), same.fingerprint())
        self.assertNotEqual(first.fingerprint(), changed.fingerprint())

    def test_a_version_key_is_accepted_and_ignored(self):
        without = parse_prompt_set(yaml.safe_dump(prompt_set_data()))
        with_version = parse_prompt_set(yaml.safe_dump(prompt_set_data(version=3)))
        self.assertFalse(hasattr(with_version, "version"))
        self.assertEqual(with_version.fingerprint(), without.fingerprint())

    def test_zero_shot_is_allowed(self):
        prompt_set = PromptSet.model_validate(prompt_set_data(examples=[]))
        self.assertEqual(prompt_set.excluded_dois(), set())


class LoadPromptSetsTest(unittest.TestCase):
    def test_file_must_declare_its_own_property(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stability.yaml"
            path.write_text(yaml.safe_dump(prompt_set_data(examples=[])), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_prompt_sets(tmp, [Property.STABILITY])

    def test_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_prompt_sets(tmp, [Property.STABILITY])

    def test_invalid_file_names_the_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "overpotential.yaml"
            path.write_text("property: overpotential\nversion: 0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "overpotential.yaml"):
                load_prompt_set(path)


class SavePromptSetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "overpotential.yaml"
        self.path.write_text(
            "# v1: first\n" + yaml.safe_dump(prompt_set_data(), allow_unicode=True),
            encoding="utf-8",
        )
        self.file = read_prompt_set_file(self.dir, Property.OVERPOTENTIAL)

    def test_read_returns_text_and_prompt_set(self):
        self.assertTrue(self.file.text.startswith("# v1: first"))
        self.assertIsNone(self.file.error)
        self.assertRegex(self.file.version_tag, r"^v1\+")

    def test_invalid_file_is_still_readable(self):
        self.path.write_text("property: overpotential\nversion: 0\n", encoding="utf-8")
        file = read_prompt_set_file(self.dir, Property.OVERPOTENTIAL)
        self.assertIsNone(file.prompt_set)
        self.assertIn("instructions", file.error)

    def test_save_keeps_text_and_comments(self):
        text = self.file.text.replace("Report overpotentials.", "Report every η.")
        text = "# v1: edited\r\n" + text
        previous, saved = save_prompt_set_file(
            self.dir, Property.OVERPOTENTIAL, text, self.file.revision
        )
        stored = self.path.read_bytes().decode("utf-8")
        self.assertNotIn("\r", stored)
        self.assertTrue(stored.startswith("# v1: edited\n# v1: first"))
        self.assertIn("Report every η.", stored)
        self.assertEqual(previous.version_tag, self.file.version_tag)
        self.assertNotEqual(saved.version_tag, previous.version_tag)
        self.assertEqual(
            saved.revision, read_prompt_set_file(self.dir, Property.OVERPOTENTIAL).revision
        )

    def test_invalid_text_is_refused_and_nothing_written(self):
        before = self.path.read_text(encoding="utf-8")
        for text in ("property: [", "- a list", yaml.safe_dump(prompt_set_data(instructions=""))):
            with self.assertRaises(ValueError):
                save_prompt_set_file(self.dir, Property.OVERPOTENTIAL, text, self.file.revision)
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_other_property_is_refused(self):
        text = yaml.safe_dump(prompt_set_data(property="stability", examples=[]))
        with self.assertRaisesRegex(ValueError, "declares property stability"):
            save_prompt_set_file(self.dir, Property.OVERPOTENTIAL, text, self.file.revision)

    def test_changed_file_is_a_conflict(self):
        self.path.write_text(self.file.text + "# edited elsewhere\n", encoding="utf-8")
        with self.assertRaises(PromptSetConflict):
            save_prompt_set_file(
                self.dir, Property.OVERPOTENTIAL, self.file.text, self.file.revision
            )


class RepoPromptSetsTest(unittest.TestCase):
    """The Prompt Sets shipped in config/prompts must always load."""

    def test_all_properties_load(self):
        prompt_sets = load_prompt_sets(REPO_PROMPTS)
        self.assertEqual(set(prompt_sets), set(Property))
        for prompt_set in prompt_sets.values():
            self.assertTrue(prompt_set.retrieval_queries, prompt_set.property)

    def test_examples_do_not_come_from_ground_truth_documents(self):
        ground_truth_dois = {
            "10.1002/adfm.202204086",
            "10.1002/adfm.202212514",
            "10.1002/aenm.202300765",
            "10.1016/j.checat.2022.09.019",
            "10.1016/j.jechem.2022.08.019",
            "10.1039/d3mh02090h",
            "10.1039/d4ta02205j",
            "10.26599/nre.2022.9120028",
            "10.1038/s41563-019-0535-9",
        }
        used = excluded_dois(load_prompt_sets(REPO_PROMPTS).values())
        self.assertFalse(used & ground_truth_dois)


if __name__ == "__main__":
    unittest.main()
