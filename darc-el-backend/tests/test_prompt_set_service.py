import unittest

import yaml
from analysis import PromptSet, excluded_dois, parse_prompt_set
from analysis.prompt_archive import read_history_file
from pydantic import ValidationError
from vocabulary import Property

from tests.fakes import InMemoryPromptSetRepository
from tests.paths import SEED_ZIP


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
        self.assertRegex(prompt_set.fingerprint(), r"^[0-9a-f]{12}$")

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


class ParsePromptSetTest(unittest.TestCase):
    def test_text_must_declare_the_property_it_is_for(self):
        text = yaml.safe_dump(prompt_set_data(examples=[]))
        with self.assertRaisesRegex(ValueError, "declares property overpotential"):
            parse_prompt_set(text, Property.STABILITY)

    def test_a_text_that_only_one_yaml_parser_accepts_is_valid(self):
        # libyaml refuses the first two, PyYAML's own parser the last: a stored text must stay
        # readable whichever is used.
        texts = {
            "a block starting with a tab": "instructions: |\n  \tReport it.\n",
            "an unknown directive": "%FOO bar\n---\ninstructions: Report it.\n",
            "a trailing tab": "instructions: Report it.\t\n",
        }
        for name, text in texts.items():
            with self.subTest(name):
                prompt_set = parse_prompt_set(text + "property: stability\n")
                self.assertEqual(prompt_set.instructions.strip(), "Report it.")

    def test_invalid_text_names_its_source(self):
        for text in ("property: [", "- a list", "property: overpotential\n"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "^upload: "):
                parse_prompt_set(text, Property.OVERPOTENTIAL, source="upload")


class RepoPromptSetsTest(unittest.TestCase):
    """The shipped seed zip must always be valid and seed every Property."""

    def setUp(self):
        self.latest = InMemoryPromptSetRepository(seed_zip=SEED_ZIP).list_latest()

    def test_the_zip_is_valid_and_covers_every_property(self):
        self.assertEqual({v.property for v in read_history_file(SEED_ZIP)}, set(Property))
        self.assertEqual([version.property for version in self.latest], list(Property))
        for version in self.latest:
            self.assertTrue(version.prompt_set.retrieval_queries, version.property)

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
        used = excluded_dois(version.prompt_set for version in self.latest)
        self.assertFalse(used & ground_truth_dois)


if __name__ == "__main__":
    unittest.main()
