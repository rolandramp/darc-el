import unittest

from core.property_analysis import (
    Evidence,
    Property,
    PropertyFinding,
    PropertyValue,
    Quantity,
    Rendition,
)
from service.prompt_set_service import load_prompt_sets
from service.prompted_method import PromptedMethod, merge_findings
from service.property_asker import AskError, PropertyAsker
from service.rendition_store import Page, RenditionDocument

from tests.fakes import FakeChatClient, last_passage
from tests.paths import REPO_ROOT

PROMPT_SETS = load_prompt_sets(REPO_ROOT / "config" / "prompts")
DOI = "10.1039/d3mh02090h"


def document(*texts):
    return RenditionDocument(
        doi=DOI,
        rendition=Rendition.OCR,
        path="x.md",
        pages=[Page(number=i, text=t) for i, t in enumerate(texts, start=1)],
    )


class StubRenditions:
    """Hands out one in-memory document, whatever is asked for."""

    def __init__(self, *texts):
        self.document = document(*texts)

    def read(self, doi, rendition):
        return self.document


def overpotential(value, evidence, unit="mV", material="S-FeCo"):
    return {
        "evidence": evidence,
        "quantity": "overpotential_mV",
        "value": value,
        "unit": unit,
        "material": material,
        "conditions": "10 mA cm-2",
    }


def reply_by_page(answers):
    """Answer according to a marker word that each page text contains."""

    def reply(messages, _):
        passage = last_passage(messages)
        for marker, answer in answers.items():
            if marker in passage:
                return answer
        return {"reported": False, "values": []}

    return reply


class PromptedMethodTest(unittest.TestCase):
    def run_method(self, answers, *texts, prop=Property.OVERPOTENTIAL):
        client = FakeChatClient(reply_by_page(answers))
        method = PromptedMethod(PropertyAsker(client, "m", retries=0), StubRenditions(*texts))
        result = method.find(DOI, Rendition.OCR, PROMPT_SETS[prop])
        return result.finding, result.pages

    def test_union_over_pages_with_verification(self):
        finding, outcomes = self.run_method(
            {
                "PAGE-A": {"reported": True, "values": [overpotential(310, "η of 310 mV")]},
                "PAGE-B": {"reported": True, "values": [overpotential(0.333, "made up", unit="V")]},
            },
            "PAGE-A the catalyst shows η of 310 mV at 10 mA cm-2",
            "PAGE-B nothing to quote here",
            "PAGE-C intro",
        )
        self.assertTrue(finding.reported)
        self.assertEqual([v.normalized_value for v in finding.values], [310, 333])
        self.assertEqual([v.evidence.page for v in finding.values], [1, 2])
        self.assertEqual([v.evidence.verified for v in finding.values], [True, False])
        self.assertFalse(finding.verified)
        self.assertEqual(len(outcomes), 3)

    def test_nothing_reported(self):
        finding, _ = self.run_method({}, "PAGE-A", "PAGE-B")
        self.assertFalse(finding.reported)
        self.assertEqual(finding.values, [])

    def test_failed_page_is_recorded_and_others_count(self):
        finding, outcomes = self.run_method(
            {
                "PAGE-A": "not json",
                "PAGE-B": {"reported": True, "values": [overpotential(300, "300 mV")]},
            },
            "PAGE-A",
            "PAGE-B η = 300 mV",
        )
        self.assertTrue(finding.reported)
        self.assertIsNotNone(outcomes[0].error)
        self.assertIsNone(outcomes[1].error)

    def test_all_pages_failing_raises(self):
        with self.assertRaises(AskError):
            self.run_method({"PAGE": "not json"}, "PAGE-A", "PAGE-B")

    def test_economic_viability_statement(self):
        finding, _ = self.run_method(
            {
                "PAGE-A": {
                    "reported": True,
                    "statement": "Uses no noble metals.",
                    "statement_evidence": "noble-metal-free",
                }
            },
            "PAGE-A a noble-metal-free catalyst",
            prop=Property.ECONOMIC_VIABILITY,
        )
        self.assertTrue(finding.reported)
        self.assertEqual(finding.statement.text, "Uses no noble metals.")
        self.assertTrue(finding.statement.evidence.verified)


def value(number, material="A", verified=True, page=1):
    return PropertyValue(
        quantity=Quantity.OVERPOTENTIAL_MV,
        value=number,
        unit="mV",
        normalized_value=number,
        material=material,
        evidence=Evidence(quote=f"{number} mV", page=page, verified=verified),
    )


class MergeFindingsTest(unittest.TestCase):
    def finding(self, *values, reported=True):
        return PropertyFinding(
            doi=DOI, property=Property.OVERPOTENTIAL, reported=reported, values=list(values)
        )

    def test_duplicates_collapse_preferring_verified(self):
        merged = merge_findings(
            DOI,
            Property.OVERPOTENTIAL,
            [self.finding(value(310, verified=False, page=1)), self.finding(value(310, page=5))],
        )
        self.assertEqual(len(merged.values), 1)
        self.assertEqual(merged.values[0].evidence.page, 5)

    def test_same_number_different_material_kept(self):
        merged = merge_findings(
            DOI, Property.OVERPOTENTIAL, [self.finding(value(310, "A"), value(310, "B"))]
        )
        self.assertEqual(len(merged.values), 2)

    def test_reported_if_any_part(self):
        merged = merge_findings(
            DOI, Property.OVERPOTENTIAL, [self.finding(reported=False), self.finding(reported=True)]
        )
        self.assertTrue(merged.reported)


if __name__ == "__main__":
    unittest.main()
