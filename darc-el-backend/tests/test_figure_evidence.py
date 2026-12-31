"""Evidence found only in values read from a figure is Verified, and marked as from a figure."""

import csv
import io
import unittest
from typing import Any

from analysis import (
    AnalysisRun,
    Evidence,
    PropertyAnswer,
    PropertyFinding,
    PropertyValue,
    StoredFinding,
    answer_to_finding,
    findings_to_csv,
    merge_findings,
)
from vocabulary import AnalysisMethod, Property, Quantity, Rendition

from tests.typed import present

DOI = "10.1000/x"
PAGE = (
    'Pt needs 31 mV.\n\n<img src="images/bbox_1_2_3_4.jpg" />\n\n'
    "<figure-values>\nChart title: Overpotential\n- Pt: 31\n- Ir: 45\n</figure-values>\n\n"
    "Fig. 1 Overpotentials."
)


def evidence_for(quote, *texts):
    answer = PropertyAnswer(
        reported=True,
        values=[{"quantity": "overpotential_mV", "value": 45, "unit": "mV", "evidence": quote}],
        statement="It is low.",
        statement_evidence=quote,
    )
    sources = list(enumerate(texts, start=1))
    finding = answer_to_finding(DOI, Property.OVERPOTENTIAL, answer, sources)
    assert present(finding.statement).evidence == finding.values[0].evidence
    evidence = finding.values[0].evidence
    return evidence.verified, evidence.from_figure, evidence.page


class FromFigureTest(unittest.TestCase):
    def test_a_quote_found_only_in_a_block_is_verified_and_from_a_figure(self):
        self.assertEqual(evidence_for("- Ir: 45", PAGE), (True, True, 1))

    def test_also_when_the_text_starts_with_the_block_as_a_chunk_can(self):
        block = PAGE[PAGE.index("<figure-values>") :]
        for chunk in (block, "\n" + block):
            self.assertEqual(evidence_for("Ir: 45", chunk), (True, True, 1))
            self.assertEqual(evidence_for("Fig. 1 Overpotentials.", chunk), (True, False, 1))

    def test_a_quote_from_the_papers_own_text_is_not(self):
        self.assertEqual(evidence_for("Pt needs 31 mV", PAGE), (True, False, 1))
        self.assertEqual(evidence_for("Fig. 1 Overpotentials.", PAGE), (True, False, 1))

    def test_the_papers_text_counts_first_wherever_it_is(self):
        self.assertEqual(evidence_for("Ir: 45", PAGE, "Table: Ir 45 mV"), (True, False, 2))

    def test_a_quote_found_nowhere_is_neither(self):
        self.assertEqual(evidence_for("Ru: 50", PAGE), (False, False, 1))

    def test_merging_prefers_the_papers_text_over_a_figure(self):
        def part(quote, **evidence):
            value = PropertyValue(
                quantity=Quantity.OVERPOTENTIAL_MV,
                value=31,
                material="Pt",
                evidence=Evidence(quote=quote, **evidence),
            )
            return PropertyFinding(
                doi=DOI, property=Property.OVERPOTENTIAL, reported=True, values=[value]
            )

        parts = [
            part("invented"),
            part("figure", verified=True, from_figure=True),
            part("text", verified=True),
            part("text again", verified=True),
        ]
        merged = merge_findings(DOI, Property.OVERPOTENTIAL, parts)
        self.assertEqual([value.evidence.quote for value in merged.values], ["text"])

    def test_the_csv_says_which_evidence_is_from_a_figure(self):
        answer = PropertyAnswer(
            reported=True,
            values=[
                {"quantity": "overpotential_mV", "value": 45, "evidence": "Ir: 45"},
                {"quantity": "overpotential_mV", "value": 31, "evidence": "Pt needs 31 mV"},
            ],
        )
        finding = answer_to_finding(DOI, Property.OVERPOTENTIAL, answer, [(1, PAGE)])
        inputs: dict[str, Any] = {
            "method": AnalysisMethod.PROMPTED,
            "rendition": Rendition.OCR,
            "model": "m",
        }
        stored = StoredFinding(**finding.model_dump(), key="k", prompt_version="v1", **inputs)
        run = AnalysisRun(
            id="r",
            properties=[Property.OVERPOTENTIAL],
            prompt_versions={},
            dois=[DOI],
            started_at="t",
            **inputs,
        )
        rows = list(csv.DictReader(io.StringIO(findings_to_csv(run, [stored]))))
        self.assertEqual([row["evidence_from_figure"] for row in rows], ["True", "False"])


if __name__ == "__main__":
    unittest.main()
