import unittest

from analysis import (
    AnswerValue,
    Evidence,
    PropertyAnswer,
    PropertyFinding,
    PropertyValue,
    Statement,
)
from infra.doi import doi_from_file_stem, load_doi_overrides, normalize_doi
from pydantic import ValidationError
from vocabulary import Property, Quantity

from tests.paths import REPO_ROOT


class NormalizeDoiTest(unittest.TestCase):
    def test_bare_doi_is_lower_cased(self):
        self.assertEqual(normalize_doi(" 10.1039/D3MH02090H "), "10.1039/d3mh02090h")

    def test_resolver_url_and_doi_prefix_are_stripped(self):
        expected = "10.1038/s41563-019-0535-9"
        self.assertEqual(normalize_doi("https://doi.org/10.1038/s41563-019-0535-9"), expected)
        self.assertEqual(normalize_doi("http://dx.doi.org/10.1038/s41563-019-0535-9"), expected)
        self.assertEqual(normalize_doi("doi: 10.1038/s41563-019-0535-9"), expected)

    def test_rejects_non_doi(self):
        for raw in ("", "Literature_search", "11.1000/abc", "10.1000/"):
            with self.assertRaises(ValueError, msg=raw):
                normalize_doi(raw)

    def test_rejects_dot_segments_which_lead_a_url_with_the_doi_to_another_route(self):
        for raw in ("10.1000/../../documents/10.1039/victim", "10.1000/a/./b", "10.1000/.."):
            with self.subTest(raw), self.assertRaises(ValueError):
                normalize_doi(raw)
        self.assertEqual(normalize_doi("10.1000/a..b/.c"), "10.1000/a..b/.c")

    def test_a_line_break_within_a_doi_is_refused(self):
        # No route would find the Document again: `{doi:path}` does not match one.
        for raw in (
            "10.1000/a\n10.1000/b",
            "10.1000/a\r\n10.1000/b",
            "10.1000/a\rb",
            "10.1000\n/a",
        ):
            with self.subTest(raw), self.assertRaisesRegex(ValueError, "not a DOI"):
                normalize_doi(raw)
        self.assertEqual(normalize_doi("10.1000/a\n"), "10.1000/a")


class DoiFromFileStemTest(unittest.TestCase):
    def test_first_underscore_becomes_slash(self):
        self.assertEqual(doi_from_file_stem("10.1002_adfm.202204086"), "10.1002/adfm.202204086")
        self.assertEqual(
            doi_from_file_stem("10.1016_S0920-5861(03)00130-5"), "10.1016/s0920-5861(03)00130-5"
        )

    def test_later_underscores_are_kept(self):
        self.assertEqual(
            doi_from_file_stem("10.21203_rs.3.rs-9014110_v1"), "10.21203/rs.3.rs-9014110_v1"
        )

    def test_override_wins(self):
        overrides = {"10.21203_rs.3.rs-9014110_v1": "10.21203/rs.3.rs-9014110/v1"}
        self.assertEqual(
            doi_from_file_stem("10.21203_rs.3.rs-9014110_v1", overrides),
            "10.21203/rs.3.rs-9014110/v1",
        )

    def test_rejects_names_without_doi(self):
        with self.assertRaises(ValueError):
            doi_from_file_stem("Literature_search")

    def test_repo_overrides_file_loads(self):
        overrides = load_doi_overrides(REPO_ROOT / "config" / "doi_overrides.yaml")
        self.assertEqual(
            doi_from_file_stem("10.21203_rs.3.rs-9014110_v1", overrides),
            "10.21203/rs.3.rs-9014110/v1",
        )

    def test_missing_overrides_file_means_none(self):
        self.assertEqual(load_doi_overrides(REPO_ROOT / "does-not-exist.yaml"), {})


def _evidence(verified=True):
    return Evidence(quote="η10 = 270 mV", page=3, verified=verified)


class PropertyAnswerTest(unittest.TestCase):
    def test_not_reported_with_values_is_invalid(self):
        with self.assertRaises(ValidationError):
            PropertyAnswer(
                reported=False,
                values=[AnswerValue(quantity=Quantity.OVERPOTENTIAL_MV, value=270, evidence="x")],
            )

    def test_statement_needs_evidence(self):
        with self.assertRaises(ValidationError):
            PropertyAnswer(reported=True, statement="cheap")

    def test_quantity_must_belong_to_property(self):
        answer = PropertyAnswer(
            reported=True,
            values=[AnswerValue(quantity=Quantity.DURATION_H, value=10, evidence="10 h")],
        )
        answer.check_for(Property.STABILITY)
        with self.assertRaises(ValueError):
            answer.check_for(Property.OVERPOTENTIAL)

    def test_evidence_quotes_include_statement(self):
        answer = PropertyAnswer(reported=True, statement="cheap", statement_evidence="low cost")
        self.assertEqual(answer.evidence_quotes(), ["low cost"])


class PropertyFindingTest(unittest.TestCase):
    def test_verified_when_all_evidence_verified(self):
        finding = PropertyFinding(
            doi="10.1000/x",
            property=Property.OVERPOTENTIAL,
            reported=True,
            values=[
                PropertyValue(
                    quantity=Quantity.OVERPOTENTIAL_MV, value=270, unit="mV", evidence=_evidence()
                )
            ],
        )
        self.assertTrue(finding.verified)
        self.assertTrue(finding.model_dump()["verified"])

    def test_unverified_when_any_evidence_unverified(self):
        finding = PropertyFinding(
            doi="10.1000/x",
            property=Property.ECONOMIC_VIABILITY,
            reported=True,
            statement=Statement(text="cheap", evidence=_evidence(verified=False)),
        )
        self.assertFalse(finding.verified)

    def test_not_reported_finding_is_trivially_verified(self):
        finding = PropertyFinding(doi="10.1000/x", property=Property.STABILITY, reported=False)
        self.assertTrue(finding.verified)

    def test_wrong_quantity_is_invalid(self):
        with self.assertRaises(ValidationError):
            PropertyFinding(
                doi="10.1000/x",
                property=Property.OVERPOTENTIAL,
                reported=True,
                values=[PropertyValue(quantity=Quantity.CYCLES, value=3, evidence=_evidence())],
            )

    def test_economic_viability_has_no_quantities(self):
        with self.assertRaises(ValidationError):
            PropertyFinding(
                doi="10.1000/x",
                property=Property.ECONOMIC_VIABILITY,
                reported=True,
                values=[PropertyValue(quantity=Quantity.CYCLES, value=3, evidence=_evidence())],
            )


if __name__ == "__main__":
    unittest.main()
