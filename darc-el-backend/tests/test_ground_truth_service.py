import tempfile
import unittest
from pathlib import Path

from core.property_analysis import Property, Quantity
from openpyxl import Workbook
from service.ground_truth_service import (
    load_ground_truth,
    parse_ground_truth_rows,
)

HEADER = (
    "doi",
    "Title",
    "Material",
    "Reaction",
    "Overpotential (mV)",
    "Stability test (CV cycles)",
    "Stability test (h)",
    "Performance loss (%)",
    "Catalyst loss (%)",
    "Economic Viability",
    "Comment",
)


def row(doi=None, material=None, eta=None, cycles=None, hours=None, perf=None, cat=None, ev=None):
    return (doi, None, material, "OER", eta, cycles, hours, perf, cat, ev, None)


ROWS = [
    HEADER,
    row("10.1039/D3MH02090H", "A", eta=310, cycles=2000, hours=275, perf=0),
    row(None, "B", eta=333),
    row(None, "NIF"),  # bare substrate: nothing reported
    tuple([None] * len(HEADER)),  # separator row
    row("https://doi.org/10.1016/j.checat.2022.09.019", "C"),
    row(None, "D", eta="~300"),
]


class ParseGroundTruthTest(unittest.TestCase):
    def setUp(self):
        self.truth = parse_ground_truth_rows(ROWS, source="test")

    def test_rows_belong_to_the_doi_above(self):
        self.assertEqual(self.truth.dois(), ["10.1039/d3mh02090h", "10.1016/j.checat.2022.09.019"])
        materials = [r.material for r in self.truth.papers["10.1039/d3mh02090h"]]
        self.assertEqual(materials, ["A", "B", "NIF"])
        self.assertEqual(
            [r.material for r in self.truth.papers["10.1016/j.checat.2022.09.019"]], ["C", "D"]
        )

    def test_values_collected_over_all_materials(self):
        expected = self.truth.expected("10.1039/D3MH02090H", Property.OVERPOTENTIAL)
        self.assertTrue(expected.known)
        self.assertTrue(expected.reported)
        self.assertEqual(expected.values, {Quantity.OVERPOTENTIAL_MV: [310.0, 333.0]})

    def test_zero_is_a_reported_value(self):
        expected = self.truth.expected("10.1039/d3mh02090h", Property.STABILITY)
        self.assertTrue(expected.reported)
        self.assertEqual(expected.values[Quantity.PERFORMANCE_LOSS_PCT], [0.0])
        self.assertEqual(expected.values[Quantity.DURATION_H], [275.0])
        self.assertEqual(expected.values[Quantity.CYCLES], [2000.0])

    def test_blank_means_not_reported(self):
        expected = self.truth.expected("10.1016/j.checat.2022.09.019", Property.STABILITY)
        self.assertTrue(expected.known)
        self.assertFalse(expected.reported)
        self.assertEqual(expected.values, {})

    def test_text_cell_is_reported_without_value(self):
        expected = self.truth.expected("10.1016/j.checat.2022.09.019", Property.OVERPOTENTIAL)
        self.assertTrue(expected.reported)
        self.assertEqual(expected.values, {})
        self.assertEqual(
            self.truth.papers["10.1016/j.checat.2022.09.019"][1].unparsed,
            {Quantity.OVERPOTENTIAL_MV: "~300"},
        )

    def test_empty_economic_viability_column_is_not_reported(self):
        expected = self.truth.expected("10.1039/d3mh02090h", Property.ECONOMIC_VIABILITY)
        self.assertTrue(expected.known)
        self.assertFalse(expected.reported)

    def test_property_without_column_is_unknown(self):
        expected = self.truth.expected("10.1039/d3mh02090h", Property.ACTIVATION_ENERGY)
        self.assertFalse(expected.known)
        self.assertIsNone(expected.reported)

    def test_added_column_makes_property_known(self):
        rows = [HEADER + ("Activation energy (kJ/mol)",), row("10.1000/a", "A") + (45,)]
        truth = parse_ground_truth_rows(rows)
        expected = truth.expected("10.1000/a", Property.ACTIVATION_ENERGY)
        self.assertTrue(expected.known)
        self.assertEqual(expected.values, {Quantity.ACTIVATION_ENERGY_KJ_MOL: [45.0]})

    def test_economic_viability_text_is_reported(self):
        truth = parse_ground_truth_rows([HEADER, row("10.1000/a", "A", ev="Ni-based, cheap")])
        self.assertTrue(truth.expected("10.1000/a", Property.ECONOMIC_VIABILITY).reported)

    def test_rows_above_first_doi_are_orphans(self):
        truth = parse_ground_truth_rows([HEADER, row(None, "X", eta=1), row("10.1000/a", "A")])
        self.assertEqual(truth.orphan_rows, [2])
        self.assertEqual(len(truth.papers["10.1000/a"]), 1)

    def test_missing_required_column_fails(self):
        with self.assertRaises(ValueError):
            parse_ground_truth_rows([("Title", "Material")])

    def test_missing_from_lists_documents_without_pdf(self):
        self.assertEqual(
            self.truth.missing_from({"10.1039/D3MH02090H"}), ["10.1016/j.checat.2022.09.019"]
        )


class LoadGroundTruthTest(unittest.TestCase):
    def test_reads_first_sheet_of_workbook(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Data_extraction"
        for values in ROWS:
            sheet.append(list(values))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truth.xlsx"
            workbook.save(path)
            truth = load_ground_truth(path)
        self.assertEqual(len(truth.dois()), 2)
        self.assertEqual(truth.source, str(path))


if __name__ == "__main__":
    unittest.main()
