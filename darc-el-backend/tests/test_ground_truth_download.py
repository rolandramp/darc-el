"""Ground Truth written to a file: importing the file again gives the same Ground Truth."""

import unittest

from ground_truth import (
    DocumentGroundTruth,
    GroundTruth,
    GroundTruthFileContent,
    InMemoryGroundTruthStore,
    MaterialRow,
    read_ground_truth_file,
)
from ground_truth.file_writer import write_csv, write_xlsx
from infra.errors import TooLarge
from vocabulary import Property, Quantity

A, B, C = "10.1000/a", "10.1000/b", "10.1000/c"
ETA, HOURS = Quantity.OVERPOTENTIAL_MV, Quantity.DURATION_H

DOCUMENTS = {
    A: DocumentGroundTruth(
        covered_properties={Property.OVERPOTENTIAL, Property.STABILITY},
        materials=[
            MaterialRow(material="S-FeCo₂", values={ETA: 310.0, HOURS: 12.5}),
            MaterialRow(),  # nothing reported, not even a name
            MaterialRow(material="Pt", unparsed={ETA: "~300", HOURS: "nan"}),
            MaterialRow(material="Pt", unparsed={ETA: "~300", HOURS: "nan"}),
        ],
    ),
    B: DocumentGroundTruth(
        covered_properties={Property.ECONOMIC_VIABILITY},
        materials=[
            MaterialRow(material="=1+1", economic_viability='cheap; "scalable", so\nsaid they'),
            MaterialRow(material="#N/A", economic_viability="=SUM(A1:A2)"),
        ],
    ),
    C: DocumentGroundTruth(covered_properties=set(), materials=[MaterialRow(material="Ni")]),
}
WRITERS = {"csv": write_csv, "xlsx": write_xlsx}


def overpotential_of(*materials):
    return {
        A: DocumentGroundTruth(
            covered_properties={Property.OVERPOTENTIAL}, materials=list(materials)
        )
    }


def store_with(documents):
    store = InMemoryGroundTruthStore()
    truth = GroundTruth(source="first.csv", documents=documents)
    store.import_file(GroundTruthFileContent(ground_truth=truth, orphan_rows=[]))
    return store


class DownloadTest(unittest.TestCase):
    def assert_round_trip(self, name, documents):
        content = read_ground_truth_file(f"truth.{name}", WRITERS[name](documents))
        self.assertEqual(content.ground_truth.documents, documents)
        self.assertEqual(content.orphan_rows, [])
        self.assertEqual(store_with(documents).import_file(content).skipped, list(documents))

    def test_a_csv_download_imports_as_the_same_ground_truth(self):
        self.assert_round_trip("csv", DOCUMENTS)

    def test_an_xlsx_download_imports_as_the_same_ground_truth(self):
        self.assert_round_trip("xlsx", DOCUMENTS)

    def test_numbers_come_back_exactly(self):
        for value in (0.0, -5.25, 0.1 + 0.2, 1e-7, 1.5e22):
            for name in WRITERS:
                with self.subTest(name, value=value):
                    self.assert_round_trip(name, overpotential_of(MaterialRow(values={ETA: value})))

    def test_text_that_a_workbook_cannot_hold_as_it_is_comes_back(self):
        """Excel writes such characters as _xHHHH_, so text that looks like that is special too."""
        for text in (
            "Ni\x0bFe",
            "Ni\uffffFe",
            "a_x000D_b",
            "_x0041_x0042_",
            "_x0041\x0bb",
            "_xD83D_",
            "_x5_",
        ):
            for name in WRITERS:
                with self.subTest(name, text=text):
                    self.assert_round_trip(name, overpotential_of(MaterialRow(material=text)))

    def test_text_too_long_for_a_workbook_cell_is_refused_and_not_cut_off(self):
        longest = overpotential_of(MaterialRow(material="x" * 32767))
        self.assert_round_trip("xlsx", longest)
        too_long = overpotential_of(MaterialRow(material="x" * 32768))
        self.assert_round_trip("csv", too_long)
        # Excel counts a character outside the basic plane as two.
        self.assert_round_trip("xlsx", overpotential_of(MaterialRow(material="😀" * 16383)))
        two_units_each = overpotential_of(MaterialRow(material="😀" * 16384))
        for documents in (too_long, two_units_each):
            with self.assertRaisesRegex(TooLarge, f"{A}.*CSV"):
                write_xlsx(documents)

    def test_a_csv_text_of_any_length_comes_back(self):
        self.assert_round_trip("csv", overpotential_of(MaterialRow(material="x" * 200_000)))

    def test_the_columns_have_a_fixed_order(self):
        """So that backups made by different server processes can be compared."""
        assessed = DocumentGroundTruth(
            covered_properties=set(Property), materials=[MaterialRow(material="Ni")]
        )
        header = write_csv({A: assessed}).decode("utf-8-sig").splitlines()[0]
        self.assertEqual(
            header,
            "doi;Material;Overpotential (mV);Activation energy (kJ/mol);Stability test (h);"
            "Stability test (CV cycles);Performance loss (%);Catalyst loss (%);Economic Viability",
        )

    def test_the_csv(self):
        """The columns of a Property that no Document covers are left out; a semicolon and a
        decimal comma are what German-language Excel opens as columns and numbers."""
        documents = {
            A: DocumentGroundTruth(
                covered_properties={Property.OVERPOTENTIAL},
                materials=[MaterialRow(material="Ni₂P", values={ETA: 310.5}), MaterialRow()],
            ),
            B: DocumentGroundTruth(
                covered_properties={Property.ECONOMIC_VIABILITY},
                materials=[MaterialRow(material="Pt", economic_viability="a;b")],
            ),
        }
        self.assertEqual(
            write_csv(documents).decode("utf-8"),
            "\ufeffdoi;Material;Overpotential (mV);Economic Viability\r\n"
            f"{A};Ni₂P;310,5;not assessed\r\n"
            f"{A};;;not assessed\r\n"
            f'{B};Pt;not assessed;"a;b"\r\n',
        )


if __name__ == "__main__":
    unittest.main()
