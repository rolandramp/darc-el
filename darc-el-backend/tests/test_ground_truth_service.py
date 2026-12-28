import csv
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from ground_truth import (
    MAX_UPLOAD_BYTES,
    GroundTruthFile,
    MaterialRow,
    load_ground_truth,
    parse_ground_truth_rows,
    read_ground_truth_file,
)
from infra.errors import NotFound
from openpyxl import Workbook
from vocabulary import Property, Quantity

import main
from tests.paths import REPO_ROOT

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
        materials = [r.material for r in self.truth.materials("10.1039/d3mh02090h")]
        self.assertEqual(materials, ["A", "B", "NIF"])
        self.assertEqual(
            [r.material for r in self.truth.materials("10.1016/j.checat.2022.09.019")],
            ["C", "D"],
        )

    def test_a_document_is_found_by_any_spelling_of_its_doi(self):
        for doi in ("10.1039/d3mh02090h", "https://doi.org/10.1039/D3MH02090H"):
            with self.subTest(doi):
                self.assertIn(doi, self.truth)
                self.assertEqual(len(self.truth.materials(doi)), 3)
        self.assertNotIn("10.1000/other", self.truth)

    def test_text_that_is_no_doi_is_not_in_it(self):
        self.assertFalse("supplement-1" in self.truth)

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
            self.truth.materials("10.1016/j.checat.2022.09.019")[1].unparsed,
            {Quantity.OVERPOTENTIAL_MV: "~300"},
        )

    def test_nan_and_infinity_are_reported_without_a_value(self):
        for cell in ("nan", "NaN", "inf", "-Infinity", "1e999", float("nan"), float("inf")):
            with self.subTest(cell=cell):
                truth = parse_ground_truth_rows([HEADER, row("10.1000/a", "A", eta=cell)])
                expected = truth.expected("10.1000/a", Property.OVERPOTENTIAL)
                self.assertTrue(expected.reported)
                self.assertEqual(expected.values, {})
                self.assertEqual(
                    truth.materials("10.1000/a")[0].unparsed,
                    {Quantity.OVERPOTENTIAL_MV: str(cell)},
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

    def test_rows_above_first_doi_are_left_out(self):
        truth = parse_ground_truth_rows([HEADER, row(None, "X", eta=1), row("10.1000/a", "A")])
        self.assertEqual([r.material for r in truth.materials("10.1000/a")], ["A"])

    def test_missing_required_column_fails(self):
        with self.assertRaises(ValueError):
            parse_ground_truth_rows([("Title", "Material")])

    def test_missing_from_lists_documents_without_pdf(self):
        self.assertEqual(
            self.truth.missing_from({"10.1039/D3MH02090H"}), ["10.1016/j.checat.2022.09.019"]
        )


class NotAssessedTest(unittest.TestCase):
    def test_marks_the_property_as_not_covered_for_that_document_only(self):
        na = "not assessed"
        truth = parse_ground_truth_rows(
            [
                HEADER,
                row("10.1000/a", "A", eta=na, ev="Cheap"),
                row(None, "B", eta=" Not  Assessed "),
                row("10.1000/b", "C", eta=250, ev="NOT ASSESSED"),
            ]
        )
        self.assertFalse(truth.expected("10.1000/a", Property.OVERPOTENTIAL).known)
        self.assertTrue(truth.expected("10.1000/a", Property.STABILITY).known)
        self.assertTrue(truth.expected("10.1000/a", Property.ECONOMIC_VIABILITY).reported)
        self.assertEqual(
            truth.expected("10.1000/b", Property.OVERPOTENTIAL).values,
            {Quantity.OVERPOTENTIAL_MV: [250.0]},
        )
        self.assertFalse(truth.expected("10.1000/b", Property.ECONOMIC_VIABILITY).known)
        self.assertEqual(
            truth.materials("10.1000/a"),
            [MaterialRow(material="A", economic_viability="Cheap"), MaterialRow(material="B")],
        )
        self.assertEqual(
            truth.materials("10.1000/b"),
            [MaterialRow(material="C", values={Quantity.OVERPOTENTIAL_MV: 250})],
        )

    def test_in_only_some_rows_or_columns_it_is_refused_with_the_row(self):
        na = "not assessed"
        all_stability = dict(cycles=na, hours=na, perf=na, cat=na)
        for name, rows, row_number in [
            ("a later row has a value", [row("10.1000/a", "A", eta=na), row(None, "B", eta=1)], 3),
            ("a later row is blank", [row("10.1000/a", "A", ev=na), row(None, "B")], 3),
            ("a later row has it", [row("10.1000/a", "A"), row(None, "B", eta=na)], 3),
            ("a column lacks it", [row("10.1000/a", "A", hours=na)], 2),
            (
                "the Document goes on further down",
                [
                    row("10.1000/a", "A", **all_stability),
                    row("10.1000/b", "B"),
                    row("10.1000/a", "C", hours=5),
                ],
                4,
            ),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(ValueError, rf"10\.1000/a.*\brow {row_number}\b"):
                    parse_ground_truth_rows([HEADER, *rows])

    def test_in_every_column_of_the_property_the_file_has_it_is_accepted(self):
        na = "not assessed"
        truth = parse_ground_truth_rows(
            [HEADER, row("10.1000/a", "A", cycles=na, hours=na, perf=na, cat=na)]
        )
        self.assertFalse(truth.expected("10.1000/a", Property.STABILITY).known)

    def test_rows_above_the_first_doi_do_not_count(self):
        truth = parse_ground_truth_rows(
            [HEADER, row(None, "X", eta="not assessed"), row("10.1000/a", "A", eta=1)]
        )
        self.assertTrue(truth.expected("10.1000/a", Property.OVERPOTENTIAL).known)


class LoadGroundTruthTest(unittest.TestCase):
    def test_reads_first_sheet_of_workbook(self):
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Data_extraction"
        for values in ROWS:
            sheet.append(list(values))
        workbook.create_sheet("Notes").append(["not the Ground Truth"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "truth.xlsx"
            workbook.save(path)
            truth = load_ground_truth(path)
        self.assertEqual(len(truth.dois()), 2)
        self.assertEqual(truth.source, str(path))


def workbook_bytes(rows=ROWS):
    workbook = Workbook()
    for values in rows:
        workbook.active.append(list(values))
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def with_part(data, name, old, new):
    """The workbook with `old` replaced in one of its XML parts."""
    changed = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(changed, "w") as target:
        for part in set(source.namelist()) - {name}:
            target.writestr(part, source.read(part))
        content = source.read(name)
        assert old in content, content
        target.writestr(name, content.replace(old, new))
    return changed.getvalue()


def csv_bytes(rows=ROWS, delimiter=",", newline="\r\n", encoding="utf-8"):
    buffer = io.StringIO(newline="")
    csv.writer(buffer, delimiter=delimiter, lineterminator=newline).writerows(rows)
    return buffer.getvalue().encode(encoding)


class ReadGroundTruthFileTest(unittest.TestCase):
    """The expected values are written out; the formats are also compared with each other."""

    ROWS = [
        HEADER,
        row(None, "left out", eta="~1"),
        row("10.1000/a", "Ni, Fe; on\nfoam", eta=250, hours="12,5", ev='"cheap"'),
        tuple([None] * len(HEADER)),
        row(None, "B", eta="~300", cycles="nan"),
        row("10.1000/b", "Fe₂O₃", eta="not assessed", hours=0.5),
        row(None, "left without values", eta="not assessed"),
    ]

    def assert_content(self, content):
        self.assertEqual(content.orphan_rows, [2])
        self.assertEqual(content.unparsed_cell_count, 2)
        truth = content.ground_truth
        self.assertEqual(truth.dois(), ["10.1000/a", "10.1000/b"])
        self.assertEqual(
            truth.materials("10.1000/a"),
            [
                MaterialRow(
                    material="Ni, Fe; on\nfoam",
                    values={Quantity.OVERPOTENTIAL_MV: 250, Quantity.DURATION_H: 12.5},
                    economic_viability='"cheap"',
                ),
                MaterialRow(
                    material="B",
                    unparsed={Quantity.OVERPOTENTIAL_MV: "~300", Quantity.CYCLES: "nan"},
                ),
            ],
        )
        self.assertEqual(
            truth.materials("10.1000/b"),
            [
                MaterialRow(material="Fe₂O₃", values={Quantity.DURATION_H: 0.5}),
                MaterialRow(material="left without values"),
            ],
        )
        self.assertFalse(truth.expected("10.1000/b", Property.OVERPOTENTIAL).known)
        self.assertTrue(truth.expected("10.1000/a", Property.OVERPOTENTIAL).known)

    def test_xlsx(self):
        content = read_ground_truth_file("Mine.XLSX", workbook_bytes(self.ROWS))
        self.assert_content(content)
        self.assertEqual(content.ground_truth.source, "Mine.XLSX")

    def test_csv(self):
        for delimiter in ",;":
            for encoding in ("utf-8", "utf-8-sig"):
                for newline in ("\n", "\r\n"):
                    with self.subTest(delimiter=delimiter, encoding=encoding, newline=newline):
                        data = csv_bytes(self.ROWS, delimiter, newline, encoding)
                        content = read_ground_truth_file("mine.csv", data)
                        self.assert_content(content)
                        self.assertEqual(content.ground_truth.source, "mine.csv")

    def test_the_header_may_hold_the_other_separator(self):
        for text in (
            "doi,material,Comment; note\n10.1000/a,A,x\n",
            'doi;material;"Comment, note, more, text"\n10.1000/a;A;x\n',
            "doi;material;Comment, note, more, text\n10.1000/a;A;x\n",
        ):
            with self.subTest(text):
                content = read_ground_truth_file("a.csv", text.encode())
                self.assertEqual(
                    content.ground_truth.materials("10.1000/a"), [MaterialRow(material="A")]
                )

    def test_line_breaks_in_a_csv_cell_read_like_those_in_a_workbook(self):
        for newline in ("\n", "\r\n", "\r"):
            with self.subTest(newline=newline):
                text = 'doi,material\n10.1000/a,"Ni\nFe"\n,B\n'.replace("\n", newline)
                truth = read_ground_truth_file("a.csv", text.encode()).ground_truth
                self.assertEqual(
                    [r.material for r in truth.materials("10.1000/a")], ["Ni\nFe", "B"]
                )

    def test_a_true_or_false_cell_is_reported_without_a_value_in_both_formats(self):
        # Excel writes a logical cell as TRUE or FALSE into a CSV.
        cells = {
            "a.xlsx": workbook_bytes([HEADER, row("10.1000/a", "A", eta=True)]),
            "a.csv": csv_bytes([HEADER, row("10.1000/a", "A", eta="TRUE")]),
        }
        for name, data in cells.items():
            with self.subTest(name):
                truth = read_ground_truth_file(name, data).ground_truth
                self.assertEqual(
                    truth.materials("10.1000/a")[0].unparsed, {Quantity.OVERPOTENTIAL_MV: "TRUE"}
                )

    def test_a_workbook_that_understates_its_size_is_read_in_full(self):
        data = with_part(
            workbook_bytes([HEADER, row("10.1000/a", "A"), row(None, "B", eta=1)]),
            "xl/worksheets/sheet1.xml",
            b'<dimension ref="A1:K3"',
            b'<dimension ref="A1:C2"',
        )
        truth = read_ground_truth_file("a.xlsx", data).ground_truth
        self.assertEqual(
            truth.materials("10.1000/a"),
            [
                MaterialRow(material="A"),
                MaterialRow(material="B", values={Quantity.OVERPOTENTIAL_MV: 1}),
            ],
        )

    def test_carriage_returns_in_a_workbook_cell_read_like_those_in_a_csv(self):
        # Excel stores a carriage return as _x000D_, other writers as a character reference.
        for stored in (b"Ni_x000D_\nFe", b"Ni_x000D_Fe", b"Ni&#13;\nFe", b"Ni&#13;Fe"):
            with self.subTest(stored):
                data = with_part(
                    workbook_bytes([HEADER, row("10.1000/a", "Ni+Fe")]),
                    "xl/worksheets/sheet1.xml",
                    b"Ni+Fe",
                    stored,
                )
                truth = read_ground_truth_file("a.xlsx", data).ground_truth
                self.assertEqual(truth.materials("10.1000/a")[0].material, "Ni\nFe")

    def test_a_workbook_that_cannot_be_read_says_why(self):
        data = with_part(workbook_bytes(), "xl/styles.xml", b"gray125", b"no-such-pattern")
        with self.assertRaisesRegex(ValueError, "stylesheet"):
            read_ground_truth_file("a.xlsx", data)

    def test_extra_blank_cells_in_a_csv_row_are_ignored(self):
        content = read_ground_truth_file("a.csv", b"doi,material\n10.1000/a,A,, \n")
        self.assertEqual(content.ground_truth.dois(), ["10.1000/a"])

    def test_a_file_of_exactly_10_mb_is_read(self):
        start = b"doi,material\n10.1000/a,A\n"
        data = start + b"\n" * (10 * 1024 * 1024 - len(start))
        self.assertEqual(read_ground_truth_file("a.csv", data).ground_truth.dois(), ["10.1000/a"])

    def test_files_that_cannot_be_read_are_refused_with_the_reason(self):
        zip_only = io.BytesIO()
        with zipfile.ZipFile(zip_only, "w") as archive:
            archive.writestr("notes.txt", "no workbook")
        header_only = b"doi,material\n"
        for name, data, reason in [
            ("a.xls", header_only, r"\.xlsx or \.csv"),
            ("a", header_only, r"\.xlsx or \.csv"),
            ("a.csv", header_only + b"," * 10 * 1024 * 1024, "larger than 10 MB"),
            ("a.xlsx", b"", "empty"),
            ("a.csv", b"", "empty"),
            ("a.csv", b"\xef\xbb\xbf", "empty"),
            ("a.csv", b"\xef\xbb\xbf\r\n", "empty"),
            ("a.xlsx", workbook_bytes([]), "empty"),
            ("a.csv", b"material;x\n", "missing column 'doi'"),
            ("a.csv", b"doi;x\n", "missing column 'material'"),
            ("a.xlsx", workbook_bytes([("Title", "Material")]), "missing column 'doi'"),
            ("a.xlsx", workbook_bytes([("doi", "Title")]), "missing column 'material'"),
            ("a.xlsx", header_only, "not an .xlsx workbook"),
            ("a.xlsx", zip_only.getvalue(), "not an .xlsx workbook"),
            ("a.xlsx", workbook_bytes()[:2000], "not an .xlsx workbook"),
            ("a.csv", "doi,material\n10.1000/a,Fe₂O₃ µ\n".encode("utf-16"), "CSV UTF-8"),
            ("a.csv", "doi,material\n10.1000/a,µ\n".encode("cp1252"), "CSV UTF-8"),
            ("a.csv", b'doi,material\n10.1000/a,"A\n10.1000/b,B\n', "not a readable CSV"),
            ("a.csv", b'material;x\n"Ni, Fe";1\n', "missing column 'doi'"),
            ("a.csv", b"My truth\ndoi,material\n10.1000/a,A\n", "missing column 'doi'"),
            ("a.csv", b"doi;x\n10.1000/a;1;2\n", "missing column 'material'"),
            # An unquoted decimal comma would move the values into the wrong columns.
            ("a.csv", b"doi,material,x\n,,\n10.1000/a,A,12,5\n", "row 3 has more cells"),
            ("a.csv", b"doi,material\nsupplement,A\n", "row 2: not a DOI: 'supplement'"),
        ]:
            with self.subTest(name=name, reason=reason, size=len(data)):
                with self.assertRaisesRegex(ValueError, reason) as caught:
                    read_ground_truth_file(name, data)
                self.assertTrue(str(caught.exception).startswith(f"{name}: "))


ONE_PAPER = [HEADER, row("10.1000/one", "X", eta=250)]


class GroundTruthFileFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "data" / "ground_truth" / "ground_truth.xlsx"
        self.store = GroundTruthFile(self.path)


class GroundTruthFileTest(GroundTruthFileFixture):
    def test_status_without_a_file(self):
        status = self.store.status()
        self.assertFalse(status.present)
        self.assertIsNone(status.current)
        self.assertIsNone(status.previous)

    def test_first_upload_creates_the_folder_and_describes_the_workbook(self):
        status = self.store.replace("Literature_search.xlsx", workbook_bytes())
        self.assertTrue(self.path.is_file())
        self.assertTrue(status.present)
        self.assertIsNone(status.error)
        self.assertEqual(status.paper_count, 2)
        self.assertEqual(status.row_count, 5)
        self.assertEqual(status.unparsed_cell_count, 1)
        self.assertIn(Property.OVERPOTENTIAL, status.covered_properties)
        self.assertIsNone(status.previous)

    def test_status_names_the_rows_above_the_first_doi_and_leaves_them_out(self):
        rows = [HEADER, row(None, "X", eta="~1"), row("10.1000/a", "A")]
        status = self.store.replace("a.xlsx", workbook_bytes(rows))
        self.assertEqual(status.orphan_rows, [2])
        self.assertEqual((status.paper_count, status.row_count), (1, 1))
        self.assertEqual(status.unparsed_cell_count, 0)

    def test_status_names_the_properties_with_a_column_also_without_documents(self):
        status = self.store.replace("a.xlsx", workbook_bytes([HEADER]))
        self.assertEqual(status.paper_count, 0)
        self.assertEqual(
            status.covered_properties,
            [Property.ECONOMIC_VIABILITY, Property.OVERPOTENTIAL, Property.STABILITY],
        )

    def test_replacing_keeps_the_previous_version(self):
        self.store.replace("a.xlsx", workbook_bytes())
        status = self.store.replace("b.xlsx", workbook_bytes(ONE_PAPER))
        self.assertEqual(status.paper_count, 1)
        self.assertIsNotNone(status.previous)
        self.assertEqual(len(load_ground_truth(self.store.previous_path).dois()), 2)

    def test_restore_swaps_current_and_previous(self):
        self.store.replace("a.xlsx", workbook_bytes())
        self.store.replace("b.xlsx", workbook_bytes(ONE_PAPER))
        self.assertEqual(self.store.restore().paper_count, 2)
        self.assertEqual(self.store.restore().paper_count, 1)  # and back again

    def test_restore_without_a_previous_version(self):
        self.store.replace("a.xlsx", workbook_bytes())
        with self.assertRaises(NotFound):
            self.store.restore()

    def test_rejected_uploads_leave_the_current_version(self):
        self.store.replace("a.xlsx", workbook_bytes())
        before = self.path.read_bytes()
        for name, data in [
            ("truth.csv", b"doi,material\n"),
            ("truth.xlsx", b"not a zip"),
            ("truth.xlsx", workbook_bytes([("Title", "Material")])),  # no doi column
            ("truth.xlsx", b"PK\x03\x04" + b"\0" * (MAX_UPLOAD_BYTES + 1)),
        ]:
            with self.subTest(name=name, size=len(data)):
                with self.assertRaises(ValueError):
                    self.store.replace(name, data)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertIsNone(self.store.status().previous)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), [self.path.name])

    def test_unreadable_workbook_is_reported_not_raised(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"garbage")
        status = self.store.status()
        self.assertTrue(status.present)
        self.assertIsNotNone(status.error)

    def test_delete_removes_current_and_previous(self):
        self.store.replace("a.xlsx", workbook_bytes())
        self.store.replace("b.xlsx", workbook_bytes())
        self.assertEqual(self.store.delete(), ["ground_truth.xlsx", "ground_truth.previous.xlsx"])
        self.assertFalse(self.store.status().present)
        with self.assertRaises(NotFound):
            self.store.delete()


class GroundTruthRoutesTest(GroundTruthFileFixture):
    def setUp(self):
        super().setUp()
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        root = self.path.parents[1]
        for target in (
            patch.dict(
                "os.environ",
                {
                    "EXTRACTION_SOURCE_ROOT": str(root),
                    "EXTRACTION_OUTPUT_ROOT": str(root.parent / "extracted"),
                    "DOI_OVERRIDES_PATH": str(root / "none.yaml"),
                    "GROUND_TRUTH_PATH": str(self.path),
                },
            ),
            patch("main.load_dotenv"),
        ):
            target.start()
            self.addCleanup(target.stop)

    def upload(self, client, data, name="mine.xlsx"):
        return client.put("/ground-truth", files={"file": (name, data, "application/octet-stream")})

    def test_upload_download_restore_delete(self):
        with TestClient(main.app) as client:
            self.assertFalse(client.get("/ground-truth").json()["present"])
            self.assertEqual(client.get("/ground-truth/file").status_code, 404)

            first = workbook_bytes()
            response = self.upload(client, first)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["paper_count"], 2)

            download = client.get("/ground-truth/file")
            self.assertEqual(download.content, first)
            self.assertIn("ground_truth.xlsx", download.headers["content-disposition"])

            self.upload(client, workbook_bytes(ONE_PAPER))
            self.assertEqual(client.get("/ground-truth").json()["paper_count"], 1)
            restored = client.post("/ground-truth/restore").json()
            self.assertEqual(restored["paper_count"], 2)

            removed = client.delete("/ground-truth").json()["removed"]
            self.assertEqual(len(removed), 2)
            self.assertEqual(client.delete("/ground-truth").status_code, 404)
            self.assertEqual(client.post("/ground-truth/restore").status_code, 404)

    def test_bad_upload_is_400_and_keeps_the_current_version(self):
        with TestClient(main.app) as client:
            self.upload(client, workbook_bytes())
            response = self.upload(client, b"nope", name="truth.xlsx")
            self.assertEqual(response.status_code, 400)
            self.assertIn("not an .xlsx", response.json()["detail"])
            self.assertEqual(client.get("/ground-truth").json()["paper_count"], 2)

    def test_documents_see_a_new_ground_truth_without_restart(self):
        self.path.parents[1].mkdir(parents=True)
        (self.path.parents[1] / "10.1000_one.pdf").write_bytes(b"%PDF-1.7\n")
        with (
            TestClient(main.app) as client,
            patch("workspace.Neo4jStorage.chunk_store", side_effect=RuntimeError("no Neo4j")),
        ):
            documents = client.get("/documents").json()["documents"]
            self.assertFalse(documents[0]["in_ground_truth"])
            self.upload(client, workbook_bytes(ONE_PAPER))
            documents = client.get("/documents").json()["documents"]
            self.assertTrue(documents[0]["in_ground_truth"])


if __name__ == "__main__":
    unittest.main()
