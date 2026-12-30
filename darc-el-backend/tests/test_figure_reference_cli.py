"""The Figure Reference Set CLI: drawing the sample, its workbook and images, and the scores."""

import contextlib
import io
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook
from PIL import Image

import figure_reference_cli
from tests.test_markdown_extraction_service import build_pdf

STEM = "10.1002_adfm.202107862"
KEPT_CAPTION = "Fig. 1 | Raman spectra."
PROPERTY_CAPTION = "**Figure 2.** Overpotential at 10 mA cm-2\nof all samples."
OTHER_CAPTION = "Scheme 3. The\x07 synthesis."
BLOCK = "\n\n<figure-values>\nChart title: Secret title\n- Secret label: 31 mV\n</figure-values>"


def tag(number):
    return f'<img src="images/bbox_{number}_100_{number + 200}_400.jpg" />'


def rendition(kept=45, suggested=45, others=25):
    """A Rendition with a page per group: figures with values, with a caption that suggests a
    Property, and neither. The caption is below the figures, or else the last one above."""
    pages = [
        ["Fig. 0 | Earlier.", KEPT_CAPTION] + [tag(i) + BLOCK for i in range(kept)],
        [tag(i) for i in range(suggested)] + [PROPERTY_CAPTION, "Text after the caption."],
        ["Fig. 9 | Earlier."] + [tag(i) for i in range(others)] + [OTHER_CAPTION],
    ]
    body = "\n\n".join(
        f"## Page {number}\n\n" + "\n\n".join(parts) for number, parts in enumerate(pages, 1)
    )
    return f'---\nmethod: "ocr_figures"\n---\n\n# x\n\n{body}\n'


class CliFixture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.extracted = self.root / "data", self.root / "extracted"
        self.workbook = self.root / "config" / "figure_reference.xlsx"
        self.out = self.root / "out"
        self.source.mkdir()
        (self.source / f"{STEM}.pdf").write_bytes(build_pdf(["one", "two", "three"]))
        self.write_rendition(rendition())

    def write_rendition(self, text, stem=STEM):
        path = self.extracted / "ocr" / "figures" / f"{stem}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def run_cli(self, command, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        folders = {
            "--source": self.source,
            "--extracted": self.extracted,
            "--workbook": self.workbook,
            "--out": self.out,
        }
        paths = [str(part) for pair in folders.items() for part in pair]
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = figure_reference_cli.main([command, *paths, *args])
        return code, stdout.getvalue(), stderr.getvalue()

    def rows(self, sheet):
        """The rows of a sheet as dicts by column name."""
        if not self.workbook.exists():
            return []
        header, *rows = load_workbook(self.workbook)[sheet].iter_rows(values_only=True)
        return [dict(zip(header, row, strict=True)) for row in rows]


class SampleTest(CliFixture):
    def test_the_sample_has_the_agreed_groups_and_held_back_figures(self):
        code, _, _ = self.run_cli("sample")

        sample = self.rows("Sample")
        self.assertEqual(code, 0)
        self.assertEqual(
            Counter((row["Group"], row["Held back"]) for row in sample),
            {
                ("kept values", None): 32,
                ("kept values", "x"): 8,
                ("property caption", None): 32,
                ("property caption", "x"): 8,
                ("other", None): 16,
                ("other", "x"): 4,
            },
        )
        # The page of each figure tells which kind it is.
        pages = {"kept values": 1, "property caption": 2, "other": 3}
        self.assertTrue(all(row["Page"] == pages[row["Group"]] for row in sample))
        self.assertEqual(len({(row["Page"], row["Box"]) for row in sample}), 100)

    def test_every_figure_has_prefilled_rows_to_fill_in(self):
        self.run_cli("sample")

        rows = self.rows("Figures")
        sample = {row["Figure"]: row for row in self.rows("Sample")}
        firsts = {}
        for row in rows:
            firsts.setdefault(row["Figure"], row)
        self.assertEqual(sorted(firsts), list(range(1, 101)))
        self.assertGreater(len(rows), 300)  # room for more than one value
        captions = {
            1: "Fig. 1 | Raman spectra.",
            2: "**Figure 2.** Overpotential at 10 mA cm-2 of all samples.",
            3: "Scheme 3. The synthesis.",
        }
        for number, row in firsts.items():
            page = sample[number]["Page"]
            self.assertEqual(row["Image"], f"{number:03}.png")
            self.assertEqual((row["DOI"], row["Page"]), ("10.1002/adfm.202107862", page))
            self.assertEqual(row["Caption"], captions[page])
        self.assertTrue(all(row["Value"] is row["Done"] is None for row in rows))

    def test_excel_keeps_a_value_as_it_is_typed(self):
        """Otherwise 1.12 becomes a date where the decimal sign is a comma."""
        self.run_cli("sample")
        header, *rows = load_workbook(self.workbook)["Figures"].iter_rows()
        value = [cell.value for cell in header].index("Value")
        self.assertEqual({row[value].number_format for row in rows}, {"@"})

    def test_a_caption_that_is_elsewhere_is_found_by_its_number(self):
        """Such as "See caption on next page": the group depends on the caption too."""
        for pointer in ("FIGURE 2 (See caption on next page.)", "Figure 2. Cont."):
            with self.subTest(pointer):
                pages = rendition().replace(PROPERTY_CAPTION, pointer)
                self.write_rendition(
                    f"{pages}\n\n## Page 4\n\nFig. 1 | {'Longer. ' * 20}\n\n{PROPERTY_CAPTION}\n"
                )
                self.workbook.unlink(missing_ok=True)

                code, _, _ = self.run_cli("sample")

                self.assertEqual(code, 0)
                captions = {row["Caption"] for row in self.rows("Sample") if row["Page"] == 2}
                self.assertEqual(
                    captions, {"**Figure 2.** Overpotential at 10 mA cm-2 of all samples."}
                )

    def test_the_configured_doi_overrides_are_used(self):
        overrides = self.root / "overrides.yaml"
        overrides.write_text(f"overrides:\n  {STEM}: 10.1000/other\n", encoding="utf-8")
        with patch.dict("os.environ", {"DOI_OVERRIDES_PATH": str(overrides)}):
            self.run_cli("sample")
        self.assertEqual({row["DOI"] for row in self.rows("Sample")}, {"10.1000/other"})

    def test_excel_refuses_anything_but_the_choices(self):
        self.run_cli("sample")
        lists = load_workbook(self.workbook)["Figures"].data_validations.dataValidation
        self.assertTrue(all(item.showErrorMessage for item in lists))
        self.assertEqual(
            {str(item.sqref).split(":")[0]: item.formula1 for item in lists},
            {
                "F2": '"x"',
                "G2": '"printed,estimated"',
                "L2": '"overpotential,activation_energy,stability,economic_viability"',
            },
        )

    def test_the_visible_sheets_do_not_tell_what_the_model_read(self):
        _, output, _ = self.run_cli("sample")

        workbook = load_workbook(self.workbook)
        self.assertEqual(workbook["Sample"].sheet_state, "hidden")
        self.assertEqual(workbook.active.title, "Figures")
        seen = output + " ".join(
            str(cell)
            for sheet in workbook.worksheets
            if sheet.sheet_state == "visible"
            for row in sheet.iter_rows(values_only=True)
            for cell in row
        )
        for word in ("Secret", "kept values", "property caption", "Held back"):
            self.assertNotIn(word, seen)
        # Nor does the order: the first figures are of more than one group.
        self.assertGreater(len({row["Group"] for row in self.rows("Sample")[:20]}), 1)

    def test_an_existing_workbook_is_never_overwritten(self):
        self.workbook.parent.mkdir()
        self.workbook.write_bytes(b"hours of work")

        code, _, error = self.run_cli("sample")

        self.assertEqual(code, 2)
        self.assertIn(str(self.workbook), error)
        self.assertEqual(self.workbook.read_bytes(), b"hours of work")

    def test_too_few_figures_of_a_group_are_named(self):
        self.write_rendition(rendition(suggested=39))

        code, _, error = self.run_cli("sample")

        self.assertEqual(code, 2)
        self.assertIn('Only 39 figures in the group "property caption"', error)
        self.assertFalse(self.workbook.exists())

    def test_the_seed_decides_which_figures_are_drawn(self):
        drawn = []
        for seed in ("5", "5", "6"):
            self.run_cli("sample", "--seed", seed)
            drawn.append(self.rows("Sample"))
            self.workbook.unlink()

        self.assertEqual(drawn[0], drawn[1])
        self.assertNotEqual(drawn[0], drawn[2])


class ImagesTest(CliFixture):
    def test_the_sample_comes_with_an_image_of_each_figure(self):
        code, _, _ = self.run_cli("sample")

        images = sorted((self.out / "images").glob("*"))
        self.assertEqual(code, 0)
        self.assertEqual([p.name for p in images], [f"{n:03}.png" for n in range(1, 101)])
        page = Image.open(io.BytesIO(images[0].read_bytes()))
        # 200/1000 of the page's width and 300/1000 of its height, at 200 dpi.
        self.assertAlmostEqual(page.width, 0.2 * 612 / 72 * 200, delta=2)
        self.assertAlmostEqual(page.height, 0.3 * 792 / 72 * 200, delta=2)

    def test_the_images_can_be_made_again_from_the_workbook(self):
        self.run_cli("sample")
        first = self.out / "images" / "001.png"
        before = first.read_bytes()
        first.unlink()
        self.write_rendition("changed since")

        code, _, _ = self.run_cli("images")

        self.assertEqual(code, 0)
        self.assertEqual(first.read_bytes(), before)

    def test_a_damaged_pdf_is_named_and_the_others_still_work(self):
        self.write_rendition(rendition(), "10.1039_other")
        (self.source / "10.1039_other.pdf").write_bytes(build_pdf(["one", "two", "three"]))
        self.run_cli("sample")
        for image in (self.out / "images").iterdir():
            image.unlink()
        (self.source / f"{STEM}.pdf").write_bytes(b"%PDF-1.4 cut off")

        code, _, error = self.run_cli("images")

        self.assertEqual(code, 1)
        self.assertIn(f"10.1002/adfm.202107862: {STEM}.pdf could not be read", error)
        others = [r["Figure"] for r in self.rows("Sample") if r["DOI"] == "10.1039/other"]
        written = [int(image.stem) for image in (self.out / "images").iterdir()]
        self.assertEqual(sorted(written), sorted(others))
        self.assertTrue(others)

    def test_a_missing_pdf_is_named(self):
        self.run_cli("sample")
        (self.source / f"{STEM}.pdf").unlink()

        code, _, error = self.run_cli("images")

        self.assertEqual(code, 1)
        self.assertIn("10.1002/adfm.202107862: no PDF", error)


class ScoreFixture(CliFixture):
    drawn = None  # the workbook of the sample, made once: its images take most of the time

    def setUp(self):
        super().setUp()
        if ScoreFixture.drawn is None:
            self.run_cli("sample")
            ScoreFixture.drawn = self.workbook.read_bytes()
        self.workbook.parent.mkdir(exist_ok=True)
        self.workbook.write_bytes(ScoreFixture.drawn)
        self.sample = self.rows("Sample")

    def numbers(self, group, held_back=None):
        return [
            row["Figure"]
            for row in self.sample
            if row["Group"] == group and row["Held back"] == held_back
        ]

    def fill(self, figures):
        """Record rows (dicts by column) for figures, and mark those done."""
        workbook = load_workbook(self.workbook)
        sheet = workbook["Figures"]
        columns = {cell.value: cell.column for cell in sheet[1]}
        first = {}
        for row in range(2, sheet.max_row + 1):
            first.setdefault(sheet.cell(row, 1).value, row)
        for number, rows in figures.items():
            sheet.cell(first[number], columns["Done"], "x")
            for offset, values in enumerate(rows):
                for name, value in values.items():
                    sheet.cell(first[number] + offset, columns[name]).value = value
        workbook.save(self.workbook)
        workbook.close()

    def read_as(self, blocks, without=(), frontmatter="figures_read: 100"):
        """Make the Rendition hold these lines for the sampled figures, and no other values."""
        pages = {1: [], 2: [], 3: []}
        for row in self.sample:
            if row["Figure"] in without:
                continue
            block = blocks.get(row["Figure"])
            text = f'<img src="images/bbox_{row["Box"]}.jpg" />'
            if block:
                text += f"\n\n<figure-values>\n{block}\n</figure-values>"
            pages[row["Page"]].append(text)
        self.write_rendition(
            f"---\n{frontmatter}\n---\n\n"
            + "\n\n".join(f"## Page {n}\n\n" + "\n\n".join(t) for n, t in pages.items())
        )

    def score(self, *args):
        code, output, error = self.run_cli("score", *args)
        self.assertEqual((code, error), (0, ""))
        return output

    def verdicts(self, name="score.xlsx"):
        """The rows of the list of values."""
        path = self.out / name
        if not path.exists():
            return []
        header, *rows = load_workbook(io.BytesIO(path.read_bytes())).active.iter_rows(
            values_only=True
        )
        return [dict(zip(header, (cell or "" for cell in row), strict=True)) for row in rows]

    def one(self, recorded, block):
        """The verdicts for one figure."""
        number = self.numbers("kept values")[0]
        self.fill({number: recorded})
        self.read_as({number: block})
        self.score()
        return self.verdicts()


NICKEL = {"Material": "Ni(OH)2", "Quantity": "Overpotential", "Value": "222.7", "Unit": "mV"}
PARTS = ("Material right", "Quantity right", "Unit right", "All right")


class VerdictTest(ScoreFixture):
    def test_a_number_without_unit_or_quantity_is_only_partly_right(self):
        self.assert_parts(self.one([NICKEL], "- Ni(OH)2: 222.7"), ["yes", "no", "no", "no"])

    def assert_parts(self, verdicts, parts):
        self.assertEqual(
            [[verdict[part] for part in PARTS] for verdict in verdicts],
            [parts],
        )
        self.assertEqual(
            verdicts[0]["Verdict"], "right" if parts == ["yes"] * 4 else "partly right"
        )

    def test_the_chart_title_can_state_the_quantity(self):
        block = "Chart title: Overpotential of different catalysts\n- Ni(OH)2: 222.7 mV"
        self.assert_parts(self.one([NICKEL], block), ["yes"] * 4)

    def test_the_label_can_state_the_unit(self):
        for axis in (
            "Overpotential (mV)",
            "Overpotential(mV)",
            "Overpotential [mV]",
            "Overpotential / mV",
        ):
            with self.subTest(axis):
                self.assert_parts(self.one([NICKEL], f"- {axis}, Ni(OH)₂: 222.7"), ["yes"] * 4)

    def test_a_name_with_a_slash_does_not_state_a_unit(self):
        row = {"Material": "Pt/C", "Value": "31", "Unit": "C"}
        self.assert_parts(self.one([row], "- Pt/C: 31"), ["yes", "yes", "no", "no"])

    def test_half_of_a_pair_is_not_the_material(self):
        for recorded, read in (("Pt/C", "Pt/C || RuO2"), ("RuO2", "Pt/C||RuO2"), ("Pt", "Pt ‖ Ir")):
            with self.subTest(read):
                row = {"Material": recorded, "Value": "31"}
                self.assert_parts(self.one([row], f"- {read}: 31"), ["no", "yes", "yes", "no"])

    def test_a_product_is_no_power_of_ten(self):
        row = {"Material": "Pt", "Value": "3", "Unit": "nm"}
        for read in ("3 x 100 nm", "3 x 105 nm"):
            with self.subTest(read):
                self.assert_parts(self.one([row], f"- Pt: {read}"), ["yes", "yes", "no", "no"])

    def test_a_double_bar_is_part_of_a_material(self):
        row = {"Material": "Pt/C || RuO2 | Pt/C//RuO2", "Value": "31"}
        for read, right in (
            ("Pt/C||RuO2", "yes"),
            ("Pt/C ∥ RuO2", "yes"),
            ("Pt/C || RuO2", "yes"),
            ("Pt/C", "no"),
        ):
            with self.subTest(read):
                [verdict] = self.one([row], f"- {read}: 31")
                self.assertEqual(verdict["Material right"], right)

    def test_a_unit_can_be_written_in_other_ways(self):
        for recorded, read in (("mV/dec", "mV dec⁻¹"), ("mA/cm2", "mA cm⁻²"), ("m²/g", "m2 g-1")):
            with self.subTest(recorded):
                row = {"Material": "Pt", "Value": "31", "Unit": recorded}
                self.assert_parts(self.one([row], f"- Pt: 31 {read}"), ["yes"] * 4)

    def test_a_unit_that_the_figure_does_not_have_is_wrong(self):
        row = {"Material": "Pt", "Value": "31"}
        self.assert_parts(self.one([row], "- Pt: 31 mV"), ["yes", "yes", "no", "no"])

    def test_part_of_another_material_is_not_the_material(self):
        for recorded, read in (
            ("NiFe", "Ce-NiFe"),
            ("Co9S8", "Co9S8@Ni(OH)2"),
            ("Ni", "Ni(OH)2"),
            ("FeCo1", "FeCo1.2"),
        ):
            with self.subTest(recorded):
                row = {"Material": recorded, "Value": "31"}
                self.assert_parts(self.one([row], f"- {read}: 31"), ["no", "yes", "yes", "no"])

    def test_a_material_can_be_typeset_in_another_way(self):
        for recorded, read in (
            ("Ni(OH)2", "Ni(OH)$_{2}$"),
            ("S-Fe", "S–Fe"),
            ("\u0394G", "\u2206G"),
            ("bulk Pt", "Bulk Pt"),
        ):
            with self.subTest(recorded):
                row = {"Material": recorded, "Value": "31"}
                self.assert_parts(self.one([row], f"- {read}: 31"), ["yes"] * 4)

    def test_other_spellings_can_be_recorded(self):
        row = {**NICKEL, "Quantity": "Overpotential | ηOER"}
        self.assert_parts(self.one([row], "- ηOER, Ni(OH)2: 222.7 mV"), ["yes"] * 4)

    def test_numbers_are_compared_by_value(self):
        for recorded, read in (
            ("222,7", "222.70"),
            (222.7, "222.7"),
            ("0,054", "0.054"),
            ("−31", "-31"),
            ("0.0001", "1.0E-4"),
            ("3.5e-4", "3.5×10⁻⁴"),
            ("3.5e-4", "3.5 x 10^-4"),
            ("3500", "3.5·10^3"),
            ("3500", "3.5 × 10³"),
            ("3.5e-4", "3.5 x 10-4"),
            ("3.5e-4", "3.5×10$^{-4}$"),
            ("3.5e-4", "3.5 × $10^{-4}$"),
            ("3.5e-4", "3.5·10^{-4}"),
        ):
            with self.subTest(recorded):
                row = {"Material": "Pt", "Value": recorded}
                self.assert_parts(self.one([row], f"- Pt: {read}"), ["yes"] * 4)

    def test_values_on_one_side_only_are_missed_or_not_in_the_figure(self):
        verdicts = self.one([{"Material": "Pt", "Value": "31"}], "- Pt: 13")

        self.assertEqual(
            [(v["Verdict"], v["Value"], v["Value read"]) for v in verdicts],
            [("missed", "31", ""), ("not in the figure", "", "13")],
        )

    def test_equal_numbers_are_matched_by_their_labels_and_only_once(self):
        rows = [{"Material": "Pt", "Value": "31"}, {"Material": "Ir", "Value": "31"}]
        verdicts = self.one(rows, "- Ir: 31\n- Pt: 31\n- Ru: 31")

        self.assertEqual(
            [(v["Verdict"], v["Material"], v["Label read"]) for v in verdicts],
            [("right", "Pt", "Pt"), ("right", "Ir", "Ir"), ("not in the figure", "", "Ru")],
        )

    def test_one_value_read_is_not_found_twice(self):
        row = {"Material": "Pt", "Value": "31"}
        verdicts = self.one([row, row], "- Pt: 31")

        self.assertEqual([v["Verdict"] for v in verdicts], ["right", "missed"])


class ReportTest(ScoreFixture):
    def table(self, output):
        """The table: row name -> column -> cell."""
        lines = [re.split(r"\s{2,}", line.strip()) for line in output.splitlines()]
        start = next((i for i, line in enumerate(lines) if "Recall" in line), None)
        if start is None:
            return {}
        return {
            line[0]: dict(zip(lines[start], line[1:], strict=True))
            for line in lines[start + 1 :]
            if len(line) == len(lines[start]) + 1
        }

    def record(self):
        """Two figures with kept values, one with a Property caption that has none kept."""
        first, second = self.numbers("kept values")[:2]
        third = self.numbers("property caption")[0]
        self.fill(
            {
                first: [
                    {**NICKEL, "Property": "overpotential"},
                    {"Material": "Pt", "Value": "31", "Key Fact": "Overpotential: Pt is lowest."},
                ],
                second: [],
                third: [
                    {"Material": "Ir", "Value": "45", "Property": "stability"},
                    {"Kind": "estimated", "Value": "20", "Unit": "h", "Property": "stability"},
                ],
            }
        )
        self.read_as({first: "- Ni(OH)2: 222.7 mV\n- Pt: 31", second: "- Ru: 7"})
        return first, second, third

    def test_the_scores_are_given_overall_per_group_and_per_property(self):
        self.record()
        output = self.score()

        table = self.table(output)
        columns = (
            "Figures Recorded Read Found Recall Precision Material Quantity Label Unit All right"
        )
        names = re.findall(r"All right|\w+", columns)
        self.assertEqual(
            {name: " ".join(row[c] for c in names) for name, row in table.items()},
            {
                "All": "3 3 3 2 67% 67% 2/2 1/2 1/2 2/2 1/2",
                "kept values": "2 2 3 2 100% 67% 2/2 1/2 1/2 2/2 1/2",
                "property caption": "1 1 0 0 0% - 0/0 0/0 0/0 0/0 0/0",
                "other": "0 0 0 0 - - 0/0 0/0 0/0 0/0 0/0",
                "overpotential": "1 1 - 1 100% - 1/1 0/1 0/1 1/1 0/1",
                "stability": "1 1 - 0 0% - 0/0 0/0 0/0 0/0 0/0",
            },
        )
        self.assertIn("Estimated Readings, which ocr_figures never holds: stability 1", output)
        self.assertIn("Key Facts: 1", output)
        self.assertIn("77 of the 80 figures are not done", output)

    def test_held_back_figures_are_scored_only_when_asked_for(self):
        self.record()
        held_back = self.numbers("kept values", "x")[0]
        self.fill({held_back: [{"Material": "Pd", "Value": "8"}]})

        usual, final = self.score(), self.score("--held-back")

        self.assertEqual(self.table(usual)["All"]["Figures"], "3")
        self.assertIn("20 held-back figures are left out", usual)
        self.assertEqual(self.table(final)["All"]["Figures"], "1")
        self.assertNotIn("Pd", [v["Material"] for v in self.verdicts()])
        self.assertEqual([v["Material"] for v in self.verdicts("score_held_back.xlsx")], ["Pd"])

    def test_a_figure_the_rendition_no_longer_has_is_named_and_not_scored(self):
        first, second, third = self.record()
        self.read_as({}, without=[third])
        output = self.score()

        self.assertEqual(self.table(output)["All"]["Figures"], "2")
        self.assertRegex(output, rf"not scored.*: {third}\b")

    def test_values_of_a_figure_that_is_not_done_do_not_count(self):
        first, *_ = self.record()
        workbook = load_workbook(self.workbook)
        sheet = workbook["Figures"]
        for row in sheet.iter_rows(min_row=2):
            if row[0].value == first:
                row[5].value = None
        workbook.save(self.workbook)

        self.assertEqual(self.table(self.score())["All"]["Recorded"], "1")

    def test_an_added_row_belongs_to_the_figure_above(self):
        first = self.numbers("kept values")[0]
        self.fill(
            {
                first: [
                    {"Material": "Ir", "Value": "1"},
                    {"Figure": None, "Material": "Pt", "Value": "2"},
                ]
            }
        )
        self.read_as({first: "- Pt: 2"})

        self.assertEqual(self.table(self.score())["All"]["Found"], "1")

    def test_figures_whose_reading_failed_are_named_and_not_scored(self):
        first, second, _ = self.record()
        box = {row["Figure"]: row["Box"] for row in self.sample}[second]
        self.read_as(
            {first: "- Pt: 31"}, frontmatter=f'figures_read: 99\nfigures_failed: ["1:{box}"]'
        )
        output = self.score()

        self.assertEqual(self.table(output)["All"]["Figures"], "2")
        self.assertRegex(output, rf"could not be read.*: {second}\b")

    def test_nothing_is_written_when_no_figure_can_be_scored(self):
        self.record()
        pdf = self.source / f"{STEM}.pdf"
        figures = self.extracted / "ocr" / "figures" / f"{STEM}.md"
        for name, spoil in (
            ("figures not read", lambda: self.read_as({}, frontmatter="page_count: 3")),
            ("no Rendition", figures.unlink),
            ("no PDF", pdf.unlink),
        ):
            with self.subTest(name):
                spoil()
                code, _, error = self.run_cli("score")
                self.assertEqual(code, 2)
                self.assertIn(f"10.1002/adfm.202107862: {name}", error)
                self.assertEqual(self.verdicts(), [])

    def test_a_value_must_say_what_it_belongs_to(self):
        self.fill({self.numbers("kept values")[0]: [{"Value": "5"}]})
        code, _, error = self.run_cli("score")

        self.assertEqual(code, 2)
        self.assertIn("Material or Quantity", error)

    def test_without_a_workbook_the_first_step_is_named(self):
        self.workbook.unlink()
        for command in ("images", "score"):
            with self.subTest(command):
                code, _, error = self.run_cli(command)
                self.assertEqual(code, 2)
                self.assertIn(f"{self.workbook} does not exist", error)

    def test_a_list_of_values_that_cannot_be_replaced_is_named_after_the_scores(self):
        self.record()
        (self.out / "score.xlsx").mkdir(parents=True)  # as when Excel has it open
        code, output, error = self.run_cli("score")

        self.assertEqual(code, 1)
        self.assertEqual(self.table(output)["All"]["Figures"], "3")
        self.assertIn("score.xlsx", error)

    def test_done_figures_of_the_other_part_are_mentioned_when_there_is_nothing_to_score(self):
        self.fill({self.numbers("kept values", "x")[0]: []})
        code, _, error = self.run_cli("score")
        self.assertEqual(code, 2)
        self.assertIn("1 done figure is held back", error)
        self.assertNotIn("No figure is done", error)

        self.workbook.write_bytes(ScoreFixture.drawn)
        self.fill({self.numbers("kept values")[0]: []})
        code, _, error = self.run_cli("score", "--held-back")
        self.assertEqual(code, 2)
        self.assertIn("1 done figure is not held back", error)

    def test_mistakes_of_a_figure_that_is_not_done_can_wait(self):
        first, second = self.numbers("kept values")[:2]
        self.fill({first: [{"Material": "Pt", "Value": "1"}], second: [{"Material": "unfinished"}]})
        workbook = load_workbook(self.workbook)
        for row in workbook["Figures"].iter_rows(min_row=2):
            if row[0].value == second:
                row[5].value = None
        workbook.save(self.workbook)
        self.read_as({})

        self.assertEqual(self.table(self.score())["All"]["Recorded"], "1")

    def test_text_read_by_the_model_is_never_a_formula_or_a_reason_to_stop(self):
        [verdict] = self.one([], "- =1+1\x07: 5")
        self.assertEqual(verdict["Label read"], "=1+1")

    def test_a_damaged_workbook_is_named(self):
        def without_sheet(workbook):
            del workbook["Sample"]

        def without_column(workbook):
            workbook["Figures"]["J1"] = "Number"

        for name, damage in (("sheet", without_sheet), ("column", without_column), ("file", None)):
            with self.subTest(name):
                self.workbook.write_bytes(ScoreFixture.drawn if damage else b"no workbook")
                if damage:
                    workbook = load_workbook(self.workbook)
                    damage(workbook)
                    workbook.save(self.workbook)
                code, _, error = self.run_cli("score")
                self.assertEqual(code, 2)
                self.assertIn(str(self.workbook), error)

    def test_a_figure_that_was_not_drawn_is_a_mistake(self):
        self.fill({1: [{"Figure": 999, "Value": "1"}]})
        code, _, error = self.run_cli("score")

        self.assertEqual(code, 2)
        self.assertIn("Row 2: no figure 999", error)

    def test_without_a_done_figure_there_is_nothing_to_score(self):
        code, _, error = self.run_cli("score")

        self.assertEqual(code, 2)
        self.assertIn("No figure is done", error)

    def test_mistakes_in_the_sheet_are_all_reported_with_their_row(self):
        first = self.numbers("kept values")[0]
        fact = {"Key Fact": "x"}
        self.fill(
            {
                first: [
                    {"Material": "Pt", "Value": "1,200", **fact},
                    {"Material": "Pt", "Value": "31 mV", **fact},
                    {"Value": "5", "Kind": "guess", "Property": "colour", **fact},
                    {"Value": "5", "Kind": "estimated", **fact},
                    {"Material": "Pt"},
                ]
            }
        )
        code, _, error = self.run_cli("score")

        start = 2 + (first - 1) * 5
        lines = error.splitlines()
        self.assertEqual(code, 2)
        for offset, words in (
            (0, "1,200"),
            (1, "31 mV"),
            (2, "guess"),
            (2, "colour"),
            (3, "Key Facts"),
            (3, "Property"),
            (4, "Value"),
        ):
            with self.subTest(words):
                self.assertTrue(
                    any(
                        line.startswith(f"Row {start + offset}:") and words in line
                        for line in lines
                    ),
                    error,
                )
        self.assertEqual(len(lines), 7)


if __name__ == "__main__":
    unittest.main()
