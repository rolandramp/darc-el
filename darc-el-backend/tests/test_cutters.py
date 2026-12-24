"""Cutting a page into Chunks: the `window` cutter's fixed output and the `structure` cutter."""

import random
import re
import unittest

from corpus import Page, RenditionDocument
from indexing import ChunkVersion, chunk_document, cut_page
from indexing.chunks import cut_window
from vocabulary import Rendition


def version(cutter="structure", size=1200, overlap=0):
    return ChunkVersion(
        name="v", cutter=cutter, size=size, overlap=overlap, cleanup=False, context=False
    )


def cut(text, size, overlap=0):
    return cut_page(text, version(size=size, overlap=overlap))


def table(rows, header="<tr><td>Name</td><td>mV</td></tr>"):
    body = "".join(f"<tr><td>cat{n}</td><td>{300 + n}</td></tr>" for n in range(rows))
    return f'<table border="1">{header}{body}</table>'


def squeezed(text):
    return "".join(text.split())


class WindowCutterTest(unittest.TestCase):
    def test_window_1200_150_gives_the_chunks_it_always_gave(self):
        # 600 words of 4 letters and a space: windows start at characters 0, 1050 and 2100.
        text = " ".join(f"w{n:03d}" for n in range(600))
        chunks = cut_page("\n" + text + "\n", version("window", 1200, 150))
        self.assertEqual(
            [(c[:4], c[-4:], len(c)) for c in chunks],
            [("w000", "w239", 1199), ("w210", "w449", 1199), ("w420", "w599", 899)],
        )

    def test_windows_that_start_in_the_same_long_whitespace_are_cut(self):
        text = "a" * 1040 + " " * 1200 + "b" * 500
        for cutter in ("window", "structure"):
            chunks = cut_page(text, version(cutter, 1200, 150))
            self.assertEqual(squeezed("".join(dict.fromkeys(chunks)))[:1040], "a" * 1040)
            self.assertTrue(chunks[-1].endswith("b"), cutter)

    def test_each_window_knows_where_on_the_page_it_starts(self):
        # The text repeats, so searching for a window would find an earlier copy of it.
        text = "\n  " + "ab " * 100
        pieces = cut_window(text, 40, 10)
        self.assertEqual([p.start for p in pieces[:3]], [3, 33, 63])
        for piece in pieces:
            self.assertEqual(text[piece.start :][: len(piece.text)], piece.text)

    def test_an_empty_page_has_no_chunks(self):
        for cutter in ("window", "structure"):
            self.assertEqual(cut_page(" \n\n ", version(cutter, 100)), [])


class StructureTest(unittest.TestCase):
    def test_a_page_that_fits_is_one_chunk(self):
        text = "# Title\n\nOne. Two.\n\n## Next\n\nThree."
        self.assertEqual(cut(text, 100), [text])

    def test_sections_are_joined_while_they_fit_and_cut_at_the_heading(self):
        first, second, third = (f"## H{n}\n\n{'x' * 30}." for n in range(3))
        self.assertEqual(
            cut("\n\n".join((first, second, third)), 85), [f"{first}\n\n{second}", third]
        )

    def test_a_section_too_long_is_cut_between_paragraphs(self):
        one, two, three = ("One a. One b.", "Two a. Two b.", "Three a. Three b.")
        self.assertEqual(
            cut(f"## H\n\n{one}\n\n{two}\n\n{three}", 40), [f"## H\n\n{one}\n\n{two}", three]
        )

    def test_a_paragraph_too_long_is_cut_between_sentences(self):
        self.assertEqual(
            cut("The first one. The second one! The third one? The fourth.", 32),
            ["The first one. The second one!", "The third one? The fourth."],
        )

    def test_text_without_blank_lines_is_cut_between_sentences_too(self):
        # As pypdf writes it: wrapped lines, no headings.
        self.assertEqual(
            cut("It needs 310 mV\nat 10 mA. It lasts\nfor 275 h. It is cheap.", 30),
            ["It needs 310 mV\nat 10 mA.", "It lasts\nfor 275 h.", "It is cheap."],
        )

    def test_a_heading_stays_with_the_text_after_it(self):
        chunks = cut("Before it. " * 5 + "\n\n## H\n\n### Sub\n\n" + "After it all. " * 8, 60)
        [with_heading] = [c for c in chunks if "## H" in c]
        self.assertIn("## H\n\n### Sub\n\nAfter it all.", with_heading)

    def test_a_heading_that_is_a_question_stays_with_its_text(self):
        chunks = cut("Aaaa.\n\n## Why so?\n\n" + "Long sentence here okay. " * 3, 40)
        self.assertIn("## Why so?\n\nLong sentence here okay.", chunks)

    def test_a_sentence_that_fits_only_without_its_heading_is_not_cut(self):
        sentence = "A" + "a" * 47 + "."
        chunks = cut(f"## Heading\n\n{sentence} Next one.", 50)
        self.assertEqual(chunks, ["## Heading", sentence, "Next one."])

    def test_a_small_piece_is_joined_with_the_long_one_after_it(self):
        chunks = cut("Paper\n\n" + "A sentence here. " * 10, 60)
        self.assertTrue(chunks[0].startswith("Paper\n\nA sentence here."), chunks[0])

    def test_sentences_do_not_end_at_abbreviations_initials_or_numbers(self):
        for kept in (
            "as in Fig. 3a and",
            "as in Figs. 3 and",
            "by Smith et al. In",
            "Pt vs. RHE at",
            "of 1.52 V at",
            "of 1. 52 V at",
            "e.g. Pt or",
            "Eq. (3) of",
            "Ref. 12 of",
            "by J. M. Smith in",
            "by Smith *et al*. In",
            "in **Fig**. 3 and",
            "of Pt Vs. RHE at",
        ):
            with self.subTest(kept):
                text = f"Aaaa bbbb cccc {kept} dddd eeee ffff gggg."
                chunks = cut(f"First one here. {text} Last one here.", len(text) + 2)
                self.assertEqual(chunks, ["First one here.", text, "Last one here."])

    def test_sentences_end_after_units_citations_and_brackets(self):
        for end in (
            "1.81 V.",
            "at 80 °C.",
            "Fe and Co.",
            "of Al.",
            "of Ca.",
            "the century.¹⁻⁴",
            "years.^[1,2]",
            "(as shown.)",
        ):
            with self.subTest(end):
                first = f"Aaaa bbbb cccc {end}"
                self.assertEqual(
                    cut(f"{first} The next sentence.", len(first) + 5),
                    [first, "The next sentence."],
                )

    def test_a_sentence_too_long_falls_back_to_windows(self):
        chunks = cut("Short one. " + "X" * 250 + " Next one.", 100, overlap=10)
        self.assertEqual(chunks[0], "Short one.")
        self.assertEqual([len(c) for c in chunks[1:3]], [100, 100])
        self.assertLessEqual(max(map(len, chunks)), 100)

    def test_overlap_repeats_whole_sentences_within_a_paragraph(self):
        text = "Alpha one. Beta two. Gamma three. Delta four. Epsilon five."
        self.assertEqual(
            cut(text, 35, overlap=12),
            [
                "Alpha one. Beta two. Gamma three.",
                "Gamma three. Delta four.",
                "Delta four. Epsilon five.",
            ],
        )
        self.assertEqual(
            cut(text, 35, overlap=5),
            ["Alpha one. Beta two. Gamma three.", "Delta four. Epsilon five."],
        )

    def test_no_overlap_across_paragraphs(self):
        self.assertEqual(
            cut("One a. One b.\n\nTwo a. Two b.", 20, overlap=10),
            ["One a. One b.", "Two a. Two b."],
        )

    def test_chunks_never_cross_a_page(self):
        document = RenditionDocument(
            doi="10.1000/x",
            rendition=Rendition.OCR,
            path="x.md",
            pages=[Page(number=1, text="One."), Page(number=4, text="Two. Three.")],
        )
        chunks, _ = chunk_document(document, version(size=7))
        self.assertEqual(
            [(c.index, c.page, c.text) for c in chunks],
            [(0, 1, "One."), (1, 4, "Two."), (2, 4, "Three.")],
        )


class StructureTableTest(unittest.TestCase):
    CAPTION = "Table 1. Overpotentials of all catalysts. Measured at 10 mA."

    def test_a_table_that_fits_stays_whole_with_its_caption(self):
        whole = f"{self.CAPTION}\n\n{table(5)}"
        for text in ("Some text. " * 10, "Some text."):
            chunks = cut(f"{text}\n\n{whole}\n\n{text}", len(whole) + 20)
            self.assertEqual(sum(whole in c for c in chunks), 1, chunks)

    def test_a_caption_may_be_two_paragraphs_or_come_after_the_table(self):
        for whole in (
            f"Table 4\n\nThe parameters of the films.\n\n{table(5)}",
            f"{table(5)}\n\nFig. 2. Summary of the films.",
            f"## TABLE II\n\n{table(5)}",
            f"Table A1. The films.\n\n{table(5)}",
        ):
            chunks = cut(f"{'Some text. ' * 20}\n\n{whole}\n\n{'Some text. ' * 20}", len(whole))
            self.assertIn(whole, chunks)

    def test_the_caption_of_the_next_table_is_not_taken(self):
        first = f"Table 1 One.\n\n{table(3)}"
        second = f"Table 2 Two.\n\n{table(3)}"
        self.assertEqual(cut(f"{first}\n\n{second}", len(first) + 5), [first, second])
        bare = f"{table(3)}\n\n{second}"
        self.assertEqual(cut(bare, len(second) + 5), [table(3), second])

    def test_captions_below_every_table_of_a_page_stay_with_the_table_above(self):
        first = f"{table(3)}\n\nTable 1. One."
        second = f"{table(3)}\n\nTable 2. Two."
        self.assertEqual(cut(f"{first}\n\n{second}", len(first) + 5), [first, second])

    def test_a_table_within_a_table_is_part_of_its_row(self):
        nested = f"<tr><td>x{table(1)}</td></tr>"
        whole = table(3).replace("</table>", f"{nested}</table>")
        self.assertEqual(cut(f"Some text here.\n\n{whole}", len(whole)), ["Some text here.", whole])
        long = table(12).replace("</table>", f"{nested}</table>")
        self.assertEqual(sum(nested in c for c in cut(long, 300)), 1)

    def test_a_table_that_fits_only_without_its_caption_is_not_cut(self):
        chunks = cut(f"{self.CAPTION}\n\n{table(5)}", len(table(5)))
        self.assertIn(table(5), chunks)
        self.assertEqual(squeezed(chunks[0])[:6], "Table1")

    def test_an_oversized_table_is_cut_by_row_repeating_its_header(self):
        chunks = cut(f"{self.CAPTION}\n\n{table(30)}\n\nAfter it.", 400)
        header = '<table border="1"><tr><td>Name</td><td>mV</td></tr>'
        parts = [c for c in chunks if "<tr>" in c]
        self.assertGreater(len(parts), 2)
        self.assertTrue(parts[0].startswith(f"{self.CAPTION}\n\n{header}"))
        for part in parts:
            self.assertIn(header, part)
            self.assertEqual(part.count("<tr>"), part.count("</tr>"))
            self.assertTrue(part.endswith("</table>"))
            self.assertLessEqual(len(part), 400)
        for n in range(30):
            row = f"<tr><td>cat{n}</td><td>{300 + n}</td></tr>"
            self.assertEqual(sum(row in part for part in parts), 1)
        self.assertEqual(chunks[-1], "After it.")

    def test_a_header_of_two_rows_is_repeated_whole(self):
        header = '<tr><td rowspan="2">A</td><td>B</td></tr><tr><td>C</td></tr>'
        for part in cut(table(30, header), 400):
            self.assertTrue(part.startswith(f'<table border="1">{header}<tr><td>cat'))

    def test_a_row_longer_than_the_size_stays_whole(self):
        row = f"<tr><td>{'y' * 300}</td></tr>"
        text = table(10).replace("</table>", f"{row}</table>")
        [part] = [c for c in cut(text, 200) if "yyy" in c]
        self.assertIn(row, part)
        self.assertEqual(part.count("<tr>"), 2)  # the header and the row

    def test_a_table_that_is_never_closed_keeps_its_rows_and_the_text(self):
        text = table(30).replace("</table>", "") + "\n\nText after it."
        chunks = cut(text, 300)
        self.assertEqual(chunks[-1], "Text after it.")
        self.assertTrue(all("cat29" in c for c in chunks[-2:-1]))


class StructureInvariantsTest(unittest.TestCase):
    """What holds for any page, checked on generated ones."""

    def page(self, rng):
        def sentence():
            words = [rng.choice(("a", "Fig. 2", "310 mV", "et al.", "1.5", "overpotential"))]
            words += ["w" * rng.randint(1, 12) for _ in range(rng.randint(0, 25))]
            return " ".join(words).capitalize() + rng.choice(".!?")

        blocks = []
        for n in range(rng.randint(1, 14)):
            kind = rng.random()
            if kind < 0.2:
                blocks.append(f"{'#' * rng.randint(1, 4)} Heading {n}")
            elif kind < 0.4:
                blocks.append(f"Table {n} {sentence()}")
                blocks.append(table(rng.randint(0, 25)).replace("cat", f"t{n}cat"))
            elif kind < 0.45:
                blocks.append("z" * rng.randint(1, 900))
            else:
                blocks.append(" ".join(sentence() for _ in range(rng.randint(1, 9))))
        return "\n\n".join(blocks)

    def test_all_text_is_kept_tables_that_fit_are_whole_and_no_chunk_is_too_long(self):
        rng = random.Random(1)
        for case in range(400):
            text, size = self.page(rng), rng.randint(120, 1500)
            overlap = rng.choice((0, 40, 100))
            chunks = cut(text, size, overlap)
            with self.subTest(case=case, size=size, overlap=overlap):
                self.assertLessEqual(max(map(len, chunks)), size)
                for whole in re.findall(r"<table.*?</table>", text):
                    if len(whole) <= size:
                        self.assertTrue(any(whole in c for c in chunks))
                    for row in re.findall(r"<tr>.*?</tr>", whole):
                        self.assertTrue(any(row in c for c in chunks))
                if overlap:  # longer than any word but the unbroken ones
                    words = {word for word in text.split() if len(word) < 30}
                    self.assertLessEqual(words, set(" ".join(chunks).split()))
                else:
                    self.assertEqual("".join(map(self.content, chunks)), self.content(text))

    @staticmethod
    def content(text):
        """The text without white space, and without what the parts of a table repeat."""
        return re.sub(r"<table.*?</tr>|</table>", "", squeezed(text))


class FigureValuesTest(unittest.TestCase):
    """A block of values read from a figure is never cut, whatever its size."""

    def test_both_cutters_keep_every_block_whole(self):
        rng = random.Random(2)
        for case in range(300):
            parts, blocks = [], []
            for n in range(rng.randint(1, 5)):
                values = "\n".join(f"- Pt{n}. Co vs. RHE: {i}.5" for i in range(rng.randint(1, 40)))
                blocks.append(f"<figure-values>\nChart title: T. {n}\n{values}\n</figure-values>")
                parts += ["Some words. " * rng.randint(0, 60), blocks[-1]]
            text = "\n\n".join([*parts, "The end."])
            size, overlap = rng.randint(120, 1500), rng.choice((0, 40, 100))
            for cutter in ("window", "structure"):
                chunks = cut_page(text, version(cutter, size, overlap))
                with self.subTest(case=case, cutter=cutter):
                    for block in blocks:
                        self.assertTrue(any(block in chunk for chunk in chunks))
                    for chunk in chunks:
                        self.assertEqual(
                            chunk.count("<figure-values>"), chunk.count("</figure-values>")
                        )
                    # Nothing but a block makes a Chunk longer than the size.
                    long = [chunk for chunk in chunks if len(chunk) > size]
                    self.assertLessEqual(set(long), set(blocks))
                    self.assertTrue(chunks[-1].endswith("."))


if __name__ == "__main__":
    unittest.main()
