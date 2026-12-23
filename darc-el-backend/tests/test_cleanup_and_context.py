"""The `cleanup` and `context` options of a Chunk version."""

import tempfile
import unittest
from pathlib import Path

from corpus import Page, RenditionDocument, RenditionStore, rendition_file
from indexing import ChunkVersion, InMemoryChunkStore, RenditionIndexService, chunk_document
from vocabulary import Rendition

DOI = "10.1000/x"


def version(cutter="structure", size=5000, cleanup=False, context=False):
    return ChunkVersion(
        name="v", cutter=cutter, size=size, overlap=0, cleanup=cleanup, context=context
    )


def cleaned(*pages, back_matter_from=None):
    """What is left of each page, by its number; every page fits one Chunk."""
    document = RenditionDocument(
        doi=DOI,
        rendition=Rendition.OCR,
        path="x.md",
        pages=[Page(number=number, text=text) for number, text in enumerate(pages, 1)],
        back_matter_from=back_matter_from,
    )
    chunks, _ = chunk_document(document, version(cleanup=True))
    return {chunk.page: chunk.text for chunk in chunks}


BODIES = ("Alpha is active.", "Beta is stable.", "Gamma is cheap.", "Delta is new.")


def references(first, last, form="[{}]"):
    return "\n".join(
        f"{form.format(n)} A. Author, B. Other, J. Catal. {1950 + n}, {n}, 12."
        for n in range(first, last)
    )


class RepeatedLinesTest(unittest.TestCase):
    def test_headers_and_footers_are_removed_whatever_their_digits(self):
        pages = [
            f"J. Catal. {n}, 100\n\n{body}\n\nDownloaded on 1{n}/04/2026\n\n{310 + n}"
            for n, body in enumerate(BODIES, 1)
        ]
        self.assertEqual(cleaned(*pages), dict(enumerate(BODIES, 1)))

    def test_a_line_on_two_pages_stays(self):
        pages = [f"Running title\n\n{body}" for body in BODIES[:2]]
        self.assertEqual(cleaned(*pages, *BODIES[2:])[1], pages[0])

    def test_figure_values_repeated_on_every_page_stay(self):
        block = "<figure-values>\nChart title: LSV curves\n- Platinum: 31\n</figure-values>"
        pages = [f"{block}\n\n{body}" for body in BODIES]
        self.assertEqual(cleaned(*pages), dict(enumerate(pages, 1)))

    def test_the_same_line_in_the_middle_of_a_page_stays(self):
        middle = "\n".join(f"Line {word} here." for word in "abcdefgh")
        page = f"Running title\n{middle}\nRunning title\n{middle.upper()}\nRunning title"
        kept = cleaned(*(page for _ in range(3)))
        # The header itself is repeated, and so is the body here: only the edges may go.
        self.assertIn("Running title", kept[2])
        self.assertFalse(kept[2].startswith("Running title"))

    def test_numbers_that_do_not_count_with_the_pages_stay(self):
        # The last cell of a table that pypdf wrote as lines, and a value.
        pages = [f"{body}\n{value}" for body, value in zip(BODIES, (310, 275, 420, 12))]
        self.assertEqual(cleaned(*pages), dict(enumerate(pages, 1)))
        pages = [f"{body}\n{value} mV" for body, value in zip(BODIES, (310, 275, 420, 12))]
        self.assertEqual(cleaned(*pages), dict(enumerate(pages, 1)))

    def test_a_subscript_near_the_page_number_stays(self):
        bodies = [f"{'It goes on. ' * n}Pt/TiO\n2\n/Si" for n in range(1, 5)]
        pages = [f"{body}\n{n}" for n, body in enumerate(bodies, 1)]
        self.assertEqual(cleaned(*pages), dict(enumerate(bodies, 1)))

    def test_page_counts_like_3_of_15_go(self):
        pages = [f"{body}\n\n{n} of 15" for n, body in enumerate(BODIES, 1)]
        self.assertEqual(cleaned(*pages), dict(enumerate(BODIES, 1)))

    def test_images_panel_labels_tables_and_captions_stay(self):
        table = "<table><tr><td>Name</td></tr></table>"
        for kept in ('<img src="images/bbox_1_2_3_4.jpg" />', "(a)", table):
            pages = [f"{kept}\n\n{body}" for body in BODIES]
            with self.subTest(kept):
                self.assertEqual(cleaned(*pages), dict(enumerate(pages, 1)))
        # A table going on over pages, as pypdf writes it: its header is repeated too.
        rows = [[f"{word} cell of page {n}" for word in "abcdefgh"] for n in ("one", "two", "six")]
        pages = ["\n".join(["Table 1 (Contd.)", "Material Rxn(s)", *cells]) for cells in rows]
        self.assertEqual(cleaned(*pages), dict(enumerate(pages, 1)))

    def test_rows_of_a_table_over_several_lines_stay(self):
        page = "<table>\n<tr><td>Name of it</td></tr>\n<tr><td>Same</td></tr>\n</table>"
        self.assertEqual(cleaned(page, page, page)[2], page)

    def test_without_cleanup_nothing_is_removed(self):
        document = RenditionDocument(
            doi=DOI,
            rendition=Rendition.OCR,
            path="x.md",
            pages=[Page(number=n, text=f"Header\n\n{body}") for n, body in enumerate(BODIES, 1)],
        )
        chunks, _ = chunk_document(document, version())
        self.assertTrue(all(chunk.text.startswith("Header") for chunk in chunks))


class ReferencesTest(unittest.TestCase):
    def test_numbered_entries_up_to_the_end_are_removed_with_their_heading(self):
        for form in ("[{}]", "({})", "{}."):
            for heading in ("■ REFERENCES\n", "’ REFERENCES\n", ""):
                with self.subTest(form=form, heading=heading):
                    text = f"The end of it.\n{heading}{references(1, 9, form)}"
                    self.assertEqual(
                        cleaned("One.", text, references(9, 20, form)),
                        {1: "One.", 2: "The end of it."},
                    )

    def test_an_entry_may_be_missing_or_written_with_spaces(self):
        entries = references(1, 13).split("\n")
        del entries[7]
        entries[10] = entries[10].replace("[12]", "[ 1 2 ]")
        self.assertEqual(cleaned("One.\n" + "\n".join(entries)), {1: "One."})

    def test_entries_may_follow_each_other_on_one_line(self):
        line = references(1, 13, "({}) ").replace("\n", " ")
        self.assertEqual(
            cleaned(f"One.\nWe thank all. References {line}"), {1: "One.\nWe thank all."}
        )

    def test_acknowledgments_before_them_stay(self):
        text = "The end.\n■ ACKNOWLEDGMENTS\nWe thank all."
        self.assertEqual(cleaned(f"{text}\n■ REFERENCES\n{references(1, 9)}"), {1: text})

    def test_entries_not_at_the_end_stay(self):
        text = f"{references(1, 9)}\n" + "The text goes on after the notes. " * 60
        self.assertEqual(cleaned(text), {1: text.strip()})

    def test_a_numbered_list_without_years_stays(self):
        text = "\n".join(f"{n}. Clean the electrode with water." for n in range(1, 9))
        self.assertEqual(cleaned(text), {1: text})

    def test_only_entries_after_a_table_or_caption_or_long_text_are_removed(self):
        for between in (
            "<table><tr><td>Pt</td><td>310 mV</td></tr></table>",
            "Table 3. All overpotentials.",
            "Fig. 7. The stability.",
            "Scheme 2. The approach.",
            "A long paragraph in the other column. " * 60,
        ):
            with self.subTest(between[:20]):
                text = f"One.\n{references(1, 9)}\n{between.strip()}"
                self.assertEqual(cleaned(f"{text}\n{references(9, 20)}"), {1: text})

    def test_nothing_more_is_removed_when_the_heading_was_found(self):
        text = f"One.\n{references(1, 9)}"
        self.assertEqual(cleaned(text, back_matter_from=2), {1: text})


class RecordingEmbedder:
    model_name = "test-embed"

    def __init__(self):
        self.texts = []

    def embed_documents(self, texts):
        self.texts += texts
        return [[1.0, 0.0] for _ in texts]


class ContextTest(unittest.TestCase):
    def index(self, body, rendition=Rendition.OCR, title=None, **options):
        """The embedded texts and the stored Chunks' texts."""
        with tempfile.TemporaryDirectory() as root:
            path = rendition_file(Path(root), rendition, "10.1000_x")
            path.parent.mkdir(parents=True)
            front = f'title: "{title}"\n' if title else ""
            path.write_text(f"---\n{front}---\n\n# 10.1000_x\n\n{body}\n", encoding="utf-8")
            embedder, store = RecordingEmbedder(), InMemoryChunkStore()
            service = RenditionIndexService(
                RenditionStore(root=Path(root)), embedder, store, version(context=True, **options)
            )
            self.assertEqual(service.index(DOI, rendition).status, "indexed")
            found = store.search(DOI, rendition, service.chunk_set, [1.0, 0.0], 99)
        return embedder.texts, [c.text for c in sorted(found, key=lambda c: c.index)]

    def test_title_and_section_are_embedded_but_not_stored(self):
        embedded, stored = self.index(
            "## Page 1\n\nJournal\n\n# The *Title*\n\nWe did it.\n\n"
            "## 2. Results\n\n### 2.1 Activity\n\nIt needs 310 mV.\n\n"
            "## Page 2\n\nIt is active.\n\n## 3. Outlook\n\nMore to do.",
            size=48,
        )
        self.assertEqual(
            stored,
            [
                "Journal\n\n# The *Title*\n\nWe did it.",
                "## 2. Results\n\n### 2.1 Activity",
                "It needs 310 mV.",
                "It is active.\n\n## 3. Outlook\n\nMore to do.",
            ],
        )
        self.assertEqual(
            embedded,
            [
                f"The Title\n\n{stored[0]}",
                f"The Title, 2.1 Activity\n\n{stored[1]}",
                f"The Title, 2.1 Activity\n\n{stored[2]}",
                f"The Title, 2.1 Activity\n\n{stored[3]}",
            ],
        )

    def test_a_section_named_like_a_part_of_the_title_counts(self):
        embedded, _ = self.index(
            "## Page 1\n\n# Activity of Pt\u2020\n\n## Activity\n\nText.", size=30
        )
        self.assertEqual(embedded[-1], "Activity of Pt, Activity\n\nText.")

    def test_a_title_over_two_headings_is_joined(self):
        embedded, _ = self.index("## Page 1\n\n# One of\n\n# Two\n\nText.\n\n# Results\n\nMore.")
        self.assertTrue(embedded[0].startswith("One of Two\n\n# One of"), embedded)

    def test_pypdf_text_has_the_title_of_the_pdf_and_no_section(self):
        embedded, stored = self.index(
            "## Page 1\n\nText.", Rendition.PYPDF, title="Title of the paper"
        )
        self.assertEqual((embedded, stored), (["Title of the paper\n\nText."], ["Text."]))

    def test_a_hash_in_pypdf_text_is_no_heading(self):
        embedded, _ = self.index(
            "## Page 1\n\nText.\n# 2003 Published by Elsevier", Rendition.PYPDF
        )
        self.assertEqual(embedded, ["Text.\n# 2003 Published by Elsevier"])

    def test_what_tools_leave_as_the_title_is_no_title(self):
        for title, context in (
            ("No Job Name", ""),
            ("ja5b07788 1..10", ""),
            ("Microsoft Word - NRE2022-0028.doc", ""),
            ("Microsoft Word - Thin films for new cells.docx", "Thin films for new cells\n\n"),
        ):
            with self.subTest(title):
                embedded, _ = self.index("## Page 1\n\nText.", Rendition.PYPDF, title=title)
                self.assertEqual(embedded, [f"{context}Text."])

    def test_without_title_or_headings_the_text_is_embedded_as_it_is(self):
        embedded, stored = self.index("## Page 1\n\nText.", Rendition.PYPDF)
        self.assertEqual((embedded, stored), (["Text."], ["Text."]))

    def test_every_part_of_a_cut_table_has_the_section_it_is_in(self):
        rows = "".join(f"<tr><td>cat{n}</td></tr>" for n in range(12))
        embedded, _ = self.index(
            f"## Page 1\n\n## A\n\n<table>{rows}</table>\n\n## B\n\n<table>{rows}</table>", size=120
        )
        sections = [text.split("\n\n")[0] for text in embedded]
        self.assertEqual(sections, sorted(sections))
        self.assertGreater(sections.count("A"), 1)
        self.assertEqual(sections.count("A"), sections.count("B"))

    def test_windows_have_context_too(self):
        embedded, _ = self.index("## Page 1\n\n## A\n\nab ab ab ab ab ab", cutter="window", size=9)
        self.assertGreater(len(embedded), 2)
        self.assertTrue(all(text.startswith("A\n\n") for text in embedded), embedded)


if __name__ == "__main__":
    unittest.main()
