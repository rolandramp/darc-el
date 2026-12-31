import tempfile
import unittest
from pathlib import Path

from corpus import (
    Page,
    RenditionStore,
    body_hash,
    cut_back_matter,
    misplaced_ocr,
    ocr_text_hash,
    rendition_file,
    split_pages,
)
from vocabulary import Rendition

from tests.fakes import markdown
from tests.typed import present


class SplitPagesTest(unittest.TestCase):
    def test_pages_without_frontmatter_and_title(self):
        pages = split_pages(markdown({1: "Intro text.", 2: "Results: η = 300 mV."}))
        self.assertEqual(
            [(p.number, p.text) for p in pages], [(1, "Intro text."), (2, "Results: η = 300 mV.")]
        )

    def test_no_page_markers_gives_no_pages(self):
        self.assertEqual(split_pages("just text"), [])


def pages(*texts):
    return [Page(number=i, text=t) for i, t in enumerate(texts, start=1)]


class CutBackMatterTest(unittest.TestCase):
    def test_cuts_from_heading_in_second_half(self):
        kept, start = cut_back_matter(
            pages("a", "b", "c", "conclusion text\n## Acknowledgements\nthanks", "[1] ref")
        )
        self.assertEqual(start, 4)
        self.assertEqual([p.text for p in kept], ["a", "b", "c", "conclusion text"])

    def test_plain_line_heading_as_written_by_pypdf(self):
        kept, start = cut_back_matter(pages("a", "b", "Notes and references\n1 A. Author"))
        self.assertEqual(start, 3)
        self.assertEqual(len(kept), 2)

    def test_heading_at_page_start_drops_the_page(self):
        kept, _ = cut_back_matter(pages("a", "b", "References\n[1] x"))
        self.assertEqual([p.number for p in kept], [1, 2])

    def test_heading_in_first_half_is_ignored(self):
        kept, start = cut_back_matter(pages("References\nfront", "b", "c", "d"))
        self.assertIsNone(start)
        self.assertEqual(len(kept), 4)

    def test_word_inside_sentence_is_not_a_heading(self):
        kept, start = cut_back_matter(pages("a", "see the references for details"))
        self.assertIsNone(start)


class RenditionStoreTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        ocr = self.root / "ocr" / "plain"
        ocr.mkdir(parents=True)
        (ocr / "10.1039_D3MH02090H.md").write_text(
            markdown({1: "a", 2: "", 3: "c", 4: "References\n[1]"}), encoding="utf-8"
        )
        (ocr / "10.21203_rs.3.rs-9014110_v1.md").write_text(markdown({1: "x"}), encoding="utf-8")
        (ocr / "notes.md").write_text("not a paper", encoding="utf-8")
        self.store = RenditionStore(
            root=self.root,
            doi_overrides={"10.21203_rs.3.rs-9014110_v1": "10.21203/rs.3.rs-9014110/v1"},
        )

    def test_available_maps_dois_to_files(self):
        available = self.store.available(Rendition.OCR)
        self.assertEqual(set(available), {"10.1039/d3mh02090h", "10.21203/rs.3.rs-9014110/v1"})
        self.assertEqual(self.store.available(Rendition.PYPDF), {})

    def test_each_rendition_has_its_own_folder_for_writing_and_reading(self):
        for rendition, folder in (
            (Rendition.PYPDF, "pypdf"),
            (Rendition.OCR, "ocr/plain"),
            (Rendition.OCR_FIGURES, "ocr/figures"),
        ):
            with self.subTest(rendition):
                path = rendition_file(self.root, rendition, "10.1000_x")
                self.assertEqual(path, self.root / folder / "10.1000_x.md")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(markdown({1: folder}), encoding="utf-8")
                self.assertEqual(self.store.available(rendition)["10.1000/x"], path)
                self.assertEqual(self.store.read("10.1000/x", rendition).pages[0].text, folder)

    def test_a_file_directly_in_the_ocr_folder_is_no_rendition(self):
        (self.root / "ocr" / "10.1000_old.md").write_text(markdown({1: "a"}), encoding="utf-8")
        for rendition in Rendition:
            self.assertNotIn("10.1000/old", self.store.available(rendition))
        message = present(misplaced_ocr(self.root))
        self.assertIn("1 OCR texts", message)
        self.assertIn(str(self.root / "ocr" / "plain"), message)

    def test_nothing_is_said_when_no_ocr_text_is_misplaced(self):
        self.assertIsNone(misplaced_ocr(self.root))
        self.assertIsNone(misplaced_ocr(self.root / "missing"))

    def test_a_text_that_is_not_utf_8_does_not_hide_the_page_counts(self):
        folder = self.root / "ocr" / "plain"
        (folder / "10.1000_x.md").write_bytes(b"---\ntitle: \xff\npage_count: 1\n---\n")
        self.assertEqual(self.store.possibly_incomplete(), {"10.1000/x": True})

    def test_read_drops_empty_pages_and_back_matter(self):
        document = self.store.read("10.1039/D3MH02090H", Rendition.OCR)
        self.assertEqual([p.number for p in document.pages], [1, 3])
        self.assertEqual(document.back_matter_from, 4)

    def text(self, content):
        (self.root / "ocr" / "plain" / "10.1000_t.md").write_text(content, encoding="utf-8")
        return self.store.read("10.1000/t", Rendition.OCR).source_text

    def test_the_text_hash_covers_the_body_but_not_the_frontmatter(self):
        body = markdown({1: "η = 310 mV"})
        first = self.text(f'---\ntext_version: 2\nextracted_at: "monday"\n---\n\n{body}')
        again = self.text(f'---\ntext_version: 2\nextracted_at: "tuesday"\n---\n\n{body}')
        changed = self.text(f"---\ntext_version: 2\n---\n\n{body}more")
        self.assertIsNotNone(first.text_hash)
        self.assertEqual(again, first)
        self.assertNotEqual(changed.text_hash, first.text_hash)

    def test_a_text_written_before_text_versions_has_no_hash(self):
        body = markdown({1: "text_version: 2"})
        self.assertIsNone(self.text(body).text_hash)
        self.assertIsNone(self.text(f'---\nmethod: "ocr"\n---\n\n{body}').text_hash)

    def test_the_body_hash_does_not_need_a_text_version(self):
        body = markdown({1: "a"})
        old = f'---\nmethod: "ocr"\n---\n\n{body}'
        new = f"---\ntext_version: 2\n---\n\n{body}"
        self.assertEqual(body_hash(old), body_hash(new))
        self.assertEqual(body_hash(new), self.text(new).text_hash)
        self.assertNotEqual(body_hash(old), body_hash(old + "more"))

    def test_the_body_hash_is_the_same_whatever_the_line_ends(self):
        text = f"---\ntext_version: 2\n---\n\n{markdown({1: 'a'})}"
        self.assertEqual(body_hash(text.replace("\n", "\r\n")), body_hash(text))

    def test_ocr_text_is_read_from_the_frontmatter_only(self):
        body = markdown({1: 'ocr_text: "in the text"'})
        self.assertEqual(ocr_text_hash(f'---\nocr_text: "ab12"\n---\n\n{body}'), "ab12")
        self.assertIsNone(ocr_text_hash(f"---\ntext_version: 2\n---\n\n{body}"))
        self.assertIsNone(ocr_text_hash(body))

    def test_a_text_has_figure_values_when_the_frontmatter_counts_some(self):
        body = markdown({1: "a"})
        for counted, expected in (
            ("", False),
            ("figure_values: 0\n", False),
            ("figure_values: 8\n", True),
        ):
            with self.subTest(counted):
                text = self.text(f"---\ntext_version: 2\n{counted}---\n\n{body}")
                self.assertEqual(text.figure_values, expected)

    def test_read_missing_rendition(self):
        with self.assertRaises(FileNotFoundError):
            self.store.read("10.1039/D3MH02090H", Rendition.PYPDF)


if __name__ == "__main__":
    unittest.main()
