"""The extraction CLI: its flags, its output lines and its exit codes."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import extract_cli
from tests.test_markdown_extraction_service import build_pdf
from tests.typed import present


class ExtractCliTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "data"
        self.out = Path(temp.name) / "extracted"
        self.source.mkdir()
        (self.source / "10.1002_adfm.202107862.pdf").write_bytes(build_pdf(["Overpotential"]))
        (self.source / "10.1039_D3MH02090H.pdf").write_bytes(build_pdf(["Stability"]))

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = extract_cli.main(["--source", str(self.source), "--out", str(self.out), *args])
        return code, stdout.getvalue().splitlines(), stderr.getvalue()

    def test_prints_a_line_per_file_and_a_summary(self):
        code, lines, _ = self.run_cli("--method", "pypdf")

        self.assertEqual(code, 0)
        self.assertEqual(len(lines), 3)
        self.assertRegex(
            lines[0], r"^\[1/2\] pypdf +written 10\.1002_adfm\.202107862\.pdf \(\d+\.\ds\)$"
        )
        self.assertRegex(
            lines[1], r"^\[2/2\] pypdf +written 10\.1039_D3MH02090H\.pdf \(\d+\.\ds\)$"
        )
        report = self.out.resolve() / "_report.json"
        self.assertEqual(lines[2], f"Done: 2 written, 0 skipped, 0 failed. Report: {report}")
        self.assertTrue((self.out / "pypdf" / "10.1039_D3MH02090H.md").is_file())
        self.assertTrue(report.is_file())

    def test_existing_markdown_is_skipped_unless_overwrite(self):
        self.run_cli()
        _, again, _ = self.run_cli()
        _, overwritten, _ = self.run_cli("--overwrite")

        self.assertRegex(again[0], r"^\[1/2\] pypdf +skipped 10\.1002_adfm\.202107862\.pdf$")
        self.assertEqual(again[2].split(". Report")[0], "Done: 0 written, 2 skipped, 0 failed")
        self.assertTrue(re.match(r"\[1/2\] pypdf +written ", overwritten[0]))

    def test_ocr_figures_is_a_method_and_both_stays_pypdf_and_ocr(self):
        for folder in ("plain", "figures"):
            (self.out / "ocr" / folder).mkdir(parents=True)
            for pdf in self.source.iterdir():
                (self.out / "ocr" / folder / f"{pdf.stem}.md").write_text("done", encoding="utf-8")
        code, figures, _ = self.run_cli("--method", "ocr_figures")
        _, both, _ = self.run_cli("--method", "both")

        self.assertEqual(code, 0)
        self.assertEqual(figures[0], "[1/2] ocr_figures skipped 10.1002_adfm.202107862.pdf")
        self.assertEqual([line.split()[1] for line in both[:-1]], ["pypdf"] * 2 + ["ocr"] * 2)
        # The status starts in the same column whatever the method.
        starts = {
            present(re.search("written|skipped", line)).start() for line in figures[:-1] + both[:-1]
        }
        self.assertEqual(len(starts), 1)

    def test_no_figures_is_an_unknown_argument(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_:
            extract_cli.main(["--no-figures"])
        self.assertEqual(exit_.exception.code, 2)
        self.assertIn("unrecognized arguments: --no-figures", stderr.getvalue())

    def test_the_doi_overrides_are_not_read_when_no_doi_is_requested(self):
        broken = self.source.parent / "overrides.yaml"
        broken.write_text("not: [valid", encoding="utf-8")
        with patch.dict("os.environ", {"DOI_OVERRIDES_PATH": str(broken)}):
            code, _, _ = self.run_cli()
        self.assertEqual(code, 0)

    def test_a_missing_source_folder_exits_with_2(self):
        self.source = self.source / "missing"
        code, lines, err = self.run_cli()

        self.assertEqual(code, 2)
        self.assertEqual(lines, [])
        self.assertEqual(err.strip(), f"Source directory not found: {self.source.resolve()}")

    def test_ocr_takes_the_registry_parameters_also_from_a_url(self):
        config = self.source.parent / "llm_models.yaml"
        config.write_text(
            "default_model: chat\n"
            "default_embedding_model: embed\n"
            "default_ocr_model: ocr-a\n"
            "providers:\n  local:\n    base_url: http://ocr-container:8080\n"
            "models:\n"
            "  chat:\n    provider: local\n    role: chat\n"
            "    parameters: {temperature: 0.0, max_tokens: 2048, use_json_schema: true, top_p: null, reasoning_effort: null,\n"
            "      seed: null, presence_penalty: null, top_k: null, request_timeout: 600}\n"
            "  embed:\n    provider: local\n    role: embedding\n"
            "  ocr-a:\n    provider: local\n    role: ocr\n"
            "    parameters: {temperature: 0.2, max_tokens: 3000, request_timeout: 45}\n",
            encoding="utf-8",
        )
        args = extract_cli.build_parser().parse_args(
            ["--llm-config-path", str(config), "--ocr-base-url", "http://localhost:8200"]
        )
        ocr = extract_cli.workspace_from_args(args).models.ocr()

        self.assertEqual(
            ocr.model_parameters(),
            {"model": "ocr-a", "temperature": 0.2, "max_tokens": 3000, "request_timeout": 45},
        )


if __name__ == "__main__":
    unittest.main()
