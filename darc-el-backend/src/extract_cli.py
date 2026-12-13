"""Extract PDFs to Markdown from the command line, without the API.

Example (from darc-el-backend/):
    python src/extract_cli.py --source ../data --out ../extracted --method pypdf
    python src/extract_cli.py --source ../data --out ../extracted --method ocr \\
        --ocr-base-url http://localhost:8200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent / "darc-el"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

REPO_ROOT = Path(__file__).resolve().parents[2]
METHOD_CHOICES = {"pypdf": ["pypdf"], "ocr": ["ocr"], "both": ["pypdf", "ocr"]}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract PDFs to Markdown (pypdf and/or OCR)")
    parser.add_argument("--source", default=str(REPO_ROOT / "data"), help="Folder with PDFs")
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted"),
        help="Output folder; files go to <out>/<method>/<stem>.md",
    )
    parser.add_argument("--method", choices=sorted(METHOD_CHOICES), default="pypdf")
    parser.add_argument(
        "--overwrite", action="store_true", help="Re-extract PDFs that already have a .md file"
    )
    parser.add_argument(
        "--ocr-base-url",
        default=None,
        help=(
            "OCR llama.cpp server URL, e.g. http://localhost:8200 when the 'ocr' compose "
            "profile runs on this machine. Without it the URL comes from --llm-config-path, "
            "whose container host names only resolve inside the compose network."
        ),
    )
    parser.add_argument(
        "--llm-config-path",
        default=str(REPO_ROOT / "config" / "llm_models.yaml"),
        help="Path to llm_models.yaml (used for OCR when --ocr-base-url is not given)",
    )
    return parser


def build_ocr_service(args: argparse.Namespace):
    from service.workspace import LlmModels

    def registry():
        from service.llm_client_service import OpenAIClientService

        from main import load_llm_registry_config

        return OpenAIClientService(registry_config=load_llm_registry_config(args.llm_config_path))

    return LlmModels(registry, ocr_url=args.ocr_base_url).ocr()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from core.extraction import ExtractionMethod, FileOutcome
    from service.markdown_extraction_service import REPORT_FILE_NAME, MarkdownExtractionService

    methods = [ExtractionMethod(name) for name in METHOD_CHOICES[args.method]]
    ocr_service = build_ocr_service(args) if ExtractionMethod.OCR in methods else None
    service = MarkdownExtractionService(ocr_service=ocr_service)

    def on_progress(outcome: FileOutcome, done: int, total: int) -> None:
        line = f"[{done}/{total}] {outcome.method.value:5} {outcome.status:7} {outcome.source}"
        if outcome.status == "written":
            line += f" ({outcome.duration_s:.1f}s)"
        if outcome.error:
            line += f"  {outcome.error}"
        print(line, flush=True)

    source_dir = Path(args.source).resolve()
    output_dir = Path(args.out).resolve()
    try:
        report = service.extract_directory(
            source_dir, output_dir, methods, overwrite=args.overwrite, on_progress=on_progress
        )
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 2

    summary = report.summary()
    print(
        f"Done: {summary['written']} written, {summary['skipped']} skipped, "
        f"{summary['failed']} failed. Report: {output_dir / REPORT_FILE_NAME}"
    )
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
