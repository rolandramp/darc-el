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


def workspace_from_args(args: argparse.Namespace):
    """The CLI's Workspace: the folders from the arguments, the OCR model from --ocr-base-url or
    the registry file. Nothing is stored, so storage stays in memory."""
    from indexing import resolve_chunk_versions_path
    from infra.doi import resolve_doi_overrides_path
    from workspace import LlmModels, MemoryStorage, Workspace

    def registry():
        from infra.llm_registry import LlmRegistryFile

        return LlmRegistryFile(args.llm_config_path).client_service()

    return Workspace(
        source_root=Path(args.source).resolve(),
        extracted_root=Path(args.out).resolve(),
        ground_truth=None,
        doi_overrides=resolve_doi_overrides_path(),
        chunk_versions=resolve_chunk_versions_path(),
        models=LlmModels(registry, ocr_url=args.ocr_base_url),
        storage=MemoryStorage(),
    )


def describe(outcome: dict) -> str:
    """One progress line after `[done/total]`, from a Text Extraction Outcome."""
    line = f"{outcome['method']:5} {outcome['status']:7} {outcome['source']}"
    if outcome["status"] == "written":
        line += f" ({outcome['duration_s']:.1f}s)"
    if outcome.get("error"):
        line += f"  {outcome['error']}"
    return line


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from infra.tracing import load_tracing_env, tracing_active

    load_tracing_env(REPO_ROOT / ".env")
    with tracing_active():
        return extract_all(args)


def extract_all(args: argparse.Namespace) -> int:
    """Extract every PDF in --source with the chosen methods, printing a line per file."""
    import text_extraction
    from infra.background_operations import PrintingOperation

    request = text_extraction.BatchExtractionRequest(
        methods=METHOD_CHOICES[args.method], overwrite=args.overwrite
    )
    with workspace_from_args(args) as workspace:
        try:
            launch = text_extraction.start(request)(workspace)
        except text_extraction.SourceFolderMissing as exc:
            print(f"Source directory not found: {exc.folder}", file=sys.stderr)
            return 2
        result = launch.work(PrintingOperation(describe))
        report = workspace.text_extraction_outcomes().path

    summary = result["summary"]
    print(
        f"Done: {summary['written']} written, {summary['skipped']} skipped, "
        f"{summary['failed']} failed. Report: {report}"
    )
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
