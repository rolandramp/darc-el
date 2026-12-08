"""Property Analysis from the command line, without the API.

Examples (from darc-el-backend/, with the gpu compose profile up):
    python src/analyze_cli.py documents
    python src/analyze_cli.py trial --doi 10.1039/D3MH02090H --property overpotential \\
        --rendition ocr --llm-base-url http://localhost:1235
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent / "darc-el"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

REPO_ROOT = Path(__file__).resolve().parents[2]


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--extracted-root",
        default=str(REPO_ROOT / "extracted"),
        help="Text Extraction output folder: <root>/<rendition>/<stem>.md",
    )
    parser.add_argument(
        "--ground-truth",
        default=str(REPO_ROOT / "data" / "Literature_search.xlsx"),
        help="Ground Truth spreadsheet (optional: missing = no comparison)",
    )
    parser.add_argument(
        "--doi-overrides",
        default=str(REPO_ROOT / "config" / "doi_overrides.yaml"),
        help="File stem -> DOI overrides",
    )


def build_parser() -> argparse.ArgumentParser:
    from core.property_analysis import AnalysisMethod, Property, Rendition

    parser = argparse.ArgumentParser(description="Property Analysis (DARC-EL)")
    commands = parser.add_subparsers(dest="command", required=True)

    documents = commands.add_parser(
        "documents", help="List Ground Truth Documents and which Renditions exist"
    )
    _add_common(documents)

    trial = commands.add_parser(
        "trial", help="Prompt Trial: one Prompt Set on one Document, compared with the Ground Truth"
    )
    _add_common(trial)
    trial.add_argument("--doi", required=True)
    trial.add_argument("--property", required=True, choices=[p.value for p in Property])
    trial.add_argument("--rendition", default="ocr", choices=[r.value for r in Rendition])
    trial.add_argument("--method", default="prompted", choices=[m.value for m in AnalysisMethod])
    trial.add_argument("--model", default=None, help="Chat model; default = registry default")
    trial.add_argument("--prompts-dir", default=str(REPO_ROOT / "config" / "prompts"))
    trial.add_argument(
        "--llm-base-url",
        default=None,
        help=(
            "Chat server URL, e.g. http://localhost:1235 for the compose llama.cpp server. "
            "Without it the URL comes from --llm-config-path, whose container host names "
            "only resolve inside the compose network."
        ),
    )
    trial.add_argument("--llm-config-path", default=str(REPO_ROOT / "config" / "llm_models.yaml"))
    trial.add_argument(
        "--no-json-schema",
        action="store_true",
        help="Don't send response_format (for providers that reject JSON schemas)",
    )
    trial.add_argument("--json", action="store_true", help="Print the full result as JSON")
    return parser


def _load_ground_truth(path: str):
    from service.ground_truth_service import load_ground_truth

    if not Path(path).exists():
        print(f"(no Ground Truth at {path}: results are not compared)", file=sys.stderr)
        return None
    return load_ground_truth(path)


def _store(args: argparse.Namespace):
    from core.doi import load_doi_overrides
    from service.rendition_store import RenditionStore

    return RenditionStore(
        root=Path(args.extracted_root), doi_overrides=load_doi_overrides(args.doi_overrides)
    )


def _asker_factory(args: argparse.Namespace):
    from service.property_asker import PropertyAsker

    use_schema = not args.no_json_schema
    if args.llm_base_url:
        from openai import OpenAI
        from service.llm_client_service import OpenAIClientService

        client = OpenAI(
            base_url=OpenAIClientService._normalize_base_url(args.llm_base_url),
            api_key="not-needed",
        )

        def from_url(model: str | None) -> PropertyAsker:
            # llama.cpp serves one model and ignores the name; record what was asked for.
            name = model or _registry_default_model(args.llm_config_path)
            return PropertyAsker(client, name, use_json_schema=use_schema)

        return from_url

    from service.llm_client_service import OpenAIClientService

    from main import load_llm_registry_config

    llm = OpenAIClientService(registry_config=load_llm_registry_config(args.llm_config_path))

    def from_registry(model: str | None) -> PropertyAsker:
        name = model or llm.default_model
        return PropertyAsker(llm.get_client(model_name=name), name, use_json_schema=use_schema)

    return from_registry


def _registry_default_model(config_path: str) -> str:
    from main import load_llm_registry_config

    return load_llm_registry_config(config_path).default_model


def cmd_documents(args: argparse.Namespace) -> int:
    from core.property_analysis import Rendition

    store = _store(args)
    available = {r: store.available(r) for r in Rendition}
    truth = _load_ground_truth(args.ground_truth)
    dois = truth.dois() if truth else sorted(set().union(*available.values()))
    header = "doi".ljust(36) + "".join(r.value.ljust(7) for r in Rendition)
    print(header + ("materials" if truth else ""))
    for doi in dois:
        line = doi.ljust(36) + "".join(
            ("yes" if doi in available[r] else "-").ljust(7) for r in Rendition
        )
        if truth:
            line += str(len(truth.papers[doi]))
        print(line)
    return 0


def cmd_trial(args: argparse.Namespace) -> int:
    from core.property_analysis import AnalysisMethod, Property, Rendition
    from service.prompt_trial_service import (
        PromptTrialRequest,
        PromptTrialService,
        format_trial,
    )

    service = PromptTrialService(
        store=_store(args),
        prompts_dir=Path(args.prompts_dir),
        asker_factory=_asker_factory(args),
        ground_truth=_load_ground_truth(args.ground_truth),
    )
    request = PromptTrialRequest(
        doi=args.doi,
        property=Property(args.property),
        rendition=Rendition(args.rendition),
        method=AnalysisMethod(args.method),
        model=args.model,
    )

    def on_page(outcome) -> None:
        state = "error" if outcome.error else ("reported" if outcome.answer.reported else "-")
        print(f"  page {outcome.page}: {state}", file=sys.stderr, flush=True)

    try:
        result = service.run(request, on_page=on_page)
    except (FileNotFoundError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    except Exception as exc:  # model server unreachable, no usable answer, ...
        print(f"trial failed: {exc}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2) if args.json else format_trial(result))
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    return {"documents": cmd_documents, "trial": cmd_trial}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
