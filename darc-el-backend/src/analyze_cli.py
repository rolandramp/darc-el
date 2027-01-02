"""Property Analysis from the command line, without the API.

Examples (from darc-el-backend/, with the gpu compose profile up):
    uv run python src/analyze_cli.py documents
    uv run python src/analyze_cli.py trial --doi 10.1039/D3MH02090H --property overpotential \\
        --rendition ocr --llm-base-url http://localhost:1235
    uv run python src/analyze_cli.py run --rendition ocr --llm-base-url http://localhost:1235
    uv run python src/analyze_cli.py index --rendition ocr --embed-base-url http://localhost:8201
    uv run python src/analyze_cli.py run --method retrieval --rendition ocr \\
        --llm-base-url http://localhost:1235 --embed-base-url http://localhost:8201
    uv run python src/analyze_cli.py benchmark --latest
    uv run python src/analyze_cli.py retrieval-check --embed-base-url http://localhost:8201
    uv run python src/analyze_cli.py retrieval-check --chunking window-1200-150 \\
        --embed-base-url http://localhost:8201
    uv run python src/analyze_cli.py pipeline --renditions ocr,pypdf --ocr-base-url http://localhost:8200 \\
        --llm-base-url http://localhost:1235 --embed-base-url http://localhost:8201
    uv run python src/analyze_cli.py run --prompt-versions stability=2 --llm-base-url http://localhost:1235
    uv run python src/analyze_cli.py prompts-export --file ../backup/prompts.zip
    uv run python src/analyze_cli.py prompts-import --file ../backup/prompts.zip
    uv run python src/analyze_cli.py ground-truth-import --file ../data/ground_truth/ground_truth.xlsx
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

PACKAGE_ROOT = Path(__file__).resolve().parent / "darc-el"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

REPO_ROOT = Path(__file__).resolve().parents[2]
# The History Zip that seeds a fresh database, and that prompts-export writes.
PROMPTS_ZIP = REPO_ROOT / "config" / "prompts" / "prompt-sets.zip"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--extracted-root",
        default=str(REPO_ROOT / "extracted"),
        help="Text Extraction output folder: <root>/pypdf, <root>/ocr/plain and <root>/ocr/figures",
    )
    parser.add_argument(
        "--doi-overrides",
        default=str(REPO_ROOT / "config" / "doi_overrides.yaml"),
        help="File stem -> DOI overrides",
    )
    parser.add_argument(
        "--chunk-versions",
        default=str(REPO_ROOT / "config" / "chunking.yaml"),
        help="File declaring the Chunk versions and the default one",
    )


def _add_model_options(parser: argparse.ArgumentParser, one_method: bool = True) -> None:
    from vocabulary import AnalysisMethod, Rendition

    if one_method:
        parser.add_argument("--rendition", default="ocr", choices=[r.value for r in Rendition])
        parser.add_argument(
            "--method", default="prompted", choices=[m.value for m in AnalysisMethod]
        )
    parser.add_argument("--model", default=None, help="Chat model; default = registry default")
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help=(
            "Chat server URL, e.g. http://localhost:1235 for the compose llama.cpp server. "
            "Without it the URL comes from --llm-config-path, whose container host names "
            "only resolve inside the compose network."
        ),
    )
    parser.add_argument("--llm-config-path", default=str(REPO_ROOT / "config" / "llm_models.yaml"))


def _add_chunking_option(parser: argparse.ArgumentParser, help_suffix: str = "") -> None:
    parser.add_argument(
        "--chunking",
        default=None,
        help=f"Name of the Chunk version (default: the default in --chunk-versions){help_suffix}",
    )


PROMPTED_IGNORES_IT = "; the prompted method ignores it"


def _add_keyword_search_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--keyword-search",
        action="store_true",
        help=f"Rank the Chunks by keyword as well as by vector{PROMPTED_IGNORES_IT}",
    )


def _prompt_versions(value: str) -> dict[str, int]:
    """The numbers of --prompt-versions by Property name; an empty value chooses none."""
    from vocabulary import Property

    numbers: dict[str, int] = {}
    for item in _split(value):
        name, _, number = (part.strip() for part in item.partition("="))
        if name not in {p.value for p in Property}:
            problem = f"{name!r} is not a Property ({', '.join(p.value for p in Property)})"
        # At most 100 digits: int() refuses thousands of them.
        elif not re.fullmatch("0*[1-9][0-9]{0,99}", number):
            problem = f"{item!r} has no valid version number"
        elif name in numbers:
            problem = f"{name} is given twice"
        else:
            numbers[name] = int(number)
            continue
        raise argparse.ArgumentTypeError(
            f"{problem}; expected for example {PROMPT_VERSIONS_EXAMPLE}"
        )
    return numbers


PROMPT_VERSIONS_EXAMPLE = "stability=2,overpotential=3"


class _AddPromptVersions(argparse.Action):
    """Merge a repeated --prompt-versions, instead of keeping only the last one."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        chosen = getattr(namespace, self.dest)
        if twice := ", ".join(name for name in values if name in chosen):
            raise argparse.ArgumentError(
                self, f"{twice} is given twice; expected for example {PROMPT_VERSIONS_EXAMPLE}"
            )
        setattr(namespace, self.dest, {**chosen, **values})


def _add_prompt_versions_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--prompt-versions",
        type=_prompt_versions,
        action=_AddPromptVersions,
        default={},
        metavar="PROPERTY=NUMBER,...",
        help=f"Prompt Set Version number per Property, e.g. {PROMPT_VERSIONS_EXAMPLE} "
        "(default: the latest of each)",
    )


def _add_ask_again_options(parser: argparse.ArgumentParser, overwrite: str) -> None:
    """Asking again when a Finding is stored: replace it (the option `overwrite`) or keep it."""
    either = parser.add_mutually_exclusive_group()
    either.add_argument(
        overwrite,
        action="store_true",
        help="Ask again even when a Finding is stored; the new answer replaces it, also in older runs",
    )
    either.add_argument(
        "--ask-again",
        action="store_true",
        help="Ask again and keep the stored Findings: the run gets an unused seed, which makes it a "
        "separate configuration in the Benchmark",
    )


def _add_neo4j_uri(parser: argparse.ArgumentParser, purpose: str, note: str = "") -> None:
    parser.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help=f"{purpose} (user/password from NEO4J_USER/NEO4J_PASS or .env){note}",
    )


def _add_storage_options(parser: argparse.ArgumentParser) -> None:
    _add_neo4j_uri(parser, "Neo4j for Findings, Chunks, Prompt Sets and the Ground Truth")
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Keep Findings and Chunks in memory: nothing is reused later, and the "
        "retrieval method indexes the Documents it needs on the fly. Prompt Sets and "
        "the Ground Truth are still read from Neo4j",
    )
    parser.add_argument(
        "--embed-base-url",
        default=None,
        help="Embedding server URL for the retrieval method, e.g. http://localhost:8201. "
        "Without it the URL comes from --llm-config-path.",
    )


def build_parser() -> argparse.ArgumentParser:
    from analysis import RetrievalOption
    from vocabulary import Property, Rendition

    parser = argparse.ArgumentParser(description="Property Analysis (DARC-EL)")
    commands = parser.add_subparsers(dest="command", required=True)

    documents = commands.add_parser(
        "documents", help="List Ground Truth Documents and which Renditions exist"
    )
    _add_common(documents)
    _add_neo4j_uri(
        documents,
        "Neo4j holding the Ground Truth",
        "; without it, every Document with a Rendition is listed",
    )

    trial = commands.add_parser(
        "trial", help="Prompt Trial: one Prompt Set on one Document, compared with the Ground Truth"
    )
    _add_common(trial)
    trial.add_argument("--doi", required=True)
    trial.add_argument("--property", required=True, choices=[p.value for p in Property])
    trial.add_argument(
        "--version",
        type=int,
        default=None,
        help="Prompt Set version number to try (default: the latest)",
    )
    _add_model_options(trial)
    _add_storage_options(trial)
    _add_chunking_option(trial, PROMPTED_IGNORES_IT)
    _add_keyword_search_option(trial)
    trial.add_argument("--json", action="store_true", help="Print the full result as JSON")

    run = commands.add_parser(
        "run", help="Analysis Run: Documents x Properties, stored in Neo4j, exported as CSV"
    )
    _add_common(run)
    _add_model_options(run)
    _add_storage_options(run)
    _add_chunking_option(run, PROMPTED_IGNORES_IT)
    _add_keyword_search_option(run)
    _add_prompt_versions_option(run)
    run.add_argument(
        "--properties",
        default=",".join(p.value for p in Property),
        help="Comma-separated Properties (default: all)",
    )
    run.add_argument(
        "--dois", default="", help="Comma-separated DOIs (default: every Ground Truth Document)"
    )
    _add_ask_again_options(run, "--overwrite")
    run.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "runs"),
        help="Folder for <run id>.csv and <run id>.json",
    )

    index = commands.add_parser(
        "index", help="Cut, embed and store Rendition Chunks for the retrieval method"
    )
    _add_common(index)
    _add_storage_options(index)
    _add_chunking_option(index)
    index.add_argument("--rendition", default="ocr", choices=[r.value for r in Rendition])
    index.add_argument("--dois", default="", help="Comma-separated DOIs (default: every Document)")
    index.add_argument("--overwrite", action="store_true", help="Re-index indexed Documents")
    index.add_argument("--llm-config-path", default=str(REPO_ROOT / "config" / "llm_models.yaml"))

    benchmark = commands.add_parser(
        "benchmark", help="Score Analysis Runs against the Ground Truth"
    )
    _add_common(benchmark)
    benchmark.add_argument("--runs", default="", help="Comma-separated run ids (default: --latest)")
    benchmark.add_argument(
        "--latest",
        action="store_true",
        help=(
            "The newest completed run per method x Rendition x model x temperature x "
            "max_tokens x top_p x reasoning_effort x seed x presence_penalty x top_k x "
            "use_json_schema x settings x Prompt Set Versions of all its Properties"
        ),
    )
    _add_neo4j_uri(benchmark, "Neo4j holding the runs, the Prompt Sets and the Ground Truth")
    benchmark.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "benchmarks"),
        help="Folder for benchmark_<time>.json, .csv and _documents.csv",
    )
    benchmark.add_argument("--json", action="store_true", help="Print the full report as JSON")

    check = commands.add_parser(
        "retrieval-check",
        help="How often retrieval finds what is known to be in the text: Ground Truth values and Verified "
        "quotes. Needs the embedding model, no chat model; writes nothing to Neo4j",
    )
    _add_common(check)
    check.add_argument(
        "--renditions",
        default="pypdf,ocr",
        help="Comma-separated: pypdf, ocr, ocr_figures (default: pypdf,ocr)",
    )
    check.add_argument(
        "--dois",
        default="",
        help="Comma-separated DOIs (default: every Document with a Ground Truth value or quote)",
    )
    _add_chunking_option(check)
    check.add_argument(
        "--option",
        default=None,
        choices=get_args(RetrievalOption),
        help="Try this on top of the Retrieval Method's ranking (default: nothing)",
    )
    check.add_argument("--source", default=str(REPO_ROOT / "data"), help="Folder with the PDFs")
    _add_neo4j_uri(check, "Neo4j to read the Ground Truth, Prompted Findings and Prompt Sets from")
    check.add_argument(
        "--embed-base-url",
        default=None,
        help="Embedding server URL, e.g. http://localhost:8201. "
        "Without it the URL comes from --llm-config-path.",
    )
    check.add_argument("--llm-config-path", default=str(REPO_ROOT / "config" / "llm_models.yaml"))
    check.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "retrieval_checks"),
        help="Folder for retrieval_check_<time>.json",
    )

    pipeline = commands.add_parser(
        "pipeline",
        help="Everything: PDFs -> Markdown -> Chunks -> Analysis Runs -> Benchmark "
        "(each stage reuses what exists)",
    )
    _add_common(pipeline)
    _add_model_options(pipeline, one_method=False)
    _add_storage_options(pipeline)
    _add_chunking_option(pipeline, PROMPTED_IGNORES_IT)
    _add_keyword_search_option(pipeline)
    _add_prompt_versions_option(pipeline)
    pipeline.add_argument("--source", default=str(REPO_ROOT / "data"), help="Folder with the PDFs")
    pipeline.add_argument(
        "--renditions",
        default="ocr",
        help="Comma-separated: pypdf, ocr, ocr_figures (default: ocr)",
    )
    pipeline.add_argument(
        "--methods",
        default="prompted,retrieval",
        help="Comma-separated Analysis Methods (default: prompted,retrieval)",
    )
    pipeline.add_argument(
        "--properties",
        default=",".join(p.value for p in Property),
        help="Comma-separated Properties (default: all)",
    )
    pipeline.add_argument(
        "--dois",
        default="",
        help="Comma-separated DOIs (default: Ground Truth Documents with a PDF)",
    )
    pipeline.add_argument(
        "--ocr-base-url",
        default=None,
        help="OCR server URL, e.g. http://localhost:8200. Without it the URL comes from "
        "--llm-config-path.",
    )
    pipeline.add_argument("--overwrite-extraction", action="store_true")
    pipeline.add_argument("--overwrite-index", action="store_true")
    _add_ask_again_options(pipeline, "--overwrite-findings")
    pipeline.add_argument("--no-benchmark", action="store_true")
    pipeline.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "pipeline"),
        help="Folder for pipeline_<id>.json, the run CSVs and the benchmark CSVs",
    )

    export = commands.add_parser(
        "prompts-export",
        help="Write every Prompt Set Version to a History Zip. Needs only Neo4j",
    )
    _add_prompts_options(export)
    export.add_argument(
        "--force",
        action="store_true",
        help="Replace the file even when it holds versions that the database lacks or has with "
        "a different text, or is not a valid History Zip",
    )

    import_ = commands.add_parser(
        "prompts-import",
        help="Add the Prompt Set Versions of a History Zip that are not stored yet, all or "
        "nothing. Needs only Neo4j",
    )
    _add_prompts_options(import_)

    ground_truth = commands.add_parser(
        "ground-truth-import",
        help="Add the new Documents of a Ground Truth file to the Ground Truth, and name those "
        "stored with other values. Needs only Neo4j",
    )
    ground_truth.add_argument(
        "--file", type=_user_path, required=True, help="The Ground Truth file (.xlsx or .csv)"
    )
    ground_truth.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite Documents stored with other values, instead of keeping these and "
        "naming them",
    )
    _add_neo4j_uri(ground_truth, "Neo4j holding the Ground Truth")
    return parser


def _user_path(value: str) -> Path:
    # PowerShell and make pass a leading ~/ on as it is. ~name is a file name here, not the
    # home folder of another user.
    from_home = value.startswith("~") and value[1:2] in (os.sep, os.altsep)
    return Path(value).expanduser() if from_home else Path(value)


def _add_prompts_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--file",
        type=_user_path,
        default=PROMPTS_ZIP,
        help="The History Zip (default: config/prompts/prompt-sets.zip in the repository)",
    )
    _add_neo4j_uri(parser, "Neo4j holding the Prompt Sets")


def neo4j_storage(args: argparse.Namespace, *, writes: bool = True):
    """Neo4j at --neo4j-uri, with the credentials from the environment or .env. A fresh
    database is seeded from PROMPTS_ZIP, unless the command writes nothing."""
    from workspace import Neo4jStorage

    def connection():
        from dotenv import load_dotenv
        from infra.neo4j import Neo4jConnection

        load_dotenv(REPO_ROOT / ".env", override=False)
        return Neo4jConnection(uri=args.neo4j_uri, apply_schema=writes)

    return Neo4jStorage(connection, prompt_seed_zip=PROMPTS_ZIP if writes else None)


def workspace_from_args(args: argparse.Namespace):
    """The CLI's Workspace: folders and files from the arguments, models from the registry file
    unless a URL is given, Findings and Chunks in Neo4j unless --no-store, Prompt Sets (a fresh
    database is seeded from PROMPTS_ZIP) and the Ground Truth always in Neo4j."""
    from workspace import LlmModels, MemoryStorage, Workspace

    config_path = getattr(args, "llm_config_path", str(REPO_ROOT / "config" / "llm_models.yaml"))

    def registry():
        from infra.llm_registry import LlmRegistryFile

        return LlmRegistryFile(config_path).client_service()

    neo4j = neo4j_storage(args, writes=args.command not in ("documents", "retrieval-check"))
    storage = (
        MemoryStorage(
            prompt_sets=neo4j.prompt_set_repository, ground_truth=neo4j.ground_truth_store
        )
        if getattr(args, "no_store", False)
        else neo4j
    )
    return Workspace(
        source_root=Path(getattr(args, "source", REPO_ROOT / "data")),
        extracted_root=Path(args.extracted_root),
        ground_truth="stored",
        doi_overrides=Path(args.doi_overrides),
        chunk_versions=Path(args.chunk_versions),
        models=LlmModels(
            registry,
            chat_url=getattr(args, "llm_base_url", None),
            embed_url=getattr(args, "embed_base_url", None),
            ocr_url=getattr(args, "ocr_base_url", None),
        ),
        storage=storage,
    )


def _say_without_ground_truth(workspace) -> None:
    if workspace.ground_truth is None:
        print("(no Ground Truth is stored: ground-truth-import adds a file)", file=sys.stderr)


def cmd_documents(args: argparse.Namespace, workspace) -> int:
    from infra.errors import ServiceUnavailable, Unavailable
    from vocabulary import Rendition

    store = workspace.renditions()
    available = {r: store.available(r) for r in Rendition}
    try:
        truth = workspace.ground_truth
        _say_without_ground_truth(workspace)
    # ValueError: no password or a malformed address.
    except (ValueError, ServiceUnavailable, Unavailable) as exc:
        truth = None
        print(f"(the Ground Truth could not be read: {exc})", file=sys.stderr)
    dois = truth.dois() if truth else sorted(set().union(*available.values()))
    widths = {r: max(7, len(r.value) + 2) for r in Rendition}
    header = "doi".ljust(36) + "".join(r.value.ljust(widths[r]) for r in Rendition)
    print(header + ("materials" if truth else ""))
    for doi in dois:
        line = doi.ljust(36) + "".join(
            ("yes" if doi in available[r] else "-").ljust(widths[r]) for r in Rendition
        )
        if truth:
            line += str(len(truth.materials(doi)))
        print(line)
    return 0


def cmd_trial(args: argparse.Namespace, workspace) -> int:
    from analysis import PromptTrialRequest, format_trial
    from vocabulary import AnalysisMethod, Property, Rendition

    try:
        service = workspace.prompt_trial_service(retrieval=args.method == "retrieval")
        _say_without_ground_truth(workspace)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    request = PromptTrialRequest(
        doi=args.doi,
        property=Property(args.property),
        rendition=Rendition(args.rendition),
        method=AnalysisMethod(args.method),
        model=args.model,
        version=args.version,
        chunking=args.chunking,
        keyword_search=args.keyword_search,
    )

    def on_page(outcome) -> None:
        state = "error" if outcome.error else ("reported" if outcome.answer.reported else "-")
        print(f"  page {outcome.page}: {state}", file=sys.stderr, flush=True)

    try:
        result = service.run(request, on_page=on_page)
    except (FileNotFoundError, ValueError, LookupError) as exc:  # LookupError: no such version
        print(exc, file=sys.stderr)
        return 2
    except Exception as exc:  # model server unreachable, no usable answer, ...
        print(f"trial failed: {exc}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2) if args.json else format_trial(result))
    return 0


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def describe_finding_outcome(outcome: dict) -> str:
    """One progress line after `[done/total]`, from a Finding outcome of an Analysis Run."""
    line = f"{outcome['status']:8} {outcome['doi']} {outcome['property']}"
    if outcome.get("reported") is not None:
        line += f" reported={outcome['reported']} verified={outcome['verified']}"
    if outcome.get("duration_s"):
        line += f" ({outcome['duration_s']:.0f}s)"
    if outcome.get("error"):
        line += f"  {outcome['error']}"
    return line


def cmd_run(args: argparse.Namespace, workspace) -> int:
    import analysis
    from analysis import AnalysisRunRequest
    from infra.background_operations import PrintingOperation
    from infra.errors import NotFound
    from vocabulary import AnalysisMethod, Property, Rendition

    try:
        request = AnalysisRunRequest(
            method=AnalysisMethod(args.method),
            rendition=Rendition(args.rendition),
            model=args.model,
            properties=[Property(name) for name in _split(args.properties)],
            dois=_split(args.dois) or None,
            overwrite=args.overwrite,
            ask_again=args.ask_again,
            chunking=args.chunking,
            keyword_search=args.keyword_search,
            prompt_numbers=args.prompt_versions,
        )
        _say_without_ground_truth(workspace)
        launch = analysis.start(request, retrieval=request.method is AnalysisMethod.RETRIEVAL)(
            workspace
        )
    except (ValueError, FileNotFoundError, NotFound) as exc:
        print(exc, file=sys.stderr)
        return 2

    planned = launch.reply["run"]
    print(
        f"run {planned['id']}: {len(planned['dois'])} Documents x "
        f"{len(planned['properties'])} Properties, "
        f"{planned['method']}/{planned['rendition']}, {planned['model']}"
        + (f", {planned['chunk_version']}" if planned["chunk_version"] else "")
        + (", keyword search" if planned["keyword_search"] else "")
        + (f", asking again with seed {planned['seed']}" if args.ask_again else ""),
        flush=True,
    )
    store = workspace.analysis_store()
    try:
        launch.work(PrintingOperation(describe_finding_outcome))
        run = store.get_run(planned["id"])
        findings = store.run_findings(run.id)
    except KeyboardInterrupt:
        print("interrupted: stored Findings are reused by the next run", file=sys.stderr)
        return 130

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run.id}.csv").write_text(analysis.findings_to_csv(run, findings), encoding="utf-8")
    report = analysis.run_payload(run)
    (out / f"{run.id}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{run.state}: {run.message} Findings: {out / (run.id + '.csv')}")
    return 0 if run.state == "completed" and not run.summary()["failed"] else 1


def describe_index_outcome(outcome: dict) -> str:
    """One progress line after `[done/total]`, from an Indexing outcome."""
    line = f"{outcome['status']:7} {outcome['doi']} {outcome['chunk_count']} chunks"
    if outcome["duration_s"]:
        line += f" ({outcome['duration_s']:.1f}s)"
    if outcome.get("error"):
        line += f"  {outcome['error']}"
    return line


def cmd_index(args: argparse.Namespace, workspace) -> int:
    import indexing
    from infra.background_operations import PrintingOperation
    from vocabulary import Rendition

    request = indexing.RenditionIndexRequest(
        rendition=Rendition(args.rendition),
        dois=_split(args.dois) or None,
        overwrite=args.overwrite,
        chunking=args.chunking,
    )
    try:
        launch = indexing.start(request)(workspace)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    summary = launch.work(PrintingOperation(describe_index_outcome))["summary"]
    failed = summary["failed"]
    print(f"Done: {summary['indexed'] + summary['skipped']} indexed or skipped, {failed} failed.")
    return 1 if failed else 0


def cmd_benchmark(args: argparse.Namespace, workspace) -> int:
    from benchmark import documents_to_csv, format_report, rows_to_csv
    from infra.errors import NotFound

    try:
        service = workspace.benchmark_service()
        run_ids = _split(args.runs) or service.latest_run_ids()
        report = service.benchmark(run_ids)
    except (ValueError, NotFound) as exc:  # NotFound: there is no Ground Truth
        print(exc, file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = out / f"benchmark_{stamp}"
    base.with_suffix(".json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    base.with_suffix(".csv").write_text(rows_to_csv(report), encoding="utf-8")
    Path(f"{base}_documents.csv").write_text(documents_to_csv(report), encoding="utf-8")
    print(report.model_dump_json(indent=2) if args.json else format_report(report))
    print()
    print(f"Report: {base.with_suffix('.json')}")
    return 0


def cmd_retrieval_check(args: argparse.Namespace, workspace) -> int:
    from analysis import format_retrieval_check
    from vocabulary import Rendition

    def on_progress(document, done: int, total: int) -> None:
        print(
            f"[{done}/{total}] {document.rendition.value} {document.doi} {document.chunks} chunks",
            file=sys.stderr,
            flush=True,
        )

    try:
        check = workspace.retrieval_check(PROMPTS_ZIP, args.chunking, args.option)
        _say_without_ground_truth(workspace)
        report = check.run(
            [Rendition(name) for name in _split(args.renditions)],
            _split(args.dois) or None,
            on_progress,
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"retrieval_check_{stamp}.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(format_retrieval_check(report))
    print()
    print(f"Report: {path}")
    return 0


def describe_pipeline_event(event: dict) -> str | None:
    """One line for each item, stage and run the pipeline announces."""
    kind = event["kind"]
    if kind == "stage":
        return f"== {event['name']}: {event['state']}. {event['message']}"
    if kind == "run":
        return (
            f"-- run {event['id']}: {event['method']}/{event['rendition']}, "
            f"{event['documents']} Documents x {event['properties']} Properties"
        )
    outcome = event["outcome"]
    line = f"  [{event['done']}/{event['total']}] "
    if kind == "extraction":
        line += f"{outcome['status']:7} {outcome['method']}:{outcome['source']}"
    elif kind == "indexing":
        line += f"{outcome['status']:7} {outcome['doi']} {outcome['chunk_count']} chunks"
    else:  # analysis: one Finding
        line += f"{outcome['status']:8} {outcome['doi']} {outcome['property']}"
    # Under a second there is nothing to show: "(0s)" would come and go with the machine's speed.
    if kind != "indexing" and (seconds := round(outcome.get("duration_s") or 0)):
        line += f" ({seconds}s)"
    return line + (f"  {outcome['error']}" if outcome.get("error") else "")


def cmd_pipeline(args: argparse.Namespace, workspace) -> int:
    import pipeline
    from analysis import findings_to_csv
    from benchmark import documents_to_csv, format_report, rows_to_csv
    from infra.background_operations import PrintingOperation
    from infra.errors import NotFound
    from vocabulary import AnalysisMethod, Property, Rendition

    report = pipeline.new_report()
    try:
        request = pipeline.PipelineRequest(
            renditions=[Rendition(n) for n in _split(args.renditions)],
            methods=[AnalysisMethod(n) for n in _split(args.methods)],
            properties=[Property(n) for n in _split(args.properties)],
            dois=_split(args.dois) or None,
            model=args.model,
            chunking=args.chunking,
            keyword_search=args.keyword_search,
            prompt_numbers=args.prompt_versions,
            overwrite_extraction=args.overwrite_extraction,
            overwrite_index=args.overwrite_index,
            overwrite_findings=args.overwrite_findings,
            ask_again=args.ask_again,
            benchmark=not args.no_benchmark,
        )
        _say_without_ground_truth(workspace)
        launch = pipeline.start(
            request, retrieval=AnalysisMethod.RETRIEVAL in request.methods, report=report
        )(workspace)
    except (ValueError, FileNotFoundError, NotFound) as exc:
        print(exc, file=sys.stderr)
        return 2
    store = workspace.analysis_store()

    def say(line: str) -> None:
        print(line, flush=True)

    if args.ask_again:
        say(f"Asking again with seed {launch.reply['seed']}.")
    try:
        launch.work(PrintingOperation(str, describe_event=describe_pipeline_event))
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for run_id in report.run_ids:
            run = store.get_run(run_id)
            if run is not None:
                (out / f"run_{run_id}.csv").write_text(
                    findings_to_csv(run, store.run_findings(run_id)), encoding="utf-8"
                )
    except KeyboardInterrupt:
        print("interrupted: the next pipeline run reuses all finished work", file=sys.stderr)
        return 130

    base = out / f"pipeline_{report.id}"
    base.with_suffix(".json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if report.benchmark is not None:
        Path(f"{base}_benchmark.csv").write_text(rows_to_csv(report.benchmark), encoding="utf-8")
        Path(f"{base}_documents.csv").write_text(
            documents_to_csv(report.benchmark), encoding="utf-8"
        )
        say("")
        say(format_report(report.benchmark))
    if report.missing_pdfs:
        say(f"\nNo PDF for: {', '.join(report.missing_pdfs)}")
    say(f"\npipeline {report.id}: {report.state}. Report: {base.with_suffix('.json')}")
    return {"completed": 0, "cancelled": 130}.get(report.state, 1)


def _print_problems(title: str, problems: list[str]) -> None:
    print("\n".join([title, *(f"  {problem}" for problem in problems)]), file=sys.stderr)


def cmd_prompts_export(args: argparse.Namespace, repository) -> int:
    from analysis import ExportRefused, NothingToExport, export_history
    from vocabulary import Property

    try:
        versions = export_history(repository, args.file, force=args.force)
    except NothingToExport as exc:
        print(f"Nothing was exported: {exc}", file=sys.stderr)
        return 1
    except ExportRefused as exc:
        _print_problems(f"Nothing was exported, {args.file} was left as it is:", exc.problems)
        ways = ["export to another path (--file)", "replace the file with --force"]
        if exc.importable:
            ways.insert(0, "import the file first (prompts-import)")
        print(f"You can {', '.join(ways[:-1])} or {ways[-1]}.", file=sys.stderr)
        return 1
    print(f"Exported to {args.file}:")
    for prop in Property:
        numbers = [version.number for version in versions if version.property is prop]
        print(f"  {prop.value}: {_number_range(numbers)}")
    return 0


def _number_range(numbers: list[int]) -> str:
    """Version numbers without gaps, lowest first, in words."""
    if not numbers:
        return "no versions"
    if len(numbers) == 1:
        return f"v{numbers[0]}"
    return f"v{numbers[0]} to v{numbers[-1]}"


def cmd_prompts_import(args: argparse.Namespace, repository) -> int:
    from analysis import HistoryZipInvalid, ImportConflict, read_history_file
    from infra.errors import TooLarge

    title = f"Nothing was imported, {args.file} is not a valid History Zip:"
    try:
        versions = read_history_file(args.file)
    except FileNotFoundError:
        print(f"Nothing was imported: there is no file {args.file}", file=sys.stderr)
        return 2
    except HistoryZipInvalid as exc:
        _print_problems(title, exc.problems)
        return 2
    except (ValueError, TooLarge) as exc:
        _print_problems(title, [str(exc)])
        return 2
    try:
        results = repository.import_versions(versions)
    except ImportConflict as exc:
        _print_problems(f"Nothing was imported from {args.file}:", exc.problems)
        return 1
    print(f"Imported from {args.file}:")
    for result in results:
        added = ", ".join(f"v{number}" for number in result.added) or "nothing"
        print(
            f"  {result.property.value}: added {added}, skipped {result.skipped}, "
            f"latest v{result.latest}"
        )
    return 0


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" + ("" if number == 1 else "s")


def cmd_ground_truth_import(args: argparse.Namespace, store) -> int:
    from ground_truth import MAX_UPLOAD_BYTES, read_ground_truth_file

    try:
        with args.file.open("rb") as file:
            data = file.read(MAX_UPLOAD_BYTES + 1)
        content = read_ground_truth_file(args.file.name, data)
    except FileNotFoundError:
        print(f"Nothing was imported: there is no file {args.file}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as exc:
        print(f"Nothing was imported: {exc}", file=sys.stderr)
        return 2
    if not content.ground_truth.documents:
        print(
            f"Nothing was imported: {args.file.name} holds no Documents (no row has a DOI)",
            file=sys.stderr,
        )
        return 2
    result = store.import_file(content, replace=args.replace)
    print(
        f"Imported from {args.file}: {_count(len(result.added), 'Document')} added, "
        f"{len(result.skipped)} skipped, {len(result.replaced)} replaced"
    )
    if result.orphan_rows:
        rows = ", ".join(map(str, result.orphan_rows))
        print(f"Rows above the first DOI were left out: {rows}", file=sys.stderr)
    if cells := result.unparsed_cell_count:
        are = "is not a number" if cells == 1 else "are not numbers"
        print(
            f"{_count(cells, 'cell')} {are}: reported, but without a value to compare",
            file=sys.stderr,
        )
    if not result.conflicts:
        return 0
    _print_problems(
        f"{_count(len(result.conflicts), 'Document')} not imported, because other values are "
        "stored. These stay, unless you import the file with --replace:",
        [f"{c.doi}: from {c.source_file}, imported {c.imported_at}" for c in result.conflicts],
    )
    return 1


def _run_on_store(command, args: argparse.Namespace, open_store) -> int:
    """Run a command that needs only one store of Neo4j: no Workspace and no tracing."""
    from infra.errors import NotConfigured, ServiceUnavailable, TooLarge, Unavailable

    store = None
    try:
        store = open_store(neo4j_storage(args))
        return command(args, store)
    except NotConfigured as exc:  # no Neo4j password
        print(exc, file=sys.stderr)
        return 2
    # ValueError: what is stored, a Prompt Set's text for one, is no longer valid.
    except (ServiceUnavailable, Unavailable, TooLarge, ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        close = getattr(store, "close", None)
        if close:
            close()


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):  # not one that a caller put in its place
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    store_commands = {
        "prompts-export": (cmd_prompts_export, lambda storage: storage.prompt_set_repository()),
        "prompts-import": (cmd_prompts_import, lambda storage: storage.prompt_set_repository()),
        "ground-truth-import": (
            cmd_ground_truth_import,
            lambda storage: storage.ground_truth_store(),
        ),
    }
    if args.command in store_commands:
        command, open_store = store_commands[args.command]
        return _run_on_store(command, args, open_store)
    commands = {
        "documents": cmd_documents,
        "trial": cmd_trial,
        "run": cmd_run,
        "index": cmd_index,
        "benchmark": cmd_benchmark,
        "pipeline": cmd_pipeline,
        "retrieval-check": cmd_retrieval_check,
    }
    from infra.errors import ServiceUnavailable, Unavailable
    from infra.tracing import load_tracing_env, tracing_active

    load_tracing_env(REPO_ROOT / ".env")
    try:
        with tracing_active(), workspace_from_args(args) as workspace:
            return commands[args.command](args, workspace)
    except (ServiceUnavailable, Unavailable) as exc:  # Neo4j or a model server
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
