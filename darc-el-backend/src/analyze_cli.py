"""Property Analysis from the command line, without the API.

Examples (from darc-el-backend/, with the gpu compose profile up):
    python src/analyze_cli.py documents
    python src/analyze_cli.py trial --doi 10.1039/D3MH02090H --property overpotential \\
        --rendition ocr --llm-base-url http://localhost:1235
    python src/analyze_cli.py run --rendition ocr --llm-base-url http://localhost:1235
    python src/analyze_cli.py index --rendition ocr --embed-base-url http://localhost:8201
    python src/analyze_cli.py run --method retrieval --rendition ocr \\
        --llm-base-url http://localhost:1235 --embed-base-url http://localhost:8201
    python src/analyze_cli.py benchmark --latest
    python src/analyze_cli.py retrieval-check --embed-base-url http://localhost:8201
    python src/analyze_cli.py retrieval-check --chunking window-1200-150 \\
        --embed-base-url http://localhost:8201
    python src/analyze_cli.py pipeline --renditions ocr,pypdf --ocr-base-url http://localhost:8200 \\
        --llm-base-url http://localhost:1235 --embed-base-url http://localhost:8201
    python src/analyze_cli.py migrate-traces
    python src/analyze_cli.py migrate-ocr-renditions
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

PACKAGE_ROOT = Path(__file__).resolve().parent / "darc-el"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPT_SEED_DIR = REPO_ROOT / "config" / "prompts"


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--extracted-root",
        default=str(REPO_ROOT / "extracted"),
        help="Text Extraction output folder: <root>/pypdf, <root>/ocr/plain and <root>/ocr/figures",
    )
    parser.add_argument(
        "--ground-truth",
        default=str(REPO_ROOT / "data" / "ground_truth" / "ground_truth.xlsx"),
        help="Ground Truth spreadsheet (optional: missing = no comparison)",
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


def _add_storage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j for Findings, Chunks and Prompt Sets "
        "(user/password from NEO4J_USER/NEO4J_PASS or .env)",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Keep Findings and Chunks in memory: nothing is reused later, and the "
        "retrieval method indexes the Documents it needs on the fly. Prompt Sets are "
        "still read from Neo4j",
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
    run.add_argument(
        "--properties",
        default=",".join(p.value for p in Property),
        help="Comma-separated Properties (default: all)",
    )
    run.add_argument(
        "--dois", default="", help="Comma-separated DOIs (default: every Ground Truth Document)"
    )
    run.add_argument(
        "--overwrite",
        action="store_true",
        help="Ask again even when a Finding is stored; the new answer replaces it, also in older runs",
    )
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
            "use_json_schema"
        ),
    )
    benchmark.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j holding the runs and Prompt Sets "
        "(user/password from NEO4J_USER/NEO4J_PASS or .env)",
    )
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
    check.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j to read Prompted Findings and Prompt Sets from "
        "(user/password from NEO4J_USER/NEO4J_PASS or .env); without it, only the Ground "
        "Truth is looked for",
    )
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

    migrate = commands.add_parser(
        "migrate-traces",
        help="One-off: record which stored Analysis Runs were traced in Langfuse and link "
        "their Findings to the Traces that produced them",
    )
    _add_common(migrate)
    migrate.add_argument(
        "--recheck",
        action="store_true",
        help="Also check the runs already marked untraced (their Traces may have arrived late)",
    )
    migrate.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j holding the runs (user/password from NEO4J_USER/NEO4J_PASS or .env)",
    )

    migrate_ocr = commands.add_parser(
        "migrate-ocr-renditions",
        help="One-off: split the OCR texts directly in <root>/ocr into <root>/ocr/plain and, where "
        "figures were read, <root>/ocr/figures. Only a report without --apply",
    )
    _add_common(migrate_ocr)
    migrate_ocr.add_argument(
        "--apply",
        action="store_true",
        help="Write the files. The originals are kept in <root>/ocr/before-migration",
    )
    migrate_ocr.add_argument(
        "--compare-with",
        default=None,
        help="Folder with OCR texts from before their figures were read: stop when a text without "
        "Figure Values differs from the file of the same name there",
    )
    migrate_ocr.add_argument(
        "--backend-url",
        default="http://localhost:8000",
        help="Backend to ask whether a Background Operation is running "
        "(default: http://localhost:8000)",
    )
    migrate_ocr.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j holding the Chunk Sets, which is only read (user/password from "
        "NEO4J_USER/NEO4J_PASS or .env)",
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
    pipeline.add_argument(
        "--overwrite-findings",
        action="store_true",
        help="Ask again even when a Finding is stored; the new answer replaces it, also in older runs",
    )
    pipeline.add_argument("--no-benchmark", action="store_true")
    pipeline.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "pipeline"),
        help="Folder for pipeline_<id>.json, the run CSVs and the benchmark CSVs",
    )
    return parser


def workspace_from_args(args: argparse.Namespace):
    """The CLI's Workspace: folders and files from the arguments, models from the registry file
    unless a URL is given, Findings and Chunks in Neo4j unless --no-store, Prompt Sets always
    in Neo4j (a fresh database is seeded from config/prompts)."""
    from workspace import LlmModels, MemoryStorage, Neo4jStorage, Workspace

    ground_truth = Path(args.ground_truth)
    without_ground_truth = ("index", "migrate-traces", "migrate-ocr-renditions")
    if args.command not in without_ground_truth and not ground_truth.exists():
        print(f"(no Ground Truth at {ground_truth}: results are not compared)", file=sys.stderr)
    writes = args.command not in ("retrieval-check", "migrate-ocr-renditions")
    config_path = getattr(args, "llm_config_path", str(REPO_ROOT / "config" / "llm_models.yaml"))

    def registry():
        from infra.llm_registry import LlmRegistryFile

        return LlmRegistryFile(config_path).client_service()

    def neo4j(doi_overrides: dict[str, str]):
        from dotenv import load_dotenv
        from infra.neo4j import Neo4jConnection

        load_dotenv(REPO_ROOT / ".env", override=False)
        return Neo4jConnection(uri=args.neo4j_uri, doi_overrides=doi_overrides, apply_schema=writes)

    neo4j_storage = Neo4jStorage(neo4j, prompt_seed_dir=PROMPT_SEED_DIR if writes else None)
    storage = (
        MemoryStorage(prompt_sets=neo4j_storage.prompt_set_repository)
        if getattr(args, "no_store", False)
        else neo4j_storage
    )
    return Workspace(
        source_root=Path(getattr(args, "source", REPO_ROOT / "data")),
        extracted_root=Path(args.extracted_root),
        ground_truth=ground_truth,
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


def cmd_documents(args: argparse.Namespace, workspace) -> int:
    from vocabulary import Rendition

    store = workspace.renditions()
    available = {r: store.available(r) for r in Rendition}
    truth = workspace.ground_truth
    dois = truth.dois() if truth else sorted(set().union(*available.values()))
    widths = {r: max(7, len(r.value) + 2) for r in Rendition}
    header = "doi".ljust(36) + "".join(r.value.ljust(widths[r]) for r in Rendition)
    print(header + ("materials" if truth else ""))
    for doi in dois:
        line = doi.ljust(36) + "".join(
            ("yes" if doi in available[r] else "-").ljust(widths[r]) for r in Rendition
        )
        if truth:
            line += str(len(truth.papers[doi]))
        print(line)
    return 0


def cmd_trial(args: argparse.Namespace, workspace) -> int:
    from analysis import PromptTrialRequest, format_trial
    from vocabulary import AnalysisMethod, Property, Rendition

    try:
        service = workspace.prompt_trial_service(retrieval=args.method == "retrieval")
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
    from vocabulary import AnalysisMethod, Property, Rendition

    try:
        request = AnalysisRunRequest(
            method=AnalysisMethod(args.method),
            rendition=Rendition(args.rendition),
            model=args.model,
            properties=[Property(name) for name in _split(args.properties)],
            dois=_split(args.dois) or None,
            overwrite=args.overwrite,
            chunking=args.chunking,
            keyword_search=args.keyword_search,
        )
        launch = analysis.start(request, retrieval=request.method is AnalysisMethod.RETRIEVAL)(
            workspace
        )
    except (ValueError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 2

    planned = launch.reply["run"]
    print(
        f"run {planned['id']}: {len(planned['dois'])} Documents x "
        f"{len(planned['properties'])} Properties, "
        f"{planned['method']}/{planned['rendition']}, {planned['model']}"
        + (f", {planned['chunk_version']}" if planned["chunk_version"] else "")
        + (", keyword search" if planned["keyword_search"] else ""),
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

    if workspace.ground_truth is None:
        return 2
    try:
        service = workspace.benchmark_service()
        run_ids = _split(args.runs) or service.latest_run_ids()
        report = service.benchmark(run_ids)
    except ValueError as exc:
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
    from infra.errors import Unavailable
    from vocabulary import Rendition

    def on_progress(document, done: int, total: int) -> None:
        print(
            f"[{done}/{total}] {document.rendition.value} {document.doi} {document.chunks} chunks",
            file=sys.stderr,
            flush=True,
        )

    try:
        report = workspace.retrieval_check(PROMPT_SEED_DIR, args.chunking, args.option).run(
            [Rendition(name) for name in _split(args.renditions)],
            _split(args.dois) or None,
            on_progress,
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    except Unavailable as exc:
        print(exc, file=sys.stderr)
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"retrieval_check_{stamp}.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(format_retrieval_check(report))
    print()
    print(f"Report: {path}")
    return 0


def cmd_migrate_traces(args: argparse.Namespace, workspace) -> int:
    from analysis import migrate_traces
    from infra import tracing

    try:
        summary = migrate_traces(workspace.analysis_store(), tracing, recheck=args.recheck)
    except tracing.TracingUnavailable as exc:
        print(f"{exc}: nothing was changed", file=sys.stderr)
        return 1
    print(
        f"{summary.checked} Analysis Runs checked: {summary.traced} traced, "
        f"{summary.untraced} untraced; {summary.findings_linked} Findings linked"
    )
    return 0


# Where the backend reports each kind of Background Operation.
_STATUS_ROUTES = {
    "extraction": "/extract/status",
    "figures": "/extract/figures/status",
    "indexing": "/renditions/index/status",
    "pipeline": "/pipeline/status",
    "analysis": "/analysis/status",
}


def _backend(url: str):
    import httpx

    return httpx.Client(base_url=url, timeout=5)


def _running_operation(url: str) -> str | None:
    """The Background Operation the backend is running, if any. A backend that can't be asked is
    reported and counts as none."""
    import httpx
    from infra.background_operations import KINDS

    failure: Exception | None = None
    with _backend(url) as client:
        for kind, route in _STATUS_ROUTES.items():
            try:
                status = client.get(route).raise_for_status().json()
            except (httpx.HTTPError, ValueError) as exc:
                failure = failure or exc
                continue
            if status.get("state") == "running":
                return KINDS[kind].running_name
    if failure:
        print(
            f"The backend at {url} could not be asked ({failure}): make sure that no Background "
            "Operation is running"
        )
    return None


def cmd_migrate_ocr_renditions(args: argparse.Namespace, workspace) -> int:
    from corpus import plan_ocr_migration, unmigrated_ocr
    from infra.errors import Conflict, NotConfigured, ServiceUnavailable, Unavailable
    from neo4j.exceptions import DriverError, Neo4jError
    from vocabulary import Rendition

    def refuse(reason: str) -> int:
        print(f"{reason}: nothing was written", file=sys.stderr)
        return 1

    backup = Path(args.compare_with) if args.compare_with else None
    for folder in (workspace.extracted_root, backup):
        if folder is not None and not folder.is_dir():
            return refuse(f"No folder {folder}")
    if unmigrated_ocr(workspace.extracted_root) is None:
        print(f"Nothing to migrate in {workspace.extracted_root}")
        return 0
    if running := _running_operation(args.backend_url):
        return refuse(f"{running} is running")
    try:
        index_states = workspace.chunk_store().index_states()
        runs = workspace.analysis_store().list_runs()
    except (NotConfigured, ServiceUnavailable, Unavailable, DriverError, Neo4jError) as exc:
        return refuse(f"Neo4j can't be read ({exc})")

    plan = plan_ocr_migration(workspace.renditions(), index_states, backup)
    total = len(plan.files)
    print(
        f"{total} files: {plan.figures_count} to split into ocr/plain and ocr/figures, "
        f"{total - plan.figures_count} without figures read to move to ocr/plain"
    )
    print(f"{total - len(plan.not_checked)} files compared with the text of their Chunk Sets")
    with_values = [
        f"{run.id} ({run.figure_documents} Documents)"
        for run in runs
        if run.rendition is Rendition.OCR and run.figure_documents
    ]
    for title, items in (
        ("Not checked, no Chunk Set says which text it was cut from", plan.not_checked),
        ("Chunk Sets already Stale, moved as it is", plan.stale),
        (f"Not in {backup}", plan.not_in_backup),
        ("Analysis Runs on ocr that used Figure Values; they stay runs on ocr", with_values),
        ("Problems", plan.problems),
    ):
        if items:
            print(f"{title}:")
            for item in items:
                print(f"  {item}")
    if plan.problems:
        return refuse(f"{len(plan.problems)} problems")
    if not args.apply:
        print("Dry run, nothing was written. Run it again with --apply to migrate the files.")
        return 0
    try:
        plan.apply()
    except Conflict as exc:
        print(f"Stopped: {exc}. The files after it are not migrated yet.", file=sys.stderr)
        return 1
    print(f"{total} files migrated. The originals are in ocr/before-migration")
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
            overwrite_extraction=args.overwrite_extraction,
            overwrite_index=args.overwrite_index,
            overwrite_findings=args.overwrite_findings,
            benchmark=not args.no_benchmark,
        )
        launch = pipeline.start(
            request, retrieval=AnalysisMethod.RETRIEVAL in request.methods, report=report
        )(workspace)
    except (ValueError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 2
    store = workspace.analysis_store()

    def say(line: str) -> None:
        print(line, flush=True)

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


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    commands = {
        "documents": cmd_documents,
        "trial": cmd_trial,
        "run": cmd_run,
        "index": cmd_index,
        "benchmark": cmd_benchmark,
        "pipeline": cmd_pipeline,
        "retrieval-check": cmd_retrieval_check,
        "migrate-traces": cmd_migrate_traces,
        "migrate-ocr-renditions": cmd_migrate_ocr_renditions,
    }
    from infra.tracing import load_tracing_env, tracing_active

    load_tracing_env(REPO_ROOT / ".env")
    with tracing_active(), workspace_from_args(args) as workspace:
        return commands[args.command](args, workspace)


if __name__ == "__main__":
    sys.exit(main())
