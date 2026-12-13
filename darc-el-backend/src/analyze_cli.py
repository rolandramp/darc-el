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
    python src/analyze_cli.py pipeline --renditions ocr,pypdf --ocr-base-url http://localhost:8200 \\
        --llm-base-url http://localhost:1235 --embed-base-url http://localhost:8201
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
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
        default=str(REPO_ROOT / "data" / "ground_truth" / "ground_truth.xlsx"),
        help="Ground Truth spreadsheet (optional: missing = no comparison)",
    )
    parser.add_argument(
        "--doi-overrides",
        default=str(REPO_ROOT / "config" / "doi_overrides.yaml"),
        help="File stem -> DOI overrides",
    )


def _add_model_options(parser: argparse.ArgumentParser, one_method: bool = True) -> None:
    from vocabulary import AnalysisMethod, Rendition

    if one_method:
        parser.add_argument("--rendition", default="ocr", choices=[r.value for r in Rendition])
        parser.add_argument(
            "--method", default="prompted", choices=[m.value for m in AnalysisMethod]
        )
    parser.add_argument("--model", default=None, help="Chat model; default = registry default")
    parser.add_argument("--prompts-dir", default=str(REPO_ROOT / "config" / "prompts"))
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
    parser.add_argument(
        "--no-json-schema",
        action="store_true",
        help="Don't send response_format (for providers that reject JSON schemas)",
    )


def _add_storage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j for Findings and Chunks (user/password from NEO4J_USER/NEO4J_PASS or .env)",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Keep everything in memory (no Neo4j): nothing is reused later, and the "
        "retrieval method indexes the Documents it needs on the fly",
    )
    parser.add_argument(
        "--embed-base-url",
        default=None,
        help="Embedding server URL for the retrieval method, e.g. http://localhost:8201. "
        "Without it the URL comes from --llm-config-path.",
    )


def build_parser() -> argparse.ArgumentParser:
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
    _add_model_options(trial)
    _add_storage_options(trial)
    trial.add_argument("--json", action="store_true", help="Print the full result as JSON")

    run = commands.add_parser(
        "run", help="Analysis Run: Documents x Properties, stored in Neo4j, exported as CSV"
    )
    _add_common(run)
    _add_model_options(run)
    _add_storage_options(run)
    run.add_argument(
        "--properties",
        default=",".join(p.value for p in Property),
        help="Comma-separated Properties (default: all)",
    )
    run.add_argument(
        "--dois", default="", help="Comma-separated DOIs (default: every Ground Truth Document)"
    )
    run.add_argument(
        "--overwrite", action="store_true", help="Ask again even when a Finding is stored"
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
        help="The newest completed run per method x Rendition x model",
    )
    benchmark.add_argument("--prompts-dir", default=str(REPO_ROOT / "config" / "prompts"))
    benchmark.add_argument(
        "--neo4j-uri",
        default="bolt://localhost:7687",
        help="Neo4j holding the runs (user/password from NEO4J_USER/NEO4J_PASS or .env)",
    )
    benchmark.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "benchmarks"),
        help="Folder for benchmark_<time>.json, .csv and _documents.csv",
    )
    benchmark.add_argument("--json", action="store_true", help="Print the full report as JSON")

    pipeline = commands.add_parser(
        "pipeline",
        help="Everything: PDFs -> Markdown -> Chunks -> Analysis Runs -> Benchmark "
        "(each stage reuses what exists)",
    )
    _add_common(pipeline)
    _add_model_options(pipeline, one_method=False)
    _add_storage_options(pipeline)
    pipeline.add_argument("--source", default=str(REPO_ROOT / "data"), help="Folder with the PDFs")
    pipeline.add_argument(
        "--renditions", default="ocr", help="Comma-separated: pypdf, ocr (default: ocr)"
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
    pipeline.add_argument("--overwrite-findings", action="store_true")
    pipeline.add_argument("--no-benchmark", action="store_true")
    pipeline.add_argument(
        "--out",
        default=str(REPO_ROOT / "extracted" / "pipeline"),
        help="Folder for pipeline_<id>.json, the run CSVs and the benchmark CSVs",
    )
    return parser


def workspace_from_args(args: argparse.Namespace):
    """The CLI's Workspace: folders and files from the arguments, models from the registry file
    unless a URL is given, Findings and Chunks in Neo4j unless --no-store."""
    from workspace import LlmModels, MemoryStorage, Neo4jStorage, Workspace

    ground_truth = Path(args.ground_truth)
    if args.command != "index" and not ground_truth.exists():
        print(f"(no Ground Truth at {ground_truth}: results are not compared)", file=sys.stderr)
    config_path = getattr(args, "llm_config_path", str(REPO_ROOT / "config" / "llm_models.yaml"))

    def registry():
        from infra.llm import OpenAIClientService

        from main import load_llm_registry_config

        return OpenAIClientService(registry_config=load_llm_registry_config(config_path))

    def neo4j(doi_overrides: dict[str, str]):
        from dotenv import load_dotenv
        from infra.neo4j import Neo4jConnection

        load_dotenv(REPO_ROOT / ".env", override=False)
        return Neo4jConnection(uri=args.neo4j_uri, doi_overrides=doi_overrides)

    return Workspace(
        source_root=Path(getattr(args, "source", REPO_ROOT / "data")),
        extracted_root=Path(args.extracted_root),
        prompts_dir=Path(getattr(args, "prompts_dir", REPO_ROOT / "config" / "prompts")),
        ground_truth=ground_truth,
        doi_overrides=Path(args.doi_overrides),
        models=LlmModels(
            registry,
            chat_url=getattr(args, "llm_base_url", None),
            embed_url=getattr(args, "embed_base_url", None),
            ocr_url=getattr(args, "ocr_base_url", None),
            use_json_schema=not getattr(args, "no_json_schema", False),
        ),
        storage=MemoryStorage() if getattr(args, "no_store", False) else Neo4jStorage(neo4j),
    )


def cmd_documents(args: argparse.Namespace, workspace) -> int:
    from vocabulary import Rendition

    store = workspace.renditions()
    available = {r: store.available(r) for r in Rendition}
    truth = workspace.ground_truth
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


def cmd_trial(args: argparse.Namespace, workspace) -> int:
    from service.prompt_trial_service import PromptTrialRequest, format_trial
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


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def cmd_run(args: argparse.Namespace, workspace) -> int:
    from core.property_analysis import AnalysisRunRequest
    from service.finding_export import findings_to_csv
    from vocabulary import AnalysisMethod, Property, Rendition

    try:
        request = AnalysisRunRequest(
            method=AnalysisMethod(args.method),
            rendition=Rendition(args.rendition),
            model=args.model,
            properties=[Property(name) for name in _split(args.properties)],
            dois=_split(args.dois) or None,
            overwrite=args.overwrite,
        )
        service = workspace.analysis_run_service(
            retrieval=request.method is AnalysisMethod.RETRIEVAL
        )
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    store = service.store
    try:
        run, prompt_sets, asker = service.plan(request)
    except (ValueError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 2

    print(
        f"run {run.id}: {len(run.dois)} Documents x {len(run.properties)} Properties, "
        f"{run.method.value}/{run.rendition.value}, {run.model}",
        flush=True,
    )

    def on_progress(current, outcome) -> None:
        line = (
            f"[{len(current.outcomes)}/{current.total}] {outcome.status:8} "
            f"{outcome.doi} {outcome.property.value}"
        )
        if outcome.reported is not None:
            line += f" reported={outcome.reported} verified={outcome.verified}"
        if outcome.duration_s:
            line += f" ({outcome.duration_s:.0f}s)"
        if outcome.error:
            line += f"  {outcome.error}"
        print(line, flush=True)

    try:
        run = service.execute(
            run, prompt_sets, asker, overwrite=request.overwrite, on_progress=on_progress
        )
        findings = store.run_findings(run.id)
    except KeyboardInterrupt:
        print("interrupted: stored Findings are reused by the next run", file=sys.stderr)
        return 130

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{run.id}.csv").write_text(findings_to_csv(run, findings), encoding="utf-8")
    report = run.model_dump(mode="json") | {"summary": run.summary()}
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
    from service.benchmark_service import documents_to_csv, format_report, rows_to_csv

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


def cmd_pipeline(args: argparse.Namespace, workspace) -> int:
    from service.benchmark_service import documents_to_csv, format_report, rows_to_csv
    from service.finding_export import findings_to_csv
    from service.pipeline_service import PipelineEvents, PipelineRequest
    from vocabulary import AnalysisMethod, Property, Rendition

    try:
        request = PipelineRequest(
            renditions=[Rendition(n) for n in _split(args.renditions)],
            methods=[AnalysisMethod(n) for n in _split(args.methods)],
            properties=[Property(n) for n in _split(args.properties)],
            dois=_split(args.dois) or None,
            model=args.model,
            overwrite_extraction=args.overwrite_extraction,
            overwrite_index=args.overwrite_index,
            overwrite_findings=args.overwrite_findings,
            benchmark=not args.no_benchmark,
        )
        service = workspace.pipeline_service(retrieval=AnalysisMethod.RETRIEVAL in request.methods)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    store = service.run_service.store

    def say(line: str) -> None:
        print(line, flush=True)

    def on_extraction(outcome, done: int, total: int) -> None:
        line = f"  [{done}/{total}] {outcome.status:7} {outcome.method.value}:{outcome.source}"
        if outcome.duration_s:
            line += f" ({outcome.duration_s:.0f}s)"
        say(line + (f"  {outcome.error}" if outcome.error else ""))

    def on_index(outcome, done: int, total: int) -> None:
        line = f"  [{done}/{total}] {outcome.status:7} {outcome.doi} {outcome.chunk_count} chunks"
        say(line + (f"  {outcome.error}" if outcome.error else ""))

    def on_finding(current, outcome) -> None:
        line = (
            f"  [{len(current.outcomes)}/{current.total}] {outcome.status:8} "
            f"{outcome.doi} {outcome.property.value}"
        )
        if outcome.duration_s:
            line += f" ({outcome.duration_s:.0f}s)"
        say(line + (f"  {outcome.error}" if outcome.error else ""))

    events = PipelineEvents(
        on_stage=lambda stage: say(f"== {stage.name}: {stage.state}. {stage.message}"),
        on_extraction=on_extraction,
        on_index=on_index,
        on_run_start=lambda run: say(
            f"-- run {run.id}: {run.method.value}/{run.rendition.value}, "
            f"{len(run.dois)} Documents x {len(run.properties)} Properties"
        ),
        on_finding=on_finding,
    )
    try:
        report = service.run(request, events)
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
    }
    with workspace_from_args(args) as workspace:
        return commands[args.command](args, workspace)


if __name__ == "__main__":
    sys.exit(main())
