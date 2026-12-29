import csv
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analysis import (
    RECORDED_PARAMETERS,
    AnalysisRun,
    Evidence,
    FindingOutcome,
    InMemoryAnalysisStore,
    ParameterOverrides,
    PropertyValue,
    Statement,
    StoredFinding,
    findings_to_csv,
    node_to_run,
    run_to_node,
)
from benchmark import (
    BenchmarkService,
    NoGroundTruthInScope,
    documents_to_csv,
    format_report,
    rows_to_csv,
    value_matches,
)
from fastapi.testclient import TestClient
from ground_truth import (
    DocumentGroundTruth,
    GroundTruth,
    MaterialRow,
    parse_ground_truth_rows,
)
from infra.llm import ChatParameters
from vocabulary import AnalysisMethod, Property, Quantity, Rendition
from workspace import MemoryStorage, Workspace

import analyze_cli
import main
from tests.fakes import (
    CHUNK_VERSIONS,
    FakeModels,
    InMemoryPromptSetRepository,
    cli_workspace,
    config_prompt_sets,
    prompts_with_few_shot,
)
from tests.paths import REPO_ROOT

A, B, C, X = "10.1000/a", "10.1000/b", "10.1000/c", "10.1000/example"

GROUND_TRUTH = parse_ground_truth_rows(
    [
        ("doi", "Material", "Overpotential (mV)", "Stability test (h)", "Economic Viability"),
        (A, "A1", 300, 100, None),
        (None, "A2", 300, None, None),  # duplicate value: counted once
        (None, "A3", 250, None, None),
        (B, "B1", None, None, None),  # B reports nothing
        (C, "C1", 400, None, "cheap"),
        (X, "X1", 1, None, None),  # few-shot source: excluded
    ]
)


def value(number, quantity=Quantity.OVERPOTENTIAL_MV, unit="mV", verified=True, normalized=True):
    return PropertyValue(
        quantity=quantity,
        value=number,
        unit=unit,
        normalized_value=number if normalized else None,
        evidence=Evidence(quote=str(number), page=1, verified=verified),
    )


def finding(run, doi, prop, reported, values=(), statement=None):
    return StoredFinding(
        doi=doi,
        property=prop,
        reported=reported,
        values=list(values),
        statement=statement,
        key=f"{run}-{doi}-{prop.value}",
        method=AnalysisMethod.PROMPTED,
        rendition=Rendition.OCR,
        model="m",
        prompt_version="v1",
    )


def make_run(
    run_id,
    started_at,
    method=AnalysisMethod.PROMPTED,
    state="completed",
    temperature=0.0,
    max_tokens=2048,
    top_p=None,
    reasoning_effort=None,
    seed=None,
    presence_penalty=None,
    top_k=None,
    use_json_schema=True,
    settings="",
    figure_dois=(),
    rendition=Rendition.OCR,
    prompt_versions=None,
    prompt_numbers=None,
):
    return AnalysisRun(
        id=run_id,
        method=method,
        rendition=rendition,
        model="m",
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        seed=seed,
        presence_penalty=presence_penalty,
        top_k=top_k,
        use_json_schema=use_json_schema,
        settings=settings,
        outcomes=[
            FindingOutcome(doi=d, property=p, status="reused", figure_values=True)
            for d in figure_dois
            for p in (Property.OVERPOTENTIAL, Property.STABILITY)
        ],
        properties=[
            Property.OVERPOTENTIAL,
            Property.ECONOMIC_VIABILITY,
            Property.ACTIVATION_ENERGY,
        ],
        prompt_versions=prompt_versions or {p: "v1" for p in Property},
        prompt_numbers=prompt_numbers or {},
        dois=[A, B, C, X, "10.1000/not-in-ground-truth"],
        started_at=started_at,
        state=state,
    )


def populated_store():
    store = InMemoryAnalysisStore()
    run = make_run("r1", "2026-12-08T10:00:00")
    store.save_run(run)
    findings = [
        # A: reported; 300 matches (twice in found, once in expected), 310 within 5 %,
        # 999 wrong, one unscorable; expected 300 and 250 -> recall 1/2.
        finding(
            "r1",
            A,
            Property.OVERPOTENTIAL,
            True,
            [value(300), value(310, verified=False), value(999), value(5, normalized=False)],
        ),
        finding("r1", B, Property.OVERPOTENTIAL, True, [value(120)]),  # false positive
        # C: Overpotential missing (failed in the run)
        finding("r1", X, Property.OVERPOTENTIAL, True, [value(1)]),  # excluded
        finding("r1", A, Property.ECONOMIC_VIABILITY, False),
        finding("r1", B, Property.ECONOMIC_VIABILITY, False),
        finding(
            "r1",
            C,
            Property.ECONOMIC_VIABILITY,
            True,
            statement=Statement(text="cheap", evidence=Evidence(quote="cheap", verified=True)),
        ),
        finding("r1", A, Property.ACTIVATION_ENERGY, True),
        finding("r1", B, Property.ACTIVATION_ENERGY, False),
        finding("r1", C, Property.ACTIVATION_ENERGY, False),
    ]
    for item in findings:
        store.save_finding("r1", item)
    return store


class ValueMatchesTest(unittest.TestCase):
    def test_tolerance(self):
        self.assertTrue(value_matches(310, 300))
        self.assertTrue(value_matches(315, 300))
        self.assertFalse(value_matches(316, 300))
        self.assertTrue(value_matches(0, 0))
        self.assertFalse(value_matches(0.1, 0))


class BenchmarkServiceTest(unittest.TestCase):
    def setUp(self):
        self.service = BenchmarkService(
            populated_store(), GROUND_TRUTH, few_shot_dois=lambda runs: {X}
        )
        self.report = self.service.benchmark(["r1"])
        self.rows = {row.property: row for row in self.report.rows}

    def test_scored_documents_exclude_examples_and_unlabelled(self):
        scored = {s.doi for s in self.report.documents}
        self.assertEqual(scored, {A, B, C})
        self.assertEqual(self.report.excluded_dois, [X])

    def test_overpotential_reported_metrics(self):
        row = self.rows[Property.OVERPOTENTIAL]
        self.assertEqual((row.documents, row.missing), (3, 1))
        self.assertEqual((row.tp, row.fp, row.fn, row.tn), (1, 1, 0, 0))
        self.assertEqual(row.precision, 0.5)
        self.assertEqual(row.recall, 1.0)
        self.assertEqual(row.f1, 0.6667)
        self.assertEqual(row.accuracy, 0.5)

    def test_overpotential_value_metrics(self):
        row = self.rows[Property.OVERPOTENTIAL]
        # A: 300 and 310 match, 999 doesn't, 5 is unscorable; B: 120 doesn't.
        self.assertEqual((row.values_found, row.values_unscorable, row.values_matched), (5, 1, 2))
        self.assertEqual(row.value_precision, 0.5)
        # Distinct expected values: A has 300, 250 (B none, C missing).
        self.assertEqual((row.values_expected, row.values_expected_found), (2, 1))
        self.assertEqual(row.value_recall, 0.5)
        self.assertEqual((row.evidence, row.evidence_unverified), (5, 1))
        self.assertEqual(row.unverified_rate, 0.2)

    def test_economic_viability_reported_only(self):
        row = self.rows[Property.ECONOMIC_VIABILITY]
        self.assertTrue(row.ground_truth)
        self.assertEqual((row.tp, row.fp, row.fn, row.tn), (1, 0, 0, 2))
        self.assertEqual(row.accuracy, 1.0)
        self.assertIsNone(row.value_precision)

    def test_property_without_ground_truth_gets_found_rate_only(self):
        row = self.rows[Property.ACTIVATION_ENERGY]
        self.assertFalse(row.ground_truth)
        self.assertIsNone(row.precision)
        self.assertEqual(row.found_rate, 0.3333)
        self.assertEqual(
            {s.status for s in self.report.documents if s.property is Property.ACTIVATION_ENERGY},
            {"no_ground_truth"},
        )

    def test_names_the_scored_documents_that_are_possibly_incomplete(self):
        store = populated_store()
        only_b = make_run("only-b", "2026-12-07T10:00:00")
        only_b.dois = [B]
        store.save_run(only_b)
        # X is a few-shot source and the last one is not in the Ground Truth: neither is scored.
        incomplete = {C, A, X, "10.1000/not-in-ground-truth"}
        service = BenchmarkService(
            store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}, possibly_incomplete=incomplete
        )
        report = service.benchmark(["r1", "only-b"])
        self.assertEqual(report.possibly_incomplete, [A, C])
        self.assertIn(f"possibly incomplete (one-page PDF): {A}, {C}", format_report(report))
        self.assertEqual(report.rows[:3], self.report.rows)  # the scores don't change

        without = service.benchmark(["only-b"])
        self.assertEqual(without.possibly_incomplete, [])
        self.assertNotIn("possibly incomplete", format_report(without))

    def test_unknown_run_and_empty_selection(self):
        with self.assertRaises(ValueError):
            self.service.benchmark(["nope"])
        with self.assertRaises(ValueError):
            self.service.benchmark([])

    def test_runs_without_ground_truth_documents_are_not_benchmarked(self):
        store = populated_store()
        custom = make_run("custom", "2026-12-08T11:00:00")
        custom.dois = ["10.1000/not-in-ground-truth", X]  # X is a few-shot example
        store.save_run(custom)
        service = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X})
        with self.assertRaisesRegex(NoGroundTruthInScope, "No Ground Truth Documents in scope"):
            service.benchmark(["custom"])

    def test_mixed_runs_score_only_the_runs_with_ground_truth_documents(self):
        store = populated_store()
        custom = make_run("custom", "2026-12-08T11:00:00")
        custom.dois = ["10.1000/not-in-ground-truth"]
        store.save_run(custom)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["r1", "custom"]
        )
        self.assertEqual({row.run_id for row in report.rows}, {"r1"})
        self.assertEqual({s.doi for s in report.documents}, {A, B, C})

    def test_latest_picks_newest_completed_per_group(self):
        store = InMemoryAnalysisStore()
        for run in (
            make_run("old", "2026-12-08T09:00:00"),
            make_run("new", "2026-12-08T11:00:00"),
            make_run("running", "2026-12-08T12:00:00", state="running"),
            make_run("retrieval", "2026-12-08T10:00:00", method=AnalysisMethod.RETRIEVAL),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(sorted(service.latest_run_ids()), ["new", "retrieval"])

    def test_every_model_parameter_separates_runs(self):
        # Every chat parameter but request_timeout, which has no part in the answer, is recorded,
        # and can be overridden unless only the registry sets it.
        chat = set(ChatParameters.model_fields) - {"request_timeout"}
        self.assertEqual(set(RECORDED_PARAMETERS), chat)
        self.assertEqual(set(ParameterOverrides.model_fields), chat - {"use_json_schema"})
        plain = make_run("plain", "2026-12-08T09:00:00")
        for name in RECORDED_PARAMETERS:
            other = {"reasoning_effort": "high", "use_json_schema": False}.get(name, 1)
            with self.subTest(name):
                self.assertNotEqual(plain.model_copy(update={name: other}).group, plain.group)

    def test_latest_separates_runs_by_prompt_version(self):
        versions = {prop: "v1+aaa" for prop in Property}
        changed = {**versions, Property.STABILITY: "v2+bbb"}
        store = InMemoryAnalysisStore()
        for run in (
            make_run("first-older", "2026-12-08T09:00:00", prompt_versions=versions),
            make_run("first", "2026-12-08T10:00:00", prompt_versions=versions),
            make_run("changed", "2026-12-08T11:00:00", prompt_versions=changed),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(sorted(service.latest_run_ids()), ["changed", "first"])

    def test_latest_ignores_the_order_of_the_properties(self):
        versions = {prop: "v1+aaa" for prop in Property}
        backwards = dict(reversed(versions.items()))
        store = InMemoryAnalysisStore()
        store.save_run(make_run("older", "2026-12-08T09:00:00", prompt_versions=versions))
        store.save_run(make_run("newer", "2026-12-08T10:00:00", prompt_versions=backwards))
        self.assertEqual(BenchmarkService(store, GROUND_TRUTH).latest_run_ids(), ["newer"])

    def test_latest_keeps_an_older_run_over_all_properties_beside_a_newer_one_over_one(self):
        versions = {prop: "v1+aaa" for prop in Property}
        one = {Property.STABILITY: "v1+aaa"}
        store = InMemoryAnalysisStore()
        store.save_run(make_run("all", "2026-12-08T09:00:00", prompt_versions=versions))
        store.save_run(make_run("one", "2026-12-08T10:00:00", prompt_versions=one))
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(sorted(service.latest_run_ids()), ["all", "one"])

    def test_latest_separates_runs_by_temperature_and_max_tokens(self):
        store = InMemoryAnalysisStore()
        for run in (
            make_run("cold", "2026-12-08T09:00:00", temperature=0.0),
            make_run("warm", "2026-12-08T10:00:00", temperature=0.7),
            make_run("long", "2026-12-08T11:00:00", max_tokens=4096),
            make_run("cold-newer", "2026-12-08T12:00:00", temperature=0.0),
            # Stored before Model Parameters were recorded: never merged with 0.0/2048.
            make_run("old", "2026-12-08T13:00:00", temperature=None, max_tokens=None),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(sorted(service.latest_run_ids()), ["cold-newer", "long", "old", "warm"])

    def test_latest_separates_runs_by_top_p_and_reasoning_effort(self):
        store = InMemoryAnalysisStore()
        for run in (
            make_run("unsent", "2026-12-08T09:00:00"),
            make_run("nucleus", "2026-12-08T10:00:00", top_p=0.9),
            make_run("nucleus-wide", "2026-12-08T11:00:00", top_p=0.95),
            make_run("thinking", "2026-12-08T12:00:00", reasoning_effort="high"),
            make_run("thinking-less", "2026-12-08T13:00:00", reasoning_effort="low"),
            make_run("thinking-newer", "2026-12-08T14:00:00", reasoning_effort="high"),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(
            sorted(service.latest_run_ids()),
            ["nucleus", "nucleus-wide", "thinking-less", "thinking-newer", "unsent"],
        )

    def test_latest_merges_runs_stored_before_top_p_with_new_runs_not_sending_it(self):
        # A run node stored before top_p and reasoning_effort existed has no such properties.
        older = run_to_node(make_run("older", "2026-12-08T09:00:00"))
        del older["top_p"], older["reasoning_effort"]
        store = InMemoryAnalysisStore()
        store.save_run(node_to_run(older))
        store.save_run(make_run("newer", "2026-12-08T10:00:00"))
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(service.latest_run_ids(), ["newer"])

    def test_latest_separates_runs_by_seed_presence_penalty_top_k_and_json_schema(self):
        store = InMemoryAnalysisStore()
        for run in (
            make_run("unsent", "2026-12-08T09:00:00"),
            make_run("seed-1", "2026-12-08T10:00:00", seed=1),
            make_run("seed-2", "2026-12-08T11:00:00", seed=2),
            make_run("seed-1-newer", "2026-12-08T12:00:00", seed=1),
            make_run("no-penalty", "2026-12-08T13:00:00", presence_penalty=0.0),
            make_run("top-20", "2026-12-08T14:00:00", top_k=20),
            make_run("schema-off", "2026-12-08T15:00:00", use_json_schema=False),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(
            sorted(service.latest_run_ids()),
            ["no-penalty", "schema-off", "seed-1-newer", "seed-2", "top-20", "unsent"],
        )

    def test_latest_separates_runs_by_settings_and_rendition_not_by_having_figure_values(self):
        window = "top_k=8;chunks=1200/150;embedding=nomic"
        small = "top_k=8;chunks=600/150;embedding=nomic"
        retrieval = {"method": AnalysisMethod.RETRIEVAL}
        figures = {"settings": window, "rendition": Rendition.OCR_FIGURES, **retrieval}
        older = run_to_node(
            make_run("window-old", "2026-12-08T09:00:00", settings=window, **retrieval)
        )
        older["outcomes_json"] = (
            '[{"doi": "10.1000/a", "property": "stability", "status": "reused"}]'
        )
        store = InMemoryAnalysisStore()
        for run in (
            node_to_run(older),  # its outcomes don't mention figure values
            make_run("window", "2026-12-08T10:00:00", settings=window, **retrieval),
            make_run("small", "2026-12-08T11:00:00", settings=small, **retrieval),
            make_run("figures-some", "2026-12-08T12:00:00", figure_dois=[A], **figures),
            make_run("figures-none", "2026-12-08T13:00:00", **figures),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(sorted(service.latest_run_ids()), ["figures-none", "small", "window"])

    def test_rows_exports_and_label_carry_the_settings_and_figure_documents(self):
        settings = "top_k=8;chunks=600/150;embedding=nomic"
        run = make_run(
            "r2",
            "2026-12-08T11:00:00",
            method=AnalysisMethod.RETRIEVAL,
            settings=settings,
            figure_dois=[A, B],
        )
        store = populated_store()
        store.save_run(run)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["r2"]
        )
        findings_csv = findings_to_csv(run, [finding("r2", A, Property.OVERPOTENTIAL, False)])
        for text in (rows_to_csv(report), documents_to_csv(report), findings_csv):
            first = next(csv.DictReader(io.StringIO(text)))
            self.assertEqual((first["settings"], first["figure_documents"]), (settings, "2"))
        self.assertIn(f" {settings} figures=2 ", format_report(report))

    def test_latest_merges_runs_stored_before_seed_with_new_runs_not_sending_it(self):
        # A run node stored before these existed has none of them; its schema counts as on.
        older = run_to_node(make_run("older", "2026-12-08T09:00:00"))
        for name in ("seed", "presence_penalty", "top_k", "use_json_schema"):
            older.pop(name, None)
        older = node_to_run(older)
        self.assertIsNone(older.use_json_schema)
        store = InMemoryAnalysisStore()
        store.save_run(older)
        store.save_run(make_run("newer", "2026-12-08T10:00:00", use_json_schema=True))
        store.save_run(make_run("schema-off", "2026-12-08T11:00:00", use_json_schema=False))
        service = BenchmarkService(store, GROUND_TRUTH)
        self.assertEqual(sorted(service.latest_run_ids()), ["newer", "schema-off"])

    def test_runs_differing_only_in_top_p_or_effort_get_separate_rows(self):
        store = populated_store()
        for run in (
            make_run("nucleus", "2026-12-08T11:00:00", top_p=0.9),
            make_run("thinking", "2026-12-08T12:00:00", reasoning_effort="high"),
        ):
            store.save_run(run)
            for item in store.run_findings("r1"):
                store.save_finding(run.id, item)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["r1", "nucleus", "thinking"]
        )
        expected = {("r1", None, None), ("nucleus", 0.9, None), ("thinking", None, "high")}
        self.assertEqual({(r.run_id, r.top_p, r.reasoning_effort) for r in report.rows}, expected)
        self.assertEqual(
            {(s.run_id, s.top_p, s.reasoning_effort) for s in report.documents}, expected
        )

    def test_rows_and_document_scores_carry_the_sampling_parameters_and_json_schema(self):
        store = populated_store()
        run = make_run(
            "sampled",
            "2026-12-08T11:00:00",
            seed=1,
            presence_penalty=0.0,
            top_k=20,
            use_json_schema=False,
        )
        store.save_run(run)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["r1", "sampled"]
        )
        for items in (report.rows, report.documents):
            self.assertEqual(
                {(i.run_id, i.seed, i.presence_penalty, i.top_k, i.use_json_schema) for i in items},
                {("r1", None, None, None, True), ("sampled", 1, 0.0, 20, False)},
            )

    def test_csv_writes_a_dash_for_not_sent_and_nothing_for_an_unrecorded_json_schema(self):
        columns = ("seed", "presence_penalty", "top_k", "use_json_schema")
        store = populated_store()
        for run in (
            make_run("unsent", "2026-12-08T11:00:00"),
            make_run("before", "2026-12-08T10:00:00", use_json_schema=None),
            make_run(
                "sampled",
                "2026-12-08T12:00:00",
                seed=0,
                presence_penalty=0.0,
                top_k=20,
                use_json_schema=False,
            ),
        ):
            store.save_run(run)
        service = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X})
        for run_id, expected in (
            ("unsent", ["–", "–", "–", "True"]),
            ("before", ["–", "–", "–", ""]),
            ("sampled", ["0", "0.0", "20", "False"]),
        ):
            report = service.benchmark([run_id])
            for text in (rows_to_csv(report), documents_to_csv(report)):
                first = next(csv.DictReader(io.StringIO(text)))
                self.assertEqual([first[c] for c in columns], expected, run_id)

    def test_label_shows_the_new_parameters_only_when_sent_and_the_schema_only_when_off(self):
        plain = "prompted/ocr/m T=0.0 max=2048 p=– effort=–"
        store = populated_store()
        for run_id, parameters, label in (
            ("unsent", {}, plain),
            ("before", {"use_json_schema": None}, plain),
            ("seeded", {"seed": 0}, f"{plain} seed=0"),
            (
                "all",
                {"seed": 1, "presence_penalty": 0.0, "top_k": 20, "use_json_schema": False},
                f"{plain} seed=1 presence=0.0 top_k=20 schema=off",
            ),
        ):
            store.save_run(make_run(run_id, "2026-12-08T11:00:00", **parameters))
            table = format_report(BenchmarkService(store, GROUND_TRUTH).benchmark([run_id]))
            first_row = table.splitlines()[2]
            self.assertEqual(first_row.split(" overpotential ")[0].rstrip(), label)

    def test_each_row_names_the_prompt_version_of_its_property(self):
        versions = {
            Property.OVERPOTENTIAL: "v3+aaa",
            Property.ECONOMIC_VIABILITY: "v12+0123456789ab",
        }
        store = populated_store()
        # Activation Energy, the run's third Property, has no version recorded.
        store.save_run(make_run("r2", "2026-12-08T11:00:00", prompt_versions=versions))
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["r2"]
        )
        self.assertEqual(
            [
                (row["property"], row["prompt_version"])
                for row in csv.DictReader(io.StringIO(rows_to_csv(report)))
            ],
            [
                ("overpotential", "v3+aaa"),
                ("economic_viability", "v12+0123456789ab"),
                ("activation_energy", ""),
            ],
        )
        header, _, *lines = format_report(report).splitlines()
        self.assertIn(" prompt set version ", header)
        self.assertEqual({len(line) for line in lines[:3]}, {len(header)}, "columns not aligned")
        start = header.index("prompt set version")
        self.assertEqual(
            [line[start:].split()[0] for line in lines[:3]], ["v3+aaa", "v12+0123456789ab", "?"]
        )

    def test_runs_differing_only_in_temperature_get_separate_rows(self):
        store = populated_store()
        warm = make_run("warm", "2026-12-08T11:00:00", temperature=0.7)
        store.save_run(warm)
        for item in store.run_findings("r1"):
            store.save_finding("warm", item)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["r1", "warm"]
        )
        groups = {(row.run_id, row.temperature, row.max_tokens) for row in report.rows}
        self.assertEqual(groups, {("r1", 0.0, 2048), ("warm", 0.7, 2048)})
        self.assertEqual(len(report.rows), 6)
        self.assertEqual(
            {(s.run_id, s.temperature, s.max_tokens) for s in report.documents},
            {("r1", 0.0, 2048), ("warm", 0.7, 2048)},
        )

    def test_old_run_without_parameters_has_empty_values(self):
        store = populated_store()
        old = make_run("old", "2026-12-08T11:00:00", temperature=None, max_tokens=None)
        store.save_run(old)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["old"]
        )
        self.assertTrue(all(r.temperature is None and r.max_tokens is None for r in report.rows))
        rows_csv = rows_to_csv(report).splitlines()
        header = rows_csv[0].split(",")
        first = rows_csv[1].split(",")
        for column in ("temperature", "max_tokens", "top_p", "reasoning_effort"):
            self.assertEqual(first[header.index(column)], "")
        documents_csv = documents_to_csv(report).splitlines()
        header = documents_csv[0].split(",")
        self.assertEqual(documents_csv[1].split(",")[header.index("top_p")], "")
        table = format_report(report)
        self.assertIn("prompted/ocr/m T=? max=? p=? effort=?", table)

    def test_parameters_not_sent_show_a_dash(self):
        store = populated_store()
        unsent = make_run(
            "unsent", "2026-12-08T11:00:00", temperature=None, reasoning_effort="high"
        )
        store.save_run(unsent)
        report = BenchmarkService(store, GROUND_TRUTH, few_shot_dois=lambda runs: {X}).benchmark(
            ["unsent"]
        )
        for text in (rows_to_csv(report), documents_to_csv(report)):
            lines = text.splitlines()
            header = lines[0].split(",")
            first = lines[1].split(",")
            self.assertEqual(
                [first[header.index(c)] for c in ("temperature", "max_tokens", "top_p")],
                ["–", "2048", "–"],
            )
            self.assertEqual(first[header.index("reasoning_effort")], "high")
        table = format_report(report)
        self.assertIn("prompted/ocr/m T=– max=2048 p=– effort=high", table)

    def test_csv_and_table(self):
        rows_csv = rows_to_csv(self.report).splitlines()
        self.assertTrue(
            rows_csv[0].startswith(
                "run_id,method,rendition,model,temperature,max_tokens,top_p,reasoning_effort,"
                "seed,presence_penalty,top_k,use_json_schema,settings"
            )
        )
        documents_csv = documents_to_csv(self.report).splitlines()
        self.assertTrue(
            documents_csv[0].startswith(
                "run_id,method,rendition,model,temperature,max_tokens,top_p,reasoning_effort,"
                "seed,presence_penalty,top_k,use_json_schema,property"
            )
        )
        self.assertIn(",0.0,2048,–,–,", documents_csv[1])
        self.assertEqual(len(rows_csv), 1 + 3)
        self.assertEqual(len(documents_to_csv(self.report).splitlines()), 1 + 9)
        table = format_report(self.report)
        self.assertIn("prompted/ocr/m T=0.0 max=2048 p=– effort=–", table)
        self.assertIn("method/rendition/model T max p effort", table.splitlines()[0])
        self.assertIn("excluded (few-shot sources): 10.1000/example", table)


class CoveragePerDocumentTest(unittest.TestCase):
    """A and B are both in the Ground Truth, but Overpotential was assessed for A only."""

    TRUTH = GroundTruth(
        source="test",
        documents={
            A: DocumentGroundTruth(
                covered_properties={Property.OVERPOTENTIAL},
                materials=[MaterialRow(material="A1", values={Quantity.OVERPOTENTIAL_MV: 300})],
            ),
            B: DocumentGroundTruth(
                covered_properties={Property.STABILITY},
                materials=[MaterialRow(material="B1", values={Quantity.DURATION_H: 10})],
            ),
        },
    )

    def benchmark(self, *findings):
        """The Overpotential row and the status of each Document."""
        store = InMemoryAnalysisStore()
        run = make_run("r", "2026-12-08T10:00:00")
        run.dois, run.properties = [A, B], [Property.OVERPOTENTIAL]
        store.save_run(run)
        for item in findings:
            store.save_finding("r", item)
        report = BenchmarkService(store, self.TRUTH).benchmark(["r"])
        return report.rows[0], {s.doi: s.status for s in report.documents}

    def test_only_the_covering_document_is_compared(self):
        unverified, unscorable = value(999, verified=False), value(5, normalized=False)
        row, statuses = self.benchmark(
            finding("r", A, Property.OVERPOTENTIAL, True, [value(300)]),
            finding("r", B, Property.OVERPOTENTIAL, True, [unverified, unscorable]),
        )
        self.assertEqual(statuses, {A: "scored", B: "no_ground_truth"})
        self.assertTrue(row.ground_truth)
        self.assertEqual((row.tp, row.fp, row.fn, row.tn), (1, 0, 0, 0))
        self.assertEqual((row.precision, row.recall, row.f1, row.accuracy), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual((row.values_found, row.values_matched, row.values_unscorable), (1, 1, 0))
        self.assertEqual((row.values_expected, row.values_expected_found), (1, 1))
        self.assertEqual((row.value_precision, row.value_recall), (1.0, 1.0))
        # These need no Ground Truth, so both Documents count.
        self.assertEqual((row.documents, row.missing), (2, 0))
        self.assertEqual(row.found_rate, 1.0)
        self.assertEqual((row.evidence, row.evidence_unverified), (3, 1))
        self.assertEqual(row.unverified_rate, 0.3333)

    def test_accuracy_divides_by_the_covering_documents(self):
        row, _ = self.benchmark(
            finding("r", A, Property.OVERPOTENTIAL, True, [value(300)]),
            finding("r", B, Property.OVERPOTENTIAL, False),
        )
        self.assertEqual((row.tp, row.fp, row.fn, row.tn), (1, 0, 0, 0))
        self.assertEqual(row.accuracy, 1.0)
        self.assertEqual(row.found_rate, 0.5)  # of both Documents

    def test_ground_truth_is_true_also_when_the_covering_document_is_missing(self):
        row, statuses = self.benchmark(finding("r", B, Property.OVERPOTENTIAL, True))
        self.assertEqual(statuses, {A: "missing", B: "no_ground_truth"})
        self.assertTrue(row.ground_truth)
        self.assertEqual((row.tp, row.fp, row.fn, row.tn), (0, 0, 0, 0))
        self.assertIsNone(row.accuracy)
        self.assertEqual((row.missing, row.found_rate), (1, 1.0))


class FewShotSourcesTest(unittest.TestCase):
    """X is a few-shot example in every seeded Activation Energy version, but not in the latest."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        prompt_sets = InMemoryPromptSetRepository(
            seed_zip=prompts_with_few_shot(root / "prompts.zip", X)
        )
        self.older = prompt_sets.latest(Property.ACTIVATION_ENERGY)
        self.latest = prompt_sets.save(
            Property.ACTIVATION_ENERGY, self.older.text.replace(X, "10.1000/other")
        ).version
        self.store = InMemoryAnalysisStore()
        self.workspace = Workspace(
            source_root=root / "data",
            extracted_root=root / "extracted",
            prompt_sets=prompt_sets,
            ground_truth=GROUND_TRUTH,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(client=None),
            storage=MemoryStorage(self.store),
        )

    def save_run(self, run_id, number, tag):
        self.store.save_run(
            make_run(
                run_id,
                "2026-12-08T10:00:00",
                prompt_versions={Property.ACTIVATION_ENERGY: tag},
                prompt_numbers={Property.ACTIVATION_ENERGY: number} if number else {},
            )
        )

    def scored(self, *run_ids):
        """The Documents scored per run."""
        report = self.workspace.benchmark_service().benchmark(list(run_ids))
        self.assertEqual(X in report.excluded_dois, X not in {d.doi for d in report.documents})
        return {run: {d.doi for d in report.documents if d.run_id == run} for run in run_ids}

    def test_an_example_of_an_older_version_is_left_out_for_every_run_when_one_used_it(self):
        self.save_run("new", self.latest.number, self.latest.tag)
        self.save_run("old", self.older.number, self.older.tag)
        self.assertEqual(self.scored("new"), {"new": {A, B, C, X}})
        self.assertEqual(self.scored("new", "old"), {"new": {A, B, C}, "old": {A, B, C}})

    def test_a_version_that_is_not_stored_is_ignored(self):
        self.save_run("gone", 999, "v999+abc")
        self.assertEqual(self.scored("gone"), {"gone": {A, B, C, X}})

    def test_a_run_without_numbers_whose_tag_is_not_stored_is_scored(self):
        self.save_run("unknown", None, "v1+abc")
        self.assertEqual(self.scored("unknown"), {"unknown": {A, B, C, X}})

    def test_the_shipped_versions_keep_the_tags_that_runs_recorded(self):
        prompt_sets = config_prompt_sets()
        self.assertEqual(
            {prop: prompt_sets.get(prop, 2).tag for prop in Property},
            {
                Property.OVERPOTENTIAL: "v2+260c01df3a09",
                Property.ACTIVATION_ENERGY: "v2+8e719df57b73",
                Property.STABILITY: "v2+aab21dbde766",
                Property.ECONOMIC_VIABILITY: "v2+8d279023c29c",
            },
        )

    def test_a_run_from_before_the_numbers_leaves_out_the_examples_of_its_version(self):
        # The tags such runs recorded for the shipped version 2 of each Property.
        old_tags = {
            Property.OVERPOTENTIAL: "v2+e64b1b217d48",
            Property.ACTIVATION_ENERGY: "v2+460a590696a9",
            Property.STABILITY: "v2+c16675e4ca42",
            Property.ECONOMIC_VIABILITY: "v2+b619c457a58f",
        }
        prompt_sets = config_prompt_sets()
        examples = {}
        for prop in Property:
            version = prompt_sets.get(prop, 2)
            examples[prop] = version.prompt_set.excluded_dois()
            without = re.sub(r"source_doi: \S+", "source_doi: 10.1000/other", version.text)
            prompt_sets.save(prop, without)
        workspace = self.workspace.replace(prompt_sets=prompt_sets)
        self.assertEqual(workspace.few_shot_dois(), {"10.1000/other"})
        for prop, tag in old_tags.items():
            with self.subTest(prop):
                run = make_run("old", "2026-12-13T10:00:00", prompt_versions={prop: tag})
                self.assertTrue(examples[prop])
                self.assertEqual(workspace.few_shot_dois([run]), examples[prop] | {"10.1000/other"})


class BenchmarkRouteTest(unittest.TestCase):
    def setUp(self):
        main.initialize_app_state(
            main.app, main.load_llm_registry_config(str(REPO_ROOT / "config" / "llm_models.yaml"))
        )
        store = populated_store()
        # Older than r1, so the "latest" default still picks r1.
        custom = make_run("custom", "2026-12-07T10:00:00")
        custom.dois = ["10.1000/not-in-ground-truth"]
        store.save_run(custom)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        prompts = prompts_with_few_shot(root / "prompts.zip", X)
        main.app.state.workspace = lambda: Workspace(
            source_root=root / "data",
            extracted_root=root / "extracted",
            prompt_sets=InMemoryPromptSetRepository(seed_zip=prompts),
            ground_truth=GROUND_TRUTH,
            doi_overrides={},
            chunk_versions=CHUNK_VERSIONS,
            models=FakeModels(client=None),
            storage=MemoryStorage(store),
        )
        target = patch("main.load_dotenv")
        target.start()
        self.addCleanup(target.stop)
        self.http = TestClient(main.app)

    def test_json_latest(self):
        response = self.http.post("/benchmark", json={})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["rows"]), 3)

    def test_possibly_incomplete_documents_come_from_the_renditions(self):
        ocr = self.root / "extracted" / "ocr" / "plain"
        ocr.mkdir(parents=True)
        for doi, count in ((A, 1), (B, 8)):
            text = f"---\npage_count: {count}\n---\n\n## Page 1\n\nText.\n"
            (ocr / f"{doi.replace('/', '_')}.md").write_text(text, encoding="utf-8")
        body = self.http.post("/benchmark", json={"run_ids": ["r1"]}).json()
        self.assertEqual(body["possibly_incomplete"], [A])

    def test_csv_formats(self):
        response = self.http.post("/benchmark?format=csv", json={"run_ids": ["r1"]})
        self.assertTrue(response.headers["content-type"].startswith("text/csv"))
        self.assertIn("value_precision", response.text)
        response = self.http.post("/benchmark?format=documents.csv", json={"run_ids": ["r1"]})
        self.assertIn("expected_matched", response.text)

    def test_errors(self):
        self.assertEqual(self.http.post("/benchmark?format=xml", json={}).status_code, 400)
        self.assertEqual(self.http.post("/benchmark", json={"run_ids": ["nope"]}).status_code, 400)

    def test_runs_without_ground_truth_documents_answer_400_with_a_notice(self):
        response = self.http.post("/benchmark", json={"run_ids": ["custom"]})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "No Ground Truth Documents in scope"})


class BenchmarkCliTest(unittest.TestCase):
    def test_writes_report_files(self):
        store = populated_store()
        with (
            tempfile.TemporaryDirectory() as tmp,
            cli_workspace(
                ground_truth=GROUND_TRUTH,
                storage=MemoryStorage(store),
                prompt_sets=config_prompt_sets(),
            ),
            patch("builtins.print"),
        ):
            code = analyze_cli.main(["benchmark", "--runs", "r1", "--out", tmp])
            files = sorted(p.name for p in Path(tmp).iterdir())
        self.assertEqual(code, 0)
        self.assertEqual(len(files), 3)
        self.assertTrue(any(name.endswith("_documents.csv") for name in files))


if __name__ == "__main__":
    unittest.main()
