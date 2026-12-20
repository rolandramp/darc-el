"""The one-off migration of Analysis Runs and Property Findings stored before Langfuse links:
`traced` on runs and `trace_id` on Findings, from the Traces Langfuse holds (a fake lookup)."""

from __future__ import annotations

import contextlib
import io
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from analysis import AnalysisRunRequest, migrate_traces
from infra import tracing
from infra.tracing import TraceRef, TracingUnavailable
from vocabulary import Property
from workspace import MemoryStorage

import analyze_cli
from tests.fakes import cli_workspace
from tests.test_analysis_run_service import A, B, RunFixture
from tests.test_tracing import without_langfuse_env


def at(minute: int) -> datetime:
    return datetime(2026, 1, 1, 12, minute, tzinfo=timezone.utc)


def trace(trace_id: str, doi: str, minute: int = 0) -> TraceRef:
    return TraceRef(id=trace_id, name="analysis", timestamp=at(minute), metadata_value=doi)


class FakeLookup:
    """Langfuse's Traces by Session id."""

    def __init__(self, traces: dict[str, list[TraceRef]] | None = None, reachable: bool = True):
        self.traces = traces or {}
        self.reachable = reachable
        self.asked: list[str] = []

    def check_reachable(self) -> None:
        if not self.reachable:
            raise TracingUnavailable("Langfuse at http://langfuse.invalid is unreachable")

    def session_traces(self, session_id: str, name: str, metadata_key: str) -> list[TraceRef]:
        if (name, metadata_key) != ("analysis", "doi"):
            raise AssertionError(f"asked for {name} Traces by {metadata_key}")
        if not self.reachable:
            raise TracingUnavailable("Langfuse at http://langfuse.invalid is unreachable")
        self.asked.append(session_id)
        return list(self.traces.get(session_id, []))


class MigrationFixture(RunFixture):
    def legacy_run(self, *properties: Property):
        """A run as stored before runs recorded `traced`: None, and Findings without trace_id."""
        run = self.service().run(AnalysisRunRequest(properties=list(properties)))
        self.store.save_run(run.model_copy(update={"traced": None}))
        return self.store.get_run(run.id)

    def trace_ids(self, run_id):
        return {(f.doi, f.property): f.trace_id for f in self.store.run_findings(run_id)}


class TraceMigrationTest(MigrationFixture):
    def test_a_run_with_traces_is_traced_and_its_findings_get_the_trace_of_their_document(self):
        run = self.legacy_run(Property.OVERPOTENTIAL, Property.STABILITY)
        lookup = FakeLookup({run.id: [trace("ta", A), trace("tb", B)]})

        summary = migrate_traces(self.store, lookup)

        self.assertIs(self.store.get_run(run.id).traced, True)
        self.assertEqual(
            self.trace_ids(run.id),
            {
                (A, Property.OVERPOTENTIAL): "ta",
                (A, Property.STABILITY): "ta",
                (B, Property.OVERPOTENTIAL): "tb",
                (B, Property.STABILITY): "tb",
            },
        )
        self.assertEqual(
            (summary.checked, summary.traced, summary.untraced, summary.findings_linked),
            (1, 1, 0, 4),
        )

    def test_a_run_without_traces_is_untraced_and_checked_again_only_with_recheck(self):
        run = self.legacy_run(Property.OVERPOTENTIAL)
        lookup = FakeLookup()

        summary = migrate_traces(self.store, lookup)
        self.assertIs(self.store.get_run(run.id).traced, False)
        self.assertEqual((summary.checked, summary.traced, summary.untraced), (1, 0, 1))

        self.assertEqual(migrate_traces(self.store, lookup).checked, 0)
        self.assertEqual(lookup.asked, [run.id])

        lookup.traces[run.id] = [trace("ta", A)]  # its Traces arrived late
        summary = migrate_traces(self.store, lookup, recheck=True)
        self.assertEqual((summary.checked, summary.traced, summary.findings_linked), (1, 1, 1))
        self.assertIs(self.store.get_run(run.id).traced, True)
        self.assertEqual(self.trace_ids(run.id)[(A, Property.OVERPOTENTIAL)], "ta")

    def test_reused_findings_keep_the_trace_of_the_run_that_analysed_them(self):
        first = self.legacy_run(Property.OVERPOTENTIAL)
        second = self.legacy_run(Property.OVERPOTENTIAL)  # reuses both Findings
        lookup = FakeLookup(
            {first.id: [trace("t1a", A), trace("t1b", B)], second.id: [trace("t2a", A)]}
        )

        summary = migrate_traces(self.store, lookup)

        self.assertEqual(summary.findings_linked, 2)
        self.assertEqual(set(self.trace_ids(second.id).values()), {"t1a", "t1b"})
        self.assertIs(self.store.get_run(second.id).traced, True)

    def test_an_overwritten_finding_gets_the_trace_of_the_run_that_overwrote_it(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        first = self.service().run(request)
        second = self.service().run(request.model_copy(update={"overwrite": True}))
        for run in (first, second):
            self.store.save_run(run.model_copy(update={"traced": None}))
        lookup = FakeLookup({first.id: [trace("t1", A)], second.id: [trace("t2", A)]})

        migrate_traces(self.store, lookup)

        self.assertEqual(self.trace_ids(second.id)[(A, Property.OVERPOTENTIAL)], "t2")

    def overwriting_runs(self, *traced: bool | None):
        """Runs of one Property, each overwriting the Findings of the one before, stored as
        legacy runs (`traced` None) unless `traced` says otherwise: oldest first."""
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        runs = []
        for minute, state in enumerate(traced):
            run = self.service().run(request.model_copy(update={"overwrite": bool(runs)}))
            self.store.save_run(
                run.model_copy(update={"traced": state, "started_at": at(minute).isoformat()})
            )
            runs.append(self.store.get_run(run.id))
        return runs

    def test_a_finding_overwritten_by_a_run_without_traces_gets_no_trace(self):
        older, newer = self.overwriting_runs(None, None)
        lookup = FakeLookup({older.id: [trace("t1a", A), trace("t1b", B)]})

        summary = migrate_traces(self.store, lookup)

        self.assertEqual(set(self.trace_ids(newer.id).values()), {None})
        self.assertEqual(summary.findings_linked, 0)
        self.assertIs(self.store.get_run(newer.id).traced, False)

    def test_a_finding_overwritten_by_a_run_marked_untraced_gets_no_trace(self):
        older, newer = self.overwriting_runs(None, False)
        lookup = FakeLookup({older.id: [trace("t1a", A), trace("t1b", B)]})

        summary = migrate_traces(self.store, lookup)

        self.assertEqual(set(self.trace_ids(newer.id).values()), {None})
        self.assertEqual(summary.findings_linked, 0)

    def test_a_finding_overwritten_by_a_traced_run_without_its_documents_trace_gets_none(self):
        older, newer = self.overwriting_runs(None, None)
        lookup = FakeLookup(
            {older.id: [trace("t1a", A), trace("t1b", B)], newer.id: [trace("t2b", B)]}
        )

        summary = migrate_traces(self.store, lookup)

        self.assertEqual(
            self.trace_ids(newer.id),
            {(A, Property.OVERPOTENTIAL): None, (B, Property.OVERPOTENTIAL): "t2b"},
        )
        self.assertEqual(summary.findings_linked, 1)

    def test_a_run_whose_traces_carry_no_doi_is_traced_and_logged(self):
        run = self.legacy_run(Property.OVERPOTENTIAL)
        nameless = TraceRef(id="t", name="analysis", timestamp=at(0), metadata_value=None)

        with self.assertLogs("analysis.trace_migration", "WARNING") as logs:
            summary = migrate_traces(self.store, FakeLookup({run.id: [nameless]}))

        self.assertIs(self.store.get_run(run.id).traced, True)
        self.assertEqual(summary.findings_linked, 0)
        self.assertEqual(len(logs.records), 1)
        self.assertIn(run.id, logs.output[0])
        self.assertIn("doi", logs.output[0])

    def test_a_finding_that_has_a_trace_id_keeps_it(self):
        run = self.legacy_run(Property.OVERPOTENTIAL)
        key = next(f.key for f in self.store.run_findings(run.id) if f.doi == A)
        self.assertTrue(self.store.set_finding_trace_id(key, "kept"))

        summary = migrate_traces(self.store, FakeLookup({run.id: [trace("new", A)]}))

        self.assertEqual(self.store.get_finding(key).trace_id, "kept")
        self.assertEqual(summary.findings_linked, 0)

    def test_the_latest_of_several_traces_of_a_document_wins_and_the_others_are_logged(self):
        run = self.legacy_run(Property.OVERPOTENTIAL)
        lookup = FakeLookup(
            {run.id: [trace("early", A, minute=1), trace("late", A, minute=9), trace("mid", A, 5)]}
        )

        with self.assertLogs("analysis.trace_migration", "WARNING") as logs:
            migrate_traces(self.store, lookup)

        self.assertEqual(self.trace_ids(run.id)[(A, Property.OVERPOTENTIAL)], "late")
        self.assertEqual(len(logs.records), 1)
        self.assertIn(A, logs.output[0])
        self.assertIn(run.id, logs.output[0])
        self.assertIn("early", logs.output[0])
        self.assertIn("mid", logs.output[0])

    def test_when_langfuse_cannot_be_asked_nothing_is_written(self):
        untraced = self.legacy_run(Property.OVERPOTENTIAL)
        traced = self.legacy_run(Property.STABILITY)
        before = self.snapshot()

        with self.assertRaises(TracingUnavailable):
            migrate_traces(self.store, FakeLookup(reachable=False))
        self.assertEqual(self.snapshot(), before)

        class FailsOnTheSecondSession(FakeLookup):
            def session_traces(self, session_id, name, metadata_key):
                if self.asked:
                    raise TracingUnavailable("Langfuse stopped answering")
                return super().session_traces(session_id, name, metadata_key)

        lookup = FailsOnTheSecondSession({traced.id: [trace("t", A)]})
        with self.assertRaises(TracingUnavailable):
            migrate_traces(self.store, lookup)
        self.assertEqual(self.snapshot(), before)
        self.assertIsNone(self.store.get_run(untraced.id).traced)

    def test_a_second_migration_changes_nothing(self):
        first = self.legacy_run(Property.OVERPOTENTIAL)
        self.legacy_run(Property.STABILITY)
        lookup = FakeLookup({first.id: [trace("t", A), trace("u", B)]})
        migrate_traces(self.store, lookup)
        after_first = self.snapshot()

        for recheck in (False, True):
            summary = migrate_traces(self.store, lookup, recheck=recheck)
            self.assertEqual(summary.findings_linked, 0)
            self.assertEqual(self.snapshot(), after_first)

    def snapshot(self):
        return (
            [run.model_dump() for run in self.store.list_runs()],
            {key: f.model_dump() for key, f in self.store.findings.items()},
        )


class MigrateTracesCliTest(MigrationFixture):
    def migrate(self, lookup, *args):
        out, err = io.StringIO(), io.StringIO()
        with (
            cli_workspace(storage=MemoryStorage(self.store)),
            patch.object(tracing, "load_tracing_env", lambda path: None),
            patch.object(tracing, "check_reachable", lookup.check_reachable),
            patch.object(tracing, "session_traces", lookup.session_traces),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = analyze_cli.main(["migrate-traces", *args])
        return code, out.getvalue(), err.getvalue()

    def test_prints_what_it_checked_and_linked(self):
        traced = self.legacy_run(Property.OVERPOTENTIAL)
        untraced = self.legacy_run(Property.STABILITY)
        lookup = FakeLookup({traced.id: [trace("ta", A), trace("tb", B)]})

        code, out, _ = self.migrate(lookup)

        self.assertEqual(code, 0)
        self.assertIn("2 Analysis Runs checked: 1 traced, 1 untraced", out)
        self.assertIn("2 Findings linked", out)
        self.assertIs(self.store.get_run(untraced.id).traced, False)

        code, out, _ = self.migrate(lookup, "--recheck")
        self.assertEqual(code, 0)
        self.assertIn("1 Analysis Runs checked: 0 traced, 1 untraced", out)

    def test_exits_non_zero_and_changes_nothing_when_langfuse_is_unavailable(self):
        run = self.legacy_run(Property.OVERPOTENTIAL)

        code, _, err = self.migrate(FakeLookup({run.id: [trace("ta", A)]}, reachable=False))

        self.assertEqual(code, 1)
        self.assertIn("unreachable", err)
        self.assertIn("nothing was changed", err)
        self.assertIsNone(self.store.get_run(run.id).traced)

    def test_exits_non_zero_and_changes_nothing_when_langfuse_is_not_configured(self):
        run = self.legacy_run(Property.OVERPOTENTIAL)
        before = self.store.get_run(run.id)
        out, err = io.StringIO(), io.StringIO()

        # The real tracing module, with no LANGFUSE_* variable and no .env to load them from.
        with (
            cli_workspace(storage=MemoryStorage(self.store)),
            without_langfuse_env(),
            patch.object(tracing, "load_tracing_env", lambda path: None),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = analyze_cli.main(["migrate-traces"])

        self.assertEqual(code, 1)
        self.assertIn("LANGFUSE_PUBLIC_KEY", err.getvalue())
        self.assertIn("nothing was changed", err.getvalue())
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(self.store.get_run(run.id), before)
        self.assertEqual({f.trace_id for f in self.store.run_findings(run.id)}, {None})


if __name__ == "__main__":
    unittest.main()
