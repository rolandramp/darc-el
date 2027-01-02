"""The scores a Benchmark sends to Langfuse: one set per Property Finding, on its own Trace.

What is sent is checked on a recorder, how it arrives with the real SDK against a server on this
machine."""

from __future__ import annotations

import random
import tempfile
import time
import unittest
from datetime import datetime
from operator import itemgetter
from typing import Any
from unittest.mock import patch

from analysis import Evidence, InMemoryAnalysisStore, Statement
from benchmark import BenchmarkService
from ground_truth import parse_ground_truth_rows
from infra import tracing
from vocabulary import Property
from workspace import MemoryStorage

import analyze_cli
from tests.fakes import (
    JsonRequestHandler,
    LocalServer,
    cli_workspace,
    config_prompt_sets,
    recording_traces,
    use_langfuse_server,
)
from tests.test_benchmark import finding, make_run, value
from tests.test_tracing import DisabledTracingTestCase, RealSdkTestCase

A, B, EXAMPLE = "10.1000/a", "10.1000/b", "10.1000/example"
CREATED_AT = "2026-12-08T10:05:00+00:00"


def truth(overpotential_of_a=300):
    """A reports two Overpotentials, B none. Activation Energy is not assessed for either."""
    return parse_ground_truth_rows(
        [
            ("doi", "Material", "Overpotential (mV)", "Economic Viability"),
            (A, "A1", overpotential_of_a, "cheap"),
            (None, "A2", 250, None),
            (B, "B1", None, None),
            (EXAMPLE, "X1", 1, None),
        ]
    )


def traced(doi, prop, reported, values=(), **changes):
    """A Finding with a Trace of its own."""
    changes = {"trace_id": f"trace-{doi}", "own_trace": True, **changes}
    return finding("r", doi, prop, reported, values).model_copy(
        update={"created_at": CREATED_AT, **changes}
    )


def service(*findings, ground_truth=None, run_ids=("r",)):
    """A Benchmark over runs that all have these Findings."""
    store = InMemoryAnalysisStore()
    for run_id in run_ids:
        run = make_run(run_id, "2026-12-08T10:00:00")
        run.dois = [A, B, EXAMPLE]
        store.save_run(run)
        for item in findings:
            store.save_finding(run_id, item)
    return BenchmarkService(store, ground_truth or truth(), few_shot_dois=lambda runs: {EXAMPLE})


class SentScoresTest(unittest.TestCase):
    def setUp(self):
        self.traces = recording_traces(self)

    def sent(self, *findings, run_ids=("r",), ground_truth=None):
        """The scores that a Benchmark of runs with these Findings sends, by name."""
        self.traces.scores.clear()
        service(*findings, run_ids=run_ids, ground_truth=ground_truth).benchmark(list(run_ids))
        names = [score.name for score in self.traces.scores]
        self.assertEqual(len(names), len(set(names)), "a score was sent twice")
        return {score.name: score.value for score in self.traces.scores}

    def test_an_assessed_finding_gets_whether_reported_is_right(self):
        for doi, reported, correct in ((A, False, False), (B, False, True)):
            with self.subTest(doi):
                sent = self.sent(traced(doi, Property.OVERPOTENTIAL, reported))
                self.assertIs(sent.get("reported_correct"), correct)

    def test_an_overpotential_finding_gets_its_value_scores(self):
        # A has 300 and 250. Of the three values that can be compared, 300 and 310 match 300.
        values = [value(300), value(310), value(999), value(5, normalized=False)]
        sent = self.sent(traced(A, Property.OVERPOTENTIAL, True, values))
        self.assertEqual((sent.get("value_precision"), sent.get("value_recall")), (0.6667, 0.5))

    def test_a_retrieval_finding_gets_the_share_of_expected_values_it_was_shown(self):
        # A has 300 and 250, and the model missed both.
        for name, shown, share in (
            ("all shown", "[page 2]\nη = 300 mV and 0.25 V", 1.0),
            ("one shown", "[page 2]\nη = 300 mV at 10 mA cm-2", 0.5),
            ("none shown", "[page 1]\nIntroduction", 0.0),
        ):
            with self.subTest(name):
                sent = self.sent(traced(A, Property.OVERPOTENTIAL, False, shown_text=shown))
                self.assertEqual(
                    (sent.get("retrieval_value_recall"), sent.get("value_recall")), (share, 0.0)
                )

    def test_no_retrieval_score_without_the_shown_text_or_without_values_to_look_for(self):
        shown = "η = 300 mV, Ea = 42 kJ/mol"
        assessed = parse_ground_truth_rows(
            [
                ("doi", "Material", "Overpotential (mV)", "Activation Energy (kJ/mol)"),
                (A, "A1", 300, 42),
                (B, "B1", None, None),
            ]
        )
        cases = {
            "no shown text": traced(A, Property.OVERPOTENTIAL, False),
            "values not scored": traced(A, Property.ACTIVATION_ENERGY, False, shown_text=shown),
            "no values": traced(B, Property.OVERPOTENTIAL, False, shown_text=shown),
            "not assessed": traced(A, Property.STABILITY, False, shown_text="stable for 300 h"),
        }
        for name, item in cases.items():
            with self.subTest(name):
                self.assertNotIn("retrieval_value_recall", self.sent(item, ground_truth=assessed))

    def test_a_value_in_two_materials_counts_once_for_retrieval(self):
        rows = [
            ("doi", "Material", "Overpotential (mV)"),
            (A, "A1", 300),
            (None, "A2", 300),
            (None, "A3", 250),
        ]
        item = traced(A, Property.OVERPOTENTIAL, False, shown_text="η = 300 mV")
        sent = self.sent(item, ground_truth=parse_ground_truth_rows(rows))
        self.assertEqual(sent.get("retrieval_value_recall"), 0.5)

    def test_a_value_score_with_nothing_to_divide_by_is_not_sent(self):
        not_comparable = value(5, normalized=False)
        cases = {
            "no value found": (traced(A, Property.OVERPOTENTIAL, False), {"value_recall": 0.0}),
            "none comparable": (
                traced(A, Property.OVERPOTENTIAL, True, [not_comparable]),
                {"value_recall": 0.0},
            ),
            "none expected": (
                traced(B, Property.OVERPOTENTIAL, True, [value(300)]),
                {"value_precision": 0.0},
            ),
            "Property without values": (traced(A, Property.ECONOMIC_VIABILITY, True), {}),
        }
        for name, (item, expected) in cases.items():
            with self.subTest(name):
                sent = self.sent(item)
                value_scores = {k: v for k, v in sent.items() if k.startswith("value_")}
                self.assertEqual(value_scores, expected)

    def test_a_finding_with_quotes_gets_whether_all_were_found(self):
        good, bad = value(300), value(250, verified=False)
        for name, values, expected in (
            ("all", [good], True),
            ("not all", [good, bad], False),
            ("no quotes", [], None),
        ):
            with self.subTest(name):
                sent = self.sent(traced(A, Property.OVERPOTENTIAL, bool(values), values))
                self.assertIs(sent.get("evidence_verified"), expected)

    def test_a_property_not_assessed_for_the_document_gets_only_its_evidence_score(self):
        quoted = Statement(text="42 kJ/mol", evidence=Evidence(quote="42 kJ/mol", verified=True))
        item = traced(A, Property.ACTIVATION_ENERGY, True, statement=quoted)
        self.assertEqual(self.sent(item), {"evidence_verified": True})

    def test_a_finding_without_a_trace_of_its_own_gets_nothing(self):
        for name, changes in {
            "untraced": {"trace_id": None, "own_trace": False},
            "one Trace for all Properties": {"own_trace": False},
        }.items():
            with self.subTest(name):
                item = traced(A, Property.OVERPOTENTIAL, True, [value(300)], **changes)
                self.assertEqual(self.sent(item), {})

    def test_a_failed_property_gets_nothing(self):
        self.assertEqual(self.sent(), {})

    def test_a_few_shot_document_left_out_gets_nothing(self):
        self.assertEqual(self.sent(traced(EXAMPLE, Property.OVERPOTENTIAL, True, [value(1)])), {})

    def test_a_finding_shared_by_several_runs_gets_one_set(self):
        item = traced(A, Property.OVERPOTENTIAL, True, [value(300)])
        sent = self.sent(item, run_ids=("r", "later"))  # fails on a score sent twice
        self.assertEqual(
            sent,
            {
                "reported_correct": True,
                "value_precision": 1.0,
                "value_recall": 0.5,
                "evidence_verified": True,
            },
        )

    def test_each_score_is_on_the_trace_of_its_finding_with_the_findings_time(self):
        later = "2026-12-09T08:00:00+00:00"
        self.sent(traced(A, Property.ECONOMIC_VIABILITY, True))
        self.assertEqual(
            [(s.trace_id, s.timestamp) for s in self.traces.scores], [(f"trace-{A}", CREATED_AT)]
        )
        self.sent(traced(B, Property.ECONOMIC_VIABILITY, False, created_at=later))
        self.assertEqual(
            [(s.trace_id, s.timestamp) for s in self.traces.scores], [(f"trace-{B}", later)]
        )


class LangfuseServer(LocalServer):
    """The part of Langfuse's public API that scores need: the project of the keys, and `posted`,
    every score received, in order."""

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []
        self.requests = 0  # with scores
        self.status: int | None = None  # answer scores with this error instead
        self.delay = 0.0  # seconds before every answer to scores
        self.rejected = 0  # of the scores in a request
        langfuse = self

        class Handler(JsonRequestHandler):
            def do_GET(self) -> None:
                project = {"id": "p", "name": "p", "metadata": {}}
                project["organization"] = {"id": "o", "name": "o"}
                self.answer(200, {"data": [project]})

            def do_POST(self) -> None:
                body = self.body()
                if self.path != "/api/public/scores":
                    self.answer(200, {})
                    return
                langfuse.requests += 1
                time.sleep(langfuse.delay)
                if langfuse.status is not None:
                    self.answer(langfuse.status, {"message": "failed"})
                    return
                langfuse.posted.extend(body)
                if langfuse.rejected:
                    accepted = len(body) - langfuse.rejected
                    errors = [{"id": "x", "status": 400, "message": "unknown type"}]
                    counts = {"accepted": accepted, "rejected": langfuse.rejected}
                    self.answer(207, {**counts, "errors": errors})
                else:
                    self.answer(202, {"message": "Accepted"})

        super().__init__(Handler)


OVERPOTENTIAL_OF_A = traced(A, Property.OVERPOTENTIAL, True, [value(300)], trace_id="a" * 32)


class ReceivedScoresTest(RealSdkTestCase):
    def setUp(self):
        super().setUp()
        self.langfuse = LangfuseServer()
        use_langfuse_server(self, self.langfuse)
        # While the server is there: what stays queued would fail during a later test.
        self.addCleanup(tracing.stop_tracing)

    def received(self):
        tracing.stop_tracing()
        return self.langfuse.posted

    def test_each_score_arrives_with_its_type_and_the_findings_time(self):
        service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        sent = self.received()
        self.assertNotIn(None, [field for score in sent for field in score.values()])
        received = {
            score["name"]: (score["traceId"], score["dataType"], score["value"]) for score in sent
        }
        self.assertEqual(
            received,
            {
                "reported_correct": ("a" * 32, "BOOLEAN", 1),
                "value_precision": ("a" * 32, "NUMERIC", 1),
                "value_recall": ("a" * 32, "NUMERIC", 0.5),
                "evidence_verified": ("a" * 32, "BOOLEAN", 1),
            },
        )

    def test_a_second_benchmark_replaces_the_scores_of_the_first(self):
        # Langfuse replaces a score with the same id, name and date of the timestamp.
        service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        service(OVERPOTENTIAL_OF_A, ground_truth=truth(900)).benchmark(["r"])
        received = self.received()
        first, second = (sorted(s, key=itemgetter("name")) for s in (received[:4], received[4:]))
        identity = [(s["id"], s["name"], s["timestamp"]) for s in first]
        self.assertEqual([(s["id"], s["name"], s["timestamp"]) for s in second], identity)
        self.assertEqual(len({s["id"] for s in first}), 4)
        # The time of the Finding, whatever the day of the Benchmark.
        self.assertEqual(
            {datetime.fromisoformat(s["timestamp"]) for s in received},
            {datetime.fromisoformat(CREATED_AT)},
        )
        changed = [{s["name"]: s["value"] for s in part} for part in (first, second)]
        self.assertEqual([c["value_precision"] for c in changed], [1, 0])
        self.assertEqual([c["value_recall"] for c in changed], [0.5, 0])

    def test_with_langfuse_down_the_benchmark_warns_once_and_keeps_nothing_to_send(self):
        self.langfuse.status = 503
        with (
            self.assertNoLogs("langfuse", "ERROR"),  # the SDK's, one for every 15 scores
            self.assertLogs("infra.tracing", "WARNING") as logs,
        ):
            service(OVERPOTENTIAL_OF_A).benchmark(["r"])
            self.assertEqual(self.received(), [])
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self.langfuse.requests, 1)

    def test_a_langfuse_that_hangs_holds_a_benchmark_up_for_one_short_request(self):
        self.langfuse.delay = 1.5
        with (
            patch.object(tracing, "SCORES_TIMEOUT_S", 0.2),
            self.assertLogs("infra.tracing", "WARNING") as logs,
        ):
            started = time.monotonic()
            service(OVERPOTENTIAL_OF_A).benchmark(["r"])
            tracing.stop_tracing()  # as the CLI does before it exits
            self.assertLess(time.monotonic() - started, 1.4)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self.langfuse.requests, 1)

    def test_a_benchmark_without_scores_to_send_does_not_ask_langfuse(self):
        service(traced(A, Property.OVERPOTENTIAL, True, own_trace=False)).benchmark(["r"])
        self.assertEqual(self.langfuse.requests, 0)

    def test_many_scores_go_in_several_requests_until_the_time_is_up(self):
        with patch.object(tracing, "SCORES_PER_REQUEST", 3, create=True):
            service(OVERPOTENTIAL_OF_A).benchmark(["r"])
            self.assertEqual((self.langfuse.requests, len(self.langfuse.posted)), (2, 4))

            self.langfuse.delay = 0.3
            with (
                patch.object(tracing, "SCORES_LIMIT_S", 0.2, create=True),
                self.assertLogs("infra.tracing", "WARNING") as logs,
            ):
                service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        self.assertEqual((self.langfuse.requests, len(self.langfuse.posted)), (3, 7))
        self.assertEqual(len(logs.records), 1)

    def test_repeated_benchmarks_get_every_score_to_a_langfuse_that_is_always_too_slow(self):
        self.langfuse.delay = 0.06
        random.seed(0)
        with (
            patch.object(tracing, "SCORES_PER_REQUEST", 1),
            patch.object(tracing, "SCORES_LIMIT_S", 0.03),  # time for one request
            self.assertLogs("infra.tracing", "WARNING"),
        ):
            for _ in range(20):
                service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        self.assertLess(self.langfuse.requests, 2 * 20)
        self.assertEqual(len({score["name"] for score in self.langfuse.posted}), 4)

    def test_scores_of_different_findings_have_different_ids(self):
        other = traced(B, Property.OVERPOTENTIAL, True, [value(300)], trace_id="b" * 32)
        service(OVERPOTENTIAL_OF_A, other).benchmark(["r"])
        received = self.received()
        self.assertEqual({score["traceId"] for score in received}, {"a" * 32, "b" * 32})
        self.assertEqual(len({score["id"] for score in received}), len(received))

    def test_scores_that_langfuse_rejects_are_in_one_warning(self):
        self.langfuse.rejected = 2
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        self.assertEqual(len(logs.records), 1)
        self.assertIn("2 rejected: unknown type", logs.output[0])

    def test_scores_are_in_the_environment_of_the_traces(self):
        with patch.dict("os.environ", {"LANGFUSE_TRACING_ENVIRONMENT": "tuning"}):
            service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        self.assertEqual({score.get("environment") for score in self.received()}, {"tuning"})

    def test_nothing_is_sent_when_the_sdk_is_switched_off(self):
        with patch.dict("os.environ", {"LANGFUSE_TRACING_ENABLED": "False"}):
            service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        self.assertEqual(self.langfuse.requests, 0)

    def test_a_score_that_cannot_be_sent_does_not_stop_the_others(self):
        undated = traced(B, Property.OVERPOTENTIAL, False, trace_id="b" * 32, created_at="")
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            service(undated, OVERPOTENTIAL_OF_A).benchmark(["r"])
            received = self.received()
        self.assertEqual([score["traceId"] for score in received], ["a" * 32] * 4)
        self.assertEqual(len(logs.records), 1)

    def test_the_report_is_the_same_with_tracing_on_off_and_langfuse_down(self):
        def report():
            return service(OVERPOTENTIAL_OF_A).benchmark(["r"]).model_dump(exclude={"created_at"})

        on = report()
        self.langfuse.status = 503
        with self.assertLogs("infra.tracing", "WARNING"):
            down = report()
        with patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": ""}):
            off = report()
        self.assertEqual(on["documents"][0]["found_matched"], 1)
        self.assertEqual(down, on)
        self.assertEqual(off, on)

    def test_the_cli_sends_its_scores_before_it_exits(self):
        store = service(OVERPOTENTIAL_OF_A).store
        with (
            tempfile.TemporaryDirectory() as out,
            cli_workspace(
                ground_truth=truth(),
                storage=MemoryStorage(store),
                prompt_sets=config_prompt_sets(),
            ),
            patch("builtins.print"),
        ):
            code = analyze_cli.main(["benchmark", "--runs", "r", "--out", out])
        self.assertEqual(code, 0)
        self.assertEqual(len(self.langfuse.posted), 4)


class TracingOffTest(DisabledTracingTestCase):
    def test_the_shown_text_is_not_searched_for_scores_nobody_gets(self):
        item = traced(A, Property.OVERPOTENTIAL, False, shown_text="η = 300 mV")
        with patch("benchmark.scoring.ValueFinder") as finder:
            service(item).benchmark(["r"])
        finder.assert_not_called()

    def test_a_benchmark_sends_nothing_and_never_loads_langfuse(self):
        with self.assertNoLogs("infra.tracing"):
            report = service(OVERPOTENTIAL_OF_A).benchmark(["r"])
        self.assertEqual(report.documents[0].found_matched, 1)


if __name__ == "__main__":
    unittest.main()
