"""Prompt Set Versions copied to Langfuse, and the calls linked to them: the real SDK against a
Langfuse server on this machine, which numbers a prompt's versions itself as the real one does."""

import json
import threading
import time
import unittest
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import patch
from urllib.parse import parse_qs, unquote, urlsplit

from analysis import AnalysisRunRequest, PromptTrialRequest
from infra import tracing
from vocabulary import Property

from tests.fakes import InMemoryPromptSetRepository, config_prompt_sets
from tests.test_analysis_run_service import A, RunFixture, save_stricter
from tests.test_prompt_trial import TrialFixture
from tests.test_tracing import RealSdkTestCase

OVERPOTENTIAL = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL], overwrite=True)


def numbered_from_one():
    """A repository where every Property's history is one version, number 1; the seed starts later."""
    return InMemoryPromptSetRepository(
        versions={
            version.property: [version.model_copy(update={"number": 1, "note": "the first"})]
            for version in config_prompt_sets().list_latest()
        }
    )


class LangfuseServer:
    """The prompts part of Langfuse's public API, in memory."""

    def __init__(self) -> None:
        self.prompts: dict[str, list[dict[str, Any]]] = {}
        self.requests: list[str] = []
        self.status: int | None = None  # answer every request with this error instead
        self.failing: tuple[str, ...] = (
            "GET",
            "POST",
        )  # the requests that `status` and `delay` apply to
        self.refused: dict[str, int] = {}  # by prompt name: answer its POSTs with this error
        self.raw: bytes | None = None  # answer every request with this body instead
        self.delay = 0.0  # seconds before every answer
        self.number_skew = 0  # versions that someone else adds before the next one
        langfuse = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                url = urlsplit(self.path)
                query = {name: values[0] for name, values in parse_qs(url.query).items()}
                langfuse.requests.append("GET")
                versions = langfuse.prompts.get(unquote(url.path.rsplit("/", 1)[1]), [])
                if "version" in query:
                    found = [v for v in versions if str(v["version"]) == query["version"]]
                elif query.get("label") == "latest":
                    found = versions[-1:]
                else:
                    found = []  # nothing has the default label, "production"
                self.answer(200, found[0]) if found else self.answer(404, {"message": "none"})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                langfuse.requests.append("POST")
                if body["name"] in langfuse.refused:
                    self.answer(langfuse.refused[body["name"]], {"message": "invalid"})
                elif langfuse.status is None:
                    versions = langfuse.prompts.setdefault(body["name"], [])
                    number = versions[-1]["version"] + 1 if versions else 1
                    number += langfuse.number_skew
                    versions.append({"labels": [], "tags": [], **body, "version": number})
                    self.answer(201, versions[-1])
                else:
                    self.answer(langfuse.status, {})

            def answer(self, status: int, body: dict[str, Any]) -> None:
                failing = self.command in langfuse.failing
                time.sleep(langfuse.delay if failing else 0)
                data = langfuse.raw or json.dumps(body).encode()
                self.send_response((langfuse.status if failing else None) or status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def numbers(self, name: str = "overpotential") -> list[int]:
        return [version["version"] for version in self.prompts.get(name, [])]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class PromptLinkFixture(RealSdkTestCase):
    def setUp(self):
        super().setUp()
        self.langfuse = LangfuseServer()
        self.addCleanup(self.langfuse.close)
        env = patch.dict("os.environ", {"LANGFUSE_BASE_URL": self.langfuse.url})
        env.start()
        self.addCleanup(env.stop)

    def restart_backend(self):
        tracing._copied_prompts.clear()

    def forget_traces(self):
        self.exported()
        self.exporter.clear()

    def links(self):
        """The prompt name and version on each Trace, in order; its calls inherit them."""
        attributes = [
            span.attributes for span in self.exported() if span.name in ("analysis", "prompt-trial")
        ]
        return [
            (
                a.get("langfuse.observation.prompt.name"),
                a.get("langfuse.observation.prompt.version"),
            )
            for a in attributes
        ]


class RunPromptLinkTest(PromptLinkFixture, RunFixture):
    def setUp(self):
        super().setUp()
        self.prompt_sets = numbered_from_one()

    def run_version(self, number):
        return self.service().run(
            OVERPOTENTIAL.model_copy(update={"prompt_numbers": {Property.OVERPOTENTIAL: number}})
        )

    def test_the_first_run_copies_the_versions_up_to_its_own_and_links_its_calls(self):
        for _ in range(2):
            save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        run = self.run_version(2)

        self.assertEqual(run.state, "completed")
        self.assertEqual(self.langfuse.numbers(), [1, 2])
        self.assertEqual(self.links(), [("overpotential", 2)] * 2)

    def test_a_copy_holds_the_messages_sent_and_says_which_version_it_is(self):
        version = self.prompt_sets.latest(Property.OVERPOTENTIAL)
        self.run_version(1)

        (copy,) = self.langfuse.prompts["overpotential"]
        self.assertEqual(copy["type"], "chat")
        sent = self.client.calls[0]["messages"]
        self.assertEqual(copy["prompt"][:-1], sent[:-1])
        self.assertEqual(
            copy["prompt"][-1],
            {"role": "user", "content": sent[-1]["content"].replace("intro", "{{passage}}")},
        )
        config = copy["config"]
        self.assertEqual(config.pop("text_hash"), sha256(version.text.encode()).hexdigest())
        self.assertEqual(
            config,
            {
                "tag": version.tag,
                "retrieval_queries": version.prompt_set.retrieval_queries,
                "note": "the first",
            },
        )

    def test_a_second_run_copies_nothing_and_does_not_ask_again(self):
        self.run_version(1)
        asked = len(self.langfuse.requests)
        self.run_version(1)

        self.assertEqual(len(self.langfuse.requests), asked)
        self.assertEqual(self.langfuse.numbers(), [1])
        self.assertEqual(self.links(), [("overpotential", 1)] * 4)

    def test_a_run_after_a_restart_copies_only_the_new_versions(self):
        self.run_version(1)
        self.restart_backend()
        self.run_version(1)
        self.assertEqual(self.langfuse.numbers(), [1])

        for _ in range(2):
            save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        self.run_version(3)
        self.run_version(2)
        self.assertEqual(self.langfuse.numbers(), [1, 2, 3])
        self.assertEqual(
            self.links(), [("overpotential", number) for number in (1, 1, 1, 1, 3, 3, 2, 2)]
        )

    def test_each_property_has_its_own_prompt(self):
        save_stricter(self.prompt_sets, Property.STABILITY)
        self.service().run(
            AnalysisRunRequest(properties=[Property.OVERPOTENTIAL, Property.STABILITY], dois=[A])
        )

        self.assertEqual(self.langfuse.numbers("stability"), [1, 2])
        self.assertEqual(self.links(), [("overpotential", 1), ("stability", 2)])

    def assert_unlinked_with_one_warning(self, run, *mentioned):
        """`run()` completes, every Trace is unlinked, and one warning names `mentioned`."""
        with self.assertLogs(level="WARNING") as logs:
            result = run()
        self.assertEqual(result.state, "completed")
        self.assertEqual(result.summary()["failed"], 0)
        self.assertEqual(len(logs.records), 1, logs.output)
        for text in mentioned:
            self.assertIn(text, logs.output[0])
        self.assertEqual(set(self.links()), {(None, None)})

    def test_another_text_under_our_number_is_not_linked(self):
        self.run_version(1)
        self.forget_traces()
        old = self.prompt_sets.latest(Property.OVERPOTENTIAL)
        self.restart_backend()  # with a database that was reset
        self.prompt_sets = InMemoryPromptSetRepository(versions={Property.OVERPOTENTIAL: []})
        ours = self.prompt_sets.save(Property.OVERPOTENTIAL, old.text + "# new\n").version
        ours_tag = ours.tag

        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(1), "overpotential", ours_tag, f"version 1 ({old.tag})"
        )
        self.assertEqual(self.langfuse.numbers(), [1])

    def test_a_prompt_that_was_not_copied_from_here_is_not_linked(self):
        self.langfuse.prompts["overpotential"] = [
            {
                "name": "overpotential",
                "version": 1,
                "type": "text",
                "prompt": "Find it.",
                "config": [],
                "labels": [],
                "tags": [],
            }
        ]
        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(1), "overpotential", "version 1 (not copied from here)"
        )

    def test_a_version_deleted_in_langfuse_is_not_copied_under_another_number(self):
        save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        self.run_version(2)
        self.forget_traces()
        self.restart_backend()
        del self.langfuse.prompts["overpotential"][0]

        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(1), "overpotential", "v1+", "version 2 (v2+"
        )
        self.assertEqual(self.langfuse.numbers(), [2])

    def test_a_restored_text_under_another_number_is_not_linked(self):
        first = self.prompt_sets.latest(Property.OVERPOTENTIAL).text
        save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        self.prompt_sets.save(Property.OVERPOTENTIAL, first)
        self.run_version(3)
        self.forget_traces()
        self.restart_backend()
        del self.langfuse.prompts["overpotential"][0]

        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(1), "overpotential", "v1+", "version 3 (v3+"
        )

    def start_history_at(self, number):
        """One overpotential version, with this number; the other Properties keep theirs."""
        version = self.prompt_sets.latest(Property.OVERPOTENTIAL)
        self.prompt_sets = InMemoryPromptSetRepository(
            versions={
                Property.OVERPOTENTIAL: [version.model_copy(update={"number": number})],
                Property.STABILITY: self.prompt_sets.history(Property.STABILITY),
            }
        )

    def test_the_shipped_history_is_linked_after_a_placeholder_for_its_missing_start(self):
        self.prompt_sets = config_prompt_sets()
        (shipped,) = self.prompt_sets.history(Property.OVERPOTENTIAL)
        self.assertEqual(shipped.number, 2)
        self.run_version(2)

        placeholder, copy = self.langfuse.prompts["overpotential"]
        self.assertEqual((placeholder["version"], copy["version"]), (1, 2))
        self.assertIs(placeholder["config"]["placeholder"], True)
        self.assertIn("version 1", placeholder["prompt"][0]["content"])
        self.assertEqual(copy["config"]["tag"], shipped.tag)
        self.assertNotIn("placeholder", copy["config"])
        self.assertEqual(self.links(), [("overpotential", 2)] * 2)

    def test_a_placeholder_is_never_linked(self):
        self.start_history_at(2)
        self.run_version(2)
        self.forget_traces()
        self.restart_backend()
        self.prompt_sets = numbered_from_one()  # version 1 was imported later

        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(1), "overpotential", "version 1 (placeholder)"
        )

    def test_a_history_that_starts_far_from_one_is_neither_copied_nor_linked(self):
        self.start_history_at(21)
        self.run_version(21)
        self.assertEqual(self.langfuse.numbers(), list(range(1, 22)))
        self.forget_traces()
        self.restart_backend()
        self.langfuse.prompts.clear()

        self.start_history_at(22)
        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(22), "overpotential", "v22+", "no version"
        )
        self.assertEqual(self.langfuse.prompts, {})

    def test_a_version_added_by_someone_else_meanwhile_is_not_linked(self):
        for _ in range(2):
            save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        self.langfuse.number_skew = 1

        self.assert_unlinked_with_one_warning(
            lambda: self.run_version(3), "overpotential", "v3+", "version 2 (v1+"
        )
        self.assertEqual(self.langfuse.numbers(), [2])

    def test_one_mismatch_leaves_the_other_property_linked(self):
        self.start_history_at(1000)
        with self.assertLogs(level="WARNING") as logs:
            self.service().run(
                AnalysisRunRequest(
                    properties=[Property.OVERPOTENTIAL, Property.STABILITY], dois=[A]
                )
            )
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self.links(), [(None, None), ("stability", 1)])

    def run_everything(self):
        return self.service().run(AnalysisRunRequest())

    def test_a_langfuse_that_is_down_gives_one_warning_for_the_run(self):
        self.langfuse.close()

        self.assert_unlinked_with_one_warning(
            self.run_everything, *(prop.value for prop in Property)
        )

    def test_a_langfuse_that_refuses_is_asked_once_in_a_run_and_again_in_the_next(self):
        self.langfuse.status = 503
        with self.assertLogs(level="WARNING") as logs:
            self.run_everything()
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self.langfuse.requests, ["GET"])

        self.langfuse.status = None
        self.run_version(1)
        self.assertEqual(self.langfuse.numbers(), [1])

    def test_a_refusal_is_logged_by_its_status_alone(self):
        self.langfuse.status = 503
        with self.assertLogs(level="WARNING") as logs:
            self.run_version(1)
        self.assertIn("HTTP 503", logs.output[0])
        self.assertNotIn("content-type", logs.output[0].lower())

    def test_a_failure_leaves_a_property_copied_earlier_linked(self):
        self.run_version(1)
        self.forget_traces()
        self.langfuse.status = 503
        with self.assertLogs(level="WARNING") as logs:
            self.service().run(
                AnalysisRunRequest(
                    properties=[Property.STABILITY, Property.OVERPOTENTIAL],
                    dois=[A],
                    overwrite=True,
                )
            )

        self.assertEqual(len(logs.records), 1)
        self.assertNotIn("overpotential", logs.output[0])
        self.assertEqual(self.links(), [(None, None), ("overpotential", 1)])

    def test_a_slow_langfuse_gets_the_rest_of_a_long_history_in_a_later_run(self):
        for _ in range(4):
            save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        self.langfuse.delay = 0.2
        with patch.object(tracing, "PROMPT_COPY_LIMIT_S", 0.7, create=True):
            self.assert_unlinked_with_one_warning(lambda: self.run_version(5), "overpotential")
        copied = self.langfuse.numbers()
        self.assertLess(len(copied), 5)
        self.assertGreater(len(copied), 0)

        self.forget_traces()
        self.langfuse.delay = 0.0
        self.run_version(5)
        self.assertEqual(self.langfuse.numbers(), [1, 2, 3, 4, 5])
        self.assertEqual(self.links(), [("overpotential", 5)] * 2)

    def test_a_langfuse_that_refuses_new_versions_is_asked_to_store_one_once(self):
        self.langfuse.failing = ("POST",)
        self.langfuse.status = 503
        self.assert_unlinked_with_one_warning(self.run_everything, "HTTP 503")
        self.assertEqual(self.langfuse.requests.count("POST"), 1)

    def test_a_langfuse_that_does_not_answer_when_storing_holds_a_run_up_once(self):
        self.langfuse.failing = ("POST",)
        self.langfuse.delay = 2
        started = time.monotonic()
        with patch.object(tracing, "PROMPT_TIMEOUT_S", 0.4):
            self.assert_unlinked_with_one_warning(self.run_everything)
        self.assertEqual(self.langfuse.requests.count("POST"), 1)
        self.assertLess(time.monotonic() - started, 1.5)

    def test_a_prompt_that_langfuse_refuses_leaves_the_others_linked(self):
        for status in (400, 413, 422):
            with self.subTest(status):
                self.restart_backend()
                self.langfuse.prompts.clear()
                self.langfuse.refused = {"overpotential": status}
                with self.assertLogs(level="WARNING") as logs:
                    self.service().run(
                        AnalysisRunRequest(
                            properties=[Property.OVERPOTENTIAL, Property.STABILITY],
                            dois=[A],
                            overwrite=True,
                        )
                    )
                self.assertEqual(len(logs.records), 1)
                self.assertIn(f"HTTP {status}", logs.output[0])
                self.assertNotIn("stability", logs.output[0])
                self.assertEqual(self.links()[-2:], [(None, None), ("stability", 1)])

    def test_a_refused_read_is_about_langfuse_and_not_one_prompt(self):
        self.langfuse.status = 400
        self.assert_unlinked_with_one_warning(
            self.run_everything, "HTTP 400", *(prop.value for prop in Property)
        )
        self.assertEqual(self.langfuse.requests, ["GET"])

    def test_a_version_known_to_be_copied_does_not_wait_for_another_run(self):
        self.run_version(1)
        self.forget_traces()
        thread = threading.Thread(target=self.run_version, args=(1,))
        with tracing._prompts_lock:
            thread.start()
            thread.join(5)
            waited = thread.is_alive()
        thread.join()

        self.assertFalse(waited)
        self.assertEqual(self.links(), [("overpotential", 1)] * 2)

    def test_reads_stop_at_the_limit_too(self):
        self.run_everything()
        self.forget_traces()
        self.restart_backend()
        asked = len(self.langfuse.requests)
        self.langfuse.delay = 0.3
        with (
            patch.object(tracing, "PROMPT_COPY_LIMIT_S", 0.4),
            self.assertLogs(level="WARNING") as logs,
        ):
            self.service().run(AnalysisRunRequest(overwrite=True, dois=[A]))

        self.assertEqual(len(self.langfuse.requests) - asked, 2)
        self.assertEqual(len(logs.records), 1)
        self.assertNotIn("overpotential", logs.output[0])
        self.assertIn(("overpotential", 1), self.links())

    def test_waiting_for_another_run_to_copy_counts_towards_the_limit(self):
        with (
            patch.object(tracing, "PROMPT_COPY_LIMIT_S", 0.1),
            self.assertLogs(level="WARNING") as logs,
        ):
            thread = threading.Thread(target=self.run_version, args=(1,))
            with tracing._prompts_lock:
                thread.start()
                time.sleep(0.5)
            thread.join()

        self.assertEqual(len(logs.records), 1)
        self.assertEqual(self.langfuse.requests, [])

    def test_an_answer_that_is_not_langfuses_is_named_as_such(self):
        self.langfuse.raw = b"<html>"
        self.langfuse.failing = ()
        self.langfuse.prompts["overpotential"] = [{"version": 1}]
        self.assert_unlinked_with_one_warning(lambda: self.run_version(1), "not Langfuse's")

    def test_a_version_that_is_no_longer_stored_does_not_fail_the_run(self):
        save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        history = self.prompt_sets.history(Property.OVERPOTENTIAL)
        for left in ([], history[1:]):
            with (
                self.subTest(left=len(left)),
                patch.object(self.prompt_sets, "history", return_value=left),
            ):
                self.assert_unlinked_with_one_warning(
                    lambda: self.run_version(2), "overpotential", "version 2"
                )
        self.assertEqual(self.langfuse.requests, [])

    def test_a_langfuse_that_does_not_answer_holds_a_run_up_once_and_not_its_findings(self):
        self.langfuse.delay = 1
        with patch.object(tracing, "PROMPT_TIMEOUT_S", 0.4):
            runs = []
            self.assert_unlinked_with_one_warning(
                lambda: runs.append(self.run_everything()) or runs[0]
            )
        self.assertEqual(self.langfuse.requests, ["GET"])
        self.assertLess(max(outcome.duration_s for outcome in runs[0].outcomes), 0.4)

    def test_a_history_that_cannot_be_read_does_not_fail_the_run(self):
        with patch.object(self.prompt_sets, "history", side_effect=ValueError("unreadable")):
            self.assert_unlinked_with_one_warning(lambda: self.run_version(1), "unreadable")

    def test_with_tracing_off_the_history_is_not_even_read(self):
        with (
            patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": ""}),
            patch.object(self.prompt_sets, "history", side_effect=ValueError("unreadable")),
            self.assertNoLogs(level="WARNING"),
        ):
            self.run_version(1)
        self.assertEqual(self.langfuse.requests, [])

    def test_a_run_that_reuses_every_finding_copies_nothing(self):
        request = AnalysisRunRequest(properties=[Property.OVERPOTENTIAL])
        with patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": ""}):
            self.service().run(request)
        self.assertEqual(self.langfuse.requests, [])  # tracing was off
        run = self.service().run(request)

        self.assertEqual(run.summary()["reused"], 2)
        self.assertEqual(self.langfuse.requests, [])

    def test_runs_at_the_same_time_copy_each_version_once(self):
        for _ in range(4):
            save_stricter(self.prompt_sets, Property.OVERPOTENTIAL)
        self.langfuse.delay = 0.02
        threads = [threading.Thread(target=self.run_version, args=(5,)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(self.langfuse.numbers(), [1, 2, 3, 4, 5])
        # Only the run that copied asked what was there.
        self.assertEqual(self.langfuse.requests.count("GET"), 2)
        self.assertEqual(set(self.links()), {("overpotential", 5)})


class TrialPromptLinkTest(PromptLinkFixture, TrialFixture):
    def setUp(self):
        super().setUp()
        self.prompt_sets = numbered_from_one()

    def trial(self, **changes):
        return self.service().run(
            PromptTrialRequest(doi="10.1039/D3MH02090H", property=Property.OVERPOTENTIAL, **changes)
        )

    def test_a_trial_links_its_calls_to_the_version_it_used(self):
        self.save_marked("CHOSEN")
        self.save_marked("LATER")
        self.trial(version=2)

        self.assertEqual(self.langfuse.numbers(), [1, 2])
        self.assertEqual(self.links(), [("overpotential", 2)])

    def test_waiting_for_langfuse_is_not_part_of_the_duration(self):
        self.langfuse.delay = 1
        with (
            patch.object(tracing, "PROMPT_TIMEOUT_S", 0.4),
            self.assertLogs("infra.tracing", "WARNING") as logs,
        ):
            result = self.trial()

        self.assertEqual(len(logs.records), 1)
        self.assertLess(result.duration_s, 0.4)
        self.assertEqual(self.links(), [(None, None)])


if __name__ == "__main__":
    unittest.main()
