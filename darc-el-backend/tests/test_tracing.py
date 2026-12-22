"""Langfuse tracing (infra/tracing.py): on only with all three LANGFUSE_* variables, chat and
OCR clients traced, embeddings never, and tracing failures never reach the caller.

No test talks to a Langfuse server: a fake `langfuse` package stands in for the SDK."""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import openai
from infra import tracing
from opentelemetry import trace

ENV = {
    "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
    "LANGFUSE_SECRET_KEY": "sk-lf-test",
    "LANGFUSE_BASE_URL": "http://langfuse.invalid:3000",
}


def without_langfuse_env():
    """No LANGFUSE_* variable, whatever the developer's shell has."""
    cleared = {
        name: value for name, value in os.environ.items() if not name.startswith("LANGFUSE_")
    }
    return patch.dict(os.environ, cleared, clear=True)


class TracedOpenAI(openai.OpenAI):
    """Stands in for `langfuse.openai.OpenAI` (which, in the real SDK, patches `openai`)."""


class FakeSpan:
    def __init__(self, observation_type: str):
        self.attributes = {"langfuse.observation.type": observation_type}


class FakeLangfuse:
    """Stands in for `langfuse.Langfuse`; records what it is asked."""

    instances: list[FakeLangfuse]
    auth_result: bool | Exception = True
    shutdown_error: Exception | None = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls: list[str] = []
        # The OTel span current as each observation opens: the real SDK nests under it.
        self.parents: list[trace.SpanContext] = []
        type(self).instances.append(self)

    def auth_check(self) -> bool:
        self.calls.append("auth_check")
        if isinstance(self.auth_result, Exception):
            raise self.auth_result
        return self.auth_result

    def flush(self) -> None:
        self.calls.append("flush")

    @contextlib.contextmanager
    def start_as_current_observation(self, *, name, as_type="span"):
        self.calls.append(f"open {as_type} {name}")
        self.parents.append(trace.get_current_span().get_span_context())
        # The SDK's observation carries the id of the Trace it belongs to.
        observation = types.SimpleNamespace(trace_id=f"trace{len(self.parents)}")
        try:
            yield observation
        except BaseException as error:
            self.calls.append(f"close {name} after {type(error).__name__}")
            raise
        self.calls.append(f"close {name}")

    def shutdown(self) -> None:
        self.calls.append("shutdown")
        if self.shutdown_error is not None:
            raise self.shutdown_error

    # Pages of observations `iter_observation_pages` yields, and an error it raises after them.
    observation_pages: list[list[types.SimpleNamespace]] = []
    observations_error: Exception | None = None

    def iter_observation_pages(self, **query):
        self.calls.append("iter_observation_pages")
        self.query = query
        for page in self.observation_pages:
            yield types.SimpleNamespace(data=page)
        if self.observations_error is not None:
            raise self.observations_error


PROPAGATED: list[dict] = []


@contextlib.contextmanager
def fake_propagate_attributes(**attributes):
    PROPAGATED.append(attributes)
    yield


def fake_sdk(langfuse_class: type = FakeLangfuse) -> dict[str, types.ModuleType]:
    langfuse = types.ModuleType("langfuse")
    langfuse.Langfuse = langfuse_class
    langfuse.propagate_attributes = fake_propagate_attributes
    langfuse.LangfuseOtelSpanAttributes = types.SimpleNamespace(
        OBSERVATION_TYPE="langfuse.observation.type"
    )
    langfuse.is_default_export_span = lambda span: True
    langfuse_openai = types.ModuleType("langfuse.openai")
    langfuse_openai.OpenAI = TracedOpenAI
    langfuse.openai = langfuse_openai
    return {"langfuse": langfuse, "langfuse.openai": langfuse_openai}


class TracingTestCase(unittest.TestCase):
    def setUp(self):
        # Each test starts with no Langfuse client set up.
        for name in (
            "_langfuse",
            "_setup_failed",
            "_scope_failure_logged",
            "_openai_failure_logged",
        ):
            patcher = patch.object(tracing, name, None if name == "_langfuse" else False)
            patcher.start()
            self.addCleanup(patcher.stop)
        PROPAGATED.clear()


class DisabledTracingTestCase(TracingTestCase):
    def setUp(self):
        super().setUp()
        env = without_langfuse_env()
        env.start()
        self.addCleanup(env.stop)
        # Importing the SDK now fails, so any attempt to load it shows up as an error.
        modules = patch.dict(sys.modules, {"langfuse": None, "langfuse.openai": None})
        modules.start()
        self.addCleanup(modules.stop)


class DisabledTracingTest(DisabledTracingTestCase):
    def test_tracing_is_off_without_the_variables(self):
        self.assertFalse(tracing.tracing_enabled())

    def test_each_of_the_three_variables_is_needed(self):
        for missing in ENV:
            with self.subTest(missing=missing):
                with patch.dict(os.environ, {**ENV, missing: " "}):
                    self.assertFalse(tracing.tracing_enabled())

    def test_a_traced_client_is_plain_openai_and_langfuse_is_never_loaded(self):
        client = tracing.openai_client("http://local:8080/v1", "not-needed", traced=True)
        self.assertIs(type(client), openai.OpenAI)
        self.assertEqual(str(client.base_url), "http://local:8080/v1/")

    def test_calls_are_not_traced_and_langfuse_is_never_loaded(self):
        self.assertFalse(tracing.calls_are_traced())

    def test_start_and_stop_do_nothing(self):
        with self.assertNoLogs("infra.tracing"):
            tracing.start_tracing()
            tracing.stop_tracing()


class EnabledTracingTestCase(TracingTestCase):
    langfuse_class: type = FakeLangfuse

    def setUp(self):
        super().setUp()
        env = patch.dict(os.environ, ENV)
        env.start()
        self.addCleanup(env.stop)
        FakeLangfuse.instances = []
        FakeLangfuse.auth_result = True
        FakeLangfuse.shutdown_error = None
        FakeLangfuse.observation_pages = []
        FakeLangfuse.observations_error = None
        modules = patch.dict(sys.modules, fake_sdk(self.langfuse_class))
        modules.start()
        self.addCleanup(modules.stop)


class EnabledTracingTest(EnabledTracingTestCase):
    def test_tracing_is_on_with_all_three_variables(self):
        self.assertTrue(tracing.tracing_enabled())

    def test_a_traced_client_is_the_langfuse_client(self):
        client = tracing.openai_client("http://local:8080/v1", "key", traced=True)
        self.assertIsInstance(client, TracedOpenAI)
        self.assertEqual((str(client.base_url), client.api_key), ("http://local:8080/v1/", "key"))

    def test_calls_are_traced(self):
        self.assertTrue(tracing.calls_are_traced())

    def test_an_untraced_client_is_plain_openai(self):
        client = tracing.openai_client("http://local:8080/v1", "key", traced=False)
        self.assertIs(type(client), openai.OpenAI)

    def test_one_langfuse_client_is_set_up_for_every_traced_client(self):
        tracing.openai_client("http://a/v1", "key", traced=True)
        tracing.openai_client("http://b/v1", "key", traced=True)
        self.assertEqual(len(FakeLangfuse.instances), 1)

    def test_embedding_observations_are_never_exported(self):
        # The SDK's OpenAI integration patches `openai` for every client, so an untraced
        # client's embedding calls still make spans: the export filter drops them.
        tracing.openai_client("http://a/v1", "key", traced=True)
        export = FakeLangfuse.instances[0].kwargs["should_export_span"]
        self.assertFalse(export(FakeSpan("embedding")))
        self.assertTrue(export(FakeSpan("generation")))


class MissingOpenAiIntegrationTest(EnabledTracingTestCase):
    """The Langfuse client is set up, but its OpenAI client can't be loaded."""

    def setUp(self):
        super().setUp()
        modules = patch.dict(sys.modules, {"langfuse.openai": None})
        modules.start()
        self.addCleanup(modules.stop)

    def test_calls_are_not_traced(self):
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            self.assertFalse(tracing.calls_are_traced())
            self.assertFalse(tracing.calls_are_traced())
        self.assertEqual(len(logs.records), 1)
        with tracing.trace_scope("analysis") as trace_id:
            self.assertIsNone(trace_id)  # a Trace no call could reach is never opened


class BrokenLangfuse(FakeLangfuse):
    def __init__(self, **kwargs):
        raise RuntimeError("cannot set up")


class BrokenSdkTest(EnabledTracingTestCase):
    langfuse_class = BrokenLangfuse

    def test_a_traced_client_falls_back_to_plain_openai(self):
        with self.assertLogs("infra.tracing", "WARNING"):
            client = tracing.openai_client("http://a/v1", "key", traced=True)
        self.assertIs(type(client), openai.OpenAI)

    def test_calls_are_not_traced(self):
        with self.assertLogs("infra.tracing", "WARNING"):
            self.assertFalse(tracing.calls_are_traced())

    def test_start_and_stop_still_do_not_raise(self):
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            tracing.start_tracing()
            tracing.stop_tracing()
        self.assertEqual(len(logs.records), 1)

    def test_the_failure_is_logged_once_however_many_clients_are_built(self):
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            tracing.start_tracing()
            for _ in range(3):
                tracing.openai_client("http://a/v1", "key", traced=True)
        self.assertEqual(len(logs.records), 1)


class StartAndStopTest(EnabledTracingTestCase):
    def test_start_checks_the_keys_quietly_when_langfuse_answers(self):
        with self.assertNoLogs("infra.tracing"):
            tracing.start_tracing()
        self.assertEqual(FakeLangfuse.instances[0].calls, ["auth_check"])

    def test_start_warns_once_when_the_auth_check_fails(self):
        for result in (False, ConnectionError("refused")):
            with self.subTest(result=result):
                FakeLangfuse.auth_result = result
                with self.assertLogs("infra.tracing", "WARNING") as logs:
                    tracing.start_tracing()
                self.assertEqual(len(logs.records), 1)
                self.assertIn("unreachable", logs.output[0])
                self.assertIn(ENV["LANGFUSE_BASE_URL"], logs.output[0])

    def test_the_client_start_sets_up_is_the_one_traced_clients_use(self):
        tracing.start_tracing()
        tracing.openai_client("http://a/v1", "key", traced=True)
        self.assertEqual(len(FakeLangfuse.instances), 1)

    def test_stop_flushes_and_shuts_down(self):
        tracing.start_tracing()
        tracing.stop_tracing()
        self.assertEqual(FakeLangfuse.instances[0].calls, ["auth_check", "flush", "shutdown"])

    def test_stop_does_not_raise_when_shutdown_fails(self):
        FakeLangfuse.shutdown_error = RuntimeError("export failed")
        tracing.start_tracing()
        with self.assertLogs("infra.tracing", "WARNING"):
            tracing.stop_tracing()

    def test_stop_without_a_client_sets_none_up(self):
        tracing.stop_tracing()
        self.assertEqual(FakeLangfuse.instances, [])


def live_registry(client_factory=None):
    """The Model Registry of tests.fakes (chat-a, bare, embed, ocr-a), building real clients
    unless given a client factory."""
    from infra.llm import OpenAIClientService

    from tests.fakes import parameter_registry

    service, _ = parameter_registry()
    return OpenAIClientService(
        registry_config=service.registry_config, client_factory=client_factory
    )


class RegistryClientsTest(EnabledTracingTestCase):
    def test_chat_and_ocr_models_get_traced_clients_and_embedding_models_plain_ones(self):
        registry = live_registry()
        self.assertIsInstance(registry.get_client("chat-a"), TracedOpenAI)
        self.assertIsInstance(registry.get_client("bare"), TracedOpenAI)
        self.assertIsInstance(registry.get_client("ocr-a"), TracedOpenAI)
        self.assertIs(type(registry.get_client("embed")), openai.OpenAI)

    def test_a_client_factory_client_is_never_wrapped(self):
        built = object()
        for env in (patch.dict(os.environ, ENV), without_langfuse_env()):
            with self.subTest(enabled=env.values == ENV), env:
                registry = live_registry(lambda base_url, api_key: built)
                for model in ("chat-a", "ocr-a", "embed"):
                    self.assertIs(registry.get_client(model), built)
        self.assertEqual(FakeLangfuse.instances, [])


class UrlOverrideClientsTest(EnabledTracingTestCase):
    def test_chat_and_ocr_urls_get_traced_clients_and_the_embedding_url_a_plain_one(self):
        from workspace import LlmModels

        models = LlmModels(
            live_registry,
            chat_url="http://localhost:1235",
            embed_url="http://localhost:8201",
            ocr_url="http://localhost:8200",
        )
        self.assertIsInstance(models.asker(None).client, TracedOpenAI)
        self.assertIsInstance(models.ocr().client, TracedOpenAI)
        self.assertIs(type(models.embedder().client), openai.OpenAI)


class ClientRetriesTestCase:
    """Chat clients don't retry by themselves (PropertyAsker does); OCR and embedding clients
    keep the OpenAI client's default."""

    def test_registry_clients(self):
        from infra.llm import OpenAIClientService
        from infra.llm_registry import parse_registry

        from tests.fakes import CHAT_PARAMETERS, parameter_registry

        config = parameter_registry()[0].registry_config.model_dump()
        config["models"]["roleless-chat"] = {"provider": "local", "parameters": CHAT_PARAMETERS}
        registry = OpenAIClientService(registry_config=parse_registry(config))
        for model, retries in {
            "chat-a": 0,
            "roleless-chat": 0,
            "bare": openai.DEFAULT_MAX_RETRIES,  # no chat parameters: can't be asked
            "ocr-a": openai.DEFAULT_MAX_RETRIES,
            "embed": openai.DEFAULT_MAX_RETRIES,
        }.items():
            with self.subTest(model):
                self.assertEqual(registry.get_client(model).max_retries, retries)

    def test_url_clients(self):
        from workspace import LlmModels

        models = LlmModels(
            live_registry,
            chat_url="http://localhost:1235",
            embed_url="http://localhost:8201",
            ocr_url="http://localhost:8200",
        )
        self.assertEqual(models.asker(None).client.max_retries, 0)
        self.assertEqual(models.ocr().client.max_retries, openai.DEFAULT_MAX_RETRIES)
        self.assertEqual(models.embedder().client.max_retries, openai.DEFAULT_MAX_RETRIES)


class TracedClientRetriesTest(ClientRetriesTestCase, EnabledTracingTestCase):
    pass


class PlainClientRetriesTest(ClientRetriesTestCase, DisabledTracingTestCase):
    pass


class DisabledRegistryClientsTest(DisabledTracingTestCase):
    def test_every_model_gets_a_plain_client(self):
        registry = live_registry()
        for model in ("chat-a", "ocr-a", "embed"):
            self.assertIs(type(registry.get_client(model)), openai.OpenAI)


class TracingEnvFromDotenvTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dotenv = Path(temp.name) / ".env"
        self.dotenv.write_text(
            "LANGFUSE_PUBLIC_KEY=pk-from-file\nLANGFUSE_SECRET_KEY=sk-from-file\n"
            "LANGFUSE_BASE_URL=http://from-file:3000\nLANGFUSE_SALT=salt\nNEO4J_URI=bolt://x\n",
            encoding="utf-8",
        )

    def test_only_the_tracing_variables_are_taken(self):
        with without_langfuse_env(), patch.dict(os.environ, {}):
            os.environ.pop("NEO4J_URI", None)
            tracing.load_tracing_env(self.dotenv)
            self.assertEqual(os.environ["LANGFUSE_PUBLIC_KEY"], "pk-from-file")
            self.assertEqual(os.environ["LANGFUSE_BASE_URL"], "http://from-file:3000")
            self.assertNotIn("LANGFUSE_SALT", os.environ)
            self.assertNotIn("NEO4J_URI", os.environ)

    def test_a_variable_already_set_wins_even_when_empty(self):
        with without_langfuse_env(), patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": ""}):
            tracing.load_tracing_env(self.dotenv)
            self.assertEqual(os.environ["LANGFUSE_PUBLIC_KEY"], "")
            self.assertFalse(tracing.tracing_enabled())

    def test_a_missing_file_changes_nothing(self):
        with without_langfuse_env():
            tracing.load_tracing_env(self.dotenv.with_name("absent.env"))
            self.assertFalse(tracing.tracing_enabled())


LINK_ENV = {"LANGFUSE_UI_URL": "http://localhost:3000", "LANGFUSE_PROJECT_ID": "proj-1"}


class LangfuseLinksTest(unittest.TestCase):
    def links_with(self, env):
        with without_langfuse_env(), patch.dict(os.environ, env):
            return tracing.session_url("abc123"), tracing.trace_url("t1")

    def test_both_links_point_into_the_project(self):
        self.assertEqual(
            self.links_with(LINK_ENV),
            (
                "http://localhost:3000/project/proj-1/sessions/abc123",
                "http://localhost:3000/project/proj-1/traces/t1",
            ),
        )

    def test_the_ui_url_falls_back_to_the_base_url(self):
        env = {"LANGFUSE_BASE_URL": "http://langfuse.host:3000", "LANGFUSE_PROJECT_ID": "proj-1"}
        self.assertEqual(
            self.links_with(env),
            (
                "http://langfuse.host:3000/project/proj-1/sessions/abc123",
                "http://langfuse.host:3000/project/proj-1/traces/t1",
            ),
        )

    def test_no_link_without_a_ui_url_or_base_url(self):
        self.assertEqual(self.links_with({"LANGFUSE_PROJECT_ID": "proj-1"}), (None, None))

    def test_no_link_without_a_project_id(self):
        env = {"LANGFUSE_UI_URL": "http://localhost:3000", "LANGFUSE_BASE_URL": "http://b:3000"}
        self.assertEqual(self.links_with(env), (None, None))

    def test_links_ignore_the_tracing_keys(self):
        self.assertEqual(self.links_with(LINK_ENV), self.links_with({**ENV, **LINK_ENV}))
        self.assertIsNotNone(self.links_with(LINK_ENV)[0])

    def test_a_trailing_slash_is_ignored_and_ids_are_url_encoded(self):
        env = {**LINK_ENV, "LANGFUSE_UI_URL": "http://localhost:3000/"}
        with without_langfuse_env(), patch.dict(os.environ, env):
            self.assertEqual(
                tracing.session_url("run 1/a?b"),
                "http://localhost:3000/project/proj-1/sessions/run%201%2Fa%3Fb",
            )
            self.assertEqual(
                tracing.trace_url("t#1"), "http://localhost:3000/project/proj-1/traces/t%231"
            )

    def test_the_link_variables_come_from_dotenv_too(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        dotenv = Path(temp.name) / ".env"
        dotenv.write_text(
            "LANGFUSE_UI_URL=http://ui-from-file:3000\nLANGFUSE_PROJECT_ID=proj-file\n",
            encoding="utf-8",
        )
        with without_langfuse_env():
            tracing.load_tracing_env(dotenv)
            self.assertEqual(
                tracing.session_url("abc123"),
                "http://ui-from-file:3000/project/proj-file/sessions/abc123",
            )
            self.assertFalse(tracing.tracing_enabled())


def observation(trace_id, doi, minute=0, name="analysis"):
    """A root observation as Langfuse lists it: the Trace's metadata is on it."""
    return types.SimpleNamespace(
        trace_id=trace_id,
        name=name,
        start_time=datetime(2026, 1, 1, 12, minute, tzinfo=timezone.utc),
        metadata=None if doi is None else {"doi": doi, "run_id": "run1"},
    )


class DisabledTraceLookupTest(DisabledTracingTestCase):
    def test_langfuse_cannot_be_asked_without_the_keys(self):
        for ask in (
            tracing.check_reachable,
            lambda: tracing.session_traces("run1", "analysis", "doi"),
        ):
            with self.subTest(ask=ask), self.assertRaises(tracing.TracingUnavailable) as caught:
                ask()
            self.assertIn("LANGFUSE_PUBLIC_KEY", str(caught.exception))


class BrokenSdkTraceLookupTest(EnabledTracingTestCase):
    langfuse_class = BrokenLangfuse

    def test_langfuse_cannot_be_asked_when_its_client_cannot_be_set_up(self):
        with self.assertLogs("infra.tracing", "WARNING"):
            with self.assertRaises(tracing.TracingUnavailable):
                tracing.check_reachable()
        with self.assertRaises(tracing.TracingUnavailable):
            tracing.session_traces("run1", "analysis", "doi")


class TraceLookupTest(EnabledTracingTestCase):
    def test_langfuse_is_reachable_when_it_accepts_the_keys(self):
        tracing.check_reachable()
        self.assertEqual(FakeLangfuse.instances[0].calls, ["auth_check"])

    def test_langfuse_is_unavailable_when_it_refuses_the_keys_or_does_not_answer(self):
        for result in (False, ConnectionError("refused")):
            with self.subTest(result=result):
                FakeLangfuse.auth_result = result
                with self.assertRaises(tracing.TracingUnavailable) as caught:
                    tracing.check_reachable()
                self.assertIn(ENV["LANGFUSE_BASE_URL"], str(caught.exception))

    def test_the_traces_of_a_session_are_its_named_root_observations_over_every_page(self):
        FakeLangfuse.observation_pages = [
            [observation("t1", "10.1/a", minute=1), observation("t2", "10.1/b", minute=2)],
            [],  # a page can be empty before the end
            [observation("t3", None, minute=3), observation("t1", "10.1/a", minute=1)],
        ]

        traces = tracing.session_traces("run1", "analysis", "doi")

        def at(minute):
            return datetime(2026, 1, 1, 12, minute, tzinfo=timezone.utc)

        self.assertEqual(
            traces,
            [
                tracing.TraceRef("t1", "analysis", at(1), metadata_value="10.1/a"),
                tracing.TraceRef("t2", "analysis", at(2), metadata_value="10.1/b"),
                tracing.TraceRef("t3", "analysis", at(3), metadata_value=None),
            ],
        )
        query = FakeLangfuse.instances[0].query
        self.assertEqual(
            {name: query.get(name) for name in ("session_id", "name", "is_root_observation")},
            {"session_id": "run1", "name": "analysis", "is_root_observation": True},
        )
        self.assertIn("metadata", query["fields"])

    def test_a_failure_while_listing_is_unavailable(self):
        FakeLangfuse.observation_pages = [[observation("t1", "10.1/a")]]
        FakeLangfuse.observations_error = ConnectionError("reset")
        with self.assertRaises(tracing.TracingUnavailable):
            tracing.session_traces("run1", "analysis", "doi")


class TracingActiveTest(EnabledTracingTestCase):
    def test_tracing_starts_before_and_stops_after_even_when_the_body_fails(self):
        with self.assertRaises(KeyError), tracing.tracing_active():
            self.assertEqual(FakeLangfuse.instances[0].calls, ["auth_check"])
            raise KeyError("command failed")
        self.assertEqual(FakeLangfuse.instances[0].calls, ["auth_check", "flush", "shutdown"])


class DisabledTraceScopeTest(DisabledTracingTestCase):
    def test_a_scope_does_nothing_and_never_loads_langfuse(self):
        with self.assertNoLogs("infra.tracing"):
            with tracing.trace_scope("analysis", session_id="run1", metadata={"doi": "x"}):
                ran = True
        self.assertTrue(ran)
        self.assertEqual(PROPAGATED, [])

    def test_an_error_in_the_block_passes_through(self):
        with self.assertRaises(KeyError), tracing.trace_scope("analysis"):
            raise KeyError("work failed")

    def test_a_scope_yields_no_trace_id(self):
        with tracing.trace_scope("analysis", session_id="run1") as trace_id:
            self.assertIsNone(trace_id)


class TraceScopeTest(EnabledTracingTestCase):
    def test_a_scope_yields_the_id_of_the_trace_it_opened(self):
        ids = []
        for doi in ("a", "b"):
            with tracing.trace_scope("analysis", metadata={"doi": doi}) as trace_id:
                ids.append(trace_id)
        self.assertEqual(ids, ["trace1", "trace2"])

    def test_a_scope_that_failed_to_open_yields_no_trace_id(self):
        def broken(**_):
            raise RuntimeError("bad attribute")

        sys.modules["langfuse"].propagate_attributes = broken
        with self.assertLogs("infra.tracing", "WARNING"):
            with tracing.trace_scope("analysis") as trace_id:
                self.assertIsNone(trace_id)

    def test_a_scope_is_one_root_observation_carrying_the_trace_attributes(self):
        with tracing.trace_scope(
            "analysis",
            session_id="run1",
            metadata={
                "doi": "10.1/x",
                "temperature": 0.0,
                "max_tokens": 2048,
                "use_json_schema": True,
                "top_p": None,
                "prompt_versions": {"overpotential": "v3+abc"},
            },
            tags=["prompted", "m"],
        ):
            self.assertEqual(FakeLangfuse.instances[0].calls, ["open span analysis"])

        self.assertEqual(FakeLangfuse.instances[0].calls, ["open span analysis", "close analysis"])
        self.assertEqual(
            PROPAGATED,
            [
                {
                    "session_id": "run1",
                    "metadata": {
                        "doi": "10.1/x",
                        "temperature": 0.0,
                        "max_tokens": 2048,
                        "use_json_schema": True,
                        "top_p": "null",
                        "prompt_versions.overpotential": "v3+abc",
                    },
                    "tags": ["prompted", "m"],
                    "trace_name": "analysis",
                }
            ],
        )

    def test_an_error_in_the_block_closes_the_observation_and_passes_through(self):
        with self.assertRaises(KeyError), tracing.trace_scope("analysis"):
            raise KeyError("work failed")
        self.assertEqual(
            FakeLangfuse.instances[0].calls, ["open span analysis", "close analysis after KeyError"]
        )

    def test_a_failure_to_open_is_logged_once_and_the_block_still_runs(self):
        def broken(**_):
            raise RuntimeError("bad attribute")

        sys.modules["langfuse"].propagate_attributes = broken
        ran = []
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            for doi in ("a", "b"):
                with tracing.trace_scope("analysis", metadata={"doi": doi}):
                    ran.append(doi)
        self.assertEqual(ran, ["a", "b"])
        self.assertEqual(len(logs.records), 1)
        # The observation already opened is closed again.
        self.assertEqual(FakeLangfuse.instances[0].calls.count("close analysis"), 2)

    def test_a_failure_to_close_is_logged_and_not_raised(self):
        @contextlib.contextmanager
        def failing_on_exit(**_):
            yield
            raise RuntimeError("export failed")

        sys.modules["langfuse"].propagate_attributes = failing_on_exit
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            with tracing.trace_scope("analysis"):
                pass
        self.assertEqual(len(logs.records), 1)

    def test_a_scope_is_a_new_trace_even_inside_another_span(self):
        # The server's request span is current when a Background Operation starts, and its
        # worker thread inherits it: every Document's Trace would nest under it, in one trace.
        ambient = trace.NonRecordingSpan(
            trace.SpanContext(trace_id=0xA1, span_id=0xB2, is_remote=False)
        )
        with trace.use_span(ambient):
            for doi in ("a", "b"):
                with tracing.trace_scope("analysis", metadata={"doi": doi}):
                    pass
            self.assertIs(trace.get_current_span(), ambient)
        self.assertEqual(
            [parent.is_valid for parent in FakeLangfuse.instances[0].parents], [False, False]
        )

    def test_without_a_langfuse_client_a_scope_does_nothing(self):
        with patch.object(tracing, "_setup_failed", True):
            with tracing.trace_scope("analysis") as trace_id:
                self.assertIsNone(trace_id)
        self.assertEqual(FakeLangfuse.instances, [])


class WiringTest(unittest.TestCase):
    """The server and both CLIs start tracing before their work and stop it after."""

    def setUp(self):
        self.events: list[str] = []
        for name in ("start_tracing", "stop_tracing"):
            patcher = patch.object(tracing, name, lambda name=name: self.events.append(name))
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_server_lifespan(self):
        from fastapi.testclient import TestClient

        import main

        with patch("main.load_dotenv", lambda **_: self.events.append("load_dotenv")):
            with TestClient(main.app):
                self.assertEqual(self.events, ["load_dotenv", "start_tracing"])
        self.assertEqual(self.events, ["load_dotenv", "start_tracing", "stop_tracing"])

    def test_the_cli_commands(self):
        import analyze_cli
        import extract_cli

        def command(*_):
            self.events.append("command")
            return 0

        def no_workspace(_):
            return contextlib.nullcontext()

        with (
            patch.object(tracing, "load_tracing_env", lambda path: self.events.append(path.name)),
            patch.object(analyze_cli, "workspace_from_args", no_workspace),
            patch.object(analyze_cli, "cmd_documents", command),
        ):
            self.assertEqual(analyze_cli.main(["documents"]), 0)
        self.assertEqual(self.events, [".env", "start_tracing", "command", "stop_tracing"])

        self.events.clear()
        with (
            patch.object(tracing, "load_tracing_env", lambda path: self.events.append(path.name)),
            patch.object(extract_cli, "extract_all", command),
        ):
            self.assertEqual(extract_cli.main(["--source", "x", "--out", "y"]), 0)
        self.assertEqual(self.events, [".env", "start_tracing", "command", "stop_tracing"])


if __name__ == "__main__":
    unittest.main()
