"""Langfuse tracing (infra/tracing.py): on only with all three LANGFUSE_* variables, chat and
OCR clients traced, embeddings never, and tracing failures never reach the caller.

No test talks to a Langfuse server: a fake `langfuse` package stands in for the SDK, or the real one
exports to memory."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import langfuse
import openai
from analysis import AnalysisRunRequest, AnalysisRunService, InMemoryAnalysisStore
from indexing import load_chunk_versions
from infra import tracing
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased
from vocabulary import AnalysisMethod, Property

from tests.fakes import config_prompt_sets
from tests.paths import REPO_ROOT
from tests.test_retrieval import DOI, RetrievalFixture
from tests.typed import ContractCase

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


class FakeObservation:
    """Stands in for the SDK's observation: it carries the id of the Trace it belongs to."""

    update_error: Exception | None = None

    def __init__(self, trace_id: str, input: Any):
        self.trace_id = trace_id
        self.input = input
        self.output: Any = None

    def update(self, *, output: Any) -> None:
        if self.update_error is not None:
            raise self.update_error
        self.output = output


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
        self.observations: list[FakeObservation] = []
        type(self).instances.append(self)

    def auth_check(self) -> bool:
        self.calls.append("auth_check")
        if isinstance(self.auth_result, Exception):
            raise self.auth_result
        return self.auth_result

    def flush(self) -> None:
        self.calls.append("flush")

    @contextlib.contextmanager
    def start_as_current_observation(self, *, name, as_type="span", input=None):
        self.calls.append(f"open {as_type} {name}")
        self.parents.append(trace.get_current_span().get_span_context())
        observation = FakeObservation(f"trace{len(self.parents)}", input)
        self.observations.append(observation)
        try:
            with TracerProvider().get_tracer("fake").start_as_current_span(name):
                yield observation
        except BaseException as error:
            self.calls.append(f"close {name} after {type(error).__name__}")
            raise
        self.calls.append(f"close {name}")

    def shutdown(self) -> None:
        self.calls.append("shutdown")
        if self.shutdown_error is not None:
            raise self.shutdown_error


PROPAGATED: list[dict] = []


@contextlib.contextmanager
def fake_propagate_attributes(**attributes):
    PROPAGATED.append(attributes)
    yield


def fake_sdk(langfuse_class: type = FakeLangfuse) -> dict[str, types.ModuleType]:
    langfuse: Any = types.ModuleType("langfuse")
    langfuse.Langfuse = langfuse_class
    langfuse.propagate_attributes = fake_propagate_attributes
    langfuse.LangfuseOtelSpanAttributes = types.SimpleNamespace(
        OBSERVATION_TYPE="langfuse.observation.type"
    )
    langfuse.is_default_export_span = lambda span: True
    langfuse_openai: Any = types.ModuleType("langfuse.openai")
    langfuse_openai.OpenAI = TracedOpenAI
    langfuse.openai = langfuse_openai
    return {"langfuse": langfuse, "langfuse.openai": langfuse_openai}


class TracingTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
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
        tracing._copied_prompts.clear()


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

    def test_a_call_gets_no_labels(self):
        self.assertEqual(tracing.call_labels("stability", {"attempt": 1}), {})

    def test_a_warning_does_nothing(self):
        with self.assertNoLogs("infra.tracing"):
            tracing.trace_warning("unusable-answer", "not JSON", {"attempt": 1})

    def test_no_prompt_is_copied_or_linked(self):
        copy = tracing.PromptCopy(number=1, tag="v1+a", text_hash="a", messages=[], config={})
        with self.assertNoLogs("infra.tracing"):
            self.assertEqual(tracing.link_prompts({"stability": [copy]}), {})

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

    def test_the_langfuse_client_carries_the_backend_version_as_release(self):
        with patch.object(tracing, "backend_version", return_value="1.2.3", create=True):
            tracing.start_tracing()
        self.assertEqual(FakeLangfuse.instances[0].kwargs.get("release"), "1.2.3")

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
        with tracing.trace_scope("analysis") as opened:
            self.assertIsNone(opened.id)  # a Trace no call could reach is never opened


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


class ClientRetriesTestCase(ContractCase):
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

    def test_the_sdks_own_switches_are_taken(self):
        # Otherwise the scores, sent after the rest of .env is loaded, differ from the Traces.
        with self.dotenv.open("a", encoding="utf-8") as file:
            file.write("LANGFUSE_TRACING_ENVIRONMENT=tuning\nLANGFUSE_TRACING_ENABLED=false\n")
        with without_langfuse_env():
            tracing.load_tracing_env(self.dotenv)
            self.assertEqual(os.environ.get("LANGFUSE_TRACING_ENVIRONMENT"), "tuning")
            self.assertEqual(os.environ.get("LANGFUSE_TRACING_ENABLED"), "false")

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
        with (
            self.assertNoLogs("infra.tracing"),
            tracing.trace_scope("analysis", session_id="run1") as opened,
        ):
            self.assertIsNone(opened.id)
            opened.set_output({"reported": True})  # does nothing


class TraceScopeTest(EnabledTracingTestCase):
    def propagate_with(self, fake) -> None:
        """Replace the fake SDK's `propagate_attributes`."""
        langfuse: Any = sys.modules["langfuse"]
        langfuse.propagate_attributes = fake

    def test_a_scope_yields_the_id_of_the_trace_it_opened(self):
        ids = []
        for doi in ("a", "b"):
            with tracing.trace_scope("analysis", metadata={"doi": doi}) as opened:
                ids.append(opened.id)
        self.assertEqual(ids, ["trace1", "trace2"])

    def test_a_scope_that_failed_to_open_yields_no_trace_id(self):
        def broken(**_):
            raise RuntimeError("bad attribute")

        self.propagate_with(broken)
        with self.assertLogs("infra.tracing", "WARNING"):
            with tracing.trace_scope("analysis") as opened:
                self.assertIsNone(opened.id)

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
                "prompt_version": "v3+abc",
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
                    "version": None,
                    "metadata": {
                        "doi": "10.1/x",
                        "temperature": 0.0,
                        "max_tokens": 2048,
                        "use_json_schema": True,
                        "top_p": "null",
                        "prompt_version": "v3+abc",
                    },
                    "tags": ["prompted", "m"],
                    "trace_name": "analysis",
                    "prompt": None,
                }
            ],
        )

    def test_a_scope_records_its_input_and_version(self):
        asked = {"doi": "10.1/x", "property": "stability"}
        with tracing.trace_scope("analysis", input=asked, version="v3"):
            pass
        self.assertEqual(FakeLangfuse.instances[0].observations[0].input, asked)
        self.assertEqual(PROPAGATED[0]["version"], "v3")

    def test_the_block_sets_the_output_of_its_trace(self):
        with tracing.trace_scope("analysis") as opened:
            opened.set_output({"reported": True})
        self.assertEqual(FakeLangfuse.instances[0].observations[0].output, {"reported": True})

    def test_a_failure_to_set_the_output_is_logged_once_and_not_raised(self):
        with (
            patch.object(FakeObservation, "update_error", RuntimeError("cannot encode")),
            self.assertLogs("infra.tracing", "WARNING") as logs,
        ):
            for _ in range(2):
                with tracing.trace_scope("analysis") as opened:
                    opened.set_output({"reported": True})
        self.assertEqual(len(logs.records), 1)

    def test_a_failure_to_add_a_warning_is_logged_once_and_not_raised(self):
        def broken(**_):
            raise RuntimeError("cannot encode")

        with (
            patch.object(FakeLangfuse, "create_event", broken, create=True),
            self.assertLogs("infra.tracing", "WARNING") as logs,
            tracing.trace_scope("analysis"),
        ):
            for _ in range(2):
                tracing.trace_warning("unusable-answer", "not JSON", {"attempt": 1})
        self.assertEqual(len(logs.records), 1)

    def test_an_error_in_the_block_closes_the_observation_and_passes_through(self):
        with self.assertRaises(KeyError), tracing.trace_scope("analysis"):
            raise KeyError("work failed")
        self.assertEqual(
            FakeLangfuse.instances[0].calls, ["open span analysis", "close analysis after KeyError"]
        )

    def test_a_failure_to_open_is_logged_once_and_the_block_still_runs(self):
        def broken(**_):
            raise RuntimeError("bad attribute")

        self.propagate_with(broken)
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

        self.propagate_with(failing_on_exit)
        with self.assertLogs("infra.tracing", "WARNING") as logs:
            with tracing.trace_scope("analysis"):
                pass
        self.assertEqual(len(logs.records), 1)

    def test_a_step_that_fails_to_open_or_close_is_logged_once_and_its_block_still_runs(self):
        @contextlib.contextmanager
        def failing_on_exit(*_, **__):
            yield FakeObservation("trace1", None)
            raise RuntimeError("export failed")

        def failing_to_open(*_, **__):
            raise RuntimeError("cannot encode")

        for failing in (failing_to_open, failing_on_exit):
            with (
                self.subTest(failing.__name__),
                patch.object(tracing, "_scope_failure_logged", False),
                self.assertLogs("infra.tracing", "WARNING") as logs,
                tracing.trace_scope("analysis"),
                patch.object(FakeLangfuse, "start_as_current_observation", failing),
            ):
                ran = []
                for part in ("a", "b"):
                    with tracing.trace_step("retrieval", "retriever") as step:
                        step.set_output([part])
                        ran.append(part)
                self.assertEqual(ran, ["a", "b"])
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
            with tracing.trace_scope("analysis") as opened:
                self.assertIsNone(opened.id)
        self.assertEqual(FakeLangfuse.instances, [])


class RealSdkTestCase(TracingTestCase):
    """The real SDK, whose spans are collected in memory instead of sent."""

    def setUp(self):
        super().setUp()
        # The SDK keeps one exporter per public key for the whole process.
        env = patch.dict(os.environ, {**ENV, "LANGFUSE_PUBLIC_KEY": f"pk-lf-{self.id()}"})
        env.start()
        self.addCleanup(env.stop)
        self.exporter = InMemorySpanExporter()
        in_memory = functools.partial(
            langfuse.Langfuse, span_exporter=self.exporter, tracer_provider=TracerProvider()
        )
        # Its OpenAI integration would patch `openai` for every later test.
        modules = patch.dict(sys.modules, {"langfuse.openai": fake_sdk()["langfuse.openai"]})
        for patcher in (patch.object(langfuse, "Langfuse", in_memory), modules):
            patcher.start()
            self.addCleanup(patcher.stop)

    def exported(self):
        tracing.stop_tracing()
        return self.exporter.get_finished_spans()


class RealSdkTraceTest(RealSdkTestCase):
    """What the real SDK exports for a Trace."""

    def test_a_trace_carries_its_attributes_input_and_output(self):
        with tracing.trace_scope(
            "analysis",
            input={"doi": "10.1/x", "property": "stability"},
            version="v3",
            session_id="run1",
            metadata={"prompt_version": "v3+abc"},
            tags=["prompted", "m", "stability"],
        ) as opened:
            opened.set_output({"reported": True})

        (span,) = self.exported()
        attributes = span.attributes
        self.assertEqual(format(span.context.trace_id, "032x"), opened.id)
        self.assertEqual(attributes["langfuse.trace.name"], "analysis")
        self.assertEqual(attributes["session.id"], "run1")
        self.assertEqual(attributes["langfuse.version"], "v3")
        self.assertEqual(attributes["langfuse.release"], tracing.backend_version())
        self.assertEqual(list(attributes["langfuse.trace.tags"]), ["prompted", "m", "stability"])
        self.assertEqual(json.loads(attributes["langfuse.trace.metadata.prompt_version"]), "v3+abc")
        self.assertEqual(
            json.loads(attributes["langfuse.observation.input"]),
            {"doi": "10.1/x", "property": "stability"},
        )
        self.assertEqual(json.loads(attributes["langfuse.observation.output"]), {"reported": True})
        self.assertTrue(span.status.is_unset)

    def assert_unrecorded(self):
        with tracing.trace_scope("analysis") as opened:
            self.assertIsNone(opened.id)  # a link to it would open nothing
            with tracing.trace_step("retrieval", "retriever") as step:
                self.assertIsNone(step.id)
                step.set_output([])
            opened.set_output({"reported": True})
        self.assertEqual(self.exported(), ())

    def test_a_trace_has_no_id_when_the_sdk_is_switched_off(self):
        with patch.dict(os.environ, {"LANGFUSE_TRACING_ENABLED": "false"}):
            self.assert_unrecorded()

    def test_a_sampled_out_trace_has_no_id(self):
        # The provider the SDK makes for LANGFUSE_SAMPLE_RATE=0. It ignores the rate when given one.
        sampling = TracerProvider(sampler=TraceIdRatioBased(0))
        client = functools.partial(langfuse.Langfuse, tracer_provider=sampling)
        with patch.object(langfuse, "Langfuse", client):
            self.assert_unrecorded()

    def test_an_error_in_the_block_marks_the_trace_with_its_message(self):
        with self.assertRaises(ValueError), tracing.trace_scope("analysis"):
            raise ValueError("no usable answer")

        (span,) = self.exported()
        status = span.status
        self.assertFalse(status.is_ok)
        self.assertIn("no usable answer", status.description)

    def test_a_warning_is_an_event_in_the_open_trace_which_stays_unmarked(self):
        with tracing.trace_scope("analysis") as opened:
            tracing.trace_warning("unusable-answer", "not JSON", {"page": 4, "attempt": 1})

        spans = {span.name: span for span in self.exported()}
        self.assertEqual(set(spans), {"analysis", "unusable-answer"})
        root, event = spans["analysis"], spans["unusable-answer"]
        self.assertEqual(format(event.context.trace_id, "032x"), opened.id)
        self.assertEqual(event.parent.span_id, root.context.span_id)
        attributes = event.attributes
        self.assertEqual(attributes["langfuse.observation.type"], "event")
        self.assertEqual(attributes["langfuse.observation.level"], "WARNING")
        self.assertEqual(attributes["langfuse.observation.status_message"], "not JSON")
        self.assertEqual(json.loads(attributes["langfuse.observation.metadata.page"]), 4)
        self.assertEqual(json.loads(attributes["langfuse.observation.metadata.attempt"]), 1)
        self.assertTrue(root.status.is_unset)
        self.assertNotIn("langfuse.observation.level", root.attributes)

    def test_a_step_is_an_observation_of_its_type_in_the_open_trace(self):
        with tracing.trace_scope("analysis") as opened:
            with tracing.trace_step(
                "retrieval", "retriever", input=["a query"], metadata={"retrieval_top_k": 8}
            ) as step:
                step.set_output([{"rank": 1}])
            with tracing.trace_step("after", "span"):
                pass

        spans = {span.name: span for span in self.exported()}
        self.assertEqual(set(spans), {"analysis", "retrieval", "after"})
        root, found = spans["analysis"], spans["retrieval"]
        self.assertEqual(format(found.context.trace_id, "032x"), opened.id)
        # The step is over when its block is: what follows is beside it, not in it.
        for name in ("retrieval", "after"):
            self.assertEqual(spans[name].parent.span_id, root.context.span_id)
        attributes = found.attributes
        self.assertEqual(attributes["langfuse.observation.type"], "retriever")
        self.assertEqual(json.loads(attributes["langfuse.observation.input"]), ["a query"])
        self.assertEqual(json.loads(attributes["langfuse.observation.output"]), [{"rank": 1}])
        self.assertEqual(json.loads(attributes["langfuse.observation.metadata.retrieval_top_k"]), 8)

    def test_an_error_in_a_step_marks_it_with_its_message_and_passes_through(self):
        with tracing.trace_scope("analysis"):
            with self.assertRaises(ValueError), tracing.trace_step("retrieval", "retriever"):
                raise ValueError("no such index")

        spans = {span.name: span for span in self.exported()}
        self.assertFalse(spans["retrieval"].status.is_ok)
        self.assertIn("no such index", spans["retrieval"].status.description)
        self.assertTrue(spans["analysis"].status.is_unset)

    def test_without_a_trace_a_step_does_nothing(self):
        # Not even inside a span that isn't ours, such as the server's request span.
        ambient = trace.NonRecordingSpan(
            trace.SpanContext(trace_id=0xA1, span_id=0xB2, is_remote=False)
        )
        with trace.use_span(ambient), tracing.trace_step("retrieval", "retriever") as step:
            self.assertIsNone(step.id)
            step.set_output([])
        with tracing.trace_scope("analysis"):
            pass
        with tracing.trace_step("retrieval", "retriever"):  # the Trace is closed again
            pass

        self.assertEqual([span.name for span in self.exported()], ["analysis"])

    def test_a_warning_shows_a_value_that_is_none(self):
        with tracing.trace_scope("analysis"):
            tracing.trace_warning("unusable-answer", "empty", {"finish_reason": None})

        event = next(span for span in self.exported() if span.name == "unusable-answer")
        shown = event.attributes.get("langfuse.observation.metadata.finish_reason")
        self.assertEqual(shown, '"null"')


class RetrievalTraceTest(RealSdkTestCase, RetrievalFixture):
    """What the real SDK exports for an Analysis Run with the Retrieval Method."""

    def test_no_retrieval_setting_is_too_long_for_any_shipped_chunk_version(self):
        self.embedder.model_name = "Qwen/Qwen3-Embedding-4B-GGUF:Q8_0"
        versions = load_chunk_versions(REPO_ROOT / "config" / "chunking.yaml")
        self.methods.versions = versions
        service = AnalysisRunService(
            self.renditions,
            config_prompt_sets(),
            self.asker,
            InMemoryAnalysisStore(),
            methods=self.methods,
        )
        with self.assertNoLogs("langfuse", "WARNING"):  # where it says that it drops a value
            for name in versions.versions:
                service.run(
                    AnalysisRunRequest(
                        method=AnalysisMethod.RETRIEVAL,
                        properties=[Property.OVERPOTENTIAL],
                        dois=[DOI],
                        chunking=name,
                        keyword_search=True,
                    )
                )

        prefix = "langfuse.trace.metadata."
        traces = [span.attributes for span in self.exported() if span.name == "analysis"]
        self.assertEqual(
            [list(attributes["langfuse.trace.tags"])[3:] for attributes in traces],
            [[f"chunks:{name}", "top_k:8", "keywords:on"] for name in versions.versions],
        )
        for version, attributes in zip(versions.versions.values(), traces, strict=True):
            with self.subTest(version.name):
                shown = {
                    name: json.loads(attributes.get(prefix + name, "null"))
                    for name in (
                        "chunk_version",
                        "chunk_settings",
                        "retrieval_top_k",
                        "keyword_search",
                        "embedding_model",
                    )
                }
                self.assertEqual(
                    shown,
                    {
                        "chunk_version": version.name,
                        "chunk_settings": version.settings,
                        "retrieval_top_k": 8,
                        "keyword_search": True,
                        "embedding_model": "Qwen/Qwen3-Embedding-4B-GGUF:Q8_0",
                    },
                )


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
