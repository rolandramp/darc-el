"""The Model Registry: the file format, keys, Provider Status and the HTTP routes that edit it."""

from __future__ import annotations

import tempfile
import traceback
import unittest
from pathlib import Path

import httpx
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from infra.background_operations import BackgroundOperations
from infra.errors import Conflict, NotConfigured, NotFound, install_error_handlers
from infra.llm import LLMRegistryFileConfig, OpenAIClientService, resolve_api_key
from infra.llm_probe import listed_model_names, probe_providers, registry_status
from infra.llm_registry import LlmRegistryFile, parse_registry, registry_document
from infra.routes import router

from tests.typed import present

REPO_REGISTRY = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"
CHAT = {
    "temperature": 0.0,
    "max_tokens": 2048,
    "use_json_schema": True,
    "top_p": None,
    "reasoning_effort": None,
    "seed": None,
    "presence_penalty": None,
    "top_k": None,
    "request_timeout": 600,
}
OCR = {"temperature": 0.0, "max_tokens": 16384, "request_timeout": 600}


def registry(**changes):
    raw = {
        "default_model": "local-chat",
        "default_embedding_model": "local-embed",
        "providers": {
            "local": {"base_url": "http://local:8080"},
            "cloud": {
                "base_url": "https://cloud.example/v1",
                "api_key": "${CLOUD_KEY}",
                "requires_key": True,
            },
        },
        "models": {
            "local-chat": {"provider": "local", "role": "chat", "parameters": dict(CHAT)},
            "local-embed": {"provider": "local", "role": "embedding"},
            "cloud-chat": {"provider": "cloud", "role": "chat", "parameters": dict(CHAT)},
        },
    }
    raw.update(changes)
    return raw


class RegistryFormatTests(unittest.TestCase):
    def test_the_repository_registry_is_valid(self):
        config = LlmRegistryFile(REPO_REGISTRY, secrets_path="unused").load()
        self.assertEqual(config.default_ocr_model, "ATH-MaaS/OvisOCR3-GGUF:Q4_K_M")
        self.assertTrue(config.providers["openai"].requires_key)
        self.assertEqual(config.models_of("openai"), [])
        self.assertNotIn("gpt-4", config.models)
        self.assertNotIn("claude-3-sonnet", config.models)

    def test_a_plain_text_key_is_refused(self):
        raw = registry()
        raw["providers"]["cloud"]["api_key"] = "sk-live-123"
        with self.assertRaisesRegex(ValueError, r"\$\{VAR\}"):
            parse_registry(raw)

    def test_a_model_of_an_unregistered_provider_is_refused(self):
        raw = registry()
        raw["models"]["stray"] = {"provider": "nowhere"}
        with self.assertRaisesRegex(ValueError, "Provider 'nowhere'"):
            parse_registry(raw)

    def test_a_default_must_be_registered(self):
        with self.assertRaisesRegex(ValueError, "default chat model 'gone' is not a registered"):
            parse_registry(registry(default_model="gone"))

    def test_a_default_must_have_its_role(self):
        with self.assertRaisesRegex(ValueError, "has the role chat, not embedding"):
            parse_registry(registry(default_embedding_model="local-chat"))

    def test_provider_names_are_restricted(self):
        raw = registry()
        raw["providers"]["Bad Name"] = {"base_url": "http://x"}
        with self.assertRaisesRegex(ValueError, "lower case"):
            parse_registry(raw)

    def test_a_model_with_its_own_base_url_is_refused(self):
        raw = registry()
        raw["models"]["local-chat"]["base_url"] = "http://local:8080"
        with self.assertRaisesRegex(ValueError, r"local-chat[\s\S]*base_url"):
            parse_registry(raw)


class ModelParameterTests(unittest.TestCase):
    def test_the_repository_registry_gives_every_chat_and_ocr_model_its_parameters(self):
        # Names only: the values in config/llm_models.yaml are tuned per model.
        config = LlmRegistryFile(REPO_REGISTRY, secrets_path="unused").load()
        for name, model in config.models.items():
            if model.role == "chat":
                self.assertEqual(present(model.parameters).model_dump().keys(), CHAT.keys(), name)
            elif model.role == "ocr":
                self.assertEqual(present(model.parameters).model_dump().keys(), OCR.keys(), name)
            else:
                self.assertIsNone(model.parameters, name)

    def test_chat_and_ocr_models_get_their_own_parameters(self):
        raw = registry()
        raw["models"]["ocr"] = {"provider": "local", "role": "ocr", "parameters": dict(OCR)}
        config = parse_registry(raw)
        self.assertEqual(config.chat_parameters("local-chat").max_tokens, 2048)
        self.assertTrue(config.chat_parameters("local-chat").use_json_schema)
        self.assertEqual(config.ocr_parameters("ocr").request_timeout, 600)

    def test_a_chat_model_without_parameters_is_refused_naming_the_missing_keys(self):
        raw = registry()
        raw["models"]["local-chat"]["parameters"] = {"temperature": 0.2}
        with self.assertRaisesRegex(
            ValueError, r"model 'local-chat' lacks the parameters max_tokens, use_json_schema"
        ):
            parse_registry(raw)
        del raw["models"]["local-chat"]["parameters"]
        with self.assertRaisesRegex(
            ValueError, r"model 'local-chat' lacks the parameters temperature"
        ):
            parse_registry(raw)

    def test_an_ocr_model_without_parameters_is_refused(self):
        raw = registry()
        raw["models"]["ocr"] = {"provider": "local", "role": "ocr"}
        with self.assertRaisesRegex(
            ValueError, r"model 'ocr' lacks the parameters .*request_timeout"
        ):
            parse_registry(raw)

    def test_keys_of_another_role_are_refused(self):
        raw = registry()
        raw["models"]["local-chat"]["parameters"]["ocr_prompt"] = "x"
        with self.assertRaisesRegex(ValueError, "ocr_prompt: Extra inputs are not permitted"):
            parse_registry(raw)
        raw = registry()
        raw["models"]["ocr"] = {
            "provider": "local",
            "role": "ocr",
            "parameters": OCR | {"use_json_schema": True},
        }
        with self.assertRaisesRegex(ValueError, "use_json_schema: Extra inputs are not permitted"):
            parse_registry(raw)

    def test_an_embedding_model_refuses_parameters(self):
        raw = registry()
        raw["models"]["local-embed"]["parameters"] = dict(CHAT)
        with self.assertRaisesRegex(ValueError, "embedding model .*no parameters"):
            parse_registry(raw)

    def test_bounds(self):
        for key, value in (("temperature", -0.1), ("temperature", 2.1), ("max_tokens", 0)):
            raw = registry()
            raw["models"]["local-chat"]["parameters"][key] = value
            with self.assertRaisesRegex(ValueError, key, msg=f"{key}={value}"):
                parse_registry(raw)
        raw = registry()
        raw["models"]["ocr"] = {
            "provider": "local",
            "role": "ocr",
            "parameters": OCR | {"request_timeout": 0},
        }
        with self.assertRaisesRegex(ValueError, "request_timeout"):
            parse_registry(raw)
        raw = registry()
        raw["models"]["local-chat"]["parameters"]["temperature"] = 2
        self.assertEqual(parse_registry(raw).chat_parameters("local-chat").temperature, 2)

    def test_a_chat_model_missing_top_p_or_reasoning_effort_is_refused_naming_them(self):
        raw = registry()
        del raw["models"]["local-chat"]["parameters"]["top_p"]
        del raw["models"]["local-chat"]["parameters"]["reasoning_effort"]
        with self.assertRaisesRegex(
            ValueError, r"model 'local-chat' lacks the parameters top_p, reasoning_effort"
        ):
            parse_registry(raw)

    def test_nullable_chat_parameters_accept_an_explicit_null(self):
        raw = registry()
        raw["models"]["local-chat"]["parameters"]["temperature"] = None
        parameters = parse_registry(raw).chat_parameters("local-chat")
        self.assertIsNone(parameters.temperature)
        self.assertIsNone(parameters.top_p)
        self.assertIsNone(parameters.reasoning_effort)

    def test_top_p_and_reasoning_effort_values(self):
        raw = registry()
        raw["models"]["local-chat"]["parameters"] |= {"top_p": 1, "reasoning_effort": "xhigh"}
        parameters = parse_registry(raw).chat_parameters("local-chat")
        self.assertEqual((parameters.top_p, parameters.reasoning_effort), (1, "xhigh"))
        for key, value in (("top_p", 0), ("top_p", 1.01), ("reasoning_effort", "extreme")):
            raw = registry()
            raw["models"]["local-chat"]["parameters"][key] = value
            with self.assertRaisesRegex(ValueError, key, msg=f"{key}={value}"):
                parse_registry(raw)

    def test_a_chat_model_missing_seed_penalty_top_k_or_timeout_is_refused_naming_them(self):
        keys = ("seed", "presence_penalty", "top_k", "request_timeout")
        for missing in (*((key,) for key in keys), keys):
            raw = registry()
            for key in missing:
                del raw["models"]["local-chat"]["parameters"][key]
            with self.assertRaisesRegex(
                ValueError, rf"model 'local-chat' lacks the parameters {', '.join(missing)} \("
            ):
                parse_registry(raw)

    def test_seed_presence_penalty_and_top_k_may_be_null_but_not_request_timeout(self):
        parameters = parse_registry(registry()).chat_parameters("local-chat")
        self.assertEqual(
            (parameters.seed, parameters.presence_penalty, parameters.top_k), (None, None, None)
        )
        raw = registry()
        raw["models"]["local-chat"]["parameters"]["request_timeout"] = None
        with self.assertRaisesRegex(ValueError, "request_timeout"):
            parse_registry(raw)

    def test_bounds_of_seed_presence_penalty_top_k_and_request_timeout(self):
        for key, value in (
            ("seed", 0),
            ("seed", 42),
            ("presence_penalty", -2),
            ("presence_penalty", 0),
            ("presence_penalty", 2),
            ("top_k", 1),
            ("request_timeout", 0.5),
        ):
            raw = registry()
            raw["models"]["local-chat"]["parameters"][key] = value
            parameters = parse_registry(raw).chat_parameters("local-chat")
            self.assertEqual(getattr(parameters, key), value)
        for key, value in (
            ("seed", -1),
            ("seed", 1.5),
            ("presence_penalty", -2.1),
            ("presence_penalty", 2.1),
            ("top_k", 0),
            ("top_k", 1.5),
            ("request_timeout", 0),
            ("request_timeout", -1),
        ):
            raw = registry()
            raw["models"]["local-chat"]["parameters"][key] = value
            with self.assertRaisesRegex(ValueError, key, msg=f"{key}={value}"):
                parse_registry(raw)

    def test_ocr_refuses_the_chat_sampling_parameters_and_a_null_temperature(self):
        for extra in (
            {"top_p": 0.9},
            {"reasoning_effort": "low"},
            {"seed": 1},
            {"presence_penalty": 0},
            {"top_k": 20},
        ):
            raw = registry()
            raw["models"]["ocr"] = {"provider": "local", "role": "ocr", "parameters": OCR | extra}
            key = next(iter(extra))
            with self.assertRaisesRegex(ValueError, f"{key}: Extra inputs are not permitted"):
                parse_registry(raw)
        raw = registry()
        raw["models"]["ocr"] = {
            "provider": "local",
            "role": "ocr",
            "parameters": OCR | {"temperature": None},
        }
        with self.assertRaisesRegex(ValueError, "temperature"):
            parse_registry(raw)

    def test_a_role_less_model_has_parameters_only_if_it_declares_them(self):
        raw = registry()
        raw["models"]["bare"] = {"provider": "local"}
        raw["models"]["chatty"] = {"provider": "local", "parameters": dict(CHAT)}
        config = parse_registry(raw)
        with self.assertRaisesRegex(ValueError, "model 'bare' has no chat parameters"):
            config.chat_parameters("bare")
        self.assertEqual(config.chat_parameters("chatty").max_tokens, 2048)
        with self.assertRaisesRegex(ValueError, "model 'chatty' has no OCR parameters"):
            config.ocr_parameters("chatty")

    def test_a_role_less_model_declares_all_chat_parameters_or_none(self):
        raw = registry()
        raw["models"]["bare"] = {"provider": "local", "parameters": {"temperature": 0.2}}
        with self.assertRaisesRegex(
            ValueError, r"model 'bare' lacks the parameters max_tokens, use_json_schema"
        ):
            parse_registry(raw)
        raw["models"]["bare"]["parameters"] = dict(OCR)
        with self.assertRaisesRegex(ValueError, "lacks the parameters use_json_schema"):
            parse_registry(raw)

    def test_parameters_of_an_unregistered_model(self):
        with self.assertRaisesRegex(ValueError, "model 'nowhere' is not registered"):
            parse_registry(registry()).chat_parameters("nowhere")


def router_registry(server=None, name="local-chat"):
    """The registry with `local` as a router and, when given, server settings on its chat model."""
    raw = registry(default_model=name)
    raw["providers"]["local"]["router"] = True
    raw["models"][name] = raw["models"].pop("local-chat")
    raw["models"]["local-embed"]["provider"] = "cloud"  # a router has one default model
    if server is not None:
        raw["models"][name]["server"] = server
    return raw


class ServerSettingsTests(unittest.TestCase):
    def server(self, settings):
        return parse_registry(router_registry(settings)).models["local-chat"].server

    def refusal(self, raw):
        with self.assertRaises(ValueError) as caught:
            parse_registry(raw)
        return str(caught.exception)

    def test_values_written_by_hand_are_kept_as_text(self):
        written = yaml.safe_load("{jinja: true, mmap: false, ctx-size: 16384, flash-attn: 'off'}")
        self.assertEqual(
            self.server(written),
            {"jinja": "true", "mmap": "false", "ctx-size": "16384", "flash-attn": "off"},
        )

    def test_spaces_around_keys_and_values_are_dropped(self):
        self.assertEqual(self.server({" ctx-size ": " 4096 "}), {"ctx-size": "4096"})

    def test_an_hf_repo_equal_to_the_models_name_is_no_setting(self):
        self.assertIsNone(self.server({"hf-repo": "local-chat"}))
        self.assertEqual(self.server({"hf-repo": "local-chat", "ctx-size": "1"}), {"ctx-size": "1"})
        self.assertEqual(self.server({"hf-repo": "org/other"}), {"hf-repo": "org/other"})

    def test_empty_server_settings_are_none(self):
        self.assertIsNone(self.server({}))

    def test_server_settings_without_a_router_are_refused(self):
        raw = router_registry({"ctx-size": "1"})
        raw["providers"]["local"]["router"] = False
        message = self.refusal(raw)
        for part in ("local-chat", "server", "'local'", "router: true"):
            self.assertIn(part, message)

    def test_unusable_keys_and_values_are_refused_naming_the_model_and_the_key(self):
        for key, value, reason in (
            (" ", "1", "empty"),
            ("ctx-size", "  ", "empty"),
            ("ctx-size", None, "empty"),
            ("ctx-size", ["1"], "must be text"),
            ("ctx\nsize", "1", "line break"),
            ("ctx-size", "1\nport = 2", "line break"),
            ("ctx-size", "1\r", "line break"),
            ("[ctx", "1", "must not contain"),
            ("ctx]", "1", "must not contain"),
            ("ctx=size", "1", "must not contain"),
            # llama.cpp reads the rest of the line as a comment.
            ("#ctx-size", "1", "must not contain"),
            (";ctx-size", "1", "must not contain"),
            ("chat-template", "a#b", "must not contain"),
            ("chat-template", "a;b", "must not contain"),
        ):
            with self.subTest(key=key, value=value):
                message = self.refusal(router_registry({key: value}))
                self.assertIn("local-chat", message)
                self.assertIn(repr(key.strip()), message)
                self.assertIn(reason, message)

    def test_keys_the_backend_or_the_router_controls_are_refused(self):
        # With llama.cpp's other spellings of the same options, which a preset accepts too.
        for key in (
            "host",
            "LLAMA_ARG_HOST",
            "port",
            "LLAMA_ARG_PORT",
            "alias",
            "a",
            "LLAMA_ARG_ALIAS",
            "api-key",
            "LLAMA_API_KEY",
            "load-on-startup",
            "__PRESET_LOAD_ON_STARTUP",
            "models-max",
            "models-preset",
            "LLAMA_ARG_MODELS_MAX",
        ):
            with self.subTest(key=key):
                message = self.refusal(router_registry({key: "1"}))
                self.assertIn("local-chat", message)
                self.assertIn(f"'{key}'", message)
                self.assertIn("controlled by", message)

    def test_a_token_is_refused_without_repeating_it(self):
        for key in ("hf-token", "hft", "HF_TOKEN"):
            with self.subTest(key=key):
                message = self.refusal(router_registry({key: "hf_abc123"}))
                self.assertIn("local-chat", message)
                self.assertIn(f"'{key}'", message)
                self.assertIn("recorded", message)
                self.assertNotIn("hf_abc123", message)

    def test_a_refused_token_is_not_in_the_traceback_of_a_failed_start(self):
        raw = router_registry({"hf-token": "hf_abc123"})
        try:
            parse_registry(raw)
        except ValueError as exc:
            shown = "".join(traceback.format_exception(exc))
        self.assertIn("'hf-token'", shown)
        self.assertNotIn("hf_abc123", shown)

    def test_other_spellings_of_the_models_source_are_refused_naming_the_long_one(self):
        # Beside the default hf-repo, llama.cpp would ignore them or use them by chance.
        for key, long_name in (
            ("hf", "hf-repo"),
            ("hfr", "hf-repo"),
            ("LLAMA_ARG_HF_REPO", "hf-repo"),
            ("m", "model"),
            ("LLAMA_ARG_MODEL", "model"),
        ):
            with self.subTest(key=key):
                message = self.refusal(router_registry({key: "x"}))
                self.assertIn("local-chat", message)
                self.assertIn(f"'{key}'", message)
                self.assertIn(f"'{long_name}'", message)

    def test_sources_beside_hf_repo_and_model_are_refused(self):
        # The default hf-repo would stand beside them, so llama.cpp would be given two sources.
        for key in (
            "docker-repo",
            "dr",
            "LLAMA_ARG_DOCKER_REPO",
            "model-url",
            "mu",
            "LLAMA_ARG_MODEL_URL",
            # llama.cpp's shortcuts for a model of its own choice
            "embd-gemma-default",
            "fim-qwen-7b-spec",
            "gpt-oss-20b-default",
            "vision-gemma-4b-default",
        ):
            with self.subTest(key=key):
                message = self.refusal(router_registry({key: "x"}))
                for part in ("local-chat", f"'{key}'", "'hf-repo' or 'model'"):
                    self.assertIn(part, message)

    def test_a_name_llama_cpp_would_cut_needs_its_own_source(self):
        for name in ("org/chat#long", "org/chat;v2"):
            with self.subTest(name=name):
                for server in (None, {"ctx-size": "1"}):
                    message = self.refusal(router_registry(server, name=name))
                    self.assertIn(repr(name), message)
                    self.assertIn("hf-repo", message)
                for source in ({"hf-repo": "org/chat"}, {"model": "/models/chat.gguf"}):
                    config = parse_registry(router_registry(source, name=name))
                    self.assertEqual(config.models[name].server, source)

    def test_a_shortcut_that_names_no_model_is_allowed(self):
        self.assertEqual(self.server({"spec-default": True}), {"spec-default": "true"})

    def test_a_name_with_a_comment_character_is_fine_without_a_router(self):
        raw = registry()
        raw["models"]["org/chat#long"] = {"provider": "cloud"}
        self.assertIn("org/chat#long", parse_registry(raw).models)

    def test_a_key_given_twice_is_refused(self):
        message = self.refusal(router_registry({"ctx-size": "1", " ctx-size ": "2"}))
        self.assertIn("local-chat", message)
        self.assertIn("'ctx-size' is given twice", message)

    def test_two_default_models_on_one_router_are_refused_naming_both(self):
        # Both would be loaded at start, and a router that holds one model then exits.
        raw = router_registry()
        raw["models"]["local-embed"]["provider"] = "local"
        message = self.refusal(raw)
        for part in ("'local'", "'local-chat'", "'local-embed'"):
            self.assertIn(part, message)

    def test_a_model_that_is_the_default_of_two_roles_is_one_model(self):
        raw = router_registry()
        raw["models"]["both"] = {"provider": "local"}
        raw |= {"default_model": "both", "default_embedding_model": "both"}
        self.assertEqual(parse_registry(raw).default_names(), {"both"})

    def test_model_names_a_section_cannot_hold_are_refused(self):
        for name in ("*", "a]b", "a\nb"):
            with self.subTest(name=name):
                self.assertIn(repr(name), self.refusal(router_registry(name=name)))

    def test_a_saved_registry_keeps_router_and_server(self):
        document = registry_document(parse_registry(router_registry({"ctx-size": 4096})))
        self.assertIs(document["providers"]["local"]["router"], True)
        self.assertEqual(document["models"]["local-chat"]["server"], {"ctx-size": "4096"})
        self.assertEqual(
            registry_document(parse_registry(yaml.safe_load(yaml.safe_dump(document)))), document
        )

    def test_a_registry_without_them_is_written_as_before(self):
        self.assertEqual(registry_document(parse_registry(registry())), registry())


class ApiKeyTests(unittest.TestCase):
    def setUp(self):
        self.cloud = parse_registry(registry()).providers["cloud"]

    def test_env_reference_is_expanded(self):
        key = resolve_api_key("cloud", self.cloud, {}, {"CLOUD_KEY": " env-key-0123456789 "})
        self.assertEqual(
            (key.value, key.source, key.env_var), ("env-key-0123456789", "env", "CLOUD_KEY")
        )

    def test_the_secrets_file_wins_over_the_environment(self):
        key = resolve_api_key(
            "cloud", self.cloud, {"cloud": "secret-key-abcd"}, {"CLOUD_KEY": "env"}
        )
        self.assertEqual((key.value, key.source), ("secret-key-abcd", "secrets"))

    def test_a_missing_key_is_none(self):
        key = resolve_api_key("cloud", self.cloud, {}, {})
        self.assertEqual((key.value, key.source), ("", "none"))

    def test_describe_never_shows_the_key(self):
        key = resolve_api_key("cloud", self.cloud, {"cloud": "sk-very-secret-a1b2"}, {})
        described = key.describe()
        self.assertEqual(described["masked"], "…a1b2")
        self.assertNotIn("sk-very-secret", str(described))
        short = resolve_api_key("cloud", self.cloud, {"cloud": "short"}, {})
        self.assertEqual(short.describe()["masked"], "set")


class ClientServiceTests(unittest.TestCase):
    def service(self, secrets=None, environ=None):
        built = []
        service = OpenAIClientService(
            registry_config=parse_registry(registry()),
            secrets=secrets or {},
            environ=environ or {},
            client_factory=lambda base_url, api_key: (
                built.append((base_url, api_key)) or (base_url, api_key)
            ),
        )
        return service, built

    def test_clients_are_built_on_first_use_from_the_provider(self):
        service, built = self.service()
        self.assertEqual(built, [])
        self.assertEqual(service.get_client(), ("http://local:8080/v1", "not-needed"))
        service.get_client("local-chat")
        self.assertEqual(len(built), 1)

    def test_a_provider_without_its_key_is_never_called(self):
        service, built = self.service()
        self.assertFalse(service.is_configured("cloud"))
        with self.assertRaisesRegex(NotConfigured, "needs an API key.*CLOUD_KEY"):
            service.get_client("cloud-chat")
        self.assertEqual(built, [])

    def test_a_provider_with_its_key_gets_it(self):
        service, _ = self.service(environ={"CLOUD_KEY": "k-123"})
        self.assertTrue(service.is_configured("cloud"))
        self.assertEqual(service.get_client("cloud-chat"), ("https://cloud.example/v1", "k-123"))

    def test_unknown_model(self):
        service, _ = self.service()
        with self.assertRaisesRegex(ValueError, "Unknown model"):
            service.get_client("nope")

    def test_defaults_come_from_the_file(self):
        service, _ = self.service()
        self.assertEqual(service.chat_model, "local-chat")
        self.assertEqual(service.embedding_model, "local-embed")
        self.assertEqual(service.ocr_model, "")


def fake_endpoints(request: httpx.Request) -> httpx.Response:
    """local lists two models; cloud wants Bearer k-123; down is down."""
    if request.url.host == "local":
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "local-chat"}, {"id": "other"}]})
    if request.url.host == "cloud.example":
        if request.headers.get("authorization") != "Bearer k-123":
            return httpx.Response(401, json={"error": {"message": "invalid key"}})
        return httpx.Response(200, json={"data": [{"id": "cloud-chat"}]})
    if request.url.host == "loading":
        return httpx.Response(503, json={"error": {"code": 503, "message": "Loading model"}})
    raise httpx.ConnectError("refused", request=request)


class ProbeTests(unittest.TestCase):
    def status(self, raw=None, environ=None):
        service = OpenAIClientService(
            registry_config=parse_registry(raw or registry()), environ=environ or {}
        )
        probes = probe_providers(service, transport=httpx.MockTransport(fake_endpoints))
        return registry_status(service, probes)

    def test_states_in_order(self):
        raw = registry()
        raw["providers"]["down"] = {"base_url": "http://down:1", "profile": "gpu"}
        raw["providers"]["loading"] = {"base_url": "http://loading:1"}
        status = self.status(raw)
        providers = status["providers"]
        self.assertEqual(providers["local"]["state"], "available")
        self.assertEqual(providers["local"]["listed_models"], ["local-chat", "other"])
        self.assertEqual(providers["cloud"]["state"], "not configured")
        self.assertIn("CLOUD_KEY", providers["cloud"]["detail"])
        self.assertEqual(providers["down"]["state"], "unreachable")
        self.assertIn("--profile gpu", providers["down"]["detail"])
        self.assertEqual(providers["loading"]["state"], "unreachable")
        self.assertEqual(providers["loading"]["detail"], "Loading model")

    def test_a_wrong_key_is_unreachable_with_the_reason(self):
        status = self.status(environ={"CLOUD_KEY": "wrong"})
        self.assertEqual(status["providers"]["cloud"]["state"], "unreachable")
        self.assertIn(
            "rejected the API key (401): invalid key", status["providers"]["cloud"]["detail"]
        )

    def test_models_carry_their_provider_state_and_listing(self):
        status = self.status()
        self.assertEqual(
            status["models"]["local-chat"],
            {"provider": "local", "role": "chat", "state": "available", "listed": True},
        )
        self.assertFalse(status["models"]["local-embed"]["listed"])
        self.assertIsNone(status["models"]["cloud-chat"]["listed"])
        self.assertEqual(status["models"]["cloud-chat"]["state"], "not configured")

    def test_listed_model_names_accepts_common_shapes(self):
        self.assertEqual(listed_model_names({"data": [{"id": "b"}, {"id": "a"}]}), ["a", "b"])
        self.assertEqual(listed_model_names({"models": [{"name": "x"}]}), ["x"])
        self.assertIsNone(listed_model_names(["not", "an", "object"]))


class RegistryFileTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "llm_models.yaml"
        self.path.write_text(yaml.safe_dump(registry()), encoding="utf-8")
        self.file = LlmRegistryFile(self.path)

    def test_secrets_live_next_to_the_registry(self):
        self.assertEqual(self.file.secrets_path.name, "llm_secrets.yaml")
        self.assertEqual(self.file.secrets(), {})
        self.file.set_secret("cloud", "k-123")
        self.assertEqual(self.file.secrets(), {"cloud": "k-123"})
        self.assertNotIn("k-123", self.path.read_text(encoding="utf-8"))
        self.assertEqual(self.file.client_service().api_key("cloud").source, "secrets")

    def test_set_secret_refuses_unknown_providers_and_bad_keys(self):
        with self.assertRaises(NotFound):
            self.file.set_secret("nowhere", "k")
        with self.assertRaises(ValueError):
            self.file.set_secret("cloud", "two words")

    def test_save_checks_the_revision(self):
        with self.assertRaises(Conflict):
            self.file.save(registry(), "stale")
        config, revision = self.file.save(registry(), self.file.revision())
        self.assertEqual(revision, self.file.revision())
        self.assertEqual(self.file.load(), config)

    def test_an_invalid_save_writes_nothing(self):
        before = self.path.read_text(encoding="utf-8")
        with self.assertRaises(ValueError):
            self.file.save(registry(default_model="gone"), self.file.revision())
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)

    def test_removing_a_provider_removes_its_key(self):
        self.file.set_secret("cloud", "k-123")
        raw = registry()
        del raw["providers"]["cloud"]
        del raw["models"]["cloud-chat"]
        self.file.save(raw, self.file.revision())
        self.assertEqual(self.file.secrets(), {})

    def test_a_saved_file_reads_back_the_same(self):
        config, _ = self.file.save(registry(default_ocr_model=None), self.file.revision())
        self.assertIsInstance(config, LLMRegistryFileConfig)
        self.assertEqual(self.file.load().models["cloud-chat"].provider, "cloud")
        self.assertNotIn("default_ocr_model", self.path.read_text(encoding="utf-8"))
        self.assertEqual(self.file.load().chat_parameters("cloud-chat").model_dump(), CHAT)

    def test_a_save_without_parameters_writes_nothing(self):
        before = self.path.read_text(encoding="utf-8")
        raw = registry()
        del raw["models"]["cloud-chat"]["parameters"]
        with self.assertRaisesRegex(ValueError, "model 'cloud-chat' lacks the parameters"):
            self.file.save(raw, self.file.revision())
        self.assertEqual(self.path.read_text(encoding="utf-8"), before)


class RegistryRouteTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "llm_models.yaml"
        self.path.write_text(yaml.safe_dump(registry()), encoding="utf-8")
        self.file = LlmRegistryFile(self.path)
        app = FastAPI()
        app.include_router(router)
        install_error_handlers(app)
        app.state.llm_registry_file = self.file
        app.state.llm_client_service = self.file.client_service(environ={})
        app.state.llm_probe_transport = httpx.MockTransport(fake_endpoints)
        app.state.operations = BackgroundOperations()
        self.app = app
        self.client = TestClient(app)

    def test_status_probes_every_provider(self):
        payload = self.client.get("/llm/status").json()
        self.assertEqual(payload["providers"]["local"]["state"], "available")
        self.assertEqual(payload["providers"]["cloud"]["state"], "not configured")

    def test_get_registry_has_the_revision_and_key_sources(self):
        payload = self.client.get("/llm/registry").json()
        self.assertEqual(payload["revision"], self.file.revision())
        self.assertEqual(payload["keys"]["cloud"]["env_var"], "CLOUD_KEY")
        self.assertEqual(payload["registry"]["models"]["cloud-chat"]["parameters"], CHAT)
        self.assertNotIn("parameters", payload["registry"]["models"]["local-embed"])

    def test_save_makes_the_registry_live(self):
        payload = self.client.get("/llm/registry").json()
        raw = payload["registry"]
        raw["models"]["new-chat"] = {"provider": "local", "role": "chat", "parameters": dict(CHAT)}
        raw["default_model"] = "new-chat"
        response = self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": payload["revision"]}
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.app.state.llm_client_service.default_model, "new-chat")
        self.assertEqual(response.json()["registry"]["models"]["new-chat"]["parameters"], CHAT)

    def test_a_save_keeps_top_p_reasoning_effort_and_a_null_temperature(self):
        payload = self.client.get("/llm/registry").json()
        raw = payload["registry"]
        set_values = {"temperature": None, "top_p": 0.9, "reasoning_effort": "low"}
        raw["models"]["local-chat"]["parameters"] |= set_values
        response = self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": payload["revision"]}
        )
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.client.get("/llm/registry").json()["registry"]["models"]["local-chat"]
        self.assertEqual(saved["parameters"], CHAT | set_values)
        self.assertEqual(
            self.file.load().chat_parameters("local-chat").model_dump(), CHAT | set_values
        )

    def test_a_save_keeps_a_zero_seed_and_presence_penalty(self):
        payload = self.client.get("/llm/registry").json()
        raw = payload["registry"]
        raw["models"]["local-chat"]["parameters"] |= {"seed": 0, "presence_penalty": 0}
        response = self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": payload["revision"]}
        )
        self.assertEqual(response.status_code, 200, response.text)
        saved = self.client.get("/llm/registry").json()["registry"]["models"]["local-chat"]
        self.assertEqual(
            (saved["parameters"]["seed"], saved["parameters"]["presence_penalty"]), (0, 0)
        )

    def test_a_save_missing_top_p_is_refused(self):
        payload = self.client.get("/llm/registry").json()
        raw = payload["registry"]
        del raw["models"]["local-chat"]["parameters"]["top_p"]
        response = self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": payload["revision"]}
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("model 'local-chat' lacks the parameters top_p", response.text)

    def test_a_save_with_bad_parameters_is_refused(self):
        payload = self.client.get("/llm/registry").json()
        raw = payload["registry"]
        raw["models"]["local-chat"]["parameters"]["max_tokens"] = 0
        response = self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": payload["revision"]}
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("max_tokens", response.text)

    def test_a_stale_save_is_a_conflict(self):
        response = self.client.put(
            "/llm/registry", json={"registry": registry(), "base_revision": "stale"}
        )
        self.assertEqual(response.status_code, 409)

    def test_removing_a_default_model_is_refused(self):
        revision = self.client.get("/llm/registry").json()["revision"]
        raw = registry()
        del raw["models"]["local-chat"]
        response = self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": revision}
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("default chat model 'local-chat'", response.json()["detail"])
        self.assertEqual(self.app.state.llm_client_service.default_model, "local-chat")

    def test_a_secret_configures_the_provider_and_is_never_returned(self):
        response = self.client.put("/llm/providers/cloud/secret", json={"api_key": "k-123"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("k-123", response.text)
        self.assertEqual(response.json()["keys"]["cloud"]["source"], "secrets")
        status = self.client.get("/llm/status")
        self.assertEqual(status.json()["providers"]["cloud"]["state"], "available")
        self.assertNotIn("k-123", status.text)

        response = self.client.delete("/llm/providers/cloud/secret")
        self.assertEqual(response.json()["keys"]["cloud"]["source"], "none")

    def test_probe_lists_models_and_can_try_unsaved_settings(self):
        payload = self.client.post("/llm/providers/local/probe").json()
        self.assertEqual(payload["listed_models"], ["local-chat", "other"])

        tried = self.client.post("/llm/providers/cloud/probe", json={"api_key": "k-123"}).json()
        self.assertEqual(tried["state"], "available")
        self.assertEqual(self.file.secrets(), {})

        new = self.client.post(
            "/llm/providers/fresh/probe", json={"base_url": "http://local:9"}
        ).json()
        self.assertEqual(new["state"], "available")

        self.assertEqual(self.client.post("/llm/providers/fresh/probe").status_code, 404)


if __name__ == "__main__":
    unittest.main()
