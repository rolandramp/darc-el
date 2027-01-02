"""The llama.cpp routers' settings files: their content, and the server's start."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml
from fastapi.testclient import TestClient
from infra.llama_routers import changed_router_files, reload_router, router_files
from infra.llm import ApiKey, ProviderDefinition
from infra.llm_registry import LlmRegistryFile, parse_registry

import main
from tests.fakes import CHAT_PARAMETERS, OCR_PARAMETERS
from tests.paths import REPO_ROOT


def registry():
    """Three routers, and a Provider that is none."""
    return {
        "default_model": "org/chat:Q4",
        "default_embedding_model": "org/embed:Q8",
        "default_ocr_model": "org/ocr:Q4",
        "providers": {
            "chat_router": {"base_url": "http://chat-router:8080", "router": True},
            "embed_router": {"base_url": "http://embed-router:8080/v1", "router": True},
            "ocr_router": {"base_url": "http://ocr-router:8080", "router": True},
            "plain": {"base_url": "http://plain:8080"},
        },
        "models": {
            "org/chat:Q4": {
                "provider": "chat_router",
                "role": "chat",
                "parameters": dict(CHAT_PARAMETERS),
            },
            "org/other:Q4": {
                "provider": "chat_router",
                "role": "chat",
                "server": {"jinja": True, "ctx-size": 16384, "flash-attn": "off"},
                "parameters": dict(CHAT_PARAMETERS),
            },
            "org/embed:Q8": {"provider": "embed_router", "role": "embedding"},
            "org/ocr:Q4": {
                "provider": "ocr_router",
                "role": "ocr",
                "server": {"hf-repo": "mirror/ocr:Q4"},
                "parameters": dict(OCR_PARAMETERS),
            },
            "plain-chat": {
                "provider": "plain",
                "role": "chat",
                "parameters": dict(CHAT_PARAMETERS),
            },
        },
    }


def files_of(raw):
    return {name: text.decode("utf-8") for name, text in router_files(parse_registry(raw)).items()}


def section(text, model):
    """The lines of one model's section."""
    return text.split(f"[{model}]\n")[1].split("\n\n")[0].splitlines()


class RouterFileTests(unittest.TestCase):
    def test_a_file_has_one_section_per_model_of_the_provider(self):
        self.assertEqual(
            files_of(registry())["chat_router"],
            "version = 1\n"
            "\n"
            "[org/chat:Q4]\n"
            "hf-repo = org/chat:Q4\n"
            "load-on-startup = true\n"
            "\n"
            "[org/other:Q4]\n"
            "ctx-size = 16384\n"
            "flash-attn = off\n"
            "hf-repo = org/other:Q4\n"
            "jinja = true\n",
        )

    def test_only_routers_get_a_file(self):
        self.assertEqual(set(files_of(registry())), {"chat_router", "embed_router", "ocr_router"})

    def test_a_router_without_models_gets_a_file_it_can_start_with(self):
        raw = registry()
        raw["providers"]["spare"] = {"base_url": "http://spare:8080", "router": True}
        self.assertEqual(files_of(raw)["spare"], "version = 1\n")

    def test_a_configured_repository_or_local_path_replaces_the_name(self):
        raw = registry()
        raw["models"]["org/other:Q4"]["server"] = {"model": "/models/other.gguf"}
        files = files_of(raw)
        self.assertEqual(
            section(files["ocr_router"], "org/ocr:Q4"),
            ["hf-repo = mirror/ocr:Q4", "load-on-startup = true"],
        )
        self.assertEqual(
            section(files["chat_router"], "org/other:Q4"), ["model = /models/other.gguf"]
        )

    def test_the_default_model_of_every_role_is_loaded_at_start_and_no_other(self):
        raw = registry()
        raw["default_model"] = "plain-chat"  # another Provider's
        loaded = {
            model
            for text in files_of(raw).values()
            for model in raw["models"]
            if f"[{model}]" in text and "load-on-startup = true" in section(text, model)
        }
        self.assertEqual(loaded, {"org/embed:Q8", "org/ocr:Q4"})

    def test_the_order_in_the_registry_does_not_change_a_file(self):
        raw = registry()
        raw["models"]["org/other:Q4"]["server"] = {
            "flash-attn": "off",
            "ctx-size": "16384",
            "jinja": "true",
        }
        raw["models"] = dict(reversed(raw["models"].items()))
        self.assertEqual(files_of(raw), files_of(registry()))

    def test_only_files_that_differ_are_changed(self):
        files = {"same": b"1\n", "other": b"2\n", "missing": b"3\n"}
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "same.ini").write_bytes(b"1\n")
            (folder / "other.ini").write_bytes(b"1\n")
            self.assertEqual(
                changed_router_files(folder, files), {"other": b"2\n", "missing": b"3\n"}
            )


class ReloadTests(unittest.TestCase):
    def reload(self, answer, key=""):
        requests = []

        def handler(request):
            requests.append(request)
            return answer

        provider = ProviderDefinition(base_url="http://router:8080/v1", router=True)
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            try:
                reload_router(provider, ApiKey(value=key), client)
            finally:
                self.requests = requests

    def test_the_router_is_asked_at_its_root_with_the_key(self):
        self.reload(httpx.Response(200, json={"data": []}), key="k-123")
        (request,) = self.requests
        self.assertEqual(
            (request.method, str(request.url)), ("GET", "http://router:8080/models?reload=1")
        )
        self.assertEqual(request.headers["authorization"], "Bearer k-123")

    def test_a_refusal_is_raised_with_llama_cpps_message(self):
        message = "option 'no-such-key' not recognized in preset 'bad'"
        with self.assertRaisesRegex(ValueError, message):
            self.reload(httpx.Response(500, json={"error": {"code": 500, "message": message}}))

    def test_a_refusal_without_a_message_names_the_status(self):
        with self.assertRaisesRegex(ValueError, "status 500"):
            self.reload(httpx.Response(500, json={"error": ""}))


class ServerStartTests(unittest.TestCase):
    """The server's start with a registry file of its own, never the repository's."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name)
        self.folder = self.config / "llama"
        self.requests: list[str] = []
        load_dotenv = patch("main.load_dotenv")
        self.load_dotenv = load_dotenv.start()
        self.addCleanup(load_dotenv.stop)

    def answer(self, request):
        self.requests.append(str(request.url))
        return httpx.Response(200, json={"data": []})

    def start(self, raw, handler=None, during=lambda: None):
        """Start and stop the server; `during` runs while it is up. Then wait for its reloads."""
        path = self.config / "llm_models.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        main.initialize_app_state(main.app, LlmRegistryFile(path))
        self.addCleanup(setattr, main.app.state, "llm_registry_file", None)
        main.app.state.llm_probe_transport = httpx.MockTransport(handler or self.answer)
        with TestClient(main.app) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            during()
        for thread in threading.enumerate():
            if thread.name.startswith("reload-"):
                thread.join(10)

    def test_the_files_are_written_and_their_routers_reloaded(self):
        self.start(registry())
        written = {path.stem: path.read_bytes() for path in self.folder.iterdir()}
        self.assertEqual(written, router_files(parse_registry(registry())))
        self.assertEqual(
            sorted(self.requests),
            [
                "http://chat-router:8080/models?reload=1",
                "http://embed-router:8080/models?reload=1",
                "http://ocr-router:8080/models?reload=1",
            ],
        )

    def test_an_unchanged_file_is_neither_written_nor_reloaded(self):
        self.start(registry())
        self.requests.clear()
        for path in self.folder.iterdir():
            os.utime(path, (1, 1))  # a long time ago: two writes can share one clock tick
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.start(raw)
        written = {path.name for path in self.folder.iterdir() if path.stat().st_mtime != 1}
        self.assertEqual(written, {"chat_router.ini"})
        self.assertEqual(self.requests, ["http://chat-router:8080/models?reload=1"])

    def test_without_a_router_nothing_is_written_or_sent(self):
        raw = registry()
        for provider in raw["providers"].values():
            provider.pop("router", None)
        for model in raw["models"].values():
            model.pop("server", None)
        self.start(raw)
        self.assertFalse(self.folder.exists())
        self.assertEqual(self.requests, [])

    def test_a_router_without_the_key_it_needs_is_not_called(self):
        raw = registry()
        raw["providers"]["chat_router"]["requires_key"] = True
        with self.assertLogs("infra.llama_routers", "WARNING") as logs:
            self.start(raw)
        self.assertNotIn("http://chat-router:8080/models?reload=1", self.requests)
        self.assertEqual(len(self.requests), 2)
        self.assertIn("chat_router", "".join(logs.output))

    def test_a_routers_key_may_come_from_the_env_file(self):
        raw = registry()
        raw["providers"]["chat_router"] |= {"api_key": "${ROUTER_TEST_KEY}", "requires_key": True}
        keys = {}

        def keep_key(request):
            keys[request.url.host] = request.headers.get("authorization")
            return self.answer(request)

        with patch.dict(os.environ):
            self.load_dotenv.side_effect = lambda **_: os.environ.update(ROUTER_TEST_KEY="k-123")
            self.start(raw, keep_key)
        self.assertEqual(
            keys, {"chat-router": "Bearer k-123", "embed-router": None, "ocr-router": None}
        )

    def test_the_server_starts_while_the_routers_are_down(self):
        def down(request):
            raise httpx.ConnectError("refused", request=request)

        with self.assertLogs("infra.llama_routers", "WARNING") as logs:
            self.start(registry(), down)
        self.assertEqual(len(logs.output), 3)
        self.assertIn("refused", logs.output[0])
        self.assertTrue((self.folder / "chat_router.ini").exists())

    def test_a_slow_router_does_not_delay_the_start(self):
        release = threading.Event()
        waited = []

        def slow(request):
            waited.append(release.wait(10))
            return self.answer(request)

        self.start(registry(), slow, during=release.set)
        self.assertEqual(waited, [True] * 3)

    def test_the_server_starts_with_a_folder_it_cannot_write_to(self):
        self.folder.write_text("a file in the folder's place", encoding="utf-8")
        with self.assertLogs("infra.llama_routers", "WARNING") as logs:
            self.start(registry())
        self.assertEqual(len(logs.output), 3)
        self.assertEqual(self.requests, [])

    def test_a_file_that_cannot_be_written_does_not_keep_the_others_back(self):
        (self.folder / "chat_router.ini").mkdir(parents=True)
        with self.assertLogs("infra.llama_routers", "WARNING") as logs:
            self.start(registry())
        self.assertEqual(len(logs.output), 1)
        self.assertIn("chat_router", logs.output[0])
        self.assertTrue((self.folder / "ocr_router.ini").is_file())
        self.assertEqual(len(self.requests), 2)


class ComposeTests(unittest.TestCase):
    """The repository's compose.yml and Model Registry, which otherwise meet only when the stack
    runs."""

    def setUp(self):
        compose = yaml.safe_load((REPO_ROOT / "compose.yml").read_text(encoding="utf-8"))
        self.services = {
            name: service
            for name, service in compose["services"].items()
            if service.get("build", {}).get("context") == "./dockerimage/llama-cpp"
        }
        self.assertEqual(len(self.services), 3)
        path = REPO_ROOT / "config" / "llm_models.yaml"
        self.config = LlmRegistryFile(path, secrets_path="unused").load()

    def test_every_llama_cpp_service_reads_the_file_of_its_provider(self):
        written = {
            httpx.URL(provider.base_url).host: f"/etc/llama/{name}.ini"
            for name, provider in self.config.providers.items()
            if provider.router
        }
        read = {
            name: dict(zip(service["command"], service["command"][1:])).get("--models-preset")
            for name, service in self.services.items()
        }
        self.assertEqual(read, written)

    def test_the_routers_see_nothing_else_of_the_config_folder(self):
        for name, service in self.services.items():
            with self.subTest(service=name):
                cache, *others = service["volumes"]
                self.assertRegex(cache, r"^darc-el-[a-z]+-models:/root/\.cache/llama\.cpp$")
                self.assertEqual(others, ["./config/llama:/etc/llama:ro"])

    def test_a_router_started_before_its_file_exists_is_started_again(self):
        for name, service in self.services.items():
            with self.subTest(service=name):
                self.assertEqual(service.get("restart"), "unless-stopped")

    def test_other_computers_and_web_pages_cannot_manage_the_routers(self):
        # A router deletes and downloads models for anyone who can call it, without a key.
        for name, service in self.services.items():
            with self.subTest(service=name):
                for port in service["ports"]:
                    self.assertRegex(port, r"^127\.0\.0\.1:\d+:8080$")
                options = dict(zip(service["command"], service["command"][1:]))
                self.assertEqual(options.get("--cors-origins"), "localhost")

    def test_the_settings_that_silently_change_results_reach_the_routers(self):
        # Without an error, others give worse OCR of tables and other embedding vectors.
        files = router_files(self.config)
        self.assertIn(b"\nmmproj-offload = false\n", files["llama_cpp_ocr"])
        self.assertIn(b"\npooling = mean\n", files["llama_cpp_embed"])


if __name__ == "__main__":
    unittest.main()
