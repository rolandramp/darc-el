"""Saving the Model Registry while llama.cpp routers use it: `PUT /llm/registry`."""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient
from infra.background_operations import BackgroundOperations, OperationBusy
from infra.errors import install_error_handlers
from infra.llama_routers import router_files, update_routers_at_start
from infra.llm_registry import LlmRegistryFile, parse_registry
from infra.routes import router

from tests.fakes import CHAT_PARAMETERS
from tests.test_llama_routers import registry

PROVIDERS = {
    "chat-router": "chat_router",
    "embed-router": "embed_router",
    "ocr-router": "ocr_router",
}


def unwritable(path):
    """Makes replacing the file at `path` fail."""
    replace = os.replace

    def refuse(source, target):
        if Path(target) == path:
            raise PermissionError("read-only")
        replace(source, target)

    return patch("infra.files.os.replace", refuse)


def down(provider, text):
    """The answer of a router that can't be reached."""
    raise httpx.ConnectError("no running container")


class RegistrySaveTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "llm_models.yaml"
        self.path.write_text(yaml.safe_dump(registry()), encoding="utf-8")
        self.folder = Path(directory.name) / "llama"
        self.folder.mkdir()
        for name, text in router_files(parse_registry(registry())).items():
            (self.folder / f"{name}.ini").write_bytes(text)

        self.file = LlmRegistryFile(self.path)
        self.operations = BackgroundOperations()
        self.app = FastAPI()
        self.app.include_router(router)
        install_error_handlers(self.app)
        self.app.state.llm_registry_file = self.file
        self.app.state.llm_client_service = self.file.client_service()
        self.app.state.operations = self.operations
        self.app.state.llm_probe_transport = httpx.MockTransport(self.route)
        self.client = TestClient(self.app)

        self.reloads = []  # (Provider, the settings file it found), one per call
        self.answer = lambda provider, text: httpx.Response(200, json={"data": []})
        self.before = self.state()

    def route(self, request):
        """A router that reads its settings file when it is asked to reload."""
        self.assertEqual(request.url.raw_path, b"/models?reload=1")
        provider = PROVIDERS[request.url.host]
        path = self.folder / f"{provider}.ini"
        text = path.read_text(encoding="utf-8") if path.exists() else None
        self.reloads.append((provider, text))
        return self.answer(provider, text)

    def refuse_option(self, option):
        def answer(provider, text):
            if option in (text or ""):
                message = f"option '{option}' not recognized in preset"
                return httpx.Response(500, json={"error": {"message": message}})
            return httpx.Response(200, json={"data": []})

        self.answer = answer

    def state(self):
        """Everything a refused save must leave as it was."""
        return (
            self.path.read_bytes(),
            {path.name: path.read_bytes() for path in self.folder.iterdir()},
            self.app.state.llm_client_service,
        )

    def files(self):
        return {path.stem: path.read_text(encoding="utf-8") for path in self.folder.iterdir()}

    def save(self, raw):
        return self.client.put(
            "/llm/registry", json={"registry": raw, "base_revision": self.file.revision()}
        )

    def saved(self, raw):
        response = self.save(raw)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def refused(self, raw, status):
        response = self.save(raw)
        self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(self.state(), self.before)
        return response.json()["detail"]

    # -- without an operation

    def test_changed_settings_reach_only_the_router_they_belong_to(self):
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        reply = self.saved(raw)
        self.assertEqual([name for name, _ in self.reloads], ["chat_router"])
        self.assertIn("ctx-size = 8192\n", self.reloads[0][1])
        self.assertEqual(reply["warnings"], [])
        live = self.app.state.llm_client_service.models["org/other:Q4"]
        self.assertEqual((live.server or {})["ctx-size"], "8192")
        self.assertEqual(self.file.load().models["org/other:Q4"], live)

    def test_a_refusal_undoes_the_save_on_every_router(self):
        # Each router in turn is the one that refuses, so one of the two is the second.
        for refusing, model in (("chat_router", "org/other:Q4"), ("ocr_router", "org/ocr:Q4")):
            with self.subTest(refusing=refusing):
                self.reloads.clear()
                self.refuse_option("no-such-key")
                raw = registry()
                raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
                raw["models"]["org/ocr:Q4"]["server"]["ctx-size"] = 8192
                raw["models"][model]["server"]["no-such-key"] = "1"
                detail = self.refused(raw, 400)
                self.assertIn(refusing, detail)
                self.assertIn("option 'no-such-key' not recognized", detail)
                old = self.files()
                for name in ("chat_router", "ocr_router"):
                    found = [text for provider, text in self.reloads if provider == name]
                    self.assertEqual(len(found), 2)
                    self.assertNotEqual(found[0], old[name])
                    self.assertEqual(found[1], old[name])

    def test_a_refused_new_router_leaves_no_file(self):
        raw = registry()
        raw["providers"]["plain"]["router"] = True
        with (
            patch.dict(PROVIDERS, {"plain": "plain"}),
            self.assertLogs("infra.registry_save", "WARNING"),
        ):
            self.answer = lambda provider, text: httpx.Response(500, json={"error": "no"})
            self.refused(raw, 400)

    def test_an_unreachable_router_gives_a_saved_registry_and_a_warning(self):
        self.answer = down
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        (warning,) = self.saved(raw)["warnings"]
        self.assertIn("chat_router", warning)
        self.assertIn("no running container", warning)
        self.assertIn("ctx-size = 8192\n", self.files()["chat_router"])
        saved = self.file.load().models["org/other:Q4"]
        self.assertEqual((saved.server or {})["ctx-size"], "8192")

    def test_a_router_without_its_key_is_not_called_and_gives_a_warning(self):
        raw = registry()
        raw["providers"]["chat_router"]["requires_key"] = True
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        (warning,) = self.saved(raw)["warnings"]
        self.assertIn("API key", warning)
        self.assertEqual(self.reloads, [])

    def test_a_registry_that_cannot_be_written_restores_the_routers(self):
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        with unwritable(self.path):
            self.refused(raw, 503)
        self.assertEqual(len(self.reloads), 2)
        self.assertEqual(self.reloads[1], ("chat_router", self.files()["chat_router"]))

    def test_a_secrets_file_that_cannot_be_written_undoes_the_registry_too(self):
        self.file.set_secret("plain", "k-123")
        raw = registry()
        del raw["providers"]["plain"], raw["models"]["plain-chat"]
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        with unwritable(self.file.secrets_path):
            self.refused(raw, 503)
        self.assertEqual(self.reloads[-1], ("chat_router", self.files()["chat_router"]))

    def test_a_settings_file_that_cannot_be_written_undoes_the_others(self):
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        raw["models"]["org/ocr:Q4"]["server"]["ctx-size"] = 8192
        with (
            unwritable(self.folder / "ocr_router.ini"),
            self.assertLogs("infra.registry_save", "WARNING"),
        ):
            self.refused(raw, 503)
        self.assertEqual(self.reloads, [])

    def test_a_second_save_during_a_reload_is_refused(self):
        seconds = []

        def save_again(provider, text):
            if not seconds:
                seconds.append(self.save(registry()))
            return httpx.Response(200, json={"data": []})

        self.answer = save_again
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.saved(raw)
        self.assertEqual(seconds[0].status_code, 409)
        self.saved(registry())  # and the next one is not

    def test_a_registry_changed_on_disk_during_the_reload_is_kept(self):
        edited = self.path.read_bytes() + b"# by hand\n"

        def edit(provider, text):
            self.path.write_bytes(edited)
            return httpx.Response(200, json={"data": []})

        self.answer = edit
        old = self.files()
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.assertEqual(self.save(raw).status_code, 409)
        self.assertEqual(self.path.read_bytes(), edited)
        self.assertEqual(self.files(), old)

    # -- during an operation

    def test_a_new_model_is_saved_and_reloaded_during_an_operation(self):
        with self.operations.reserve("analysis"):
            self.saved(self.add_model(registry()))
        ((provider, text),) = self.reloads
        self.assertEqual(provider, "chat_router")
        self.assertIn("[org/new:Q4]\n", text)

    def test_what_would_stop_a_model_is_refused_during_an_operation(self):
        changed = registry()
        changed["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        removed = registry()
        del removed["models"]["org/other:Q4"]
        moved = registry()
        moved["default_model"] = "org/other:Q4"
        provider_removed = registry()
        del provider_removed["providers"]["ocr_router"], provider_removed["models"]["org/ocr:Q4"]
        del provider_removed["default_ocr_model"]
        for case, raw, models in (
            ("changed settings", changed, ["org/other:Q4"]),
            ("a removed model", removed, ["org/other:Q4"]),
            ("a moved default", moved, ["org/chat:Q4", "org/other:Q4"]),
            ("a removed router", provider_removed, ["org/ocr:Q4"]),
        ):
            with self.subTest(case), self.operations.reserve("analysis"):
                detail = self.refused(raw, 409)
                self.assertIn("An Analysis Run", detail)
                named = [model for model in registry()["models"] if model in detail]
                self.assertEqual(named, models)
        self.assertEqual(self.reloads, [])

    def test_other_changes_are_saved_during_an_operation_without_a_reload(self):
        raw = registry()
        raw["models"]["org/chat:Q4"]["parameters"]["max_tokens"] = 99
        raw["providers"]["plain"]["base_url"] = "http://moved:8080"
        raw["providers"]["more"] = {"base_url": "http://more:8080"}
        with self.operations.reserve("analysis"):
            self.saved(raw)
            key = self.client.put("/llm/providers/plain/secret", json={"api_key": "k-123"})
            self.assertEqual(key.status_code, 200)
            del raw["providers"]["plain"], raw["models"]["plain-chat"]
            self.saved(raw)
        self.assertEqual(self.reloads, [])

    def miss_a_reload(self):
        """Change a model's settings while its router, which keeps running, can't be asked."""

        up, self.answer = self.answer, down
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.assertEqual(len(self.saved(raw)["warnings"]), 1)
        self.answer = up
        self.reloads.clear()
        return raw

    def add_model(self, raw):
        raw["models"]["org/new:Q4"] = {
            "provider": "chat_router",
            "role": "chat",
            "parameters": dict(CHAT_PARAMETERS),
        }
        return raw

    def test_a_missed_reload_is_made_up_for_by_the_next_save(self):
        raw = self.miss_a_reload()
        self.assertEqual(self.saved(raw)["warnings"], [])
        self.assertEqual([name for name, _ in self.reloads], ["chat_router"])
        self.saved(raw)
        self.assertEqual(len(self.reloads), 1)

    def test_a_late_refusal_of_saved_settings_does_not_block_other_changes(self):
        raw = self.miss_a_reload()
        self.refuse_option("ctx-size = 8192")
        raw["providers"]["plain"]["base_url"] = "http://moved:8080"
        (warning,) = self.saved(raw)["warnings"]
        self.assertIn("chat_router", warning)
        self.assertIn("not recognized", warning)
        self.assertEqual(self.file.load().providers["plain"].base_url, "http://moved:8080")

    def test_a_missed_reload_is_not_made_up_for_during_an_operation(self):
        raw = self.miss_a_reload()
        with self.operations.reserve("analysis"):
            raw["models"]["org/chat:Q4"]["parameters"]["max_tokens"] = 99
            self.saved(raw)
            self.assertEqual(self.reloads, [])
            self.before = self.state()
            self.assertIn("org/other:Q4", self.refused(self.add_model(raw), 409))
        self.assertEqual(self.reloads, [])

    # After a missed reload the router may have been started again: then it runs the newer file.

    def test_an_undone_setting_reaches_a_router_that_was_started_meanwhile(self):
        self.miss_a_reload()
        self.saved(registry())
        self.assertEqual(self.reloads, [("chat_router", self.files()["chat_router"])])

    def test_an_undone_setting_counts_as_a_change_during_an_operation(self):
        self.miss_a_reload()
        self.before = self.state()
        with self.operations.reserve("analysis"):
            detail = self.refused(self.add_model(registry()), 409)
        self.assertIn("org/other:Q4", detail)
        self.assertEqual(self.reloads, [])

    def test_every_version_since_the_last_reload_counts_during_an_operation(self):
        # Three missed: a change, the change with a new model, and the original again. Started in
        # between, the router runs the one with the new model.
        self.miss_a_reload()

        self.answer = down
        extra = self.add_model(registry())
        extra["models"]["org/new:Q4"]["server"] = {"ctx-size": "1"}
        extra["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.saved(extra)
        self.saved(registry())
        self.before = self.state()
        with self.operations.reserve("analysis"):
            detail = self.refused(self.add_model(registry()), 409)
        self.assertIn("org/new:Q4", detail)

    def test_a_router_first_started_after_the_backend_counts_during_an_operation(self):
        for path in self.folder.iterdir():
            path.unlink()
        with self.assertLogs("infra.llama_routers", "WARNING"):
            self.start_with_a_changed_file(500)
        self.app.state.llm_client_service = self.file.client_service()
        self.before = self.state()
        with self.operations.reserve("analysis"):
            self.assertIn("org/other:Q4", self.refused(registry(), 409))

    def test_a_slow_reload_at_the_start_does_not_hide_a_later_miss(self):
        asked, release = threading.Event(), threading.Event()

        def slow(request):
            asked.set()
            release.wait(10)
            return httpx.Response(200, json={})

        self.edited_file()
        update_routers_at_start(self.file, self.file.client_service(), httpx.MockTransport(slow))
        self.assertTrue(asked.wait(10))
        up = self.answer

        self.answer = down
        self.saved(registry())
        release.set()
        self.join_reloads()
        self.answer = up
        self.reloads.clear()
        self.saved(registry())
        self.assertEqual([name for name, _ in self.reloads], ["chat_router"])

    def test_a_reload_missed_while_undoing_a_save_is_made_up_for(self):
        # The router takes the new settings, the registry can't be written, and then the router
        # is gone: it still runs what was undone.
        def once(provider, text):
            if len(self.reloads) > 1:
                raise httpx.ConnectError("no running container")
            return httpx.Response(200, json={"data": []})

        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        up, self.answer = self.answer, once
        with (
            unwritable(self.path),
            self.assertLogs("infra.registry_save", "WARNING"),
        ):
            self.refused(raw, 503)
        self.answer = up
        self.reloads.clear()
        with self.operations.reserve("analysis"):
            self.assertIn("org/other:Q4", self.refused(self.add_model(registry()), 409))
        self.saved(registry())
        self.assertEqual(self.reloads, [("chat_router", self.files()["chat_router"])])

    def test_a_deleted_settings_file_does_not_hide_what_its_router_runs(self):
        (self.folder / "chat_router.ini").unlink()
        self.before = self.state()
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        with self.operations.reserve("analysis"):
            self.assertIn("org/other:Q4", self.refused(raw, 409))

    def edited_file(self):
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return raw

    def join_reloads(self):
        for thread in threading.enumerate():
            if thread.name.startswith("reload-"):
                thread.join(10)

    def start_with_a_changed_file(self, status):
        """Start the server after an edit of the registry file; the router answers `status`."""
        raw = self.edited_file()
        transport = httpx.MockTransport(lambda request: httpx.Response(status, json={}))
        update_routers_at_start(self.file, self.file.client_service(), transport)
        self.join_reloads()
        return raw

    def test_a_reload_done_at_the_start_is_not_repeated(self):
        self.saved(self.start_with_a_changed_file(200))
        self.assertEqual(self.reloads, [])

    def test_a_reload_missed_at_the_start_is_made_up_for(self):
        with self.assertLogs("infra.llama_routers", "WARNING"):
            raw = self.start_with_a_changed_file(500)
        with self.operations.reserve("analysis"):
            self.assertEqual(self.save(self.add_model(raw)).status_code, 409)
        self.saved(raw)
        self.assertEqual([name for name, _ in self.reloads], ["chat_router"])

    def test_no_operation_starts_before_the_saved_registry_is_live(self):
        busy = []
        client_service = self.file.client_service

        def watched():
            busy.append(self.operations.busy())
            return client_service()

        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        with patch.object(self.file, "client_service", watched):
            self.saved(raw)
        self.assertEqual(busy, ["A save of server settings"])

    def test_no_operation_starts_while_a_save_may_stop_its_model(self):
        started = []

        def start(provider, text):
            try:
                with self.operations.reserve("analysis"):
                    started.append(True)
            except OperationBusy as exc:
                started.append(str(exc))
            return httpx.Response(200, json={"data": []})

        self.answer = start
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        self.saved(raw)
        self.assertEqual(started, ["A save of server settings is running"])
        with self.operations.reserve("analysis"):
            pass

    def test_routers_are_asked_side_by_side(self):
        # So one that is slow to stop its model does not add its time to the others'.
        both = threading.Barrier(2, timeout=5)

        def wait(provider, text):
            both.wait()
            return httpx.Response(200, json={"data": []})

        self.answer = wait
        raw = registry()
        raw["models"]["org/other:Q4"]["server"]["ctx-size"] = 8192
        raw["models"]["org/ocr:Q4"]["server"]["ctx-size"] = 8192
        self.assertEqual(self.saved(raw)["warnings"], [])
        self.assertEqual({name for name, _ in self.reloads}, {"chat_router", "ocr_router"})


if __name__ == "__main__":
    unittest.main()
