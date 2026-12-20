"""Service Health: the probe of every service in the compose stack, and `GET /services/health`."""

from __future__ import annotations

import unittest
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
from infra.llm import OpenAIClientService
from infra.llm_registry import LlmRegistryFile
from infra.version import backend_version
from service_health import ServiceCheck, check_all, configured_checks
from service_health.routes import router

REPO_REGISTRY = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"

NAMES = [
    "Backend API",
    "Neo4j Knowledge Graph",
    "Embedding Server (llama.cpp)",
    "Chat LLM (llama.cpp)",
    "OCR Server (llama.cpp)",
    "Ollama",
    "Chat LLM (Strata)",
    "Langfuse (tracing)",
]


def client_service(secrets: dict[str, str] | None = None) -> OpenAIClientService:
    """The repository's registry with only the given keys: none from this machine."""
    config = LlmRegistryFile(REPO_REGISTRY).load()
    return OpenAIClientService(registry_config=config, secrets=secrets or {}, environ={})


def check_named(name: str, service: OpenAIClientService | None = None) -> ServiceCheck:
    return next(c for c in configured_checks(service or client_service()) if c.name == name)


def ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"status": "ok"})


class ServiceHealthRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.requests: list[httpx.Request] = []
        self.respond = ok
        app = FastAPI()
        app.include_router(router)
        app.state.llm_client_service = client_service()
        app.state.service_health_transport = httpx.MockTransport(self.handler)
        self.app = app
        self.client = TestClient(app)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request)

    def services(self) -> list[dict]:
        response = self.client.get("/services/health")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["services"]

    def test_every_service_in_the_monitor_order(self) -> None:
        services = self.services()
        self.assertEqual([s["name"] for s in services], NAMES)
        for service in services:
            self.assertEqual(set(service), {"name", "url", "profile", "state", "detail", "version"})

    def test_the_backend_row_is_built_without_probing_itself(self) -> None:
        backend = self.services()[0]
        self.assertEqual(backend["state"], "up")
        self.assertEqual(backend["version"], backend_version())
        # The other 7 health probes, three llama.cpp /props and Ollama's /api/version; Strata
        # has no key here, so no /props for it.
        self.assertEqual(len(self.requests), 7 + 3 + 1)
        self.assertFalse(any(r.url.path == "/health" and r.url.port == 8000 for r in self.requests))

    def test_a_down_service_is_reported_with_its_detail(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.port == 7474:
                return httpx.Response(500, text="boom")
            return ok(request)

        self.respond = handler
        neo4j = self.services()[1]
        self.assertEqual(neo4j["url"], "http://localhost:7474/")
        self.assertEqual(neo4j["profile"], None)
        self.assertEqual(neo4j["state"], "down")
        self.assertEqual(neo4j["detail"], "HTTP 500: boom")
        self.assertIsNone(neo4j["version"])

    def test_strata_reports_build_info_with_the_registry_key(self) -> None:
        self.app.state.llm_client_service = client_service({"strata": "strata-secret-key"})

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.port == 1236 and request.url.path == "/props":
                if request.headers.get("Authorization") != "Bearer strata-secret-key":
                    return httpx.Response(401, json={"detail": "unauthorized"})
                return httpx.Response(200, json={"build_info": "Strata 0.1.66"})
            return ok(request)

        self.respond = handler
        strata = self.services()[6]
        self.assertEqual(strata["state"], "up")
        self.assertEqual(strata["version"], "Strata 0.1.66")
        [health] = [r for r in self.requests if r.url.port == 1236 and r.url.path == "/health"]
        self.assertNotIn("Authorization", health.headers)


class ProbeTests(unittest.TestCase):
    def run_checks(self, checks: list[ServiceCheck], handler) -> list:
        return check_all(checks, transport=httpx.MockTransport(handler))

    def test_classifies_each_service(self) -> None:
        checks = [
            ServiceCheck("Up", "http://up/health"),
            ServiceCheck("Loading", "http://loading/health", profile="llamacpp"),
            ServiceCheck("Down", "http://down/health"),
            ServiceCheck("Gone", "http://gone/health"),
            ServiceCheck("Optional", "http://optional/health", profile="ocr"),
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            if host == "up":
                return httpx.Response(200, json={"status": "ok"})
            if host == "loading":
                return httpx.Response(
                    503, json={"error": {"code": 503, "message": "Loading model"}}
                )
            if host == "down":
                return httpx.Response(500, text="boom")
            raise httpx.ConnectError("refused", request=request)

        results = {r.name: r for r in self.run_checks(checks, handler)}
        self.assertEqual(results["Up"].state, "up")
        self.assertEqual(results["Loading"].state, "loading")
        self.assertEqual(results["Loading"].detail, "Loading model")
        self.assertEqual(results["Down"].state, "down")
        self.assertIn("boom", results["Down"].detail)
        self.assertEqual(results["Gone"].state, "unreachable")
        self.assertEqual(results["Optional"].state, "not running")
        self.assertEqual(results["Optional"].detail, "Optional; start with --profile ocr")

    def test_the_health_urls_come_from_the_environment(self) -> None:
        checks = configured_checks(
            client_service(), environ={"OLLAMA_HEALTH_URL": "http://ollama:11434"}
        )
        urls = {check.name: check.url for check in checks}
        self.assertEqual(urls["Ollama"], "http://ollama:11434")
        self.assertEqual(urls["Embedding Server (llama.cpp)"], "http://localhost:8201/health")

    def test_langfuse_reports_its_version_in_the_health_payload(self) -> None:
        [result] = self.run_checks(
            [check_named("Langfuse (tracing)")],
            lambda request: httpx.Response(200, json={"status": "OK", "version": "3.2.1"}),
        )
        self.assertEqual(result.state, "up")
        self.assertEqual(result.version, "3.2.1")

    def test_neo4j_reports_its_version_from_the_discovery_document(self) -> None:
        [result] = self.run_checks(
            [check_named("Neo4j Knowledge Graph")],
            lambda request: httpx.Response(
                200, json={"neo4j_version": "5.26.0", "neo4j_edition": "community"}
            ),
        )
        self.assertEqual(result.state, "up")
        self.assertEqual(result.version, "5.26.0")

    def test_llamacpp_servers_report_build_info_from_props(self) -> None:
        names = ["Embedding Server (llama.cpp)", "Chat LLM (llama.cpp)", "OCR Server (llama.cpp)"]
        builds = {
            "http://localhost:8201/props": "b6123-0",
            "http://localhost:1235/props": "b6123-1",
            "http://localhost:8200/props": "b6123-2",
        }

        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) in builds:
                return httpx.Response(200, json={"build_info": builds[str(request.url)]})
            return httpx.Response(200, json={"status": "ok"})

        results = self.run_checks([check_named(name) for name in names], handler)
        self.assertEqual([r.state for r in results], ["up"] * 3)
        self.assertEqual([r.version for r in results], ["b6123-0", "b6123-1", "b6123-2"])

    def test_ollama_reports_its_version_from_api_version(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) == "http://ollama:11434/api/version":
                return httpx.Response(200, json={"version": "0.12.3"})
            return httpx.Response(200, text="Ollama is running")

        [check] = [
            c
            for c in configured_checks(
                client_service(), environ={"OLLAMA_HEALTH_URL": "http://ollama:11434"}
            )
            if c.name == "Ollama"
        ]
        [result] = self.run_checks([check], handler)
        self.assertEqual(result.state, "up")
        self.assertEqual(result.version, "0.12.3")

    def test_a_failing_version_request_leaves_the_service_up_without_version(self) -> None:
        failures = {
            "connection error": None,
            "non-2xx": httpx.Response(404, text="not found"),
            "bad json": httpx.Response(200, text="<html>"),
            "missing field": httpx.Response(200, json={"other": "x"}),
        }
        for label, version_response in failures.items():
            for name, path in [
                ("Ollama", "/api/version"),
                ("Embedding Server (llama.cpp)", "/props"),
            ]:
                with self.subTest(label, service=name):

                    def handler(request: httpx.Request, path=path, answer=version_response):
                        if request.url.path == path:
                            if answer is None:
                                raise httpx.ConnectError("refused", request=request)
                            return answer
                        return httpx.Response(200, text="ok")

                    [result] = self.run_checks([check_named(name)], handler)
                    self.assertEqual(result.state, "up")
                    self.assertEqual(result.detail, "HTTP 200")
                    self.assertIsNone(result.version)

    def test_no_version_request_unless_the_service_is_up(self) -> None:
        def loading(request):
            return httpx.Response(503, json={"error": {"code": 503, "message": "Loading model"}})

        def down(request):
            return httpx.Response(500, text="boom")

        def refused(request):
            raise httpx.ConnectError("refused", request=request)

        def timeout(request):
            raise httpx.ReadTimeout("slow", request=request)

        strata = check_named("Chat LLM (Strata)", client_service({"strata": "k"}))
        cases = [
            ("loading", loading, check_named("Chat LLM (llama.cpp)")),
            ("down", down, check_named("Ollama")),
            ("not running", refused, check_named("Ollama")),
            ("not running", refused, strata),
            ("unreachable", refused, check_named("Embedding Server (llama.cpp)")),
            ("unreachable", timeout, check_named("OCR Server (llama.cpp)")),
        ]
        for state, respond, check in cases:
            with self.subTest(state=state, service=check.name):
                paths: list[str] = []

                def handler(request, respond=respond, paths=paths):
                    paths.append(request.url.path)
                    return respond(request)

                [result] = self.run_checks([check], handler)
                self.assertEqual(result.state, state)
                self.assertIsNone(result.version)
                self.assertEqual(len(paths), 1)

    def test_strata_without_a_key_is_up_without_version_and_asks_nothing_more(self) -> None:
        paths: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            paths.append(request.url.path)
            return httpx.Response(200, json={"status": "ok", "build_info": "Strata 0.1.66"})

        [result] = self.run_checks([check_named("Chat LLM (Strata)")], handler)
        self.assertEqual(result.state, "up")
        self.assertIsNone(result.version)
        self.assertEqual(paths, ["/health"])

    def test_strata_key_comes_from_the_environment_variable_too(self) -> None:
        config = LlmRegistryFile(REPO_REGISTRY).load()
        service = OpenAIClientService(registry_config=config, environ={"STRATA_API_KEY": "env-key"})
        seen: list[str | None] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/props":
                seen.append(request.headers.get("Authorization"))
                return httpx.Response(200, json={"build_info": "Strata 0.1.66"})
            return httpx.Response(200, json={"status": "ok"})

        [result] = self.run_checks([check_named("Chat LLM (Strata)", service)], handler)
        self.assertEqual(result.version, "Strata 0.1.66")
        self.assertEqual(seen, ["Bearer env-key"])

    def test_strata_refusing_the_key_is_up_without_version(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/props":
                return httpx.Response(401, json={"detail": "invalid key"})
            return httpx.Response(200, json={"status": "ok"})

        check = check_named("Chat LLM (Strata)", client_service({"strata": "wrong"}))
        [result] = self.run_checks([check], handler)
        self.assertEqual(result.state, "up")
        self.assertEqual(result.detail, "HTTP 200")
        self.assertIsNone(result.version)

    def test_other_services_send_no_key(self) -> None:
        service = client_service({"strata": "strata-secret-key"})
        checks = [c for c in configured_checks(service) if c.name != "Chat LLM (Strata)"]
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, json={"status": "ok"})

        self.run_checks(checks, handler)
        self.assertTrue(seen)
        self.assertFalse(any("Authorization" in r.headers for r in seen))


if __name__ == "__main__":
    unittest.main()
