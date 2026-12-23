"""Probes and host names: a container that is not running has none, and Docker can take seconds
to say so."""

from __future__ import annotations

import socket
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from infra.llm import OpenAIClientService
from infra.llm_probe import probe_providers
from infra.llm_registry import LlmRegistryFile
from service_health import ServiceCheck, check_all

REPO_REGISTRY = Path(__file__).resolve().parents[2] / "config" / "llm_models.yaml"
SLOW_LOOKUP_SECONDS = 3.0
# Well below the slow lookup, and far above what a probe that gives up needs.
SOON_SECONDS = 2.0


def lookups(seconds: dict[str, float]):
    """Every host name is unknown; one in `seconds` takes that long to be."""

    def getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        time.sleep(seconds.get(name, 0))
        raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")

    return patch.object(socket, "getaddrinfo", getaddrinfo)


class SlowLookupTests(unittest.TestCase):
    def test_service_health_does_not_wait_for_a_container_that_is_not_running(self) -> None:
        checks = [
            ServiceCheck("Ollama", "http://ollama-backend:11434/", profile="ollama"),
            ServiceCheck("Neo4j", "http://neo4j-kg:7474/"),
        ]
        slow = {"ollama-backend": SLOW_LOOKUP_SECONDS, "neo4j-kg": SLOW_LOOKUP_SECONDS}
        with lookups(slow):
            started = time.perf_counter()
            ollama, neo4j = check_all(checks)
            elapsed = time.perf_counter() - started
        self.assertLess(elapsed, SOON_SECONDS)
        self.assertEqual(ollama.state, "not running")
        self.assertEqual(neo4j.state, "unreachable")
        self.assertIn("neo4j-kg", neo4j.detail)

    def test_provider_status_does_not_wait_for_a_container_that_is_not_running(self) -> None:
        config = LlmRegistryFile(REPO_REGISTRY).load()
        service = OpenAIClientService(registry_config=config, secrets={}, environ={})
        with lookups({"darc-el-ollama-backend": SLOW_LOOKUP_SECONDS}):
            started = time.perf_counter()
            probe = probe_providers(service)["ollama"]
            elapsed = time.perf_counter() - started
        self.assertLess(elapsed, SOON_SECONDS)
        self.assertEqual(probe.state, "unreachable")
        self.assertIn("--profile ollama", probe.detail)

    def test_a_slow_lookup_of_an_internet_host_is_waited_for(self) -> None:
        with lookups({"api.example.org": 1.0}):
            (health,) = check_all([ServiceCheck("Remote", "https://api.example.org/health")])
        self.assertIn("Name or service not known", health.detail)


if __name__ == "__main__":
    unittest.main()
