import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from indexing import chunk_text
from infra.llm import LLMRegistryFileConfig, OpenAIClientService
from infra.neo4j import Neo4jConnection
from pydantic import ValidationError
from text_extraction import (
    DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS,
    DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH,
    pdf_stream_parsing_max_tokens,
    pdf_zlib_max_output_length,
)

import main


class ChunkAndPdfSettingsTests(unittest.TestCase):
    def test_chunk_text_cuts_overlapping_windows(self):
        chunks = chunk_text("a" * 2500, chunk_size=1000, overlap=100)

        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(chunk) <= 1000 for chunk in chunks))

    def test_pdf_page_reading_uses_default_pdf_zlib_limit(self):
        with patch.dict("os.environ", {}, clear=True):
            limit = pdf_zlib_max_output_length()

        self.assertEqual(limit, DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH)

    def test_pdf_page_reading_uses_configured_pdf_zlib_limit(self):
        with patch.dict("os.environ", {"PDF_ZLIB_MAX_OUTPUT_LENGTH": "250000000"}, clear=True):
            limit = pdf_zlib_max_output_length()

        self.assertEqual(limit, 250000000)

    def test_pdf_page_reading_clamps_negative_pdf_zlib_limit(self):
        with patch.dict("os.environ", {"PDF_ZLIB_MAX_OUTPUT_LENGTH": "-1"}, clear=True):
            limit = pdf_zlib_max_output_length()

        self.assertEqual(limit, 0)

    def test_pdf_page_reading_falls_back_for_invalid_pdf_zlib_limit(self):
        with patch.dict("os.environ", {"PDF_ZLIB_MAX_OUTPUT_LENGTH": "invalid"}, clear=True):
            limit = pdf_zlib_max_output_length()

        self.assertEqual(limit, DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH)

    def test_pdf_page_reading_uses_default_stream_parsing_budget(self):
        with patch.dict("os.environ", {}, clear=True):
            limit = pdf_stream_parsing_max_tokens()

        self.assertEqual(limit, DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS)

    def test_pdf_page_reading_uses_configured_stream_parsing_budget(self):
        with patch.dict("os.environ", {"PDF_STREAM_PARSING_MAX_TOKENS": "100000000"}, clear=True):
            limit = pdf_stream_parsing_max_tokens()

        self.assertEqual(limit, 100000000)

    def test_zero_stream_parsing_budget_means_no_limit(self):
        with patch.dict("os.environ", {"PDF_STREAM_PARSING_MAX_TOKENS": "0"}, clear=True):
            limit = pdf_stream_parsing_max_tokens()

        self.assertEqual(limit, sys.maxsize)


class PydanticValidationTests(unittest.TestCase):
    def _write_llm_config(self, directory: str) -> str:
        config_path = Path(directory) / "llm_models.yaml"
        config_path.write_text(
            "\n".join(
                [
                    "default_provider: llama.cpp",
                    'default_model: "ministral-3:3b"',
                    'default_embedding_model: "nomic-embed-text"',
                    "provider_defaults:",
                    '  ollama: "ministral-3:3b"',
                    '  llama_cpp: "mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M"',
                    '  openrouter: "openrouter/auto"',
                    "models:",
                    '  "ministral-3:3b":',
                    "    provider: ollama",
                    "    base_url: http://ollama:11434",
                    '  "nomic-embed-text":',
                    "    provider: ollama",
                    "    base_url: http://ollama:11434",
                    '  "mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M":',
                    "    provider: llama.cpp",
                    "    base_url: http://llama-cpp:8080",
                    '  "openrouter/auto":',
                    "    provider: openrouter",
                    "    base_url: https://openrouter.ai/api/v1",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        return str(config_path)

    def test_neo4j_service_uses_env_defaults(self):
        with patch.dict(
            "os.environ",
            {
                "NEO4J_URI": " bolt://example:7687 ",
                "NEO4J_USER": " neo4j-user ",
                "NEO4J_PASS": " secret ",
            },
            clear=True,
        ):
            service = Neo4jConnection()

        self.assertEqual(service.uri, "bolt://example:7687")
        self.assertEqual(service.user, "neo4j-user")
        self.assertEqual(service.password, "secret")

    def test_neo4j_service_requires_password(self):
        with patch.dict(
            "os.environ",
            {
                "NEO4J_URI": "bolt://example:7687",
                "NEO4J_USER": "neo4j-user",
            },
            clear=True,
        ):
            with self.assertRaises(ValidationError) as exc:
                Neo4jConnection()

        self.assertIn("Missing Neo4j password", str(exc.exception))

    def test_llm_client_service_uses_yaml_registry(self):
        created_clients: list[tuple[str, str]] = []

        def fake_client_factory(base_url: str, api_key: str):
            created_clients.append((base_url, api_key))
            return {"base_url": base_url, "api_key": api_key}

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_llm_config(temp_dir)
            registry_config = LLMRegistryFileConfig.model_validate(
                yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
            )
            service = OpenAIClientService(
                registry_config=registry_config,
                api_key=" test-key ",
                client_factory=fake_client_factory,
            )

        self.assertEqual(service.default_provider, "llama_cpp")
        self.assertEqual(service.default_model, "ministral-3:3b")
        self.assertEqual(service.chat_model, "ministral-3:3b")
        self.assertEqual(service.embedding_model, "nomic-embed-text")
        self.assertEqual(
            created_clients,
            [
                ("http://ollama:11434/v1", "test-key"),
                ("http://ollama:11434/v1", "test-key"),
                ("http://llama-cpp:8080/v1", "test-key"),
                ("https://openrouter.ai/api/v1", "test-key"),
            ],
        )
        self.assertEqual(
            service.get_client(model_name="ministral-3:3b"),
            {"base_url": "http://ollama:11434/v1", "api_key": "test-key"},
        )
        self.assertEqual(
            service.get_llama_cpp_client(),
            {"base_url": "http://llama-cpp:8080/v1", "api_key": "test-key"},
        )
        self.assertEqual(
            service.get_openrouter_client(),
            {"base_url": "https://openrouter.ai/api/v1", "api_key": "test-key"},
        )
        status_payload = service.status_payload()
        self.assertIn("models", status_payload)
        self.assertIn("ministral-3:3b", status_payload["models"])
        self.assertIn("openrouter", status_payload["providers"])

    def test_llm_client_service_falls_back_to_ollama_provider(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = self._write_llm_config(temp_dir)
            registry_config = LLMRegistryFileConfig.model_validate(
                yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
            )
            service = OpenAIClientService(
                registry_config=registry_config,
                default_provider="unknown",
                client_factory=lambda base_url, api_key: {
                    "base_url": base_url,
                    "api_key": api_key,
                },
            )

        self.assertEqual(service.default_provider, "llama_cpp")
        selected_client = service.get_client()
        self.assertEqual(selected_client["base_url"], "http://ollama:11434/v1")

    def test_llm_client_service_raises_for_missing_yaml(self):
        with self.assertRaises(ValueError) as exc:
            main.load_llm_registry_config("C:/missing/llm_models.yaml")

        self.assertIn("LLM config file not found", str(exc.exception))


if __name__ == "__main__":
    unittest.main()
