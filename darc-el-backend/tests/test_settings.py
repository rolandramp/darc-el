import sys
import unittest
from unittest.mock import patch

from indexing import chunk_text
from infra.neo4j import Neo4jConnection
from pydantic import ValidationError
from text_extraction import (
    DEFAULT_PDF_STREAM_PARSING_MAX_TOKENS,
    DEFAULT_PDF_ZLIB_MAX_OUTPUT_LENGTH,
    pdf_stream_parsing_max_tokens,
    pdf_zlib_max_output_length,
)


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


class Neo4jSettingsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
