from __future__ import annotations

import base64
import importlib.util
import io
import unittest
from unittest.mock import MagicMock, patch

from text_extraction import (
    OcrMode,
    OcrService,
    UnsupportedOcrInputError,
    describe_ocr_unavailable,
    estimate_image_tokens,
    parse_page_spec,
)
from text_extraction.ocr_prompts import (
    DOCUMENT_LAYOUT_PROMPT,
    DOCUMENT_MARKDOWN_PROMPT,
    KIE_OPEN_PROMPT,
    KIE_SCHEMA_PROMPT,
    PLAIN_OCR_PROMPT,
    prompt_for_mode,
)

from tests.fakes import OCR_PARAMETERS


def _completion(text: str, finish_reason: str | None = "stop") -> dict:
    return {
        "choices": [
            {
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }
        ]
    }


class EstimateImageTokensTests(unittest.TestCase):
    def test_768_pixel_square_matches_model_geometry(self) -> None:
        # 768 / 16 = 48 patches per side, merged 2x2 -> 24 x 24 tokens.
        self.assertEqual(estimate_image_tokens(768, 768), 576)

    def test_datasheet_page_token_estimate(self) -> None:
        # 1275 x 1650 at 150 DPI is the reference page from llama.cpp issue #29629.
        self.assertEqual(estimate_image_tokens(1275, 1650), 2080)

    def test_non_positive_dimensions_return_zero(self) -> None:
        self.assertEqual(estimate_image_tokens(0, 100), 0)


class ParsePageSpecTests(unittest.TestCase):
    def test_missing_spec_selects_every_page(self) -> None:
        self.assertEqual(parse_page_spec(None, 3), [1, 2, 3])
        self.assertEqual(parse_page_spec("   ", 2), [1, 2])

    def test_ranges_and_singles_are_expanded_in_order(self) -> None:
        self.assertEqual(parse_page_spec("1-3,7", 10), [1, 2, 3, 7])
        self.assertEqual(parse_page_spec("5, 2-3", 10), [5, 2, 3])

    def test_duplicates_are_removed(self) -> None:
        self.assertEqual(parse_page_spec("1,1-2,2", 5), [1, 2])

    def test_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_page_spec("0-2", 5)
        with self.assertRaises(ValueError):
            parse_page_spec("4-9", 5)

    def test_descending_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_page_spec("5-2", 10)

    def test_garbage_raises(self) -> None:
        with self.assertRaises(ValueError):
            parse_page_spec("first-page", 10)
        with self.assertRaises(ValueError):
            parse_page_spec(",", 10)


class PromptForModeTests(unittest.TestCase):
    def test_modes_map_to_vendored_prompts(self) -> None:
        self.assertEqual(prompt_for_mode("plain"), PLAIN_OCR_PROMPT)
        self.assertEqual(prompt_for_mode("markdown"), DOCUMENT_MARKDOWN_PROMPT)
        self.assertEqual(prompt_for_mode("layout"), DOCUMENT_LAYOUT_PROMPT)
        self.assertEqual(prompt_for_mode("kie_open"), KIE_OPEN_PROMPT)

    def test_kie_schema_uses_literal_replacement(self) -> None:
        schema = '{"title": "string", "value": "number"}'
        prompt = prompt_for_mode("kie_schema", schema)
        self.assertIn(schema, prompt)
        self.assertNotIn("{schema_json}", prompt)
        # Braces outside the placeholder must survive untouched.
        self.assertTrue(prompt.startswith("Extract the information from the image"))
        self.assertEqual(KIE_SCHEMA_PROMPT.count("{schema_json}"), 1)

    def test_kie_schema_requires_a_schema(self) -> None:
        with self.assertRaises(ValueError):
            prompt_for_mode("kie_schema")
        with self.assertRaises(ValueError):
            prompt_for_mode("kie_schema", "   ")

    def test_unknown_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            prompt_for_mode("figure_captioning")


class OcrServiceTests(unittest.TestCase):
    def _service(self, text: str = "Extracted text") -> tuple[OcrService, MagicMock]:
        client = MagicMock()
        client.chat.completions.create.return_value = _completion(text)
        service = OcrService(client=client, model_name="ocr-model", **OCR_PARAMETERS)
        return service, client

    def test_pdf_pages_are_transcribed_and_joined(self) -> None:
        service, client = self._service("Page text")
        client.chat.completions.create.side_effect = [
            _completion("First page"),
            _completion("Second page"),
        ]

        with patch.object(
            OcrService,
            "_rasterize_pdf",
            return_value=(5, [(1, b"png-one", 576), (3, b"png-three", 600)]),
        ):
            result = service.ocr_document(
                file_name="paper.pdf",
                content_type="application/pdf",
                data=b"%PDF-1.7 fake",
                mode=OcrMode.MARKDOWN,
            )

        self.assertEqual(result.file_name, "paper.pdf")
        self.assertEqual(result.source_type, "pdf")
        self.assertEqual(result.page_count, 5)
        self.assertEqual([page.page_number for page in result.pages], [1, 3])
        self.assertEqual([page.text for page in result.pages], ["First page", "Second page"])
        self.assertEqual(result.text, "First page\n\nSecond page")
        self.assertEqual(client.chat.completions.create.call_count, 2)

    def test_request_payload_matches_the_model_contract(self) -> None:
        service, client = self._service("ok")

        with patch.object(
            OcrService,
            "_rasterize_pdf",
            return_value=(1, [(1, b"\x89PNG-bytes", 100)]),
        ):
            service.ocr_document(
                file_name="paper.pdf",
                content_type="application/pdf",
                data=b"%PDF-1.7 fake",
                mode=OcrMode.PLAIN,
            )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "ocr-model")
        self.assertEqual(kwargs["max_tokens"], 16384)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["timeout"], 600)
        self.assertEqual(kwargs["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})

        content = kwargs["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "image_url")
        encoded = base64.b64encode(b"\x89PNG-bytes").decode("ascii")
        self.assertEqual(content[0]["image_url"]["url"], "data:image/png;base64," + encoded)
        self.assertEqual(content[1], {"type": "text", "text": PLAIN_OCR_PROMPT})

    def test_image_upload_skips_pdf_rasterisation(self) -> None:
        service, client = self._service("Image text")

        with patch.object(
            OcrService,
            "_prepare_image",
            return_value=(1, b"png-bytes", 42),
        ) as prepare:
            result = service.ocr_document(
                file_name="scan.png",
                content_type="image/png",
                data=b"png",
            )

        prepare.assert_called_once_with(b"png")
        self.assertEqual(result.source_type, "image")
        self.assertEqual(result.page_count, 1)
        self.assertEqual(result.pages[0].image_tokens, 42)
        self.assertEqual(client.chat.completions.create.call_count, 1)

    def test_finish_reason_is_recorded_when_generation_is_truncated(self) -> None:
        service, client = self._service()
        client.chat.completions.create.return_value = _completion("partial", finish_reason="length")

        with patch.object(
            OcrService,
            "_rasterize_pdf",
            return_value=(1, [(1, b"png", 10)]),
        ):
            result = service.ocr_document(
                file_name="paper.pdf",
                content_type="application/pdf",
                data=b"%PDF",
            )

        self.assertEqual(result.pages[0].finish_reason, "length")

    def test_empty_input_is_rejected(self) -> None:
        service, _ = self._service()
        with self.assertRaises(UnsupportedOcrInputError):
            service.ocr_document(file_name="paper.pdf", content_type="application/pdf", data=b"")

    def test_unsupported_input_type_is_rejected(self) -> None:
        service, _ = self._service()
        with self.assertRaises(UnsupportedOcrInputError):
            service.ocr_document(file_name="archive.zip", content_type="application/zip", data=b"x")

    def test_missing_client_raises_actionable_error(self) -> None:
        service = OcrService(model_name="ocr-model", **OCR_PARAMETERS)
        with self.assertRaises(RuntimeError):
            service._resolve_client()

    def test_client_is_looked_up_from_the_shared_registry(self) -> None:
        registry = MagicMock()
        registry.get_client.return_value = "sentinel-client"
        service = OcrService(llm_client_service=registry, model_name="ocr-model", **OCR_PARAMETERS)

        self.assertEqual(service._resolve_client(), "sentinel-client")
        registry.get_client.assert_called_once_with(model_name="ocr-model")

    def test_model_parameters_have_no_defaults(self) -> None:
        from pydantic import ValidationError

        for key in OCR_PARAMETERS:
            with self.subTest(key), self.assertRaisesRegex(ValidationError, key):
                OcrService(
                    client=MagicMock(), **{k: v for k, v in OCR_PARAMETERS.items() if k != key}
                )

    def test_render_scale_shrinks_towards_the_token_budget(self) -> None:
        # A4 in PDF points, rendered at 200 DPI would be ~3820 image tokens.
        service = OcrService(
            client=MagicMock(),
            model_name="ocr-model",
            **OCR_PARAMETERS,
            max_image_tokens=1000,
            dpi=200,
        )
        scale = service._render_scale(595, 842)
        tokens = estimate_image_tokens(round(595 * scale), round(842 * scale))
        self.assertLessEqual(tokens, 1000)

    def test_render_scale_stays_positive_for_oversized_pages(self) -> None:
        service = OcrService(
            client=MagicMock(),
            model_name="ocr-model",
            **OCR_PARAMETERS,
            max_image_tokens=256,
            dpi=200,
        )
        scale = service._render_scale(30000, 40000)
        self.assertGreater(scale, 0)
        tokens = estimate_image_tokens(round(30000 * scale), round(40000 * scale))
        self.assertLessEqual(tokens, 256)


class DescribeOcrUnavailableTests(unittest.TestCase):
    def test_connection_errors_mention_the_ocr_profile(self) -> None:
        message = describe_ocr_unavailable(ConnectionError("Connection refused"))
        self.assertIn("--profile ocr", message)
        self.assertIn("Connection refused", message)

    def test_other_errors_pass_through(self) -> None:
        self.assertEqual(describe_ocr_unavailable(ValueError("bad pages")), "bad pages")


@unittest.skipUnless(
    importlib.util.find_spec("pypdfium2") and importlib.util.find_spec("PIL"),
    "pypdfium2 and Pillow are required for rasterisation",
)
class RasterisationTests(unittest.TestCase):
    def test_blank_pdf_page_is_rasterised_to_png(self) -> None:
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=595, height=842)  # A4 in points
        buffer = io.BytesIO()
        writer.write(buffer)

        service = OcrService(client=MagicMock(), model_name="ocr-model", **OCR_PARAMETERS)
        page_count, pages = service._rasterize_pdf(buffer.getvalue(), None)

        self.assertEqual(page_count, 1)
        page_number, png_bytes, image_tokens = pages[0]
        self.assertEqual(page_number, 1)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))
        self.assertGreater(image_tokens, 0)
        self.assertLessEqual(image_tokens, service.max_image_tokens)

    def test_page_selector_limits_rendered_pages(self) -> None:
        from pypdf import PdfWriter

        writer = PdfWriter()
        for _ in range(4):
            writer.add_blank_page(width=595, height=842)
        buffer = io.BytesIO()
        writer.write(buffer)

        service = OcrService(client=MagicMock(), model_name="ocr-model", **OCR_PARAMETERS)
        page_count, pages = service._rasterize_pdf(buffer.getvalue(), "2,4")

        self.assertEqual(page_count, 4)
        self.assertEqual([page[0] for page in pages], [2, 4])


if __name__ == "__main__":
    unittest.main()
