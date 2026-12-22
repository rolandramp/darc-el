"""Rasterise documents and run them through the OvisOCR3 llama.cpp server.

The OCR model runs in its own container (compose profile ``ocr``) and exposes an
OpenAI-compatible ``/v1/chat/completions`` endpoint. This service owns the part
llama.cpp cannot do: turning a PDF into page images and enforcing an image token
budget so a single dense page cannot exhaust the server context.
"""

from __future__ import annotations

import base64
import io
import math
import re
from typing import Any, ClassVar

from corpus import FigureReading
from infra.completion_text import extract_completion_text, extract_finish_reason
from pydantic import BaseModel, ConfigDict, Field

from .figures import has_numbers, read_chart
from .ocr_prompts import CHART_PARSING_PROMPT, PLAIN_OCR_PROMPT, prompt_for_mode
from .ocr_request import OcrDocumentResult, OcrMode, OcrPageResult

# Qwen3.5 vision encoder: 16px patches, 2x2 spatial merge.
PATCH_SIZE = 16
SPATIAL_MERGE_SIZE = 2

# Enough for the longest figure; an answer that goes on is one that repeats itself.
FIGURE_MAX_TOKENS = 4096

PDF_CONTENT_TYPES = {"application/pdf"}
IMAGE_CONTENT_TYPES = {
    "image/png": "png",
    "image/jpeg": "jpeg",
    "image/jpg": "jpeg",
    "image/webp": "webp",
    "image/tiff": "tiff",
}

_PAGE_SPEC_PART_RE = re.compile(r"^(\d+)(?:\s*-\s*(\d+))?$")


class UnsupportedOcrInputError(ValueError):
    pass


def estimate_image_tokens(width_px: int, height_px: int) -> int:
    """Estimate the vision token count for an image of the given pixel size."""
    if width_px <= 0 or height_px <= 0:
        return 0
    patches_wide = math.ceil(width_px / PATCH_SIZE)
    patches_high = math.ceil(height_px / PATCH_SIZE)
    return math.ceil(patches_wide * patches_high / (SPATIAL_MERGE_SIZE**2))


def parse_page_spec(spec: str | None, page_count: int) -> list[int]:
    """Expand a page selector such as ``"1-3,7"`` into 1-based page numbers.

    An empty or missing spec selects every page. Ranges are inclusive and
    results are de-duplicated while preserving order.
    """
    if page_count < 1:
        raise ValueError("Document has no pages to process")

    raw = (spec or "").strip()
    if not raw:
        return list(range(1, page_count + 1))

    selected: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue

        match = _PAGE_SPEC_PART_RE.match(token)
        if not match:
            raise ValueError(f"Invalid page selector: {token!r}. Use forms like '3' or '1-5,9'.")

        start = int(match.group(1))
        end = int(match.group(2) or start)
        if start > end:
            raise ValueError(f"Invalid page range: {token!r}")
        if start < 1 or end > page_count:
            raise ValueError(
                f"Page selector {token!r} is outside the document range 1-{page_count}"
            )

        for page_number in range(start, end + 1):
            if page_number not in seen:
                seen.add(page_number)
                selected.append(page_number)

    if not selected:
        raise ValueError("Page selector matched no pages")
    return selected


class OcrService(BaseModel):
    """Run OvisOCR3 over PDFs and images.

    The model name and its Model Parameters (`temperature`, `max_tokens`, `request_timeout`)
    come from the OCR model's registry entry; they have no defaults here.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    default_max_image_tokens: ClassVar[int] = 4096

    model_name: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0)
    max_tokens: int = Field(ge=1)
    request_timeout: float = Field(gt=0)
    dpi: int = Field(default=200, ge=72, le=600)
    max_image_tokens: int = Field(default=default_max_image_tokens, ge=256)

    client: Any | None = Field(
        default=None,
        description="Pre-built OpenAI-compatible client; takes precedence over llm_client_service.",
    )
    llm_client_service: Any | None = Field(
        default=None,
        description="Shared client registry, used to look up the OCR model client.",
    )

    def with_overrides(
        self,
        temperature: float | None = None,
        max_tokens: int | None = None,
        request_timeout: float | None = None,
    ) -> "OcrService":
        """A new service with a Text Extraction's overrides; a value not given keeps this
        service's. The values are validated like the registry's."""
        return OcrService(
            **{
                **dict(self),
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
                "request_timeout": (
                    self.request_timeout if request_timeout is None else request_timeout
                ),
            }
        )

    def model_parameters(self) -> dict[str, Any]:
        """The model and the effective Model Parameters, as a Text Extraction records them."""
        return {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "request_timeout": self.request_timeout,
        }

    def figure_parameters(self) -> dict[str, Any]:
        """The same for the calls about a figure, whose answers are short."""
        return {**self.model_parameters(), "max_tokens": min(self.max_tokens, FIGURE_MAX_TOKENS)}

    def ocr_document(
        self,
        file_name: str,
        content_type: str | None,
        data: bytes,
        mode: OcrMode | str = OcrMode.MARKDOWN,
        pages: str | None = None,
        schema_json: str | None = None,
    ) -> OcrDocumentResult:
        if not data:
            raise UnsupportedOcrInputError(f"{file_name} is empty")

        ocr_mode = OcrMode(mode)
        prompt = prompt_for_mode(ocr_mode.value, schema_json)
        source_type = self._detect_source_type(file_name, content_type)
        client = self._resolve_client()

        if source_type == "pdf":
            page_count, page_images = self._rasterize_pdf(data, pages)
        else:
            page_images = [self._prepare_image(data)]
            page_count = 1

        results: list[OcrPageResult] = []
        for page_number, png_bytes, image_tokens in page_images:
            completion = self._request_page(client, png_bytes, prompt)
            results.append(
                OcrPageResult(
                    page_number=page_number,
                    text=extract_completion_text(completion).strip(),
                    finish_reason=extract_finish_reason(completion),
                    image_tokens=image_tokens,
                )
            )

        return OcrDocumentResult(
            file_name=file_name,
            source_type=source_type,
            mode=ocr_mode,
            model=self.model_name,
            page_count=page_count,
            pages=results,
            text="\n\n".join(page.text for page in results if page.text),
        )

    # -- figures --------------------------------------------------------

    def crop_figures(
        self, data: bytes, page_number: int, boxes: list[tuple[int, int, int, int]]
    ) -> list[bytes]:
        """The images in these boxes (left, top, right, bottom, from 0 to 1000) of a PDF page."""
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(data)
        try:
            page = document[page_number - 1].render(scale=self.dpi / 72.0).to_pil().convert("RGB")
        finally:
            document.close()
        return [
            self._encode_image(
                page.crop(
                    (
                        page.width * left // 1000,
                        page.height * top // 1000,
                        math.ceil(page.width * right / 1000),
                        math.ceil(page.height * bottom / 1000),
                    )
                )
            )[0]
            for left, top, right, bottom in boxes
        ]

    def read_figure(self, png_bytes: bytes) -> FigureReading:
        """The values printed in a figure. Chart parsing is only asked for when plain OCR shows a
        number, since no value could be kept otherwise."""
        client = self._resolve_client()
        plain = self._figure_answer(client, png_bytes, PLAIN_OCR_PROMPT)
        if not has_numbers(plain):
            return FigureReading()
        return read_chart(self._figure_answer(client, png_bytes, CHART_PARSING_PROMPT), plain)

    def _figure_answer(self, client: Any, png_bytes: bytes, prompt: str) -> str:
        """The answer, or "" for one that was cut off."""
        max_tokens = self.figure_parameters()["max_tokens"]
        completion = self._request_page(client, png_bytes, prompt, max_tokens)
        if extract_finish_reason(completion) == "length":
            return ""
        return extract_completion_text(completion)

    # -- client ---------------------------------------------------------

    def _resolve_client(self) -> Any:
        if self.client is not None:
            return self.client

        if self.llm_client_service is None:
            raise RuntimeError("OcrService has no client configured")

        try:
            return self.llm_client_service.get_client(model_name=self.model_name)
        except Exception as exc:  # pragma: no cover - depends on registry contents
            raise RuntimeError(
                f"Could not build an OCR client for {self.model_name}: {exc}"
            ) from exc

    def _request_page(
        self, client: Any, png_bytes: bytes, prompt: str, max_tokens: int | None = None
    ) -> Any:
        data_uri = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        return client.chat.completions.create(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    # Image first, then the task prompt: matches the model card.
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            max_tokens=max_tokens or self.max_tokens,
            temperature=self.temperature,
            timeout=self.request_timeout,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    # -- input detection ------------------------------------------------

    def _detect_source_type(self, file_name: str, content_type: str | None) -> str:
        normalized = (content_type or "").split(";")[0].strip().lower()
        if normalized in PDF_CONTENT_TYPES:
            return "pdf"
        if normalized in IMAGE_CONTENT_TYPES:
            return "image"

        suffix = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
        if suffix == "pdf":
            return "pdf"
        if suffix in {"png", "jpg", "jpeg", "webp", "tif", "tiff"}:
            return "image"

        raise UnsupportedOcrInputError(
            f"Unsupported OCR input: {content_type or file_name}. Supported: PDF, PNG, JPEG, WEBP, TIFF."
        )

    # -- PDF rasterisation ----------------------------------------------

    def _rasterize_pdf(
        self, data: bytes, pages: str | None
    ) -> tuple[int, list[tuple[int, bytes, int]]]:
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(data)
        try:
            page_count = len(document)
            selected = parse_page_spec(pages, page_count)
            rendered: list[tuple[int, bytes, int]] = []
            for page_number in selected:
                page = document[page_number - 1]
                width_pt, height_pt = page.get_size()
                scale = self._render_scale(width_pt, height_pt)
                bitmap = page.render(scale=scale)
                image = bitmap.to_pil().convert("RGB")
                png_bytes, image_tokens = self._encode_image(image)
                rendered.append((page_number, png_bytes, image_tokens))
            return page_count, rendered
        finally:
            document.close()

    def _render_scale(self, width_pt: float, height_pt: float) -> float:
        base_scale = self.dpi / 72.0
        return base_scale * self._shrink_factor(
            round(width_pt * base_scale),
            round(height_pt * base_scale),
        )

    def _shrink_factor(self, width_px: int, height_px: int) -> float:
        """Scale factor in (0, 1] that brings pixels within the token budget."""
        tokens = estimate_image_tokens(width_px, height_px)
        if tokens == 0 or tokens <= self.max_image_tokens:
            return 1.0

        factor = math.sqrt(self.max_image_tokens / tokens)
        # Patch counts use ceil(), so the first estimate can land slightly over.
        for _ in range(4):
            candidate = estimate_image_tokens(
                max(1, int(width_px * factor)),
                max(1, int(height_px * factor)),
            )
            if candidate <= self.max_image_tokens:
                return factor
            factor *= math.sqrt(self.max_image_tokens / candidate) * 0.995
        return factor

    def _prepare_image(self, data: bytes) -> tuple[int, bytes, int]:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")

        png_bytes, image_tokens = self._encode_image(image)
        return 1, png_bytes, image_tokens

    def _encode_image(self, image: Any) -> tuple[bytes, int]:
        from PIL import Image

        factor = self._shrink_factor(image.width, image.height)
        if factor < 1.0:
            resized = (
                max(1, int(image.width * factor)),
                max(1, int(image.height * factor)),
            )
            image = image.resize(resized, Image.Resampling.LANCZOS)

        tokens = estimate_image_tokens(image.width, image.height)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue(), tokens


def describe_ocr_unavailable(error: Exception) -> str:
    """Turn a connection failure into an actionable message."""
    message = str(error)
    hint = (
        "The OCR model runs in its own compose profile. Start it with "
        "`docker compose --profile ocr up -d darc-el-ocr-backend` and retry."
    )
    if "Connection" in message or "connect" in message.lower():
        return f"OCR container is not reachable. {hint} Original error: {message}"
    return message


__all__ = [
    "OcrService",
    "UnsupportedOcrInputError",
    "describe_ocr_unavailable",
    "estimate_image_tokens",
    "parse_page_spec",
]
