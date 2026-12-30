"""The images of the figures, cropped from the PDFs as the OCR model gets them."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import groupby
from pathlib import Path

from text_extraction import OcrService

from .sample import SampledFigure
from .workbook import image_name


def write_images(
    sample: list[SampledFigure], pdfs: Mapping[str, Path], folder: Path
) -> dict[str, str]:
    """Write an image per figure into `folder`. Returns DOI -> what is wrong with its PDF."""
    # Only for its cropping: no model is called.
    ocr = OcrService(model_name="none", temperature=0, max_tokens=1, request_timeout=1)
    folder.mkdir(parents=True, exist_ok=True)
    problems: dict[str, str] = {}
    ordered = sorted(sample, key=lambda figure: (figure.doi, figure.page))
    for (doi, page), on_page in groupby(ordered, key=lambda figure: (figure.doi, figure.page)):
        if doi not in pdfs:
            problems[doi] = "no PDF"
            continue
        figures = list(on_page)
        try:
            images = ocr.crop_figures(pdfs[doi].read_bytes(), page, [f.box for f in figures])
        except Exception as exc:  # whatever pdfium makes of a damaged PDF: the others still work
            problems[doi] = f"{pdfs[doi].name} could not be read: {exc}"
            continue
        for figure, image in zip(figures, images, strict=True):
            (folder / image_name(figure.number)).write_bytes(image)
    return problems
