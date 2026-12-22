"""Task prompts for ATH-MaaS/OvisOCR3.

OvisOCR3 selects its behaviour purely through the task prompt, so these strings
are part of the model contract rather than tunable configuration. They are
vendored verbatim from the model repository:

    https://huggingface.co/ATH-MaaS/OvisOCR3/tree/main/prompts

Do not reword them. Changing a prompt changes the output format the model was
trained to produce.

The `kie_schema` prompt contains a literal ``{schema_json}`` placeholder. The
model card explicitly asks for literal replacement rather than ``str.format``,
because the surrounding text also contains JSON braces.
"""

from __future__ import annotations

DOC_PROMPTS_SOURCE_URL = "https://huggingface.co/ATH-MaaS/OvisOCR3/tree/main/prompts"

KIE_SCHEMA_PLACEHOLDER = "{schema_json}"

PLAIN_OCR_PROMPT = """Read all the text in the image. Directly output the content.

Rules:
1. Preserve the original text exactly without translation, paraphrasing, correction, or completion.
2. Follow the natural human reading order.
3. Output plain text only. Use spaces and line breaks only to preserve text separation and reading order.
4. Do not output Markdown, HTML, JSON, bounding boxes, category labels, explanations, or code fences."""

DOCUMENT_MARKDOWN_PROMPT = (
    "Extract all readable content from the image in natural human reading order and output the "
    "result as a single Markdown document. For charts or images, represent them using an HTML "
    'image tag: <img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />, where left, top, '
    "right, bottom are bounding box coordinates scaled to [0, 1000). Format formulas as LaTeX. "
    "Format tables as HTML: <table>...</table>. Transcribe all other text as standard Markdown. "
    "Preserve the original text without translation or paraphrasing."
)

_DOCUMENT_CATEGORIES = (
    '["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", '
    '"figure_title", "footer", "footer_image", "footnote", "formula_number", "header", '
    '"header_image", "image", "inline_formula", "number", "paragraph_title", "reference_content", '
    '"seal", "table", "text", "vertical_text", "vision_footnote"]'
)

DOCUMENT_STRUCTURED_PROMPT = f"""Analyze the document structure and extract text content. Return a single JSON array in natural reading order.

Each element follows this schema:
`{{"bbox": [x_min, y_min, x_max, y_max], "category": "string", "content": "string"}}`

Rules:
1. The bbox coordinates are integers scaled to [0, 1000).
2. The category is exactly one of:
{_DOCUMENT_CATEGORIES}.
3. The content formatting depends on category:
- For "footer_image", "header_image", "image", or "chart": write as an HTML image tag <img src="images/bbox_{{x_min}}_{{y_min}}_{{x_max}}_{{y_max}}.jpg" />.
- For "display_formula" or "inline_formula": write in LaTeX.
- For "table": write as a standard HTML `<table>...</table>`.
- Otherwise: write in Markdown.
4. Output must be strictly valid JSON. Properly escape quotes and special characters inside content."""

DOCUMENT_LAYOUT_PROMPT = f"""Analyze the document structure and return a single JSON array in natural reading order.

Each element follows this schema:
`{{"bbox": [x_min, y_min, x_max, y_max], "category": "string"}}`

Rules:
1. The bbox coordinates are integers scaled to [0, 1000).
2. The category is exactly one of:
{_DOCUMENT_CATEGORIES}."""

KIE_OPEN_PROMPT = (
    "Extract all key-value pairs from the image and return them as a JSON object. Keep the values "
    "exactly as shown, use empty strings for empty values, and use arrays for repeated values. "
    "Output JSON only."
)

KIE_SCHEMA_PROMPT = """Extract the information from the image using exactly this JSON schema:
{schema_json}
Keep the values exactly as shown and use empty strings for missing values. Output JSON only."""

CHART_PARSING_PROMPT = """Parse all key information in the chart and output one valid JSON object using exactly this top-level schema:
{"title":"","source":"","x_title":"","y_title":"","values":{}}

Rules:
1. Preserve visible title, source, axis titles, series or category labels, x-axis labels, and values without explanation or inference.
2. Use the literal string "None" when the chart has no visible value for title, source, or an axis title. For a dual-axis chart, `y_title` may be an array of two strings in visual order; otherwise it must be one string.
3. `values` must be a non-empty object. Preserve the chart hierarchy and encode every scalar data value as a JSON string. An empty series name may be represented by the key "" when the chart has no visible series label.
4. Output JSON only. Do not output Python syntax, Markdown fences, comments, prose, or extra keys."""


_PROMPTS_BY_MODE: dict[str, str] = {
    "plain": PLAIN_OCR_PROMPT,
    "markdown": DOCUMENT_MARKDOWN_PROMPT,
    "structured": DOCUMENT_STRUCTURED_PROMPT,
    "layout": DOCUMENT_LAYOUT_PROMPT,
    "kie_open": KIE_OPEN_PROMPT,
    "kie_schema": KIE_SCHEMA_PROMPT,
}


def prompt_for_mode(mode: str, schema_json: str | None = None) -> str:
    """Return the task prompt for an OCR mode.

    ``kie_schema`` requires a schema definition; every other mode ignores it.
    """
    try:
        prompt = _PROMPTS_BY_MODE[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown OCR mode: {mode}") from exc

    if mode != "kie_schema":
        return prompt

    schema = (schema_json or "").strip()
    if not schema:
        raise ValueError("OCR mode 'kie_schema' requires a schema_json definition")

    # Literal replacement, not str.format: the prompt contains JSON braces.
    return prompt.replace(KIE_SCHEMA_PLACEHOLDER, schema)
