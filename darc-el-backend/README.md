# DARC-EL Backend

FastAPI backend for DARC-EL.

## Scope

This README documents backend-specific setup and operations.
For project-wide architecture and full-stack orchestration, see [`../README.md`](../README.md).

## Run locally

```bash
python src/main.py --llm-config-path ../config/llm_models.yaml
```

## Run with Docker Compose

From the repository root:

```bash
docker compose build darc-el-backend
docker compose up darc-el-backend
```

To rebuild and recreate only the backend service:

```bash
docker compose up -d --build --force-recreate darc-el-backend
```

## API Endpoints

- `GET /health` checks backend service health.
- `GET /status` reports runtime status.
- `GET /llm/status` returns non-secret LLM client configuration and initialization state.
- `POST /llm/default-model` sends a prompt to the configured default model.
- `POST /download` triggers literature download processing.
- `POST /upload` ingests uploaded documents.
- `POST /search` returns the document chunks most similar to a query.
- `POST /ocr` transcribes PDFs and images with OvisOCR3 (does not write to Neo4j).
- `GET /documents` lists ingested documents.
- `DELETE /documents/{file_name}` deletes all ingested records for a file name.

## Shared LLM Clients

The backend initializes a shared OpenAI-compatible client registry at startup.
Client registrations are read from [`../config/llm_models.yaml`](../config/llm_models.yaml), where each model defines provider and base URL.
For `openrouter` providers, the backend uses the dedicated OpenRouter SDK client path during registration.

The default embedding model is `nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0`,
served by the CPU-only `darc-el-embed-backend` llama.cpp container
(`http://darc-el-embed-backend:8080`). Request embeddings by model name
(`get_client(model_name=embedding_model)`), not via `get_llama_cpp_client()`,
which resolves to the chat model. Nomic Embed expects `search_document: ` /
`search_query: ` prefixes on inputs; `EmbeddingService`
([`src/darc-el/service/embedding_service.py`](src/darc-el/service/embedding_service.py))
adds them, so go through it rather than calling the client directly.

## Default Model Prompt Endpoint

Use `POST /llm/default-model` with JSON payload:

- `prompt` (required)
- `system_prompt` (optional)
- `max_tokens` (optional)
- `temperature` (optional)

The endpoint invokes the configured default model through the shared client registry and returns model/provider metadata together with generated response text.

## Document Uploads

Use `POST /upload` with `multipart/form-data` and one or more files in the `files` field.

Supported types in this implementation:

- PDF
- DOCX
- plain text

The API extracts text and metadata, chunks the text, and writes the result to Neo4j as:

- one `Document` node per file
- one `DocumentMetadata` node per file
- one `DocumentChunk` node per chunk, with its vector in `embedding`

Before writing to Neo4j, every chunk is embedded with the default embedding model and
stored in the `document_chunk_embedding` vector index (cosine, 768 dimensions for Nomic
Embed, created on first use). The response's `embedding` field reports the outcome. If
the embed server is unreachable, the documents are still stored, without vectors,
`embedding.status` is `failed`, and they will not appear in search results until
re-uploaded.

For PDFs with large compressed content streams, the parser decompression limit is configurable
through `PDF_ZLIB_MAX_OUTPUT_LENGTH` (default: `200000000` bytes).

The upload response now reports per-file outcomes in `files` with `status` values of
`parsed` or `error`. Batch uploads can complete with `status: "partial"` when at least one
file succeeds and one or more files fail.

The current Neo4j connection used by the app inside Docker is `bolt://darc-el-neo4j-kg:7687`, with credentials controlled by `NEO4J_USER` and `NEO4J_PASS`.

## Semantic Search

Use `POST /search` with JSON `{"query": "...", "top_k": 5}` (`top_k` 1-100, default 5).
The query is embedded with the `search_query: ` prefix and matched against the chunk
vector index. Each result carries `file_name`, `source_type`, `chunk_index`, `text` and a
cosine `score`. An empty result list means no chunks have vectors yet.

Changing the embedding model means re-embedding: vectors from different models are not
comparable, and the index keeps its original dimensions. Drop it with
`DROP INDEX document_chunk_embedding` and re-upload the documents.

## OCR

`POST /ocr` runs uploaded PDFs or images through
[`ATH-MaaS/OvisOCR3`](https://huggingface.co/ATH-MaaS/OvisOCR3), a 0.8B
Qwen3.5 vision-language model served by llama.cpp in its own container.

Request (multipart/form-data):

| Field | Required | Description |
| --- | --- | --- |
| `files` | yes | One or more PDF, PNG, JPEG, WEBP, or TIFF files. |
| `mode` | no | `markdown` (default), `plain`, `structured`, `layout`, `kie_open`, `kie_schema`. |
| `pages` | no | PDF page selector such as `1-3,7`. Defaults to every page. |
| `schema_json` | only for `kie_schema` | JSON schema definition to fill. |

Each page is rasterised with pypdfium2 at 200 DPI, downscaled if needed to stay
within the 4096-image-token budget, and sent as a single-image chat completion.
`mode` selects one of the task prompts vendored in
[`src/darc-el/core/ocr_prompts.py`](src/darc-el/core/ocr_prompts.py) from the
model repository. Responses report `finish_reason` per page so truncated
generations are visible.

`schema_json` for `kie_schema` must be a real JSON Schema document
(`{"type": "object", "properties": {...}}`). A flat `{"field": "string"}` map is
not a schema and the model will copy the type names into its output. Output is
returned as raw model text with no JSON repair or validation, matching the model
card: if a mode asks for JSON, check it downstream.

The model is not part of the default compose stack. Start it first:

```bash
docker compose --profile ocr up -d darc-el-ocr-backend
```

Without it, `POST /ocr` returns a per-file error explaining that the container is
unreachable. The OCR model registration lives in
[`../config/llm_models.yaml`](../config/llm_models.yaml) as
`ATH-MaaS/OvisOCR3-GGUF:Q4_K_M` and appears in `GET /llm/status`.

### llama.cpp caveat

The OCR container starts llama.cpp with `--no-mmproj-offload`, which keeps the
vision encoder on CPU. CUDA flash attention produces degraded Qwen3.5/Qwen3-VL
image embeddings (llama.cpp issue #29629), which changes OCR output on
table-heavy pages. Do not remove that flag to "speed up" OCR.

## Extraction to Markdown

Turns a folder of PDFs into Markdown files, one per PDF and method, for later
LLM-only analysis. There are two methods:

- `pypdf` extracts the embedded text layer. It is fast and needs no extra container.
- `ocr` runs each page through OvisOCR3 in Markdown mode. It is slow and needs the `ocr` compose profile.

Output layout:

```
<output_dir>/
  pypdf/<pdf stem>.md
  ocr/<pdf stem>.md
  _report.json          # per-file outcome of the last run
```

Each file starts with YAML frontmatter (`source`, `method`, `page_count`, `title` or
`model` where known, `extracted_at`), then `# <stem>` and one `## Page N` section per page.

- **Reruns skip** PDFs that already have a `.md` file unless `overwrite` is set, so
  an interrupted OCR run continues where it stopped.
- **Files are written atomically**, so a crash never leaves a partial file behind.
- **If the OCR server is unreachable**, the rest of the OCR files are marked failed
  without being attempted.

### Via the API

The compose file mounts `./data` read-only at `/app/data`
(`EXTRACTION_SOURCE_ROOT`) and `./extracted` at `/app/extracted`
(`EXTRACTION_OUTPUT_ROOT`). The folders in a request are relative to those roots and
may not escape them.

```bash
curl -X POST localhost:8000/extract/batch -H 'Content-Type: application/json' \
  -d '{"output_dir": "run1", "methods": ["pypdf", "ocr"], "overwrite": false}'
curl localhost:8000/extract/status
```

The job runs in the background, and only one job can run at a time (409 otherwise).
`GET /extract/status` reports `state`, `done`/`total`, the current file, the most recent
outcomes and a final summary.

### Via the CLI (host)

```bash
cd darc-el-backend
python src/extract_cli.py --source ../data --out ../extracted --method pypdf
python src/extract_cli.py --source ../data --out ../extracted --method ocr \
  --ocr-base-url http://localhost:8200      # OCR container's host port
```

`--method` accepts `pypdf`, `ocr` or `both`. Add `--overwrite` to re-extract. Once the
package is installed, the same command is available as `extract-pdfs`.

## Document Management

The backend document workflow is implemented through `DocumentService` and persists records using Neo4j.

- Use `GET /documents` to retrieve ingested document rows including parser, chunk count, update time, and metadata summary.
- Use `DELETE /documents/{file_name}` to remove all matching document records by file name.

## Static Analysis

This project uses Ruff for Python static code analysis and linting.

From the repository root:

```bash
make lint
make lint-fix
```

Or from the backend folder:

```bash
pip install -e .[dev]
ruff check src tests
ruff check --fix src tests
```

## Test File Upload Script

PowerShell helper script location:

- [`scripts/test-upload-pdf.ps1`](scripts/test-upload-pdf.ps1)

From the backend folder:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
.\scripts\test-upload-pdf.ps1 -PdfPath "..\data\10.1002_adfm.202107862.pdf"
```

## Notes

- Keep `.env` private. Do not commit real API keys.
- Dependencies are installed from `pyproject.toml` during image build.
