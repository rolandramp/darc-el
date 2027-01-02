# DARC-EL Backend

FastAPI backend for DARC-EL.

## Scope

This README documents backend-specific setup and operations.
For project-wide architecture and full-stack orchestration, see [`../README.md`](../README.md).

## Layout

The backend is organised by domain concept (corpus, text extraction, indexing, analysis, …) rather than by technical layer: each package holds its own routes, logic and storage code.
Everything lives under `src/darc-el/`:

- **Slices**, one package per concept: `corpus`, `text_extraction`, `indexing`, `analysis`,
  `ground_truth`, `benchmark`, `corpus_analysis`, `pipeline` and `service_health`. A slice holds its HTTP routes
  (`routes.py`), its Background Operation (`operation.py`) if it has one, its models and its
  storage: each store's interface sits next to its Neo4j and in-memory implementations. There
  is no separate persistence layer. A slice's `__init__` is its public interface.
- **`infra`**: technical code that names no domain concept: the Neo4j connection and schema,
  the LLM registry and clients, the Background Operation runner, the base errors and their HTTP
  statuses, DOI parsing and overrides, the backend version, and the `/health` and `/llm/status`
  routes.
- **`vocabulary`**: the shared enums (Property, Analysis Method, Rendition, Quantity) and which
  Quantities belong to each Property.
- **The Workspace** (`workspace.py`): builds the slices from folders, models and storage, and
  wires them together, for the server and both CLIs.

`src/main.py` builds the app's router from each slice's routes and the `infra` routes.

Slices depend on each other in one direction only:

- Pipeline → Corpus, Ground Truth, Text Extraction, Indexing, Analysis, Benchmark
- Corpus Analysis → Analysis, Corpus
- Benchmark → Analysis, Ground Truth
- Analysis → Corpus, Indexing, Ground Truth
- Indexing → Corpus
- Text Extraction → Corpus

`tests/test_import_rules.py` enforces these rules, and also that:

- a slice imports another slice only through its `__init__`
- no slice imports the Workspace
- `infra` imports no slice
- `vocabulary` imports nothing from the project

When a slice needs data from a slice above it, the Workspace passes it in as plain values, or as a
function that returns them when reading them can be slow or fail.

## Run locally

```bash
uv run python src/main.py --llm-config-path ../config/llm_models.yaml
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
- `GET /upload/status` reports the state of the latest upload.
- `GET /services/health` probes every service in the compose stack now and returns each one's state (`up`, `loading`, `down`, `not running`, `unreachable`), detail and live version, in the Monitor page's order; the Backend API row is built without a request. A container whose name Docker does not resolve within 0.5 s counts as not running; `GET /llm/status` gives up on one as soon.
- `GET /llm/status` probes every Provider now and returns its Provider Status (`available`, `unreachable`, `not configured`) and the models it lists; keys are only described.
- `GET`, `PUT /llm/registry` read and save the Model Registry (with `base_revision`; a save is live at once).
  A save answers 400 for an invalid registry or a server setting that a llama.cpp router refuses, and
  409 when the file changed since `base_revision`, another save is under way, or a running operation
  may be using a model the save would stop; nothing is saved then. `warnings` in the reply names the
  routers that could not be asked, or refused settings that an earlier save stored (see [Model Registry](#model-registry)).
- `POST /llm/providers/{name}/probe` tests a Provider, saved or not, and lists its models.
- `PUT`, `DELETE /llm/providers/{name}/secret` store or forget a Provider's API key in the secrets file.
- `POST /upload` adds PDFs to the corpus as Documents, optionally starting Text Extraction.
- `POST /ocr` transcribes PDFs and images with OvisOCR3 (does not write to Neo4j).
- `GET /documents` lists the Documents with their Text Extraction and Indexing state per Rendition.
- `GET /documents/{doi}/renditions/{rendition}` returns a Markdown Rendition.
- `GET /documents/{doi}/pdf` returns a Document's PDF.
- `DELETE /documents/{doi}` deletes a Document's PDF, Renditions and Chunks, and its Document
  node unless Findings remain (Findings are kept).
- `POST /extract/batch`, `GET /extract/status` turn PDFs (all, or chosen DOIs) into Markdown Renditions.
- `POST /extract/figures`, `GET /extract/figures/status`, `POST /extract/figures/cancel` make the
  `ocr_figures` Rendition of Documents that have an `ocr` one (see [Figure values](#figure-values)).

Property Analysis (see [Property Analysis](#property-analysis)):

- `GET /prompt-sets` lists the latest Prompt Set Version of every Property; `GET /prompt-sets/{prop}`
  returns the latest in full (text, parsed Prompt Set, tag).
- `GET /prompt-sets/{prop}/versions` lists a Property's history, newest first;
  `GET /prompt-sets/{prop}/versions/{number}` returns one version in full.
- `PUT /prompt-sets/{prop}` saves `{text, base_version, note?}` as a new version (409 when
  `base_version` is no longer the latest; unchanged text creates nothing, `created: false`).
- `POST /prompt-sets/{prop}/versions/{number}/restore` copies an old version's text into a new version.
- `GET /prompt-sets/{prop}/download[?version=N]` and `POST /prompt-sets/{prop}/upload` download
  and upload one `<property>.yaml`.
- `GET /prompt-sets/download.zip` and `POST /prompt-sets/upload.zip` export and import the whole
  prompt history, every version of every Property (see [Prompt Sets](#prompt-sets)).
- `POST /analysis/trial` runs a Prompt Set Version on one Document (Prompt Trial; nothing
  stored): the one numbered `version`, or the latest when `version` is left out. The result carries
  `trace_id`, `null` when untraced, and `langfuse_trace_url`, `null` without a link (see
  [Langfuse links](#langfuse-links)).
- `POST /analysis/runs`, `GET /analysis/status`, `POST /analysis/runs/cancel` run an Analysis Run in the background.
  `prompt_numbers` picks the Prompt Set Version per Property (see [Prompt Sets](#prompt-sets)).
- `GET /analysis/runs`, `GET /analysis/runs/{id}`, `GET /analysis/runs/{id}/findings`, `GET /analysis/runs/{id}/findings.csv` read stored runs and Property Findings.
  Every run (also in `GET /analysis/status`) carries `langfuse_session_url` and every Finding in
  `findings` carries `langfuse_trace_url`, `null` without a link (see
  [Langfuse links](#langfuse-links)).
- `DELETE /analysis/runs/{id}` deletes a run and the Property Findings no other run includes.
- `GET /chunk-versions` lists the [Chunk versions](#chunk-versions) with their values, and the default.
- `POST /renditions/index`, `GET /renditions/index/status` cut, embed and store Rendition Chunks for the Retrieval Method, in the background.
- `POST /benchmark` scores runs against the Ground Truth.
- `POST /ground-truth/import` imports a Ground Truth file and `GET /ground-truth/file?format=csv|xlsx` downloads all of it as one; `GET /ground-truth` and `GET /ground-truth/{doi}` list the Ground Truth and read one Document's rows; `DELETE /ground-truth` and `DELETE /ground-truth/{doi}` delete all of it or one Document's (see [Managing the Ground Truth](#inputs)).
- `POST /pipeline`, `GET /pipeline/status`, `POST /pipeline/cancel` run everything from PDFs to the Benchmark.
  `POST /pipeline/affected-runs` takes the same body, starts nothing and names the older runs whose Findings
  `overwrite_findings` would replace.

## Model Registry

The Model Registry ([`../config/llm_models.yaml`](../config/llm_models.yaml)) lists **Providers**, each an
OpenAI-compatible endpoint, and the models registered under them:

```yaml
default_model: mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M
default_embedding_model: nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0
default_ocr_model: ATH-MaaS/OvisOCR3-GGUF:Q4_K_M
providers:
  llama_cpp: {base_url: "http://darc-el-llama-cpp-backend:8080", profile: llamacpp, router: true}
  llama_cpp_embed: {base_url: "http://darc-el-embed-backend:8080", router: true}
  llama_cpp_ocr: {base_url: "http://darc-el-ocr-backend:8080", profile: ocr, router: true}
  openai: {base_url: "https://api.openai.com/v1", api_key: "${OPENAI_API_KEY}", requires_key: true}
models:
  mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M:
    provider: llama_cpp
    role: chat
    parameters:
      temperature: 0.0
      max_tokens: 4096
      use_json_schema: true
      top_p: null             # null = not sent
      reasoning_effort: null
      seed: null
      presence_penalty: null
      top_k: null
      request_timeout: 600
  nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0:
    provider: llama_cpp_embed
    role: embedding
    server:                   # llama.cpp options, only under a Provider with router: true
      embedding: 'true'
      pooling: mean
      ctx-size: '2048'
      batch-size: '2048'
      ubatch-size: '2048'
      threads: '6'
  ATH-MaaS/OvisOCR3-GGUF:Q4_K_M:
    provider: llama_cpp_ocr
    role: ocr
    server:
      hf-repo: prithivMLmods/ATH-MaaS-OvisOCR3-GGUF:Q4_K_M
      mmproj-offload: 'false'
      jinja: 'true'
      ctx-size: '32768'
      image-min-tokens: '1024'
      image-max-tokens: '4096'
    parameters: {temperature: 0.0, max_tokens: 16384, request_timeout: 600}
```

**llama.cpp routers.** A Provider with `router: true` is a llama.cpp server that starts without a
model and loads the one a request names; a name it doesn't know is refused. The backend writes its
settings file, `config/llama/<provider>.ini`, from the registry when it starts and on every save, and
asks the router to reload a file that changed. **So the backend must start once before a llama.cpp container
works**, also for use from the CLI only.

- A router's models may have **server settings** under `server:`: llama.cpp's own options by their
  long names, kept as text. Quote `'on'` and `'off'`, which YAML reads as booleans. Without `hf-repo`
  or `model`, the model's name is the Hugging Face repository to load.
- Refused are options that the backend or the router sets (`host`, `port`, `alias`, `api-key`,
  `load-on-startup`, `models-*`), `hf-token`, and `#` or `;` in a setting.
- **A save asks llama.cpp about the other options.** llama.cpp checks their names, not their values: a
  wrong value shows only when the model is loaded. The routers whose file changes reload it before the registry
  is written. If one refuses a setting, the save answers 400 with llama.cpp's message, and the registry
  and all router files are as before. A router that can't be reached, or has no API key it needs,
  doesn't stop the save: the reply has a warning that its settings were not checked. If one is
  wrong, that router stops at its next start and says so in its log.
- **A router that missed a reload while it was running keeps its old settings.** Every later save
  without a running operation asks it again until it answers. If it then refuses settings that an
  earlier save stored, the save gives a warning, or a 400 if it changes that router's file too. Until it answers, the backend doesn't know
  which settings it runs, so during an operation it can refuse a harmless save, such as a new model on
  that router. A restart of the backend forgets the missed reload, and then a save during an operation,
  even one that only adds a model, can stop a model in use. To prevent that, restart the router, or
  change one of its settings, before the next operation.
- **A save never stops a model that a Background Operation may be using**, apart from that case. A router stops a running
  model when its settings change, when it is removed, and when `load-on-startup` moves, that is, when
  another model of the router becomes the default. While an operation runs, such a save answers 409
  with the operation and the models. During such a save no operation can start, and no Document or
  Analysis Run can be deleted. Everything else
  can be saved at any time: new models, request parameters, keys and other Providers. The backend
  doesn't see Prompt Trials and CLI runs, so a save can interrupt those.
- A router Provider removed from the registry keeps its settings file, because its container still
  reads it.
- The registry's default model is loaded when the router starts, so a router can have only one. Any
  other is loaded, and the first time downloaded, by its first request, within `request_timeout`.
- A new router also needs a service in `compose.yml` that reads its file.

Why each model has its settings is in
[`../dockerimage/llama-cpp/README.md`](../dockerimage/llama-cpp/README.md).

Each chat and OCR model declares its **Model Parameters** under `parameters:`. An OCR model has
`temperature`, `max_tokens` and `request_timeout`, with the bounds below and no `null`. A chat
model has:

| Parameter | Values | `null` (not sent) | Override per run |
| --- | --- | --- | --- |
| `temperature` | 0 to 2 | yes | yes |
| `max_tokens` | whole number ≥ 1 | no | yes |
| `use_json_schema` | `true` or `false`: send the answer's JSON schema as `response_format` | no | no |
| `top_p` | more than 0, up to 1 | yes | yes |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | yes | yes |
| `seed` | whole number ≥ 0 (`-1`, "random" on some Providers, is refused) | yes | yes |
| `presence_penalty` | −2 to 2; `0` is a sent value, unlike `null` | yes | yes |
| `top_k` | whole number ≥ 1 | yes | yes |
| `request_timeout` | seconds, more than 0 | no | no |

A parameter that is not sent is left out of the request, so the Provider's default applies. Whether
a model accepts a value is left to its Provider.
The code has no defaults for Model Parameters, so a registry whose chat or OCR model lacks one is refused,
naming the model and the missing keys; an embedding model takes none. A model without a role
is usable for chat only if it declares chat parameters. With `--llm-base-url` or
`--ocr-base-url` the parameters still come from the registry entry of the model recorded.
An Analysis Run can override the parameters marked above (`POST /analysis/runs`, same bounds);
`POST /pipeline` takes the same ones and passes them to every run it starts. For a parameter that
may be `null`, a missing field is no override and a field given as `null` is "not sent"; for
`max_tokens` both mean no override. The effective values, except `request_timeout`, are stored on
the run and on each Finding. Runs and Findings stored before any were recorded (`max_tokens` null)
show them as not recorded (`?`). On later ones, a `null` is "not sent" (`–`), except that
`use_json_schema: null` always means not recorded.
A Text Extraction can override the OCR `temperature`, `max_tokens` and `request_timeout`
(`POST /extract/batch`, same bounds, `request_timeout` > 0). The effective values are
reported under `ocr`, next to `model`, in the operation's status and result.

**Repeating a run.** `seed` tells repeated runs apart: runs with different seeds don't share
Findings and are separate Benchmark groups. It is best-effort and doesn't promise identical output.
Start at 1, because Strata reads 0 as "the engine's own default". At temperature 0 a seed has no
effect on the answer, so repeat runs with a temperature above 0. `--ask-again` (API: `ask_again`) picks an
unused seed for you, see [Reuse](#analysis-runs-the-benchmark-and-the-pipeline-cli).

**Timeouts and retries of chat calls.** The OpenAI client's own retries are off for chat models
(OCR and embedding clients keep them). Instead:

| What happens | Reaction |
| --- | --- |
| No answer within `request_timeout` | No retry. Fails the page (Prompted Method) or the Finding (Retrieval Method); the run goes on. |
| 429, 5xx or a failure to connect (5 s connect timeout, or `request_timeout` if shorter) | Up to 2 retries, after 1 s and 2 s or the response's `Retry-After` (at most 60 s). Then the run fails. |
| Strata's `finish_reason=length` error (a 502), or an empty answer cut off at `max_tokens` | Asked once more with 4 times the token budget. |
| Any other unusable answer (empty, not JSON, not matching the schema) | Asked once more with the same budget; the two kinds of second try share one attempt. Then the page or the Finding fails. |
| 400 | No retry. Fails the page or the Finding with the Provider's message. |
| Any other error, e.g. 401 or 404 | No retry. The run fails. |

`request_timeout` limits the wait between bytes received, so a Provider that sends keep-alive bytes
while generating can take longer. A Provider that accepts calls but never answers makes every page
wait out its `request_timeout`: cancel the run.

**Provider support** for `seed`, `presence_penalty` and `top_k`, from the Providers' docs
(December 2026):

| Provider | Support |
| --- | --- |
| [Anthropic](https://platform.claude.com/docs/en/api/openai-sdk) | Ignores `seed` and `presence_penalty` (and `reasoning_effort`); `top_k` is not mentioned. |
| [Ollama](https://docs.ollama.com/api/openai-compatibility) | Lists `seed` and `presence_penalty`, but not `top_k`. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) | Documents all three. Not sent: random seed, `presence_penalty` 0, `top_k` 40, unless the server was started with others. |
| [Strata](https://github.com/Niko1221/Strata/blob/HEAD/docs/DETAILS.md) | Documents all three; `top_k` keeps at most 64 candidates. Sampled output is not reproducible by default, even with a seed. |
| [OpenRouter](https://openrouter.ai/docs/api/reference/parameters) | Documents all three, but it depends on the model and who serves it: a parameter that is not supported there is [ignored](https://openrouter.ai/docs/guides/routing/provider-selection). |

Strata fills in the model card's defaults for sampling fields that aren't sent. For Qwen3.6-35B-A3B
these are `presence_penalty` 1.5 and `top_k` 20 (no penalty at temperature 0), which is why the
registry sends `presence_penalty: 0.0` for `qwen3.6-35b-a3b-ud-q4_k_xl`.

A Provider's `api_key` is empty or a `${VAR}` reference to an environment variable; a key
itself is refused there. Keys entered on the UI's Models page are kept in
`config/llm_secrets.yaml` (gitignored, Docker-ignored, override `LLM_SECRETS_PATH`), which wins
over the `${VAR}`. A Provider with `requires_key: true` and no key is *not configured*: asking
for one of its models raises `NotConfigured` (502) instead of calling it. Clients are built on
first use with `get_client(model_name=...)`; a saved registry replaces the live one at once.

The default embedding model is `nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0`,
served by the CPU-only `darc-el-embed-backend` llama.cpp container
(`http://darc-el-embed-backend:8080`). Request embeddings by model name
(`get_client(model_name=embedding_model)`). Nomic Embed expects `search_document: ` /
`search_query: ` prefixes on inputs; `EmbeddingService`
([`src/darc-el/indexing/embedding.py`](src/darc-el/indexing/embedding.py))
adds them, so go through it rather than calling the client directly.

## Documents

A Document is a PDF in `EXTRACTION_SOURCE_ROOT` (`/app/data`, mounted read-write from
`./data`) named after its DOI: `10.1039_D3MH02090H.pdf` is `10.1039/d3mh02090h` (see
`config/doi_overrides.yaml` for stems that don't follow the pattern). The folder, not Neo4j,
says which Documents exist.

- `POST /upload` (`multipart/form-data`): PDFs in `files`; optional `doi` (single file only)
  when the file name is not a DOI; optional repeated `extract` (`pypdf`, `ocr`, `ocr_figures`) to start Text
  Extraction of the stored Documents; without it none starts. Each file is stored as `<DOI with / as _>.pdf`.
  Non-PDFs, files without a DOI and DOIs that already exist are rejected per file
  (`status` `rejected` or `duplicate`). The response's `extraction` says whether
  extraction started, or why not (another Background Operation running).
- `GET /documents` lists every Document with, per Rendition, `extraction.state`
  (`exists`, `missing`, `failed`; from the files and the merged `extracted/_report.json`), for `ocr_figures`
  `extraction.figures` (figures `read`, `values` kept, `failed` ones; null when not read) and
  `extraction.from_earlier_ocr` (true when a repeated OCR has since given the Document another `ocr` text, null when that
  can't be told; see [Figure values](#figure-values)), and `indexing.state` (`indexed`, `not_indexed`, `failed`, `stale` when the Rendition changed
  after it was indexed; `unknown` with `index_error` set when Neo4j is unavailable, or when no
  embedding model or valid Chunk versions file is configured), `in_ground_truth` and
  `possibly_incomplete`: true when the PDF has only one page, so may be just a preview. It is read from the
  Renditions' `page_count`, so it is null until one is extracted. Such Documents are still analysed.
  `indexing` is about the default [Chunk version](#chunk-versions) with the current embedding model;
  `other_chunk_sets` lists the Chunks kept beside it, each with its id (`chunk_set`), version name,
  effective values, embedding model and the same state fields.
- `GET /documents/{doi}/pdf` returns the PDF as stored, as `application/pdf` with
  `Content-Disposition: inline` and its file name, so that a browser shows it, and
  `Cache-Control: no-cache`, so that it never shows an old copy after the Document was replaced. Text that is
  not a DOI answers 400, a DOI without a Document 404.
- `DELETE /documents/{doi}` removes the PDF, its Markdown Renditions, its report entries and
  its Chunks. Property Findings of past Analysis Runs are kept, and so is the Document node
  while they point to it; otherwise the node is deleted too.

**Replacing a one-page PDF.** When the full paper of a possibly incomplete Document is available:

1. Delete the Document (Documents page or `DELETE /documents/{doi}`); an upload never replaces a PDF. If the
   answer has a `chunk_error`, its Chunks are still in Neo4j: index with `overwrite` in step 4.
2. Upload the full PDF under the same DOI.
3. Run Text Extraction for the Renditions you use. `ocr_figures` makes the `ocr` one first.
4. Index it with every Chunk version you use, since the deletion covers all of its Chunks.

Older runs keep their Findings. A new run asks again, because the text changed. The
`possibly_incomplete` flag disappears once the new text is extracted, also for a Benchmark of older runs, which read only the one page.
Then repeat the [retrieval check](#the-retrieval-check) and the Benchmark if the Document is in the Ground
Truth, and do the same after adding a missing Ground Truth PDF: both cover so few Documents that one more can
change which Chunk version looks best.

Only one Background Operation runs at a time: Text Extraction, reading figures, Indexing, a pipeline or an Analysis Run.
Starting another, or deleting a Document or an Analysis Run meanwhile, answers 409.

For PDFs with large content streams (huge vector figures), two pypdf limits are
configurable: `PDF_ZLIB_MAX_OUTPUT_LENGTH`, the decompressed bytes of one stream (default:
`200000000`), and `PDF_STREAM_PARSING_MAX_TOKENS`, the tokens parsed in one content stream
(default: `2000000`, pypdf's own). `0` disables either limit. A page over a limit is extracted
as empty text with a warning in the log; the other pages are kept. Raising the limits costs
time and memory: a 234 MB stream of 58M tokens takes about two minutes to read.

## Neo4j schema

Inside Docker the backend connects to `bolt://darc-el-neo4j-kg:7687`, with the credentials
in `NEO4J_USER` and `NEO4J_PASS`. Neo4j holds the Rendition Chunks, the Indexing outcome
per Rendition and Chunk set, the Property Findings, the Analysis Runs, the Prompt Set Versions and
the Ground Truth. The PDFs and the Markdown Renditions live in files. A `Document` node is created
when it is first indexed or analysed, or when Ground Truth is imported for it.

The server and the CLI read the Ground Truth from here (see [Managing the Ground Truth](#inputs)).
Or can also be show in Noe4J with the Cypher command 

```cypher
CALL db.schema.visualization();
```

```mermaid
erDiagram
    Document ||--o{ DocumentChunk : HAS_CHUNK
    Document ||--o{ RenditionIndex : HAS_INDEX
    Document ||--o{ PropertyFinding : HAS_FINDING
    Document ||--o| GroundTruth : HAS_GROUND_TRUTH
    AnalysisRun }o--o{ PropertyFinding : INCLUDES
    AnalysisRun }o--o{ PromptSetVersion : USED_PROMPT
    PromptSet ||--|{ PromptSetVersion : HAS_VERSION

    Document {
        string doi UK
        string file_name
    }
    DocumentChunk {
        string rendition
        string chunk_set
        int index
        int page
        string text
        list embedding
    }
    RenditionIndex {
        string rendition
        string chunk_set
        string chunk_version
        string chunk_values_json
        string embedding_model
        string status
        int chunk_count
        string source_hash
        string text_hash
        bool figure_values
        datetime indexed_at
    }
    PropertyFinding {
        string key UK
        string doi
        string property
        string method
        string rendition
        string model
        string prompt_version
        string settings
        string text_hash
        string shown_text
        bool reported
        bool verified
        string values_json
        string statement_json
        string trace_id
    }
    AnalysisRun {
        string id UK
        string method
        string rendition
        string model
        string settings
        string chunk_version
        bool keyword_search
        string state
        string prompt_numbers_json
        string outcomes_json
    }
    GroundTruth {
        string doi UK
        list covered_properties
        string rows_json
        string source_file
        string imported_at
    }
    PromptSet {
        string property UK
    }
    PromptSetVersion {
        string property "unique with number"
        int number "unique with property"
        string text
        string created_at
        string note
    }
```

The diagram shows the main properties; [Properties](#properties) lists all of them.

```
(:Document {doi})-[:HAS_CHUNK]->(:DocumentChunk {rendition, chunk_set, index, page})
(:Document {doi})-[:HAS_INDEX]->(:RenditionIndex {rendition, chunk_set})
(:Document {doi})-[:HAS_FINDING]->(:PropertyFinding {key})<-[:INCLUDES]-(:AnalysisRun {id})
(:Document {doi})-[:HAS_GROUND_TRUTH]->(:GroundTruth {doi})
(:PromptSet {property})-[:HAS_VERSION]->(:PromptSetVersion {property, number})
(:AnalysisRun {id})-[:USED_PROMPT {property}]->(:PromptSetVersion {property, number})
```

Each Property has one `PromptSet` and an append-only list of `PromptSetVersion`s, numbered
without gaps, though not necessarily from 1 (the shipped history starts at v2); the highest number is the live version. A run links to the version it
used for every Property it asks about, if that version is stored. Findings do not link to versions (one Finding is
shared by many runs); they carry the tag in `prompt_version`.

**Chunk sets.** Chunks are kept side by side, one set per [Chunk version](#chunk-versions) and
embedding model. A set's id is a hash of the version's effective values and the embedding model's
name; the version's own name is only a label. A Document has one `RenditionIndex` per Rendition
(`pypdf`, `ocr`, `ocr_figures`) and set, and its chunks for each of them. Neo4j grows with every set indexed.

A Finding belongs to exactly one Document but can be included in many runs, because
runs reuse stored Findings (see [Analysis Runs](#analysis-runs-the-benchmark-and-the-pipeline-cli)).

### Constraints and indexes

| Name | On | Kind |
| --- | --- | --- |
| `document_doi` | `Document.doi` | unique |
| `property_finding_key` | `PropertyFinding.key` | unique |
| `analysis_run_id` | `AnalysisRun.id` | unique |
| `ground_truth_doi` | `GroundTruth.doi` | unique |
| `prompt_set_property` | `PromptSet.property` | unique |
| `prompt_set_version_number` | `(PromptSetVersion.property, PromptSetVersion.number)` | unique |

The backend creates the constraints the first time it connects to a database
([`src/darc-el/infra/neo4j.py`](src/darc-el/infra/neo4j.py)). There is no vector index: the
Retrieval Method scores the few dozen chunks of one Document, Rendition and set exactly, with
`vector.similarity.cosine`. Vectors from different models cannot be compared, so another
embedding model gets sets of its own, also with other dimensions.

### Properties

Properties marked *written, not read* are set by the backend, but no code reads them back.

**`Document`**

| Property | Type | Meaning |
| --- | --- | --- |
| `doi` | string | The Document's DOI, lowercase (`10.1039/d3mh02090h`). Unique. |
| `file_name` | string | Its PDF in the corpus folder (`10.1039_D3MH02090H.pdf`). Set on create, but absent when the node was created by a Ground Truth Import: such a Document may have no PDF. *Written, not read.* |
| `source_type` | string | Always `pdf`. Set on create, but absent when the node was created by a failed Indexing or a Ground Truth Import. *Written, not read.* |
| `updated_at` | datetime | When the node was created. Absent when a Ground Truth Import created it. *Written, not read.* |

**`DocumentChunk`** (one piece of a Markdown Rendition, see [The two Analysis Methods](#the-two-analysis-methods))

| Property | Type | Meaning |
| --- | --- | --- |
| `rendition` | string | `pypdf`, `ocr` or `ocr_figures`. |
| `chunk_set` | string | Id of the Chunk set it belongs to. |
| `index` | int | Position of the chunk in the Rendition, from 0. |
| `page` | int | Page the chunk was cut from. |
| `text` | string | The chunk's text. |
| `embedding` | list of float | Its embedding (`search_document: ` prefix, and title and section when the version has `context`). |

**`RenditionIndex`** (the last Indexing outcome of one Rendition and Chunk set)

| Property | Type | Meaning |
| --- | --- | --- |
| `rendition` | string | `pypdf`, `ocr` or `ocr_figures`. |
| `chunk_set` | string | Id of the Chunk set. |
| `chunk_version` | string | The Chunk version's name at the last Indexing. |
| `chunk_values_json` | string (JSON) | The version's effective values: cutter, revision, size, overlap, cleanup, context, and `cleanup_revision` / `context_revision` when on. |
| `embedding_model` | string | The embedding model's name. |
| `status` | string | `indexed` or `failed`. |
| `chunk_count` | int | Chunks stored by the last successful Indexing. *Written, not read*: the backend counts the chunks. |
| `source_hash` | string | Hash of the Rendition that was indexed. If it no longer matches, `GET /documents` shows `stale`. |
| `text_hash` | string | Hash of the text the chunks were cut from, without its frontmatter; written together with the chunks. Null for a text without `text_version`, and for older chunks. |
| `figure_values` | bool | That text held values read from figures. |
| `indexed_at` | datetime | Last successful Indexing. A later failure leaves it unchanged. |
| `error` | string | Why the last Indexing failed. Null after a success. |
| `failed_at` | datetime | Last failed Indexing. *Written, not read.* |

**`PropertyFinding`** (one Property in one Document, from one set of inputs; model:
`StoredFinding` in [`src/darc-el/analysis/models.py`](src/darc-el/analysis/models.py))

| Property | Type | Meaning |
| --- | --- | --- |
| `key` | string | Hash of the inputs: DOI, Property, method, Rendition, model, Prompt Set version, settings, Model Parameters and the text's hash (`finding_key`). Unique. |
| `doi`, `file_name` | string | The Document, repeated on the node. |
| `property` | string | The Property, e.g. `overpotential`, `stability`. |
| `method`, `rendition`, `model` | string | Analysis Method, Rendition and chat model. |
| `prompt_version` | string | Version of the Prompt Set used. |
| `settings` | string | The method's own inputs: for `retrieval` the number of Chunks (`top_k`), the Chunk version's effective values, the embedding model and, when it is on, [keyword search](#keyword-search). |
| `temperature`, `top_p`, `presence_penalty` | float | Model Parameters. Null means not sent (or not recorded when `max_tokens` is null). |
| `max_tokens` | int | Requested token budget. Null for Findings stored before it was recorded. |
| `reasoning_effort` | string | Model Parameter. Null as for `temperature`. |
| `seed`, `top_k` | int | Model Parameters. Null as for `temperature`. This `top_k` is the chat model's sampling parameter, not the number of Chunks in `settings`. |
| `use_json_schema` | bool | Whether the answer's JSON schema was sent as `response_format` (the prompt always holds it). Null means not recorded; it then counts as on. |
| `text_hash` | string | Hash of the text the answer comes from; for `retrieval` the text the chunks were cut from. Null for a text without `text_version`. |
| `shown_text` | string | `retrieval` only: the passage the model was shown, about 10,000 characters, kept because the Chunks may be cut again before a Benchmark scores what retrieval found. Not in any API answer or CSV. Null for `prompted` and on older Findings. |
| `reported` | bool | The Document reports the Property. |
| `verified` | bool | Every evidence quote was found in the text. *Written, not read*: worked out again from the evidence. |
| `values_json` | string (JSON) | List of `PropertyValue`: quantity, value, unit, normalized value, material, conditions, evidence (quote, page, verified, and `from_figure` when the quote was found only among [figure values](#figure-values)). |
| `statement_json` | string (JSON) | `Statement` (text and evidence) or `null`. |
| `pages_asked`, `pages_failed` | int | Model calls made, and how many of them failed. |
| `duration_s` | float | Time spent on this Finding. |
| `created_at` | string (ISO time) | When the Finding was stored. |
| `trace_id` | string | The Langfuse Trace whose calls produced the Finding. A reused Finding keeps it; an overwritten one gets the new Trace. Null when untraced or unknown. |
| `own_trace` | bool | Whether that Trace holds this Finding only. False when untraced. Null on older Findings, which means no: their Trace holds every Property of the Document. |

**`AnalysisRun`** (model: `AnalysisRun` in [`src/darc-el/analysis/models.py`](src/darc-el/analysis/models.py))

| Property | Type | Meaning |
| --- | --- | --- |
| `id` | string | Run id. Unique. |
| `method`, `rendition`, `model`, `settings` | string | As on the Finding. |
| `chunk_version` | string | Name of the Chunk version searched, when the run was planned. Null for the Prompted Method and for older runs. |
| `keyword_search` | bool | Whether the Chunks were also ranked by keyword. Null on older runs, which means no. |
| `temperature`, `max_tokens`, `top_p`, `reasoning_effort`, `seed`, `presence_penalty`, `top_k`, `use_json_schema` | | The effective Model Parameters, as on the Finding. |
| `properties`, `dois` | list of string | What the run was asked to cover. |
| `scope` | string | `corpus`, `ground_truth` or `custom`. Null for older runs. |
| `state` | string | `running`, `completed`, `failed` or `cancelled`. |
| `message` | string | Summary or error message. |
| `started_at`, `finished_at` | string (ISO time) | Start and end. `finished_at` is null while running. |
| `traced` | bool | Whether the run's model calls were traced in Langfuse, set when it starts. Null when unknown. |
| `prompt_versions_json` | string (JSON) | Object mapping each Property to its Prompt Set Version tag (`v{number}+{fingerprint}`). |
| `prompt_numbers_json` | string (JSON) | Object mapping each Property to its Prompt Set Version number; `USED_PROMPT` is made from it. Empty or absent on runs from before Prompt Sets were versioned in Neo4j. |
| `outcomes_json` | string (JSON) | List of `FindingOutcome`: DOI, Property, status (`analysed`, `reused`, `failed`), Finding key, reported, verified, error, duration, and whether the text used held figure values (absent, so false, on older runs). |

**`PromptSet`** (one per Property)

| Property | Type | Meaning |
| --- | --- | --- |
| `property` | string | The Property, e.g. `stability`. Unique. |

**`GroundTruth`** (the [Ground Truth](#inputs) of one Document; model: `StoredGroundTruth` in
[`src/darc-el/ground_truth/store.py`](src/darc-el/ground_truth/store.py))

| Property | Type | Meaning |
| --- | --- | --- |
| `doi` | string | The Document's DOI, repeated on the node. Unique. |
| `covered_properties` | list of string | The Properties assessed for the Document. Only for these does a missing value mean "not reported". |
| `rows_json` | string (JSON) | List of `MaterialRow`, in file order: material, values by quantity, entries that are not a number (`unparsed`), economic viability. |
| `source_file` | string | Name of the file it was imported from. |
| `imported_at` | string (ISO time) | When it was imported. |

**`PromptSetVersion`** (immutable; model: `PromptSetVersion` in [`src/darc-el/analysis/prompt_sets.py`](src/darc-el/analysis/prompt_sets.py))

| Property | Type | Meaning |
| --- | --- | --- |
| `property`, `number` | string, int | The Property and the version number. Unique together. |
| `text` | string | The YAML exactly as saved, comments kept, newlines as `\n`, ending in a newline. |
| `created_at` | string (ISO time) | When the version was stored. |
| `note` | string | Optional free text given on save, upload or restore. An imported or seeded version keeps the note it had in the zip. |

### Writes and deletes

- **Indexing a Rendition** (`POST /renditions/index`, a `retrieval` run, the pipeline)
  replaces the Rendition's chunks of one Chunk set of the Document in one transaction, and updates
  that set's `RenditionIndex`. Other sets stay. A failure updates only `status`, `error`, `failed_at` and the
  version's name, and the old chunks stay.
- **Storing a Finding** merges the `Document` and the `PropertyFinding` by key, overwrites the
  Finding's properties, and adds `INCLUDES` from the run. A run that **reuses** a stored
  Finding only adds `INCLUDES`.
- **`DELETE /documents/{doi}`** deletes the Document's chunks and `RenditionIndex` nodes of every set, then
  the `Document` node if it has no relationships left. A Document with Findings or Ground Truth is
  kept, with both.
- **`DELETE /analysis/runs/{id}`** deletes the run and the Findings that no other run
  includes. It then deletes those Findings' Documents if they have no relationships left.
- **Importing Ground Truth** locks the `Document` nodes of the file in DOI order (creating missing
  ones), compares the file with what is stored and writes, in one transaction. A new Document is
  added. One stored with the same Properties and the same rows, in any order, is skipped and keeps
  its file name and date. One stored with other content is a conflict: it stays as it is, unless the
  import was told to replace such Documents. Documents that the file does not hold stay.
- **Deleting Ground Truth**, of one Document or all, then deletes the `Document` nodes that have no
  relationships left. Indexing, storing a Finding and importing Ground Truth lock the `Document` node
  before they use it (`lock_document`), so one that is being deleted at that moment is created again.
- **Saving a Prompt Set** (save, upload, restore) locks the Property's `PromptSet`, reads the
  latest number and creates the next `PromptSetVersion` in one transaction. Text equal to the
  latest version creates nothing. Versions are never changed or deleted.
- **Importing Prompt Set Versions** (`POST /prompt-sets/upload.zip`, the CLI's `prompts-import`)
  takes the same lock, for each Property in Property order, and adds the versions that are
  missing with the number, date and note they bring, in one transaction. One stored with the
  same text is skipped, and keeps its date and note. One stored with a different text, or a gap
  in a Property's numbers, refuses the whole import, and every such problem is named. The highest
  number is live afterwards. An import does not seed first: a Property it lacks is seeded on the
  next use.
- **Seeding**: the first use of the Prompt Sets in a process gives every Property that has no
  `PromptSetVersion` its whole history from `config/prompts/prompt-sets.zip`, each version with
  its number, date and note, in one transaction per Property. It takes the same lock, so two
  processes seeding at the same time create each version once. A Property with a version is left
  alone.

### Example queries

For Neo4j Browser (`http://localhost:7474`):

```cypher
// Indexing state per Document, Rendition and Chunk set
MATCH (d:Document)-[:HAS_INDEX]->(i:RenditionIndex)
RETURN d.doi, i.rendition, i.chunk_version, i.embedding_model, i.status, i.chunk_count, i.indexed_at, i.error
ORDER BY d.doi, i.rendition, i.chunk_version;

// Chunks per Document, Rendition and Chunk set
MATCH (d:Document)-[:HAS_CHUNK]->(c:DocumentChunk)
RETURN d.doi, c.rendition, c.chunk_set, count(c) AS chunks
ORDER BY d.doi, c.rendition, c.chunk_set;

// Every Finding for one Document and Property, with the runs that include it
MATCH (d:Document {doi: '10.1039/d3mh02090h'})-[:HAS_FINDING]->(f:PropertyFinding {property: 'overpotential'})
OPTIONAL MATCH (r:AnalysisRun)-[:INCLUDES]->(f)
RETURN f.method, f.rendition, f.model, f.reported, f.verified, f.values_json, collect(r.id) AS runs;

// Runs with their Finding counts, newest first
MATCH (r:AnalysisRun)
OPTIONAL MATCH (r)-[:INCLUDES]->(f:PropertyFinding)
RETURN r.id, r.method, r.rendition, r.model, r.state, r.started_at, count(f) AS findings
ORDER BY r.started_at DESC;

// The 5 chunks nearest to a chunk's embedding, across all Documents, within its Chunk set
MATCH (:Document {doi: '10.1039/d3mh02090h'})-[:HAS_CHUNK]->(q:DocumentChunk {rendition: 'ocr', index: 0})
WITH q LIMIT 1
MATCH (d:Document)-[:HAS_CHUNK]->(c:DocumentChunk {chunk_set: q.chunk_set})
WHERE c.embedding IS NOT NULL
RETURN d.doi, c.rendition, c.page, vector.similarity.cosine(c.embedding, q.embedding) AS score,
       left(c.text, 120) AS text
ORDER BY score DESC LIMIT 5;
```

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
[`src/darc-el/text_extraction/ocr_prompts.py`](src/darc-el/text_extraction/ocr_prompts.py) from the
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
unreachable. The OCR model is the registry's `default_ocr_model` in
[`../config/llm_models.yaml`](../config/llm_models.yaml),
`ATH-MaaS/OvisOCR3-GGUF:Q4_K_M` under the `llama_cpp_ocr` Provider, and appears in `GET /llm/status`.

### llama.cpp caveat

The OCR model's server setting `mmproj-offload: 'false'` keeps the
vision encoder on CPU. CUDA flash attention produces degraded Qwen3.5/Qwen3-VL
image embeddings (llama.cpp issue #29629), which changes OCR output on
table-heavy pages. Do not remove that setting to "speed up" OCR.

## Extraction to Markdown

Turns a folder of PDFs into Markdown files, one per PDF and method, for later
LLM-only analysis. There are three methods, each making the Rendition of the same name:

- `pypdf` extracts the embedded text layer. It is fast and needs no extra container.
- `ocr` runs each page through OvisOCR3 in Markdown mode. It is slow and needs the `ocr` compose profile.
- `ocr_figures` is the `ocr` text with the values printed in its figures added (see [Figure values](#figure-values)).
  It is the slowest and needs the same profile.

`POST /extract/batch` runs `pypdf` and `ocr` unless `methods` says otherwise; `ocr_figures` runs only when asked for.

Output layout:

```
<output_dir>/
  pypdf/<pdf stem>.md
  ocr/plain/<pdf stem>.md      # ocr
  ocr/figures/<pdf stem>.md    # ocr_figures
  _report.json                 # per-file outcome of the last run
```

Each file starts with YAML frontmatter (`source`, `method`, `page_count`, `title` or
`model` where known, `text_version`, `extracted_at`), then `# <stem>` and one `## Page N` section per page.

`text_version` marks a text whose hash is part of the identity of its Findings (see
[Reuse](#analysis-runs-the-benchmark-and-the-pipeline-cli)); older files don't have it.
`ocr_text`, `figures_read`, `figure_values` and `figures_failed` are only in `ocr_figures` files, explained under [Figure values](#figure-values).

- **Reruns skip** PDFs that already have a `.md` file unless `overwrite` is set, so
  an interrupted OCR run continues where it stopped.
- **Files are written atomically**, so a crash never leaves a partial file behind.
- **If the OCR server is unreachable**, the rest of the OCR files are marked failed
  without being attempted. A request that times out fails only its own file.

### Figure values

The OCR writes a chart as an image tag only. The `ocr` Rendition stays that way; `ocr_figures` is the same text
with the values printed in the figures added, so the two can be compared. For it, each tagged figure is cropped from
the page (`dpi` 200) and OvisOCR3 is asked twice: plain OCR, and, if that shows a number, its `chart_parsing` prompt.
The values kept go into a block right after the tag:

```
<figure-values>
Chart title: Overpotential of different catalysts
- Ni(OH)2: 222.7
- Co3O4: 239.7
</figure-values>
```

Chart parsing invents values and reads axis ticks as data, so
([`figures.py`](src/darc-el/text_extraction/figures.py)):

- a number is kept only if the plain OCR text shows it on its own (not in a formula, range, label or scale
  bar), and at least as often as chart parsing uses it;
- numbers in a series of three or more, evenly spaced or each ten times the last, are ticks, and so is 0; a
  figure whose answer uses one keeps nothing;
- if fewer than half of a figure's values are printed, only those printed with their unit are kept;
- a unit that isn't printed next to the number is left out.

A figure's answer is limited to 4,096 tokens (or the OCR model's `max_tokens`, if lower); one that is cut off
gives no values and is not asked again.

This confirms the number, not its label or what it measures: in a sample, 4 of 28 values had a wrong label. The title is often the model's own wording.

Without its frontmatter and the blocks, the file holds the `ocr` text it was made from. No Chunk cutter cuts a block. Evidence found only in a block is
Verified and marked `from_figure` (CSV column `evidence_from_figure`).

The frontmatter of an `ocr_figures` file also has these keys:

| Key | Meaning |
| --- | --- |
| `ocr_text` | Hash of the `ocr` text it was made from, without its frontmatter. |
| `figures_read` | Figures read. |
| `figure_values` | Values kept. Above 0, runs count the Document as having figure values. |
| `figures_failed` | The images that could not be read, only when there are some. |

There are two ways to make it. Neither changes the `ocr` text or its Chunks, and both take about 6 s per figure:

- **Text Extraction with `ocr_figures`.** A Document without an `ocr` text is OCR'd first, and that text is written and
  reported too; if its OCR fails, both fail. An existing `ocr_figures` file is skipped. With `overwrite` its
  figures are read again; the `ocr` text is replaced only if `ocr` is among the methods too.
- **"Read figures"** (`POST /extract/figures`, the Documents page, or `extract_cli.py --figures-only`), for Documents
  that have an `ocr` text. It makes missing files, makes those from an earlier OCR again, retries only the failed images of the
  others, and skips the rest. A Document is written only when all its figures are done, so it can be cancelled and continued.

A Document in which no value is found gets a file too, so runs on `ocr_figures` cover as many Documents as runs on `ocr`.

**From an earlier OCR.** When OCR is repeated and gives another text, the `ocr_figures` file no longer matches it.
`GET /documents` (`from_earlier_ocr`) and the Documents page say so. The file stays usable and its Chunks don't become
Stale; "Read figures" makes it again. Making a file again or retrying its failed images changes it, so its own Chunks are
Stale afterwards.

### Via the API

The compose file mounts `./data` at `/app/data`
(`EXTRACTION_SOURCE_ROOT`) and `./extracted` at `/app/extracted`
(`EXTRACTION_OUTPUT_ROOT`). The folders in a request are relative to those roots and
may not escape them.

```bash
curl -X POST localhost:8000/extract/batch -H 'Content-Type: application/json' \
  -d '{"output_dir": "run1", "methods": ["pypdf", "ocr"], "overwrite": false}'
curl localhost:8000/extract/status
```

It is a Background Operation, and only one can run at a time (409 otherwise).
`GET /extract/status` reports `state`, `done`/`total`, the current file, the most recent
outcomes and a final summary.

### Via the CLI (host)

```bash
cd darc-el-backend
uv run python src/extract_cli.py --source ../data --out ../extracted --method pypdf
uv run python src/extract_cli.py --source ../data --out ../extracted --method ocr \
  --ocr-base-url http://127.0.0.1:8200      # OCR container's host port
uv run python src/extract_cli.py --source ../data --out ../extracted --method ocr_figures \
  --ocr-base-url http://127.0.0.1:8200
# "Read figures": from the existing ocr files only
uv run python src/extract_cli.py --figures-only --ocr-base-url http://127.0.0.1:8200
```

`--method` accepts `pypdf` (the default), `ocr`, `ocr_figures` or `both` (`pypdf` and `ocr`). Add `--overwrite` to
re-extract with the chosen method and `--dois` to choose Documents. Once the
package is installed, the same command is available as `extract-pdfs`
(and `analyze_cli.py` as `analyze`).

## Property Analysis

Finds four Properties in the Documents of the Ground Truth and measures how well that
works:

| Property | What counts | Scored on |
| --- | --- | --- |
| `overpotential` | η in mV (at a stated current density) | reported + values |
| `activation_energy` | Eₐ in kJ/mol | found rate and unverified rate only (no Ground Truth column yet) |
| `stability` | test duration (h), cycles, performance or catalyst loss (%) | reported + values |
| `economic_viability` | a statement about cost, scalability or abundant materials | reported |

### The two Analysis Methods

- **`prompted`**: the Markdown Rendition is read page by page (back matter such as
  References is cut). Each page goes to the chat model with the Property's few-shot
  prompt; the values from all pages are merged.
- **`retrieval`**: the Rendition is cut into page-bound chunks (by the chosen
  [Chunk version](#chunk-versions)), embedded and stored in Neo4j (see [Neo4j schema](#neo4j-schema)). For each Property, its retrieval queries
  pick the 8 most similar chunks *of that Document, Rendition and Chunk version*, ranked by keyword too
  with [keyword search](#keyword-search). These go to the model
  in reading order, with their page numbers, in one call with the same prompt.

Both methods ask for JSON that matches a schema, with the evidence quote first. Each
quote is then searched in the text: a value whose quote is not found word for word
(after normalizing whitespace, dashes, LaTeX and punctuation) is kept, but marked
`verified: false`. Values are converted to the base unit of their quantity (`V`→`mV`,
`days`→`h`, `eV`→`kJ/mol`, …) for scoring.

### Inputs

| What | Where (host) | In the container | Override |
| --- | --- | --- | --- |
| PDFs | `data/*.pdf` | `/app/data` | `EXTRACTION_SOURCE_ROOT` |
| Markdown Renditions | `extracted/{pypdf,ocr/plain,ocr/figures}/<stem>.md` | `/app/extracted` | `EXTRACTION_OUTPUT_ROOT` |
| Ground Truth | Neo4j, filled by importing files | — | — |
| Prompt Sets | Neo4j; a fresh database is seeded from `config/prompts/prompt-sets.zip` | `/app/config/prompts/prompt-sets.zip` (seed only; replacing it changes nothing once seeded) | — |
| DOI overrides | `config/doi_overrides.yaml` | `/app/config/doi_overrides.yaml` (mounted) | `DOI_OVERRIDES_PATH` |
| Chunk versions | `config/chunking.yaml` | `/app/config/chunking.yaml` (mounted) | `CHUNKING_PATH` |

**Managing the Ground Truth.** The Ground Truth lives in Neo4j and is filled by importing files, on the
UI's Documents page, with `POST /ground-truth/import` (form field `file`, `.xlsx` or `.csv`) or with the
CLI's `ground-truth-import`. The file is read in full first, so an unreadable one is refused (400) and
changes nothing. Then, per Document of the file:

- not stored yet: added;
- stored with the same Properties and rows, in any order: skipped;
- stored with other content: a conflict. The stored values stay, and the answer names the DOI with the
  file and date they came from. With `replace=true` the file's values overwrite them.

Documents that the file does not hold stay as they are. To undo a replace, import the older file with
`replace=true`. `GET /ground-truth` lists what is stored, `DELETE /ground-truth/{doi}` deletes one
Document's Ground Truth and `DELETE /ground-truth` all of it. Changes apply from the next request; runs
already going on keep what they loaded.

**Reading one Document's.** `GET /ground-truth/{doi}` gives the Document's entry of `GET /ground-truth`
(`doi`, `material_count`, `covered_properties`, `source_file`, `imported_at`) and its `materials`: the rows in
stored order, each with `material`, `values`, `unparsed` (entries that are not a number, with their original
text) and `economic_viability`. A value missing from an assessed Property was not reported; a Property that is
not in `covered_properties` was not assessed. Text that is not a DOI answers 400, a Document without Ground
Truth 404, and a Neo4j that fails or cannot be reached 502 or 503, never an empty answer.

**Downloading it.** `GET /ground-truth/file?format=csv` or `format=xlsx`, or the links on the Documents page,
give the whole Ground Truth as one file in the format below: a backup, a file to edit and import again, or
one to import on another install. With nothing stored, the answer is 404.

- It holds only what is stored: columns that an import ignores, such as Tafel slope and Comment, are not
  in it, and neither are the names and dates of the files the values came from. Keep the original files.
- Every row has its DOI. A Property that was not assessed for a Document says `not assessed`; one that was
  assessed for none has no columns.
- The CSV is UTF-8 with a byte order mark, semicolons and decimal commas, which Excel opens as a table where
  the list separator is a semicolon (German, for example). In an English-language Excel, and for editing in
  general, take the `.xlsx`: Excel may turn text in a CSV into something else, such as `=…` into a formula
  or `5-10` into a date.
- The same Ground Truth always gives the same CSV, so two backups can be compared.
- An import takes at most 10 MB. That is tens of thousands of materials in a CSV and more in an `.xlsx`,
  which is compressed, so take the `.xlsx` for a very large Ground Truth.

With nothing stored, `POST /benchmark` answers 404, the pipeline skips the Benchmark, and a run without a
scope covers the whole Corpus. Neo4j out of reach is an error instead (503) and starts nothing; only
the Document list still loads, with `in_ground_truth` false for every Document.

**Importing from the command line** follows the same rules and needs only Neo4j:

```bash
uv run python src/analyze_cli.py ground-truth-import --file PATH [--replace] [--neo4j-uri URI]
```

`make ground-truth-import GROUND_TRUTH_FILE=PATH` runs it too, with `GROUND_TRUTH_REPLACE=1` for `--replace`
(`make.ps1`: `-GroundTruthFile PATH` and `-GroundTruthReplace`). It prints how many Documents were added,
skipped and replaced, and names every conflict with the file and date its stored values came from; the other
Documents of the file are imported all the same. The exit code is 0 when every Document was imported or
skipped, 1 when conflicts were kept or Neo4j failed, and 2 when the file cannot be read or holds no
Documents, or the Neo4j password is not set.

**Ground Truth sheet.** The format of a Ground Truth file, `.xlsx` or `.csv`.

- The first row is the header. Columns are found by header name, in any case and order; others are
  ignored. `doi` and `material` are required. The rest: `Overpotential (mV)`,
  `Activation energy (kJ/mol)`, `Stability test (h)`, `Stability test (CV cycles)`,
  `Performance loss (%)`, `Catalyst loss (%)` and `Economic Viability`. A column makes its Property
  assessed, and so scorable, for the file's Documents: adding `Activation energy (kJ/mol)` is
  enough for Eₐ.
- One row per material. A row with a DOI starts a Document; the rows below it, up to the next DOI, are
  further materials of the same Document. A DOI that occurs again adds rows to its Document. Rows above
  the first DOI are left out and reported by number. A DOI cell with a line break in it, such as one
  that holds two DOIs, is refused with its row number.
- A blank cell means "not reported". A cell that is not a number (`~300`, also `nan` and `inf`)
  counts as reported, without a value to compare.
- `not assessed` (in any case) means that nobody looked for the Property in that Document, so it is
  not scored there. It must stand in every row of the Document and every column of the Property that
  the file has; in only some of them, the file is refused with the row number.
- A comma in a number is the decimal sign: `12,5` is 12.5. Thousands separators are not supported:
  the text `1,200` is read as 1.2.
- `.xlsx`: the first sheet is read.
- `.csv`: UTF-8, with or without a byte order mark; in Excel, save it as "CSV UTF-8". The separator is
  a comma or a semicolon, found from the header row. Cells that hold the separator or a line break
  stand in double quotes; a row with a filled cell beyond the last header column is refused, as
  its values would be read from the wrong columns. Excel writes numbers into a CSV as the sheet shows them, so rounded or
  formatted cells (`5%`) differ from the `.xlsx`.
- At most 10 MB. A file that cannot be read in full is refused with the reason.

### Chunk versions

`config/chunking.yaml` names the ways of cutting Chunks and the `default` one, which Indexing and
the Retrieval Method use unless a request names another. It is read again for every request. Every key is required and unknown
ones are refused:

```yaml
default: window-1200-150
versions:
  window-1200-150:
    cutter: window      # or structure
    size: 1200          # most characters in a Chunk
    overlap: 150        # characters repeated from the Chunk before, below size
    cleanup: false      # leave out page headers, footers and missed references
    context: false      # embed title and section before the text
```

The shipped file has four versions, all with an overlap of 150:

| Version | Cutter | Size | Cleanup | Context |
| --- | --- | --- | --- | --- |
| `window-1200-150` (default) | window | 1200 | no | no |
| `structure-1200` | structure | 1200 | yes | no |
| `structure-1200-context` | structure | 1200 | yes | yes |
| `structure-2000-context` | structure | 2000 | yes | yes |

- **`window`** cuts character windows, wherever they end.
- **`structure`** cuts at headings, then between paragraphs, then between sentences, and joins small
  pieces up to `size`. An HTML table stays whole with its caption; one over `size` is cut between
  rows and each part repeats the header. `overlap` repeats whole sentences where a paragraph is
  cut. A sentence over `size` is cut into windows. Only a table row over `size`, or a table header
  with the row below it, or a [figure-values block](#figure-values) makes a longer Chunk.
- **`cleanup`** leaves out, before cutting, lines repeated at the top or bottom of at least 3 pages
  whatever their digits, and references that have no usable heading: a run of numbered entries up to
  the end of the Document. It keeps tables, captions, images and everything before the references.
  The Prompted Method's text is not cleaned.
- **`context`** embeds "title, section" before each Chunk's text. This helps the search find a passage
  that doesn't name its own topic: "The value reached 222 mV after 10 h" is embedded with the paper's
  title and "Stability tests" in front. The title is the first level-1
  heading, or for `pypdf` the PDF's own title when it looks like one; `pypdf` text has no sections. The
  stored text, which the chat model reads and quotes are checked against, never has it.

**Choosing a version.** `POST /renditions/index`, `POST /analysis/runs`, `POST /analysis/trial` and
`POST /pipeline` take an optional `chunking`, the CLI's `index`, `run`, `trial`, `pipeline` and
`retrieval-check` a `--chunking <name>`; without it the default is used. An unknown name is refused
before any work starts (400, exit code 2). The Prompted Method ignores it. A run records the name as
`chunk_version`, which every Findings and Benchmark CSV carries (empty for the Prompted Method and
for runs from before it was recorded); the Reporting Matrix names it in a column when its runs differ
in it. `GET /chunk-versions` also gives each version's `chunk_set`,
the id its Chunks have in `GET /documents` with the current embedding model.

The name is only a label. The settings recorded on runs and Findings hold the effective values,
with the cutter's revision (`CUTTERS` in `indexing/chunks.py`, raised when a code change
alters its Chunks) and, when they are on, those of `cleanup` and `context`; `window` keeps the short form
`chunks=1200/150` as long as its code is unchanged and both options are off.

**Changing the default** or the embedding model leaves the Chunks already in Neo4j as they are (see
[Chunk sets](#neo4j-schema)). A `retrieval` run indexes what the new version doesn't have yet; an
existing set is searched as it is, also when it is Stale, until it is indexed again with
`overwrite`. Renaming a version keeps its Chunks, editing its values makes a new set.

### Keyword search

Off by default. With it, the Retrieval Method ranks a Document's Chunks a second time by keyword
(BM25, with the words of the Property's queries) and fuses the two rankings by rank (reciprocal
rank fusion), which helps with exact terms such as "η10" or "mA cm⁻²". The number of Chunks sent
to the chat model stays the same, and nothing has to be indexed again. It is the same code as
[`retrieval-check --option keyword`](#the-retrieval-check).

`POST /analysis/runs`, `POST /analysis/trial` and `POST /pipeline` take `keyword_search: true`, the
CLI's `run`, `trial` and `pipeline` a `--keyword-search`. The Prompted Method ignores it. A run
records it as `keyword_search` and in its `settings`, so results with and without it are never
reused for each other, are separate Benchmark groups, and are named in the Reporting Matrix's
columns when its runs differ in it. The settings also hold a revision (`KEYWORD_REVISION` in
`analysis/retrieval_options.py`), to be raised when a code change alters the ranking.

It works for every Rendition. The check compared `pypdf` and `ocr`, and only `ocr` gained without a loss: on `pypdf` it found
more targets overall and 1 or 2 fewer for Economic Viability.

### Prompt Sets

Each Property has one Prompt Set, written as YAML and stored in Neo4j as a history of
immutable **Prompt Set Versions** (see [Neo4j schema](#neo4j-schema)). The latest version is
the live one: runs and Prompt Trials use it unless an older one is chosen. A Prompt Set looks
like this:

```yaml
property: stability
instructions: |-
  You read a passage from an electrocatalysis paper and report ...
examples:                  # few-shot pairs, shown before the real passage
  - source_doi: 10.1039/C5CY00702J   # excluded from Benchmark scoring
    text: |-
      The catalyst stability in the six reactors varied around 40 ± 5 hours. ...
    answer:
      reported: true
      values:
        - quantity: duration_h
          value: 40
          unit: h
          material: catalyst
          conditions: methane steam reforming
          evidence: "The catalyst stability in the six reactors varied around 40 ± 5 hours."
retrieval_queries:          # search texts for the retrieval method
  - long-term stability chronopotentiometry for h at mA cm-2
```

`source_doi: null` marks a constructed example, written to show a pattern that no
unlabelled paper contains; it must be given explicitly. Economic Viability examples
carry an `assessment` (`cost or price figure`, `cost comparison`,
`precious-metal saving` or `none`): the model has to classify its answer the same way,
and `none` always means not reported.

Every save checks every example: its answer must fit the Property, and each `evidence`
must be a quote from its `text`; an invalid Prompt Set, or one with more than about 100,000
values, is refused (400) and nothing is stored. Take examples from papers that are *not* in the Ground Truth, or that paper is
dropped from the Benchmark.

**Versions.** Every save (`PUT /prompt-sets/{prop}`, the UI's Prompts page), upload or
restore whose text differs from the latest version stores a new version, numbered
automatically per Property; identical text is a no-op (`created: false`). There is no
`version` key to raise: one in an older file is accepted and ignored. The tag is
`v{number}+{fingerprint}`, where the fingerprint hashes the parsed content and
`ANSWER_FORMAT` (`analysis/models.py`, the version of how prompts are put to the model).
It is calculated whenever a version is read, so raising `ANSWER_FORMAT` changes the tag of every
stored version, and the next run asks again; the tags recorded on runs and Findings stay.
A run records the tag of every Property, so **any** change to the content gives new
Findings instead of reusing stored ones (a comment-only edit makes a new number but keeps
the fingerprint). A save carries the `base_version` it was loaded from and gets 409 when a
newer version exists. Restoring (`POST /prompt-sets/{prop}/versions/{number}/restore`) copies
an old version's text into a new version; versions are never deleted.

**Choosing a version for a run.** `POST /analysis/runs` and `POST /pipeline` take an optional
`prompt_numbers`, for example `{"stability": 2}`, the CLI's `run` and `pipeline`
`--prompt-versions stability=2,overpotential=3`. A Property that is left out uses its latest
version. The pipeline passes the choice to every run it starts. A number that does not exist (404)
and a Property that is not part of the request (400) are refused before any work starts, for the
pipeline before Text Extraction; the CLI exits with code 2. The version is part of a Finding's
key, so going back to an older one reuses the Findings stored for it. To compare versions, start
one run per version.

**Seeding.** The first time the Prompt Sets are used, every Property without a version gets its
whole history from `config/prompts/prompt-sets.zip`, a History Zip (see below). This never
happens at startup, so the backend starts with Neo4j down; Prompt Set endpoints, runs and trials
answer 503 until it is reachable. A missing or invalid zip, or one that lacks a Property, is
logged, and those Properties then have no Prompt Set. The backend reads a corrected zip only
after a restart. Importing it needs none, but is refused if it conflicts with stored versions.
**Replacing the zip does not change a
running install**: change the Prompt Set on the Prompts page, or import the zip. Opening the
Prompts page or the Analysis page counts as first use. To fill a new install with another history, run
`prompts-import` before that, or replace the zip before the first start.

**Download and upload.** One version moves as YAML, the whole history as a zip:

- `GET /prompt-sets/{prop}/download[?version=N]` returns `<property>.yaml`, byte for byte the
  stored text (the latest, or version N). `POST /prompt-sets/{prop}/upload` takes one YAML
  file (multipart `file`, optional `note` and `base_version`; without `base_version` it
  overwrites).
- `GET /prompt-sets/download.zip` returns the History Zip: every stored version of every
  Property. `manifest.json` lists each with its Property, number, file, date and note, and
  `<property>/v<number>.yaml` holds its text byte for byte. An unchanged history gives the
  same bytes.
- `POST /prompt-sets/upload.zip` (multipart `file`) imports a History Zip, which may hold any
  subset of the Properties. It answers, per Property, the numbers `added`, how many versions
  were `skipped` because they are stored with the same text, and the `latest` number. Refused
  as a whole, with nothing written: 400 when the zip is not valid (`errors: [{file, error}]`),
  409 when a version is stored with a different text or a number would be missing
  (`errors: [{error}]`), 413 when it is over 20 MiB, packed or unpacked. 400 and 409 name
  every problem, with three limits: a YAML file names only its first 20 errors, YAML files
  after more than 1 MiB of invalid ones are named but not checked, and a manifest listing over
  1000 more versions than the zip has files is refused without checking them.

To back up the prompt history or move it to another install, download the zip and upload it
there, or use the CLI, which needs only Neo4j:

```bash
uv run python src/analyze_cli.py prompts-export [--file PATH] [--force] [--neo4j-uri URI]
uv run python src/analyze_cli.py prompts-import [--file PATH] [--neo4j-uri URI]
```

`PATH` is `config/prompts/prompt-sets.zip` in the repository unless given; `make prompts-export`
and `make prompts-import` run the same commands. Both print what they did per Property.

- **Export** seeds an empty database first, as every use of the Prompt Sets does, but not when
  it is refused because of the file it would replace: that file can then still be imported. So
  with an empty database, an export to the default path is refused: import that file first. It never
  writes an empty history, and refuses to replace a file that holds versions the database lacks
  or has with a different text, or that is not a valid History Zip. It names them, and `--force`
  replaces the file anyway. A failed export leaves the file as it was.
- **Import** follows the rules of the upload and does not seed first. A refused one lists every
  problem and writes nothing.
- The exit code is 0 when it worked, 1 when it was refused or failed (for example, Neo4j cannot be reached),
  and 2 when the file to import is missing or invalid or the Neo4j password is not set.

### Tailoring a prompt (the trial loop)

1. Pick a Document and Property, and run a Prompt Trial. It prints the Finding, every
   value with its quote and page, whether each quote was verified, and the Ground Truth
   values next to it, and ends with the link to its Langfuse Trace when there is one:

   ```bash
   uv run python src/analyze_cli.py trial --doi 10.1039/D3MH02090H --property stability \
     --rendition ocr --llm-base-url http://127.0.0.1:1235
   # retrieval: add --method retrieval --embed-base-url http://127.0.0.1:8201
   # an older version: add --version 2 (default: the latest)
   ```

2. Change the Stability Prompt Set on the UI's Prompts page (or upload an edited
   `stability.yaml`): rules, examples, or retrieval queries. Each save is a new version.
3. Repeat until the trial looks right on a few Documents, then run and benchmark it
   (below) to see that it holds for all of them.

With the API, the same is `POST /analysis/trial` with
`{"doi": "...", "property": "stability", "rendition": "ocr", "method": "prompted"}`; add
`"version": 2` to try that Prompt Set Version instead of the latest.

### Analysis Runs, the Benchmark and the pipeline (CLI)

From `darc-el-backend/`, with the stack running. `--llm-base-url`, `--embed-base-url`
and `--ocr-base-url` point to the host ports of the model containers. Without them, the
URLs come from `config/llm_models.yaml`, whose host names only resolve inside compose.
Findings, runs and chunks go to Neo4j at `bolt://localhost:7687` (see
[Neo4j schema](#neo4j-schema)), with the credentials read from `.env`; `--no-store` keeps Findings, runs and chunks in
memory. Prompt Sets and the Ground Truth are always read from Neo4j, also with `--no-store`. Without Neo4j,
`documents` lists every Document with a Rendition instead of the Ground Truth Documents and says why.

```bash
# which Ground Truth Documents have which Rendition
uv run python src/analyze_cli.py documents

# one Analysis Run: one method x one Rendition over Documents x Properties
uv run python src/analyze_cli.py run --method prompted --rendition ocr --llm-base-url http://127.0.0.1:1235
uv run python src/analyze_cli.py run --method retrieval --rendition ocr \
  --llm-base-url http://127.0.0.1:1235 --embed-base-url http://127.0.0.1:8201

# index Rendition Chunks ahead of time (runs also index missing Documents themselves)
uv run python src/analyze_cli.py index --rendition ocr --embed-base-url http://127.0.0.1:8201
# index, run, trial and pipeline take another Chunk version of config/chunking.yaml
uv run python src/analyze_cli.py index --rendition ocr --chunking <name> --embed-base-url http://127.0.0.1:8201

# run, trial and pipeline can also rank the Chunks by keyword
uv run python src/analyze_cli.py run --method retrieval --rendition ocr --keyword-search \
  --llm-base-url http://127.0.0.1:1235 --embed-base-url http://127.0.0.1:8201

# run and pipeline can use older Prompt Set Versions (default: the latest of each Property)
uv run python src/analyze_cli.py run --prompt-versions stability=2,overpotential=3 \
  --llm-base-url http://127.0.0.1:1235

# run and pipeline can ask again and keep the stored Findings (see "Reuse" below)
uv run python src/analyze_cli.py run --ask-again --llm-base-url http://127.0.0.1:1235

# score the newest completed run of each group (see "Benchmark metrics")
uv run python src/analyze_cli.py benchmark --latest

# how often retrieval finds known values and quotes (embedding model only, no chat model)
uv run python src/analyze_cli.py retrieval-check --embed-base-url http://127.0.0.1:8201
# the same for another Chunk version of config/chunking.yaml
uv run python src/analyze_cli.py retrieval-check --chunking <name> --embed-base-url http://127.0.0.1:8201
# the same with keyword search on top (or: neighbours)
uv run python src/analyze_cli.py retrieval-check --option keyword --embed-base-url http://127.0.0.1:8201

# everything: PDFs -> Markdown -> Chunks -> 4 runs -> Benchmark
uv run python src/analyze_cli.py pipeline --renditions ocr,pypdf --ocr-base-url http://127.0.0.1:8200 \
  --llm-base-url http://127.0.0.1:1235 --embed-base-url http://127.0.0.1:8201

# the prompt history to and from a file (see Prompt Sets)
uv run python src/analyze_cli.py prompts-export
uv run python src/analyze_cli.py prompts-import

# add a file to the Ground Truth (see Inputs)
uv run python src/analyze_cli.py ground-truth-import --file ../data/ground_truth/ground_truth.xlsx
```

Options that matter:

- `--rendition` and `--renditions` take `pypdf`, `ocr` and `ocr_figures`. The pipeline uses only `ocr` by default,
  `retrieval-check` `pypdf,ocr`. `--renditions ocr,ocr_figures` compares the OCR text without and with
  [figure values](#figure-values): OCR runs once per Document, but each has its own Chunks, runs and Benchmark rows.
- `--dois a,b` and `--properties overpotential,stability` narrow a run or the pipeline.
  By default, every Ground Truth Document with the Rendition (or with a PDF, for the
  pipeline) is used, with all four Properties.
- `--model` picks a chat model from the registry; it is part of every Finding.
- **Reuse:** a Finding is stored under a key made of DOI, Property, method, Rendition,
  model, Prompt Set version, the method's settings and the Model Parameters: `max_tokens` (the
  requested budget, not the raised one of a length retry), `temperature`, `top_p`,
  `reasoning_effort`, `seed`, `presence_penalty` and `top_k` when sent, and `use_json_schema`
  when off. `request_timeout` is not part of it. A hash of the text, without its frontmatter, is:
  after a Text Extraction that changes the text, a run asks again and older runs keep their
  Findings. The `retrieval` method uses the text its Chunks were cut from, so with Stale
  Chunks it reuses the old Findings until they are indexed again. A text from before `text_version`
  has no hash and adds nothing to the key, so its Findings stay reusable. The `prompted`
  method needs the Rendition for this, also to reuse a Finding. A run reuses a stored
  Finding with the same key, so an interrupted run continues where it stopped, and two runs
  that share Findings both point to them.

  There are three ways to treat the stored Findings:

  | Choice | CLI | API | What happens |
  | --- | --- | --- | --- |
  | Reuse them (default) | | | Only missing Findings are asked for. |
  | Ask again and keep them | `--ask-again` | `ask_again` | Every Finding is asked for, with a `seed` that no stored run or Finding has. Older runs and their Benchmarks stay as they are. |
  | Ask again and replace them | `--overwrite`, pipeline: `--overwrite-findings` | `overwrite`, pipeline: `overwrite_findings` | Every Finding is asked for and takes the place of the one with the same key. **This changes the results of older runs**: every run that shares the Finding shows the new answer, and so does its Benchmark. |

  - Asking again and keeping them together with replacing them is refused.
  - With `ask_again` the pipeline gives all its runs the same `seed`. It is recorded like one given by hand, the
    CLI prints it and the API returns it, in the pipeline's reply as `seed`. The runs are a configuration
    of their own in the Benchmark. At `temperature` 0 their answers will mostly be the same as the old ones.
  - The API also takes a `seed` together with `ask_again` and uses that one. If a stored Finding that the
    run would otherwise reuse has it, the request is refused (400) before anything starts. For a Document whose text the pipeline
    extracts first, a Finding from any of its earlier texts counts. If a Document's Chunks could not be indexed
    again, so that its old text is used after all, only its own Findings fail. `seed: null` ("not sent") is refused (422).
  - A Provider that rejects the `seed` fails the Findings or the run with its message. Nothing is
    asked again without the `seed`.
  - The CLI and the API replace Findings without a question. `POST /pipeline/affected-runs` tells beforehand
    which older runs would change; the Analysis page uses it to ask.
  - The pipeline's `--overwrite-index` and `--overwrite-extraction` redo Chunks and Markdown, not Findings.
- **Output files:** `run` writes `extracted/runs/<id>.csv` (one row per value) and
  `<id>.json`. `benchmark` writes `extracted/benchmarks/benchmark_<time>.json`, `.csv`
  and `_documents.csv`. `pipeline` writes all of these to `extracted/pipeline/`. Every CSV has a
  column for each recorded Model Parameter: `temperature`, `max_tokens`, `top_p`,
  `reasoning_effort`, `seed`, `presence_penalty`, `top_k` and `use_json_schema`, with a dash for
  "not sent" and an empty cell for "not recorded", and also `settings` and `figure_documents`: in
  how many of the run's Documents the text held values read from figures. `evidence_from_figure`
  tells whether a quote was found only among such values.

The pipeline skips work that already exists at every stage. If the OCR container is not
running, OCR extraction fails fast with the command to start it, the runs for Documents
without OCR Markdown are skipped, and the pipeline ends `partial`.

### The retrieval check

`retrieval-check` measures retrieval without a chat model, to compare ways of cutting Chunks. It
looks for two kinds of target, per Rendition, Document and Property:

- `value`: each distinct Ground Truth value, written with its unit, also in a list
  ("310, 350 and 390 mV") or in another unit ("0.31 V"). The material it belongs to is not checked.
- `quote`: each Verified quote of the stored Prompted Findings of the same Rendition, once.

A target is found when one retrieved Chunk contains it: a quote cut in two by a Chunk border is a
miss. A target the Rendition doesn't contain is counted under `not in text`, not as a miss. The
table gives the targets found in the top 4, 8, 12 and 16 Chunks, and within the best 9,600
characters (the last Chunk is cut off there), so that larger Chunks gain nothing from their size.
Below it are the Documents left out, those with a one-page PDF, and the
targets missed in the top 8, with their pages.

`--chunking <name>` checks another [Chunk version](#chunk-versions) than the default; the result
names the version and its effective values.

`--option` tries something on top of the Retrieval Method's default ranking; the result names it:

- `keyword`: what runs do with [keyword search](#keyword-search);
- `neighbours`: each retrieved Chunk brings along the ones before and after it. Only the check can do this. It sends more text,
  so compare within the 9,600 characters too.

It cuts and embeds in memory and only reads from Neo4j; without Neo4j it stops with an error. A Property without a Prompt Set in Neo4j takes its queries from its latest
version in `config/prompts/prompt-sets.zip`, which is also named in the result. The JSON in `extracted/retrieval_checks/`
holds every target with its rank, the queries, the embedding model and each Rendition's
fingerprint, but no time, so two files can be compared directly. New Prompted Findings add quotes,
so compare results made from the same Findings. Chunks are embedded one at a time, because the
embedding server gives slightly different vectors when it works on several texts at once; for the same
reason, let nothing else use it during the check. Embedding `pypdf` and `ocr` of the whole Corpus, the default, takes
about 15 minutes on the CPU server; `--dois` and `--renditions` narrow it.

### Via the API

```bash
curl -X POST localhost:8000/pipeline -H 'Content-Type: application/json' \
  -d '{"renditions": ["ocr"], "methods": ["prompted", "retrieval"]}'
curl localhost:8000/pipeline/status        # stage, progress, run ids, finally the benchmark table

curl -X POST localhost:8000/analysis/runs -H 'Content-Type: application/json' \
  -d '{"method": "retrieval", "rendition": "ocr", "properties": ["overpotential"]}'
# with version 2 of the Overpotential Prompt Set
curl -X POST localhost:8000/analysis/runs -H 'Content-Type: application/json' \
  -d '{"properties": ["overpotential"], "prompt_numbers": {"overpotential": 2}}'
curl localhost:8000/analysis/status
curl localhost:8000/analysis/runs/<id>/findings.csv

curl -X POST 'localhost:8000/benchmark?format=csv' -H 'Content-Type: application/json' -d '{}'
```

Pipelines, Analysis Runs and Text Extractions run in the background, one at a time: a
second request gets 409 while any of them is running. The retrieval method needs the
embedding container and Neo4j. Without them, a request for it gets 400 and only
`prompted` is available.

### Langfuse links

The backend builds the Langfuse links of the Analysis and Prompt Set pages; the UI only renders them.
A run links to `{LANGFUSE_UI_URL}/project/{LANGFUSE_PROJECT_ID}/sessions/{run_id}` when its `traced`
is true, and a Finding or a Prompt Trial's result to `.../traces/{trace_id}` when it has a
`trace_id`. All need the two variables:

| Variable | Meaning |
| --- | --- |
| `LANGFUSE_UI_URL` | Langfuse as a browser opens it. Defaults to `LANGFUSE_BASE_URL`, which inside compose (`http://langfuse-web:3000`) a browser can't open, so compose sets it (default `http://localhost:3000`). |
| `LANGFUSE_PROJECT_ID` | The Langfuse project. Compose sets it from `LANGFUSE_INIT_PROJECT_ID`; outside compose it comes from the environment or `.env`. |

The tracing keys don't matter for the links: a run traced earlier stays linkable after tracing
is turned off.

### Langfuse scores

With tracing on, every Benchmark (`POST /benchmark`, the CLI and the pipeline) sends these scores for each Property
Finding it scores, on the Trace in the Finding's `trace_id`: `reported_correct` and `evidence_verified` (boolean),
`value_precision`, `value_recall` and, from the Finding's `shown_text`, `retrieval_value_recall` (0 to 1). What they mean
and how to chart them is in [the main README](../README.md#tracing-with-langfuse). A score's id is
`{trace_id}-{name}`, so a repeated Benchmark replaces it.

Limits:

- A Finding gets scores only when `own_trace` is true. Older ones share a Trace with the other Properties of the Document, and
  a run that reuses them gets none either: `overwrite` and `ask_again` make new ones. The scores of a replaced Finding stay on its old Trace,
  so Langfuse's averages then hold both answers, while the Benchmark only sees the new one.
- A reused Finding opens no Trace. It keeps its own, in the Session of the run that made it, so the Session of a fully
  reused run is empty.
- Averages in Langfuse can differ from the Benchmark, which stays the reference: it leaves out few-shot Documents depending
  on the runs compared, and sums the values of all Documents before dividing, while Langfuse averages one score per Document.
- Langfuse shows OpenAI's default for a parameter that wasn't sent (`top_p: 1`). The real ones are in the call's metadata,
  under `sent_parameters`.

### Benchmark metrics

Runs are grouped by Analysis Method, Rendition, chat model, every recorded Model Parameter and the
method's `settings` (number of Chunks, the Chunk version's effective values, embedding model, keyword search), and
by the recorded Prompt Set Version tags of all the run's Properties. Runs on `ocr` and
`ocr_figures` are therefore separate groups, and so are runs that differ in one Prompt Set Version
or cover other Properties: a newer run over one Property does not hide an older one over all four.
By default the newest completed run of each group is scored. Runs with different seeds are separate
groups; nothing is averaged over them. An unrecorded `use_json_schema` groups with on. The CLI's
table names `seed`, `presence_penalty` (as `presence`) and `top_k` only when sent, and the schema
only when off (`schema=off`). It adds the `settings` for the Retrieval Method, and `figures=N` when N
Documents had figure values, which is only information. Every row names the Prompt Set Version tag of
its Property: the CSV in `prompt_version`, the CLI's table under `prompt set version` (`?` when not recorded).

Per run x Property, over the Documents that are in the run and in the Ground Truth,
minus the `source_doi` of the few-shot examples in the latest Prompt Set Versions and in every version
that one of the compared runs used. The same Documents are left out for every run, so the scores stay
comparable; a version that is no longer stored is ignored. A run with none of these gets no rows; when
none of the chosen runs has any, `POST /benchmark` answers 400 "No Ground Truth Documents in
scope" and the pipeline's Benchmark stage is `skipped` with that message. The report's
`possibly_incomplete` (and a line under the CLI's table) names the scored Documents that are possibly
incomplete now, whatever they were when the run was made: what they are said not to report may be on the
missing pages. The scores are the same either way.

A Document without a Finding for the Property (its analysis failed) is counted in `missing` and left
out of every other metric; it is not counted as "not reported". There is no overall score.

The Ground Truth records per Document which Properties were assessed (covered). A Document that does not
cover the Property has the status `no_ground_truth`: it counts in `documents`, `found_rate` and
`unverified_rate`, which need no Ground Truth, and in no other score. So precision, recall, F1, accuracy
and the value scores of one row can rest on fewer Documents than `documents - missing`. In the workbook, a
column covers its Property for every Document except those marked `not assessed` in it.

**Is the Property reported?** For every Document that covers the Property. Each counts once;
it is reported in the Ground Truth when a cell of the Property is not blank:

| | Ground Truth: reported | Ground Truth: blank |
| --- | --- | --- |
| Run: reported | `tp` (true positive) | `fp` (false positive) |
| Run: not reported | `fn` (false negative) | `tn` (true negative) |

**Are the values right?** For Overpotential and Stability only. A found value, converted to the
quantity's unit (mV, h, cycles or %), matches when it is within ±5 % of any Ground Truth value of the
same Document and quantity: `|found - expected| <= 0.05 * |expected|`. The counts are summed over the
Documents before dividing, so a Document with many values weighs more.

| CSV column | UI | Meaning |
| --- | --- | --- |
| `ground_truth` | | Whether at least one scored Document covers the Property. |
| `documents` | Docs | Scored Documents, the missing ones included. |
| `missing` | Missing | Documents without a Finding for the Property. |
| `precision` | P | `tp / (tp + fp)`: how often "reported" is right. |
| `recall` | R | `tp / (tp + fn)`: how many of the reporting Documents were recognised. |
| `f1` | F1 | `2 * precision * recall / (precision + recall)` |
| `accuracy` | Acc | `(tp + tn) / (tp + fp + fn + tn)`: how often the run is right, over the Documents that cover the Property and have a Finding. |
| `found_rate` | Found | Documents where the run says reported / Documents with a Finding. Says nothing about correctness and needs no Ground Truth, so Documents that do not cover the Property count too. Not to be confused with `values_found`, which counts values. |
| `value_precision` | Value P | `values_matched / (values_found - values_unscorable)`: how many of the found values are right. |
| `value_recall` | Value R | `values_expected_found / values_expected`: how many of the Ground Truth values were found. |
| `values_found`, `values_matched` | | Found values, and those that match a Ground Truth value. |
| `values_unscorable` | | Found values without a number or with a missing or unknown unit, which cannot be compared. |
| `values_expected`, `values_expected_found` | | Distinct Ground Truth values per Document and quantity, and those that a found value matches. |
| `unverified_rate` | Unverified | `evidence_unverified / evidence`: share of the evidence quotes not found word for word in the text the model was shown, ignoring differences in whitespace, dashes, LaTeX and punctuation. Only the quote is checked, not whether the value is right. Needs no Ground Truth, so Documents that do not cover the Property count too. |
| `evidence`, `evidence_unverified` | | Evidence quotes, and those not found in the text. |

Example: the Ground Truth of a Document has 270, 320 and 350 mV; the run found 0.272 V, 400 mV and "300"
without a unit. 0.272 V is 272 mV and matches 270, 400 mV matches nothing and "300" is unscorable. So
`value_precision` is 1/2 and `value_recall` is 1/3.

When reading the scores:

- Materials and conditions are not compared: the right number for the wrong catalyst or current density
  matches.
- A `tp` only says that the Property is reported. The values found may still be wrong.
- A correct value that the Ground Truth does not list lowers `value_precision`.
- Findings with unverified evidence count like all others.
- An empty score (`-` in the UI and the CLI) is undefined, not 0: nothing to divide by, or not scored for
  the Property. `f1` is also empty when precision and recall are both 0.

The per-Document CSV has the counts behind each row, one line per run x Document x Property: `status`
(`scored`, `missing` or `no_ground_truth`), `expected_reported` and `found_reported`, `expected_values`
and `expected_matched`, `found_values`, `found_matched` and `found_unscorable`, `evidence` and
`evidence_unverified`.

### Code map

| Module (`src/darc-el/`) | Role |
| --- | --- |
| `vocabulary/` | The shared enums: Property, Analysis Method, Rendition, Quantity |
| `infra/` | Technical modules: LLM registry, Background Operation runner, base errors, atomic file writes, DOI, the current time, version, `/health` and `/llm/status` |
| `workspace.py` | Builds and wires everything for the server and both CLIs |
| `corpus/` | Corpus: the Documents, upload, the Document list and delete, reading Markdown Renditions (pages, back matter, fingerprints), their folders, and the `/documents` and `/upload` routes |
| `text_extraction/` | Text Extraction: pypdf, OCR and reading figures, writing Markdown Renditions, the Text Extraction Outcomes, its Background Operation, and the `/extract` and `/ocr` routes |
| `indexing/` | Indexing: Chunk cutting, the embedding model, the indexer, the chunk store (Neo4j and in memory), its Background Operation and `/renditions/index` routes |
| `analysis/` | Analysis: the models (answers, Findings, runs, Finding keys), Prompt Sets (checking, fingerprints, the versioned repository in Neo4j and in memory, seeding), asking the chat model (few-shot messages, JSON schema, parsing answers), the Prompted and Retrieval Methods, quote verification, unit conversion, the retrieval check, Prompt Trials, Analysis Runs (planning, executing, reusing stored Findings, cancelling) as a Background Operation, the analysis store (Neo4j and in memory), Finding export, and the `/prompt-sets`, `/analysis/trial` and `/analysis/runs` routes |
| `ground_truth/` | Ground Truth: the expected values and the assessed Properties per Document, reading and writing `.xlsx` and `.csv` files, the store and its import rules (Neo4j and in memory), and the `/ground-truth` routes |
| `benchmark/` | Benchmark: scoring Findings against the Ground Truth, the summaries, the CSV and text output, and the `/benchmark` route |
| `corpus_analysis/` | Corpus Analysis: the Reporting Matrix, readiness, export, and the `/corpus` and `/corpus/export` routes |
| `pipeline/` | Pipeline: the stage order from Text Extraction to the Benchmark, cancelling between stages, the stage reports, its Background Operation and the `/pipeline` routes |
| `service_health/` | Service Health: probing each compose service for its state and version (Strata's `/props` with the registry key), and the `/services/health` route |
| `src/main.py` | The server: app state, and the router built from every slice's routes |
| `src/extract_cli.py` | The `extract-pdfs` CLI |
| `src/analyze_cli.py` | The `analyze` CLI |

## Checks and tests

From the repository root (`.\make.ps1 <target>` on Windows takes the same targets):

| Target | What it runs |
|---|---|
| `make check` | All of the below; every step runs, and the failed ones are listed at the end. Run it before pushing. |
| `make lint` / `make lint-fix` | Ruff lint on the backend, the UI and `scripts/` |
| `make format-check` | `ruff format --check` on the Python files changed since `main` (`CHECK_BASE` picks another ref) |
| `make types` | ty on all Python files of the backend, the UI and `scripts/`, tests included |
| `make test` | The backend (`pytest`), UI (`manage.py test webapp`) and `scripts/tests` suites |
| `make test-ui-browser` | The paging and Columns menus of the Analysis and document pages, the Analysis page's start form at phone width, and the cards that the entry page and the Monitor page load after they have opened, and the page with a PDF beside its Ground Truth or a Rendition, in headless Chrome. Not part of `make check`: it needs Node 22+ and Chrome. Run it after changing those tables, that form, those cards, that page or their scripts. |
| `make hooks` | Once per clone: a pre-commit hook running Ruff lint and format on the staged Python files and `make types` on the whole working tree (nothing runs when no Python file is staged), and a commit-msg hook refusing Claude attribution lines |
| `make test-neo4j` | The backend suite against a fresh throwaway Neo4j, deleted afterwards |

All of them are `scripts/check.py` and `scripts/test_stack.py`.

**Use `uv run`.** Every tool runs as `uv run <tool>` in its project (`darc-el-backend`,
`darc-el-ui`), which syncs the project's `.venv` with the `dev` dependency group (pytest, ruff, ty)
first. A bare `pytest`, `ruff` or `python` picks up whatever is on PATH, such as an activated conda
env: another interpreter without this project's dependencies, or an older ruff. The scripts in
`scripts/` need no project: the `make` targets start them with `uv run --no-project python`, and the
`.python-version` at the repository root makes uv choose Python 3.15 for them.

**ty findings are fixed, not silenced.** `# ty: ignore[rule]` is allowed only where the code is right
and ty is wrong, or where a test passes bad input on purpose. It names its rule and gives the reason.
No rule is switched off for a whole project or folder, and there is no baseline file.

**In a git worktree**, `uv run` builds the worktree its own `.venv` on first use (gitignored). The
main checkout's `.venv` also works there, because `tests/conftest.py` puts the worktree's `src`
ahead of the editable install, which points at the main checkout:
`"<main checkout>/darc-el-backend/.venv/Scripts/python" -m pytest -q`. The repo path contains a
space: quote every path.

**Neo4j tests.** The Analysis store, chunk store, Ground Truth store, Prompt Set repository, prompts CLI and Ground Truth CLI tests also run against Neo4j when
`NEO4J_TEST_URI` (with `NEO4J_TEST_USER`, `NEO4J_TEST_PASS`) names a **throwaway** database; they
wipe it. Otherwise they are skipped. Never point them at the live `darc-el-neo4j-kg`. The
throwaway one comes from `compose.test.yml` (compose project `darc-el-test`, own volumes, host
ports moved off the live ones):

```bash
make test-neo4j                 # fresh Neo4j, the whole backend suite, then delete it
make neo4j-test-up              # or keep one running and print the NEO4J_TEST_* settings
make test-stack-down            # stop it and delete its data
```

**Checking a change by hand.** `make test-stack-up` builds this checkout's backend and UI and
starts them with the throwaway Neo4j: UI on http://localhost:18081, backend on
http://localhost:18000, Neo4j Browser on http://localhost:17474. It seeds the Prompt Sets into the
empty database on first use, but there is no Ground Truth until you import a file on its Documents page
(`data/ground_truth/ground_truth.xlsx`, say). The live stack keeps running beside it. `./data`, `./extracted` and
`./config` are still the repo's folders, so Document uploads and Model Registry saves there change
the live install too. `make test-stack-down` removes it.

**Checking a UI change with the real Documents.** In a git worktree the test stack has no Renditions
(`extracted/` is gitignored). Run the UI alone on a free port instead, against the running live backend, from
the checkout's `darc-el-ui`:

```bash
uv run python manage.py runserver 127.0.0.1:18091 --noreload   # BACKEND_BASE_URL defaults to http://localhost:8000
```

- This is the live install: open pages only. Uploads, deletes, imports, saves and starting an operation change it.
- The live backend can be older than the checkout. If a route is missing there, or to see an error, set
  `BACKEND_BASE_URL` to a fake backend, as `darc-el-ui/browser_tests/harness.mjs` does.
- For Firefox where it is not installed, install Playwright and its Firefox in a temporary folder outside the repo.
  Its Firefox shows PDFs only with the preference `pdfjs.disabled` set to `false`.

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
