# DARC-EL: LLM-Based Data Extraction for Assessing Reporting Completeness in Electrocatalysis Literature

DARC-EL Data-driven Assessment of Reporting Completeness in Electrocatalysis Literature

## Project Description

Reliable evaluation of electrocatalysts requires consistent reporting of key properties such as activity, overpotential, and long-term stability, yet these metrics are frequently incomplete or inconsistently documented in the literature. This project's goal is to develop a GenAI-powered automated pipeline to systematically analyze a large body of electrocatalysis literature, extract key properties, and quantify how often essential information is missing. A benchmark on prompt-engineered and retrieval-augmented LLM approaches using a ground-truth dataset will be done, then the best-performing method will be applied to a broad corpus of papers. The system identifies underreporting trends and variations across journals and publication years, providing data-driven insights into the evolution of reporting practices in electrocatalysis.

The backend implements both approaches as **Property Analysis**: it finds four Properties
(Overpotential, Activation Energy, Stability and Economic Viability) in each paper, using two
Analysis Methods (few-shot prompting and retrieval-augmented prompting), and benchmarks
both against a hand-labelled Ground Truth. See [Property Analysis](#property-analysis).

The API also accepts document uploads for ingestion into Neo4j. Uploaded files are parsed by type, extracted into a transport object, chunked for later retrieval, and stored as separate graph nodes.

Backend implementation details, API endpoint behavior, and upload internals are documented in `darc-el-backend/README.md`.
UI runtime, Django configuration, and frontend integration details are documented in `darc-el-ui/README.md`.

## Author

- Roland Ramp
- ORCID: [0009-0003-5145-2197](https://orcid.org/0009-0003-5145-2197)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Prerequisites

- Docker installed and running
- Docker Compose v2 (`docker compose`) or the legacy `docker-compose` command
- [uv](https://docs.astral.sh/uv/) 0.13 or newer for everything that runs Python outside the containers: the CLIs, `make check`,
  `make env` and the other `make` targets with Python. It is the only prerequisite for Python: uv downloads
  Python 3.15 if it is missing, and creates each service's `.venv`
- A configured `.env` file for backend, UI, Neo4j, and optional LLM provider keys
- Neo4j runs as part of the compose stack at `bolt://darc-el-neo4j-kg:7687`

## Project Structure

- `darc-el-backend/` contains the FastAPI backend, its `pyproject.toml`, and backend Dockerfile
- `darc-el-ui/` contains the Django web UI, its `pyproject.toml`, and UI Dockerfile
- `darc-el-analysis/` contains the notebook `co2data.ipynb`. It uses the backend's `.venv` as its kernel: run
  `uv sync --project darc-el-backend` once, then pick `darc-el-backend/.venv` as the kernel in VS Code
- `compose.yml` builds and runs backend + UI together with Neo4j and LLM providers
- `config/` holds the model registry (`llm_models.yaml`), the llama.cpp settings files that the
  backend writes from it (`llama/`, git-ignored), the DOI overrides for Property
  Analysis and the prompt history (`prompts/prompt-sets.zip`) that fills a fresh Neo4j database
- `data/` holds the PDFs; `extracted/` the
  Markdown Renditions, run exports and benchmark reports (both are git-ignored)
- `.env` stores runtime environment variables
- `.env.example` provides a safe template without secrets

## VS Code

Open the repository root and install the recommended extensions. ty then shows type errors in the open files, once both
projects have their `.venv`. Only `make types` checks all files, and only it reports an import of the other project's
code or packages.

```bash
make venv    # Windows: .\make.ps1 venv
```

`make clean` removes both `.venv` folders again, along with the build artifacts and caches.

On Linux or macOS without the dev container, run `make venv` again whenever the UI's `.venv` is recreated or the
checkout is moved. It also links the UI's packages to the Windows path that `.vscode/settings.json` names them by;
without that link ty cannot find Django.

## Service Documentation

- Backend service documentation: [`darc-el-backend/README.md`](darc-el-backend/README.md)
- UI service documentation: [`darc-el-ui/README.md`](darc-el-ui/README.md)

## Current Functional Focus

- Property Analysis: few-shot (`prompted`) and RAG (`retrieval`) extraction of
  Overpotential, Activation Energy, Stability and Economic Viability, with evidence quotes,
  a Benchmark against the Ground Truth and a one-command pipeline (API + CLI)
- PDF-to-Markdown extraction with pypdf, OCR or OCR with figures (Markdown Renditions)
- UI pages for home, monitor, document management, analysis (every Run Scope: Ground Truth
  Documents, Whole Corpus or Selected Documents), Prompt Sets and models
- Document upload parsing, chunking, Neo4j ingestion, and document deletion workflows
- OCR for PDFs and images through OvisOCR3 (plain text, Markdown, structured/layout JSON, key-value JSON)
- LLM provider routing via the shared model registry
- Runtime observability through health and status endpoints exposed to the UI

## System Architecture

DARC-EL runs as a compose-managed multi-service stack. The backend orchestrates document upload and ingestion, OCR transcription, document management operations, and LLM/embedding provider routing through a shared registry configured in `config/llm_models.yaml`, while the Django UI consumes backend APIs for monitoring, document management and analysis workflows.

The diagram below shows the deployment topology and service boundaries.

```mermaid
flowchart TD
    User[User Browser or Client]

    subgraph Stack[Docker Compose Stack]
        UI[darc-el-ui\nDjango UI]
        API[darc-el-backend\nFastAPI Backend]
        KG[neo4j-kg\nNeo4j Graph]
        LLAMA[llama-cpp-backend\nContainer: darc-el-llama-cpp-llm\nMinistral chat\nGPU profile]
        EMB[embed-backend\nContainer: darc-el-embed-llm\nnomic-embed-text-v1.5\nCPU]
        OCR[darc-el-ocr-backend\nContainer: darc-el-ocr-llm\nOvisOCR3 0.8B\nOCR profile]
        OLL[ollama-backend\nContainer: darc-el-ollama-llm\nLegacy fallback\nollama profile]
    end

    OR[OpenRouter Cloud]

    User --> UI
    User --> API
    UI -->|BACKEND_BASE_URL| API
    API -->|bolt://darc-el-neo4j-kg:7687| KG
    API -->|llama.cpp chat calls| LLAMA
    API -->|embedding calls| EMB
    API -.->|legacy fallback| OLL
    API -->|POST /ocr| OCR
    API -->|openrouter provider calls| OR
```

The runtime flow below summarizes how backend services process requests, route LLM calls, and persist graph data.

```mermaid
flowchart TD
	UIReq[Django UI Request] --> API[FastAPI Backend]
	ClientReq[Direct Client Request] --> API

	API --> DOC[CorpusService]
	API --> LLM[OpenAIClientService\nShared model registry]
	API --> STATUS[Health/Status Handlers]

	DOC -->|POST /upload parse + chunk| DOC
	DOC -->|GET /documents| NEO[(Neo4j Graph)]
    DOC -->|DELETE /documents/:file_name\ndelete all matching file_name| NEO
	DOC -->|ingest records| NEO

	API -->|POST /ocr| OCRS[OcrService]
	OCRS -->|rasterise PDF, cap image tokens| OCRP[OvisOCR3 Provider\nllama.cpp multimodal]

	LLM --> LLMP[llama.cpp Provider\nchat + embeddings]
	LLM -.-> OLLP[Ollama Provider\nlegacy fallback]
	LLM --> ORP[OpenRouter Provider]

	STATUS --> CFG[GET /health, /upload/status, /llm/status, /services/health]
```

The backend is organised by domain concept (corpus, text extraction, indexing, analysis, …) rather than by technical layer: each package holds its own routes, logic and storage code.
There is one package, or slice, per concept: Corpus, Text Extraction, Indexing, Analysis,
Ground Truth, Benchmark, Corpus Analysis, Pipeline and Service Health. Each slice holds its routes, its
Background Operation, its models and its storage, with both the Neo4j and the in-memory
implementation. Below the slices sit `infra`, technical code that names no domain concept,
and `vocabulary`, the shared enums. The Workspace builds and wires the slices for the server
and both CLIs. A test enforces the import rules. See
[`darc-el-backend/README.md`](darc-el-backend/README.md#layout).

Backend API endpoint details and upload internals are maintained in `darc-el-backend/README.md`.
UI runtime and integration behavior are maintained in `darc-el-ui/README.md`.

## Property Analysis

For each paper and Property, the result is a **Property Finding**: whether the paper
reports the Property, which values (with unit, material and conditions), and for each
value an evidence quote and page from the paper. Quotes are checked against the text, so
invented numbers show up as `verified: false`.

```mermaid
flowchart LR
    PDF[PDFs
data/] -->|pypdf, OCR or OCR with figures| MD[Markdown Renditions
extracted/pypdf, extracted/ocr/plain,
extracted/ocr/figures]
    MD -->|page by page
few-shot prompt| P[prompted]
    MD -->|chunk + embed
Neo4j| CH[Rendition Chunks]
    CH -->|top-8 chunks per Property
same prompt| R[retrieval]
    P --> F[(Property Findings
Neo4j + CSV)]
    R --> F
    F --> B[Benchmark
vs. Ground Truth
Neo4j]
```

- **Two methods, same prompts.** Each Property has one Prompt Set: instructions,
  few-shot examples and search queries, written as YAML and kept in Neo4j as a history
  of numbered versions (see [Prompt Sets](#prompt-sets-backup-and-moving)). `prompted`
  sends every page of a paper to the chat model; `retrieval` sends only the 8 chunks most
  similar to the Property's queries.
- **2 x 2 Benchmark.** Each method runs on the pypdf and the OCR Markdown Rendition. A third Rendition, OCR with
  figures (the OCR text plus the values printed in figures), can be compared with them.
  The Benchmark reports, per run and Property: precision/recall of "reported", the share
  of found values within ±5 % of the Ground Truth (and of Ground Truth values found), and
  the share of quotes that are not in the paper. See
  [Benchmark metrics](darc-el-backend/README.md#benchmark-metrics) for the formulas and how to read them.
- **Everything is reused.** Markdown, chunks and Findings are kept and reused, so a run
  continues after an interruption, and changing one prompt only recomputes that
  Property.
- **Models run on premises.** Ministral 3B (chat, llama.cpp), nomic-embed-text-v1.5
  (embeddings) and OvisOCR3 (OCR); the chat model is a run parameter.

Quick start, with the stack running (`docker compose --profile llamacpp up -d`, plus the
`ocr` profile when PDFs still need OCR; the backend must have started once, because it writes
the settings files of the llama.cpp containers):

```bash
cd darc-el-backend
uv run python src/analyze_cli.py pipeline --renditions ocr,pypdf \
  --ocr-base-url http://127.0.0.1:8200 --llm-base-url http://127.0.0.1:1235 \
  --embed-base-url http://127.0.0.1:8201
```

or `POST http://localhost:8000/pipeline` and poll `GET /pipeline/status`. Prompt tailoring,
all commands and endpoints, the Prompt Set format and the metrics are described in
[`darc-el-backend/README.md`](darc-el-backend/README.md#property-analysis).

### Prompt Sets: backup and moving

Prompt Sets live in Neo4j. Every save, upload or restore on the UI's Prompts page (or the
`/prompt-sets` endpoints) adds a new, numbered version, and the latest version is the one
runs use unless they are started with an older one. `config/prompts/prompt-sets.zip` only seeds a fresh database: on first use, every
Property without a version gets its whole history from it. **Replacing that file does not change
a running install.** Import it instead.

- **Back up** the whole prompt history with the zip download (`GET /prompt-sets/download.zip`,
  or the Prompts page): every version of every Property, with its number, date and note.
- **Move or restore** it by uploading that zip to the other install
  (`POST /prompt-sets/upload.zip`, or the Prompts page). Versions missing there are added with
  their number, date and note, and those already stored are skipped, so uploading the same zip
  twice changes nothing. The highest number of each Property is live afterwards. The zip is
  refused as a whole, with nothing written and every problem listed, if it is not valid, if a
  version is stored there with a different text, or if a number would be missing in between. A
  fresh install seeds its own versions on first use, which includes opening the Prompts or the Analysis page, and
  these can conflict with the zip. To start with another history, run `make prompts-import` before
  that, or replace `config/prompts/prompt-sets.zip` before the first start.
- **From the command line**, with only Neo4j running: `make prompts-export` writes the zip to
  `config/prompts/prompt-sets.zip`, and `make prompts-import` imports that file.
  `PROMPTS_ZIP=path` picks another file (`.\make.ps1 prompts-export -PromptsZip path`); a
  relative path starts at the repository root. An export does not replace a file holding
  versions that the database lacks or has with a different text, for example after a
  `git pull`: it names them and changes nothing. Import that file first, export to another
  path, or see [`--force`](darc-el-backend/README.md#prompt-sets).
- **One version of one Property** moves as YAML: `GET /prompt-sets/{property}/download` and
  `POST /prompt-sets/{property}/upload`, which stores the text as the next version. Zips from
  before the history zip hold only such files: upload those one by one.

## 1. Configure Environment Variables

Copy `.env.example` to `.env` and set the runtime values for the UI and backend services:

NEO4J_USER=neo4j
NEO4J_PASS=your_neo4j_password
NEO4J_URI=bolt://darc-el-neo4j-kg:7687
PDF_ZLIB_MAX_OUTPUT_LENGTH=200000000
PDF_STREAM_PARSING_MAX_TOKENS=2000000

Optional provider keys:

OPENROUTER_API_KEY=
ANTHROPIC_API_KEY=
OPENAI_API_KEY=

Then fill in the secrets that are still empty, the UI's `DJANGO_SECRET_KEY` and the Langfuse ones:

```bash
make env   # .\make.ps1 env on Windows
```

It never changes a value that is already set. Compose refuses to start any service without these secrets, so run it once
per checkout, and again when an update adds one.

The UI runs without debug mode. `DJANGO_DEBUG=true` in `.env` turns it on for local runs **and** for the container, whose
port is open to the network, and debug pages show system details: see
[`darc-el-ui/README.md`](darc-el-ui/README.md#ui-environment-variables).

The UI container uses `BACKEND_BASE_URL=http://darc-el-backend:8000` by default in `compose.yml`.
The Model Registry (Providers, their models and the default chat, embedding and OCR
models) is `config/llm_models.yaml`, edited on the UI's Models page; keys entered there are
kept in `config/llm_secrets.yaml`, which is gitignored. A cloud Provider without its key is
shown as *not configured* and never called. The
default embedding model is `nomic-ai/nomic-embed-text-v1.5-GGUF:Q8_0`, served by
the CPU-only `darc-el-embed-backend` container on port 8201.

## 2. Build with Docker Compose

From the project root, build the services:

```bash
docker compose build
```

For service-specific build commands, see the backend and UI README files.

## 3. Run the Stack

Start the full stack:

```bash
docker compose up
```

If you want to rebuild before starting:

```bash
docker compose up --build
```

The three llama.cpp containers (chat, OCR, embeddings) start without a model and read their models
and options from `config/llama/`. The backend writes those files from the Model Registry when it
starts and when the registry is saved, so **it must start once before a llama.cpp container works**. Until then the containers
restart, and they come up by themselves once the files exist. See
[`dockerimage/llama-cpp/README.md`](dockerimage/llama-cpp/README.md#models-and-settings-files).

After an update, run `docker compose up -d --build darc-el-backend darc-el-ui` first, then your usual
command. `config/` is read from the checkout but the code is in the images. An older backend image can
refuse the new registry, and then no llama.cpp container gets its settings file. An older UI image can
drop settings it doesn't know when the Models page is saved.

To start up everything with Llama.cpp:

```bash
docker compose --profile llamacpp up -d
```

To start the OCR service (OvisOCR3, separate profile so it does not compete with
the Ministral container for VRAM):

```bash
docker compose --profile ocr up -d darc-el-ocr-backend
# or: make ocr-up
```

The first start downloads roughly 750 MB of weights into the `darc-el-ocr-models`
volume, so allow up to a few minutes before the first page is read. `GET /health` on port 8200
already answers while the model loads; `GET /models` there shows its `status`.
The backend does not depend on this profile; `POST /ocr` returns an actionable
error until the container is running.

The default embedding provider is the CPU llama.cpp server
`darc-el-embed-backend` (nomic-embed-text-v1.5, ~146 MB). It starts with the
default stack and shares the `darc-el-llamacpp-models` volume. Ollama is kept
only as a legacy fallback behind its own profile:

```bash
docker compose --profile ollama up -d darc-el-ollama-backend
# or: make ollama-up
```

### Strata chat server

[Strata](https://github.com/Niko1221/Strata) serves a local chat model from a prebuilt image
(profile `strata`, port 1236). It **replaces** the `llamacpp` profile: it sizes its context to fill the
card, so never run it next to `darc-el-llama-cpp-backend` (or OCR) on an 8 GB GPU.

```bash
# once: set STRATA_API_KEY in .env, e.g. to the output of
openssl rand -hex 24
docker compose --profile strata up -d darc-el-strata-backend
# or: make strata-up
```

The first start downloads and tunes several GB into the `darc-el-strata-data` volume; the
container reports `healthy` once the model is loaded. Strata picks the model for the card
unless `STRATA_FAMILY` / `STRATA_MODEL` are set. The registry has a `strata` provider but no
model: after the first start, read the model id from `GET http://localhost:1236/v1/models`
(with `Authorization: Bearer $STRATA_API_KEY`) and register it on the UI's Models page. On
Windows it needs Docker Desktop with the WSL 2 backend and NVIDIA GPU support.

### Tracing with Langfuse

Chat and OCR calls can be traced in a self-hosted Langfuse (profile `langfuse`). Each Analysis Run's Traces, one per
Document and Property, form a Session; so do each Text Extraction's, one per Document; each Prompt Trial is its own Trace. Embeddings are not traced.
An Analysis Run's or Prompt Trial's calls are named after the Property; their metadata holds the page (Prompted Method),
the attempt and, in `sent_parameters`, the Model Parameters that were really sent (Langfuse itself shows OpenAI's default
for one that wasn't). An answer that couldn't be used is followed by an `unusable-answer` event with the reason.

With the Retrieval Method, a `retrieval` step comes before the call: the Property's queries, and the Chunks sent to the
model, best first, each with rank, page, `score` and text. `score` is the vector score; with Keyword Search the order
comes from the fused ranking, so a lower score can rank higher. The Trace's tags name the Chunk Version
(`chunks:<name>`), the number of Chunks (`top_k:<n>`) and Keyword Search (`keywords:on` or `keywords:off`), so charts can
compare them. Its metadata has them too, with the Chunk Version's values (`chunk_settings`) and the embedding model; there
`retrieval_top_k` is the number of Chunks and `top_k` the chat model's sampling parameter. Rename a Chunk Version when you
change its values in `config/chunking.yaml`: under the same name its tag stays the same, and charts mix the runs from
before and after the change.

Each call is linked to the Prompt Set Version it used, so Langfuse can show speed and tokens per version. For that, a run
or trial first copies the missing versions to Langfuse, as one chat prompt per Property (`overpotential`) with the same
version numbers. The Prompt Sets themselves stay in Neo4j: saving one doesn't touch Langfuse, and a change made to a
prompt in Langfuse has no effect on a run. Langfuse numbers the versions itself, from 1. When a Property's history here
starts later, as in the shipped `config/prompts/prompt-sets.zip` (at 2), the missing numbers are filled with versions
marked as placeholders. Calls stay unlinked, with a warning in the backend's log, when the numbers or texts don't match:
after the database was reset, after a version was deleted in Langfuse, when more than 20 placeholders would be needed, or
when a version was imported here after its placeholder was made. They are also unlinked, with one warning per run, when
Langfuse doesn't answer or needs more than about 10 seconds; the next run carries on with the copying.

Every Benchmark (Analysis page, CLI and pipeline) also sends its results to Langfuse, as scores on the Trace of each
Property Finding, so charts can compare versions and settings by quality:

| Score | Meaning |
| --- | --- |
| `reported_correct` | Whether the Finding is Reported, or not, as in the Ground Truth |
| `value_precision` | Share of the found values (those with a normalized value) that match the Ground Truth |
| `value_recall` | Share of the Ground Truth values that were found |
| `evidence_verified` | Whether every evidence quote was found in the text |
| `retrieval_value_recall` | Retrieval Method, Overpotential and Stability: share of the Ground Truth values that were in the text shown to the model |

`retrieval_value_recall` tells whether a missed value was missed by retrieval or by the model: with 1 there and 0 in
`value_recall`, the model was shown every value and found none. It looks for the exact number with its unit next to it, in
any unit ("0.31 V" for 310 mV). A value in a table that has the unit only in the header therefore counts as not shown,
and so does a slightly different number that `value_recall` still accepts. So does a performance loss that the paper
writes as what is left ("91.3 % retention" for a loss of 8.7 %) or only in words ("no decay" for 0 %). `value_recall` is
therefore often the higher one.
Findings of the Prompted Method, which is shown every page, and those stored before the shown text was kept don't get
this score; a run that asks again (either "Ask again" choice under Stored Findings) makes new ones.

A score that can't be calculated is not sent: for a Property that wasn't assessed for the Document only
`evidence_verified` is, and a Finding without quotes doesn't get that one. Failed and untraced Findings, those from when
one Trace held every Property of a Document, and the few-shot Documents that the Benchmark leaves out get no scores. A
later Benchmark replaces the scores of an earlier one; a score that can't be calculated any more, after a change of the
Ground Truth, keeps its old value. The Benchmark waits until Langfuse has the scores, but at most 3 seconds for an
answer and about 10 in all; when scores are missing for that or another reason, the backend logs one warning, and
repeating the Benchmark can send the rest. The Benchmark's own report never depends on Langfuse, and stays the reference.

To compare by score, as in Langfuse 4.107:

- **Chart.** Under Dashboards > Widgets, create a widget of type Bar with From `Scores numeric`, Where
  `scoreName:value_recall traceTags:overpotential traceTags:retrieval` and Aggregate `Avg` of `Value`. Always keep one
  Property in the filter: `v2` of Overpotential and `v2` of Stability are different prompts. `Scores boolean` has
  `reported_correct` and `evidence_verified`.
  - To compare Prompt Set Versions, group by `Version` and filter to one configuration, or a bar averages all of them:
    add `traceTags:"chunks:structure-1200-context" traceTags:"keywords:off" traceTags:"top_k:8"` and the model's tag.
  - To compare Chunk Versions, Keyword Search or the number of Chunks, group by `Trace Tags` and filter to one Prompt Set
    Version with `version:v2`. Each bar is one whole list of tags, which Langfuse sorts by name; the labels are cut off,
    and the type Table shows more of them.
  - Rendition, Model Parameters and embedding model are not in the tags, and Langfuse can't filter scores by them or by Session. Runs that
    differ in them share a bar, and so do a Finding and the one that replaced it with "Ask again and replace the old answers", whose older scores stay.
    Only the chart's period can keep them apart; otherwise use the Benchmark.
- **Prompt Set Versions.** The Metrics page of a prompt (Prompts > `overpotential` > Metrics) shows median latency, tokens and
  the scores per version. Its speed and tokens include Prompt Trials, which have no scores.
- **Values the model was shown but missed.** On the Tracing page, add `scores.value_recall:0 scores.retrieval_value_recall:1`
  to the search bar, next to `isRootObservation:true`, which shows one row per Trace. That finds the Findings that missed
  every value; `scores.value_recall:<1` also finds those that missed some. The page starts with the past day only.

```bash
make env           # once per checkout: fills in the missing secrets and keys in .env
make langfuse-up   # starts Langfuse
```

Then open `http://localhost:3000` and sign in with `LANGFUSE_INIT_USER_EMAIL` and
`LANGFUSE_INIT_USER_PASSWORD` from `.env`. `make env` is needed even if you never start
Langfuse: compose refuses to run without its secrets. Tracing is on only when `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL` are all set (compose sets the base URL for the
backend container); empty the two keys in `.env` to turn it off (`make env` then leaves them
empty), and copy the values of `LANGFUSE_INIT_PROJECT_PUBLIC_KEY` and
`LANGFUSE_INIT_PROJECT_SECRET_KEY` into them to turn it on again. With the keys set but Langfuse not
running, the backend works as usual and traces are dropped. It logs a warning at its start, one for each Benchmark, one for each
run or Prompt Trial whose prompts can't be linked, and a "Failed to export spans batch" for every batch of lost traces.
Started together with Langfuse, it can log the first one too, because Langfuse takes longer to start: later traces
still arrive. The stack is heavy
(upstream recommends 16 GiB RAM) and meant for local development only.
`make langfuse-down` stops it and keeps its data volumes.
`make langfuse-upgrade` pulls the newest web and worker images for `LANGFUSE_IMAGE_TAG` (default `4`) and restarts both
on them in the background, also keeping the data.

The Analysis page links each traced Analysis Run to its Langfuse Session and each Property
Finding to the Trace that produced it (a reused Finding to its original Trace). A Prompt Trial's
result links to its Trace, on the Prompt Set page and in the CLI. The backend
builds the links from two variables, and shows none unless both are set: `LANGFUSE_UI_URL`, a
Langfuse URL a browser can open (compose defaults it to `http://localhost:3000`; outside compose
it falls back to `LANGFUSE_BASE_URL`), and `LANGFUSE_PROJECT_ID` (compose sets it from
`LANGFUSE_INIT_PROJECT_ID`). `make env` doesn't set `LANGFUSE_PROJECT_ID`, so for a link in the CLI, add it to `.env` with
the value of `LANGFUSE_INIT_PROJECT_ID`. A run that was traced stays linkable after tracing is turned off.
The UI's own `LANGFUSE_UI_URL` is only for the Monitor page.
See [the backend README](darc-el-backend/README.md#langfuse-links) for details.

## 4. Verify Output

After starting the stack, verify UI and service functionality:

1. Open the UI at `http://localhost:8081` and confirm pages load for home, monitor, document, analysis, prompt and model views.
2. Confirm backend health at `http://localhost:8000/health`.
3. Upload one or more PDFs named after their DOI from the document page and check the per-file outcomes.
4. Confirm the Documents via `GET /documents`, start Text Extraction and Indexing from the document page, and test deletion.
5. Optionally validate upload progress via `GET /upload/status` and model status via `GET /llm/status`.

## Access the Services

- DARC-EL API (FastApi): http://localhost:8000
- DARC-EL UI (Django): http://localhost:8081
- Neo4j Browser: http://localhost:7474
- Neo4j Bolt: bolt://localhost:7687
- Embedding API (nomic-embed-text-v1.5, CPU): http://127.0.0.1:8201
- Ollama API (legacy fallback, `ollama` profile): http://localhost:6543
- OCR API (OvisOCR3, `ocr` profile): http://127.0.0.1:8200
- Chat API (Ministral, `llamacpp` profile): http://127.0.0.1:1235
- Strata chat API (`strata` profile): http://localhost:1236
- Langfuse UI (tracing, `langfuse` profile): http://localhost:3000

The three llama.cpp APIs (embedding, OCR, chat) can be reached from this computer only: see
[Who can call a router](dockerimage/llama-cpp/README.md#who-can-call-a-router).

For backend endpoints, LLM client configuration and upload behavior, see [`darc-el-backend/README.md`](darc-el-backend/README.md). Its [Checks and tests](darc-el-backend/README.md#checks-and-tests) section covers `make check`, the test suites, the throwaway Neo4j and the test stack.

For UI local runtime and integration settings, see [`darc-el-ui/README.md`](darc-el-ui/README.md).

## Notes

- Keep `.env` private. Do not commit real API keys.
- Dependencies are installed from each service's `pyproject.toml` during image build.
