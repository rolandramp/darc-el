# DARC-EL UI

Django-based UI for the DARC-EL backend.

## Scope

This README documents UI-specific setup and operations.
For project-wide architecture and full-stack orchestration, see [`../README.md`](../README.md).

## Run locally

From the `darc-el-ui` folder:

```bash
python manage.py migrate
python manage.py runserver 0.0.0.0:8081
```

Set `BACKEND_BASE_URL` to point to the FastAPI backend (default `http://localhost:8000`).

## Run with Docker Compose

From the repository root:

```bash
docker compose build darc-el-ui
docker compose up darc-el-ui
```

To rebuild and recreate only the UI service:

```bash
docker compose up -d --build --force-recreate darc-el-ui
```

## UI Environment Variables

- `BACKEND_BASE_URL`: Base URL for the backend API consumed by the UI.
- `DJANGO_DEBUG`: Enables debug mode when set to `true` (default in compose).
- `DJANGO_ALLOWED_HOSTS`: Comma-separated allowed hosts (defaults to `*` in local settings).
- `BACKEND_HEALTH_URL`, `NEO4J_HEALTH_URL`, `EMBED_HEALTH_URL`, `LLM_HEALTH_URL`, `OCR_HEALTH_URL`, `OLLAMA_HEALTH_URL`: Endpoints the Monitor page probes. They default to the host ports compose publishes (`localhost:8000`, `7474`, `8201`, `1235`, `8200`, `6543`); `docker-compose.yml` sets them to the service names for the UI container.

## Service Access

- UI URL: `http://localhost:8081`
- Backend URL expected by default: `http://localhost:8000`

## Pages and Navigation

- Monitor page: `/monitor` (health of every compose service, probed directly by the UI, plus the Provider Status of the Model Registry)
- Models page: `/models` (add, edit and remove Providers, store their API keys, register models from what each endpoint lists or by name, and choose the default chat, embedding and OCR models; saved by the backend and live at once)
- Document page: `/document`
- Analysis page: `/analysis` (Property Analysis), with one page per run at `/analysis/runs/<id>/`

The UI includes a top menu with `Monitor`, `Document`, `Analysis`, `Corpus`, `Prompts` and `Models` items.
The document page shows the corpus from `GET /documents`: one row per Document (a PDF in the
backend's data folder named after its DOI), whether it is in the Ground Truth, and per Rendition
(pypdf, OCR) the Text Extraction state (exists, missing, failed) and the Indexing state (indexed,
not indexed, failed, stale). An existing Rendition opens as Markdown at
`/document/rendition/<rendition>/<doi>/`.
From the page the user uploads PDFs (`POST /upload`, with an optional DOI and extract-after-upload
checkboxes), starts Text Extraction (`POST /extract/batch`) or Indexing (`POST /renditions/index`)
for one Document or for every Document that needs it, and deletes Documents
(`DELETE /documents/{doi}`). Re-extracting, re-indexing and deleting ask for confirmation.
Its Ground Truth card shows whether the Ground Truth workbook is there (`GET /ground-truth`), when
it and the previous version were uploaded, how many papers and material rows it holds and which
Properties it covers. It uploads or replaces the workbook (`PUT /ground-truth`), downloads it
(`/document/ground-truth.xlsx`), restores the previous version (`POST /ground-truth/restore`) and
deletes it (`DELETE /ground-truth`); restore and delete ask for confirmation.
Actions are disabled while a job runs (the page then reloads every 5 s) and when the OCR server,
embedding server or Neo4j they need is not up.

## Analysis Page

The analysis page is the UI for Property Analysis (see
[`../darc-el-backend/README.md`](../darc-el-backend/README.md#property-analysis)):

- **Pipeline:** start the full pipeline (`POST /pipeline`) with a choice of methods,
  Renditions, Properties, DOIs, chat model and overwrite options; follow its stage and
  progress (`GET /pipeline/status`; the page reloads every 5 s while work runs); cancel
  it; see the Benchmark of the last pipeline.
- **Analysis Runs:** every stored run (`GET /analysis/runs`) with its state and counts,
  a Findings CSV download, and a page per run that lists each Property Finding with its
  values, material, conditions, evidence quote, page and whether the quote was verified,
  filterable by Property. The selected runs, or the run on its own page, can be deleted
  (`DELETE /analysis/runs/{id}`, after a confirmation); Findings no other run includes go
  with them.
- **Benchmark:** score the selected runs, or the newest completed run per method ×
  Rendition × model when none is selected (`POST /benchmark`), with the metrics and
  per-Document CSV downloads.

CSV downloads go through the UI (`/analysis/runs/<id>/findings.csv`,
`/analysis/benchmark.csv?runs=a,b[&format=documents]`), because the browser cannot reach
the backend's compose host name.

## Tests

```bash
python manage.py test webapp
```

The tests replace the backend with a fake, so no backend needs to run.
