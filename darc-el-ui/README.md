# DARC-EL UI

Django-based UI for the DARC-EL backend.

## Scope

This README documents UI-specific setup and operations.
For project-wide architecture and full-stack orchestration, see [`../README.md`](../README.md).

## Run locally

From the `darc-el-ui` folder:

```bash
uv run python manage.py migrate
uv run python manage.py runserver 0.0.0.0:8081
```

`runserver` is for local work only: the container runs Gunicorn, which does not run on Windows.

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

The container serves the UI with [Gunicorn](https://gunicorn.org) (the command is in the [`Dockerfile`](Dockerfile)): 2
workers with 32 threads each, access and error log on the console (`make ui-logs`). A request that waits on the backend,
such as a prompt trial of up to 10 minutes, holds one thread and is not cut off, and other pages load meanwhile.
[WhiteNoise](https://whitenoise.readthedocs.io) serves the CSS and images from the app folders, without `collectstatic`. It
also does so under `runserver` with debug off, where an edited file shows without a restart.

With debug off, an unknown address and a crash show the UI's own pages (`webapp/templates/404.html` and `500.html`),
without system details. A crash is written to the console with its traceback, with debug on and off: `make ui-logs`
shows it for the container.

A form that arrives without a valid CSRF cookie or token gets an own page too (`403_csrf.html`), with debug on and off. A
malformed request, such as one with a bad Host header or a broken upload, gets Django's plain 400 page when debug is
off. The log gives the reason for both, with debug off in one line without a traceback.

## UI Environment Variables

- `BACKEND_BASE_URL`: Base URL for the backend API consumed by the UI, Service Health included.
- `DJANGO_DEBUG`: Enables debug mode when set to `true`; off by default, in the container and in a local run. To turn it
  on, put `DJANGO_DEBUG=true` in the root `.env`, then restart a local run or recreate the container
  (`docker compose up -d --no-deps darc-el-ui`; the backend reads `.env` too, so without `--no-deps` compose recreates it
  as well, which ends the work running there). **That line acts on local runs and on the container**, whose port 8081 is open to the
  network, and debug pages show system details (source code, paths, settings) to anyone who opens them. To turn debug on for
  one local run only, set the variable in that shell instead.
- `DJANGO_SECRET_KEY`: The key Django signs with. `make env` (from the repository root) writes one to the root `.env`, and
  compose refuses to start without it. Anywhere else a missing or empty key means a random one per start.
- `DJANGO_ALLOWED_HOSTS`: Comma-separated allowed hosts (defaults to `*` in local settings).
- The Monitor page shows the backend's `GET /services/health`; the `*_HEALTH_URL` variables it probes are set on the backend, not the UI.

## Service Access

- UI URL: `http://localhost:8081`
- Backend URL expected by default: `http://localhost:8000`

## Pages and Navigation

- Entry page: `/` (what the project assesses, a short manual from a PDF to a result, how to read the results, why a button is disabled, and what the other pages are for; the page itself asks the backend for nothing and loads its "At a glance" card from `/numbers/`: Documents and Ground Truth Documents from `GET /documents`, Completed Analysis Runs from `GET /analysis/runs`, as of page load. If one of the two requests fails, its numbers show "unavailable" with the reason and the others are still shown)
- Monitor page: `/monitor` (health of every compose service, from the backend, plus the Provider Status of the Model Registry; the page opens at once and loads the two cards from `/monitor/services/` and `/monitor/models/`)
- Models page: `/models` (add, edit and remove Providers, store their API keys, register models from what each endpoint lists or by name, edit each model's role and Model Parameters (a chat model's `temperature`, `top_p` and `reasoning_effort` can be "not sent", saved as `null`), and choose the default chat, embedding and OCR models; saved by the backend and live at once, with a warning when a llama.cpp router could not check its new settings)
- Prompts page: `/prompts` (the Prompt Sets, with one page per Property at `/prompts/<property>/` to edit, restore, download, upload (YAML, with an optional note) and try them; the whole prompt history as a zip, downloaded and uploaded here: after an upload a table shows per Property the versions added, how many were skipped and the latest, and a refused zip lists every problem)
- Documents page: `/document`, with one page per Document at `/document/view/<doi>/` (its PDF beside its Ground Truth or one of its Renditions)
- Analysis page: `/analysis` (Property Analysis), with one page per run at `/analysis/runs/<id>/`

The UI includes a top menu with `Monitor`, `Document`, `Analysis`, `Prompts` and `Models` items.
The document page shows the Corpus from `GET /documents`: one row per Document (a PDF in the
backend's data folder named after its DOI), whether it is in the Ground Truth, and per Rendition
(pypdf, OCR, OCR with figures) the Text Extraction state (exists, missing, failed) and the Indexing state (indexed,
not indexed, failed, stale). An existing Rendition opens as Markdown at
`/document/rendition/<rendition>/<doi>/`.
From the page the user uploads PDFs (`POST /upload`, with an optional DOI and an extract-after-upload
checkbox per Rendition, only pypdf ticked at first), starts Text Extraction (`POST /extract/batch`) or Indexing (`POST /renditions/index`)
for one Document or for every Document that needs it, and deletes Documents
(`DELETE /documents/{doi}`). Its **Model parameters** section (OCR `temperature`, `max_tokens`,
`request_timeout`) is prefilled from the default OCR model (`GET /llm/registry`); only the values
changed from the prefill are sent with a Text Extraction of OCR or OCR with figures. They belong to the "Extract OCR"
form; a little JavaScript copies them into the other Extract forms of these two. Without JavaScript those forms use the
registry values, as a Text Extraction started by an upload always does.
**Read figures** (`POST /extract/figures`, for one Document or all that need it, with Cancel) makes the OCR with
figures Rendition from the OCR one, which it never changes. A Document with OCR needs it when its OCR with figures is
missing, has images that failed or is **from an earlier OCR** (a badge: a repeated OCR has since given another text). The OCR with figures
cell shows how many values it holds. When such a Rendition exists already, the confirmation says that its own Chunk sets
are Stale afterwards. Re-extracting, re-indexing and deleting ask for confirmation.
A **Chunk version** select (`GET /chunk-versions`, kept in `?chunking=`) picks the version that
Indexing uses; the Indexing states, the counts and "Index … that need it" are about that version.
Each Rendition also lists every Chunk set it has, with its state and Chunk count.
Its Ground Truth card imports a file, `.xlsx` or `.csv` (`POST /ground-truth/import`), and says how many
Documents were added, skipped and replaced. A Document stored with other values stays as it is, and a
warning names it with the file and date of the stored values, unless **Replace conflicting Documents** is
ticked. The card lists every Document with Ground Truth, also those without a PDF, with its number of
materials, its Properties, file and import date (`GET /ground-truth`), in pages of 25 rows. **Delete** removes one
Document's Ground Truth (`DELETE /ground-truth/{doi}`) and **Delete all** all of it
(`DELETE /ground-truth`); both ask for confirmation. A Document without a PDF has a **no PDF** badge, unless the
Documents could not be loaded. **Download CSV** and **Download .xlsx**
(`GET /ground-truth/file?format=csv|xlsx`, shown once something is stored) give the whole Ground Truth as a
file that can be imported again. Columns the backend does not store, such as Tafel slope and Comment, are
not in it.
It also counts, per Rendition, the Documents extracted and indexed, and lists the Documents
not ready (failed Text Extraction, failed Indexing or Stale Chunks), each with Delete.
A Document whose PDF has only one page (`possibly_incomplete`) has a **possibly incomplete** badge; the page
counts them and `?show=incomplete` lists only those.
Both tables, the Documents and the Documents not ready, are shown in pages of 25 rows (or 10, 50 or all) and have a
**Columns** menu each; every column shows at first, and the DOI, the Delete button and, for the Documents not ready, the
Rendition always do. The browser remembers the columns and page size, and the tab its page; another `?show=` starts the
Documents at page 1. The counts and the buttons for all Documents cover every Document, whatever the tables show. Unlike
on the Analysis page, the menus do not say which hidden columns differ, since nearly all would. Without JavaScript every
row and column is shown.
In all three tables a DOI opens the [page of that Document](#pdf-beside-the-ground-truth) in a new tab.
Actions are disabled while a Background Operation runs (the page then reloads every 5 s) and when the OCR server,
embedding server or Neo4j they need is not up.

## PDF beside the Ground Truth

`/document/view/<doi>/` shows a Document's PDF, in the browser's own viewer, beside the Ground Truth stored for it, to
check one against the other. It is read only: correct a wrong value in the file and import that again with **Replace
conflicting Documents**. `?page=N` opens the PDF at page N of the file, which need not be the page number printed on it;
anything but a positive whole number is ignored. A Rendition's text starts at its `## Page N` heading too, the first
time it is shown, or at the top when it has none. **Open PDF alone** opens only the PDF. The page uses the whole
window: the values take only the width they need, at most 40%, and the PDF gets the rest. In Chrome and Edge the PDF
opens without its thumbnails and as wide as its frame; the viewer's own buttons change both. On a narrow window the
values are below the PDF.

The buttons above the values switch the panel between the **Ground Truth**, with which the page always opens, and the raw
text of one Markdown Rendition: **pypdf**, **OCR** or **OCR with figures**. A text shows as Text Extraction stored it,
frontmatter included; its formulas stay LaTeX and its tables HTML. Only a NUL character, which a browser would drop,
shows as "␀": the PDF's text layer gave a NUL there, sometimes for a lost sign such as a minus. The text takes the full
40% and scrolls in its own box, on a narrow window too, while the PDF stays in view and is not loaded again. A text is
loaded when it is first picked, and keeps its place when you switch away and back. The panel says when the Document
lacks a Rendition; after an error, pick the Rendition again to try again. The choice is not in the address. Without
JavaScript there are no buttons.

The values are one row per material, in stored order, under the import file's name and date and the number of materials.
**not assessed** in a column heading means that nobody looked for that Property in this Document, and its cells are
empty; `-` means that the Document does not report the value. An entry that is **not a number** shows its original
text, and a material without a name shows "(no name)".

The page itself asks the backend for nothing. It loads its parts by themselves, and each says what is missing without stopping the others:

- `/document/pdf/<doi>` passes the PDF on from `GET /documents/{doi}/pdf`, since the browser cannot reach the backend's
  compose host name. Only the UI's own pages may frame it. An error is plain text with the backend's status code, or 502
  when the backend cannot be reached.
- `/document/ground-truth/values/<doi>` gives the values from `GET /ground-truth/{doi}`, loaded with JavaScript.
- `/document/text/<rendition>/<doi>` gives one text from `GET /documents/{doi}/renditions/{rendition}`, escaped and
  with each NUL as "␀", loaded with JavaScript. `<rendition>` is `pypdf`, `ocr` or `ocr_figures`; any other is a 404.

## Analysis Page

The analysis page is the UI for Property Analysis (see
[`../darc-el-backend/README.md`](../darc-el-backend/README.md#property-analysis)):

There is one page for every Run Scope; there is no separate Corpus page.

- **Pipeline:** start the full pipeline (`POST /pipeline`) for a Run Scope: **Ground Truth
  Documents** (the default, scope `ground_truth`), **Whole Corpus** (`corpus`) or **Selected
  Documents** (`custom`, the ticked DOIs are sent). Choose methods, Renditions (OCR, OCR with figures, pypdf; only OCR is ticked at first), Properties,
  chat model, Chunk version and keyword search (both shown and sent only with the Retrieval Method; keyword search is off by default), whether to extract and index again, and whether to benchmark at the end. Under
  **Stored Findings** choose one of three:
  - **Reuse stored Findings** (the default) asks only for missing ones.
  - **Ask again and keep the old answers** (`ask_again`) gives the pipeline's runs an unused `seed`, which the start
    message names, or the `seed` you enter under Model parameters (one prefilled from the registry and left as it
    is does not count). One that a stored Finding of these runs
    already has is refused. The runs are a separate configuration in the Benchmark; at `temperature` 0 their
    answers will mostly be the same.
  - **Ask again and replace the old answers** (`overwrite_findings`) also changes the older runs that share these
    Findings, and their Benchmarks. The page first asks `POST /pipeline/affected-runs` which ones, names
    them and starts only once you confirm. With none affected it starts at once.

  The optional **Model
  parameters** (`temperature`, `max_tokens`, `top_p`, `reasoning_effort`, `seed`,
  `presence_penalty`, `top_k`) are prefilled from
  the chosen chat model's registry values (`GET /llm/registry`; a little JavaScript refills
  them when the model changes) and only the values changed from the prefill are sent as
  overrides; all but `max_tokens` can be "not sent", and one changed
  to it is sent as `null`. Under **Prompt Set Versions** each Property has a dropdown of its versions
  (`GET /prompt-sets/<property>/versions`), newest first, with number, date and note. "Latest (vN)"
  is preselected and sends nothing; an older version is sent as `prompt_numbers`, only for a ticked
  Property. If the versions cannot be loaded, the page says why and offers only the latest. Follow
  the pipeline's stage and
  progress (`GET /pipeline/status`; the page reloads every 5 s while work runs); cancel
  it; see the Benchmark of the last pipeline. Benchmark at the end scores only the Ground
  Truth Documents in the runs, and is skipped with "No Ground Truth Documents in scope"
  when there are none.
- **Document picker:** shown only for Selected Documents. A checkbox table of every
  Document (`GET /documents`) with extracted / indexed badges per Rendition, a DOI filter,
  the quick-selects All, None, Ground Truth and Not yet analysed (in no completed run), and
  an "N selected" counter. A little JavaScript runs the filter, quick-selects and counter,
  and keeps Start disabled until a Document is ticked; without it the plain checkboxes still
  work and the server rejects Selected Documents with none ticked.
- **Analysis Runs:** one table of every stored run (`GET /analysis/runs`), filtered by
  scope (`?scope=all|ground_truth|corpus|custom`), with its Chunk version (`-` for the
  Prompted Method, "not recorded" for older runs) and whether it used keyword search, state, Scope, model, the Prompt Set Version of each
  Property (the version tags for runs that did not record the numbers), temperature,
  max tokens, Top P, reasoning effort, seed, presence penalty, Top K (`–` when not sent, `?` for
  runs that did not record them) and JSON schema (on, off, or `?` when not recorded), Documents, Not
  covered (Corpus runs only: the Corpus Documents the run has no Finding for) and Latest. **Select
  latest** ticks the newest completed run per method × Rendition × model × temperature ×
  max_tokens × top_p × reasoning_effort × seed × presence_penalty × top_k × use_json_schema ×
  settings (so also per Chunk version) × Prompt Set Versions of all the run's Properties within the
  filter, as the backend groups them; an unrecorded `use_json_schema` counts as on.

  The table is shown in pages of 25 runs (or 10, 50 or all). Ticked runs stay ticked on other
  pages and every action includes them; the counter and the Delete confirmation say how many
  those are. A **Columns** menu shows and hides columns, here and on the Benchmark table; the
  Model Parameters are hidden at first (here except the seed), and here also Chunk version and Not covered. Its button
  says how many hidden columns differ between the rows, over all pages. The browser remembers the
  columns and page size, and the tab its page. All of this is JavaScript in the page; without it
  every run and column is shown. The CSV downloads always hold every column.

  Every action needs at least one ticked run:
  - **Benchmark** (`POST /benchmark`), each row labelled by its method, Rendition, model
    and the same Model Parameters as in the runs table, its Chunk version, settings, the number
    of Documents with figure values and the Prompt Set Version tag of its Property (`?` when not
    recorded), with the metrics (explained in
    [Benchmark metrics](../darc-el-backend/README.md#benchmark-metrics)) and per-Document CSV downloads;
    skipped as above when the runs hold no Ground Truth Document. A warning names the scored
    Documents that are possibly incomplete;
  - **Findings CSV** and **Reporting Matrix CSV** (`POST /corpus/export`); the Reporting
    Matrix rows are the Documents of the ticked runs, plus the whole Corpus when one of
    them has scope `corpus`;
  - **Delete** (`DELETE /analysis/runs/{id}`, after a confirmation); Findings no other run
    includes go with them.

  Each run has a page that lists each Property Finding with its values, material,
  conditions, evidence quote, page and whether the quote was verified, filterable by
  Property, and above them the run's `seed` and its failed Findings (the first 20) with their errors, such as a
  `seed` that the Provider rejected; it can be deleted there too. A Finding's DOI opens the
  [page of that Document](#pdf-beside-the-ground-truth) in a new tab, and the page number before an
  evidence quote (`p5`) opens its PDF at that page. Evidence without a page number has no link, and
  for a Document deleted since the run the page says "No PDF for this Document".

CSV downloads go through the UI (`/analysis/runs/<id>/findings.csv`,
`/analysis/benchmark.csv?runs=a,b[&format=documents]`,
`/analysis/export.csv?format=findings|matrix&run_ids=a&run_ids=b`), because the browser
cannot reach the backend's compose host name.

## Tests

```bash
uv run python manage.py test webapp
```

The tests replace the backend with a fake, so no backend needs to run.

They do not run the pages' JavaScript. The paging and Columns menus of the Analysis and document pages, the
Analysis page's start form at phone width, the cards that a page loads after it has opened, and the page with a PDF beside
its Ground Truth or a Rendition have browser tests in `browser_tests/`; run them
from the repository root after changing those tables, that form, those cards, that page or their scripts:

```bash
make test-ui-browser   # .\make.ps1 test-ui-browser on Windows
```

They start the UI with a fake backend on free ports and drive headless Chrome, and need Node 22 or
newer, `uv` and Chrome (set `CHROME` to its executable if it is not found), but no npm packages.
