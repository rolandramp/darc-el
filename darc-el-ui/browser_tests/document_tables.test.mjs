// The "Documents" and "Documents not ready" tables of the Document page: paging and Columns menus.
import assert from "node:assert/strict";
import { after, before, beforeEach, describe, it } from "node:test";
import { start } from "./harness.mjs";
import { canStep, menu, next, pagerText, pageSize, previous, shownColumns, toggle } from "./tables.mjs";

const doi = (number) => `10.1/d${String(number).padStart(2, "0")}`;
const rendition = (extraction, indexing, chunk_count) => ({
    extraction: { state: extraction, written_at: "2026-12-08T10:00:00", error: null },
    indexing: { state: indexing, chunk_count, indexed_at: null, error: null },
});
const failedOcr = {
    ...rendition("failed", "not_indexed", 0),
    extraction: { state: "failed", written_at: null, error: "OCR server timed out" },
};
// Document 1 has a failed OCR as well, so the rows differ in Stage, State and Reason.
// The first `stale` Documents have Stale pypdf Chunks in both Chunk versions, so a row each in "Documents not ready", and
// the first `incomplete` ones are possibly incomplete. The Chunk count differs for every Document.
const corpusDocument = (number, { stale, failed, incomplete }) => ({
    doi: doi(number),
    file_name: `d${number}.pdf`,
    in_ground_truth: number % 2 === 0,
    possibly_incomplete: number <= incomplete,
    renditions: {
        pypdf: {
            ...rendition("exists", number <= stale ? "stale" : "indexed", number),
            other_chunk_sets: [{
                chunk_set: "v2", chunk_version: "v2", embedding_model: "bge", chunk_count: number,
                state: number <= stale ? "stale" : "indexed",
            }],
        },
        ocr: failed && number === 1 ? failedOcr : rendition("missing", "not_indexed", 0),
        ocr_figures: rendition("missing", "not_indexed", 0),
    },
});

const data = {}; // what the backend answers; a test may change it
let ui;
before(async () => {
    ui = await start((method, path) => ({
        "GET /documents": {
            documents: Array.from({ length: data.documents }, (_, index) => corpusDocument(index + 1, data)),
        },
        "GET /chunk-versions": {
            versions: ["v1", "v2"].map((name) => ({ name, chunk_set: name, cutter: "page", size: 900, overlap: 0 })),
            default: "v1", embedding_model: "bge",
        },
        [`DELETE /documents/${doi(26)}`]: {
            doi: doi(26), renditions_removed: ["pypdf"], chunks_removed: 3, chunk_error: null,
        },
        "GET /extract/status": { state: data.state, message: "" },
    })[`${method} ${path}`]);
});
after(() => ui?.stop());
beforeEach(() => Object.assign(data, { documents: 60, stale: 30, failed: true, incomplete: 40, state: "idle" }));

/** Run `body` on a fresh tab with the Document page open; `prepare` sees the tab first. */
const onDocuments = (body, prepare) => ui.visit("/document/", body, prepare);

/** The DOIs of the rows shown in a table. */
const shown = (page, name) => page.run((table) =>
    Array.from(document.querySelectorAll(`table[data-pages="${table}"] tbody tr`))
        .filter((row) => row.offsetParent).map((row) => row.cells[0].firstChild.textContent.trim()), name);
/** The columns that a table's menu offers, as [name, ticked]. */
const offered = (page, name) => page.run((css) =>
    Array.from(document.querySelectorAll(`${css} input`)).map((box) => [box.value, box.checked]), menu(name));
/** What the menu says about hidden columns that differ: on its button, and the columns marked. */
const marks = (page, name) => page.run((css) => {
    const summary = document.querySelector(`${css} summary`);
    return {
        button: summary.textContent,
        title: summary.title,
        marked: Array.from(document.querySelectorAll(`${css} label`))
            .filter((label) => label.querySelector(".status-badge:not([hidden])"))
            .map((label) => label.querySelector("input").value),
    };
}, menu(name));

const DOCUMENTS_COLUMNS = ["DOI", "Ground Truth", "pypdf", "OCR", "OCR with figures", "Actions"];
const NOT_READY_COLUMNS = ["DOI", "Rendition", "Stage", "State", "Reason", "Actions"];

describe("Paging the Document page's tables", { concurrency: 1 }, () => {
    it("shows 25 Documents per page, with Previous and Next stopping at the ends", () =>
        onDocuments(async (page) => {
            let dois = await shown(page, "documents");
            assert.deepEqual([dois.length, dois[0]], [25, "10.1/d01"]);
            assert.equal(await pagerText(page, "documents"), "Page 1 of 3 (60 Documents)");
            assert.deepEqual(await canStep(page, "documents"), [false, true]);
            await next(page, "documents");
            await next(page, "documents");
            dois = await shown(page, "documents");
            assert.deepEqual([dois.length, dois.at(-1)], [10, "10.1/d60"]);
            assert.deepEqual(await canStep(page, "documents"), [true, false]);
            await previous(page, "documents");
            assert.equal((await shown(page, "documents"))[0], "10.1/d26");
        }));

    it("pages the rows not ready on their own", () => onDocuments(async (page) => {
        assert.equal(await pagerText(page, "not-ready"), "Page 1 of 2 (31 rows)");
        await next(page, "documents");
        assert.equal((await shown(page, "not-ready"))[0], "10.1/d01");
        await pageSize(page, "not-ready", "10");
        await next(page, "not-ready");
        await next(page, "not-ready");
        const dois = await shown(page, "not-ready");
        assert.deepEqual([dois.length, dois[0]], [10, "10.1/d20"]);
        assert.equal(await pagerText(page, "documents"), "Page 2 of 3 (60 Documents)");
    }));

    it("another page size starts at page 1, is remembered and can be All", () => onDocuments(async (page) => {
        await next(page, "documents");
        await pageSize(page, "documents", "10");
        assert.equal(await pagerText(page, "documents"), "Page 1 of 6 (60 Documents)");
        await page.open("/document/");
        assert.equal((await shown(page, "documents")).length, 10);
        assert.equal((await shown(page, "not-ready")).length, 25);
        await pageSize(page, "documents", "all");
        assert.equal((await shown(page, "documents")).length, 60);
    }));

    /** Page both tables to page 2, load the page again by `action`, and expect them there still. */
    const keepsPages = (action) => onDocuments(async (page) => {
        await next(page, "documents");
        await next(page, "not-ready");
        await page.loads(() => action(page));
        assert.equal((await shown(page, "documents"))[0], "10.1/d26");
        assert.equal((await shown(page, "not-ready"))[0], "10.1/d25");
    });

    it("keeps the pages after an action in a row", () => keepsPages((page) => page.run((name) => {
        window.confirm = () => true;
        const row = Array.from(document.querySelectorAll('table[data-pages="documents"] tbody tr'))
            .find((candidate) => candidate.textContent.includes(name));
        row.querySelector(".btn-danger").click();
    }, doi(26))));

    it("keeps the pages when the page reloads itself while work runs", () => {
        data.state = "running";
        return keepsPages(() => {});
    });

    it("keeps the pages when another Chunk version is picked", () => keepsPages((page) => page.run(() => {
        const select = document.getElementById("chunking");
        select.value = "v2";
        select.dispatchEvent(new Event("change"));
    })));

    it("starts only the Documents at page 1 when the filter changes", () => onDocuments(async (page) => {
        await next(page, "not-ready");
        const pages = async () => [await pagerText(page, "documents"), await pagerText(page, "not-ready")];
        for (const [link, expected] of [
            ["Possibly incomplete", "Page 1 of 2 (40 Documents)"],
            ["All", "Page 1 of 3 (60 Documents)"],
        ]) {
            await next(page, "documents");
            await page.loads(() => page.run((text) => Array.from(document.querySelectorAll("nav a"))
                .find((anchor) => anchor.textContent.startsWith(text)).click(), link));
            assert.deepEqual(await pages(), [expected, "Page 2 of 2 (31 rows)"]);
        }
    }));

    it("shows the last page when the remembered one no longer exists", () => onDocuments(async (page) => {
        await next(page, "documents");
        await next(page, "documents");
        data.documents = 30;
        await page.open("/document/");
        assert.equal(await pagerText(page, "documents"), "Page 2 of 2 (30 Documents)");
    }));

    it("counts and acts on every Document while pages and columns are hidden", () => onDocuments(async (page) => {
        const totals = () => page.run(() => Array.from(document.querySelectorAll(
            ".title-row, .kv-list, [aria-label='Filter the Documents'], [id^='extract-pending'], [id^='extract-pending'] + form",
        )).map((element) => element.innerText));
        const before = await totals();
        assert.match(before.join("\n"), /Extract OCR with figures for 60 missing/);
        assert.match(before.join("\n"), /Index pypdf for 30 that need it/);
        await pageSize(page, "documents", "10");
        await toggle(page, "documents", "pypdf");
        await page.open("/document/");
        assert.deepEqual(await totals(), before);
    }));
});

describe("The Columns menus of the Document page", { concurrency: 1 }, () => {
    it("offers the columns of Documents, all shown at first", () => onDocuments(async (page) => {
        assert.deepEqual(await shownColumns(page, "documents"), DOCUMENTS_COLUMNS);
        assert.deepEqual(await offered(page, "documents"),
            [["Ground Truth", true], ["pypdf", true], ["OCR", true], ["OCR with figures", true]]);
    }));

    it("never marks a hidden column of Documents as differing", () => onDocuments(async (page) => {
        for (const [column] of await offered(page, "documents")) await toggle(page, "documents", column);
        assert.deepEqual(await shownColumns(page, "documents"), ["DOI", "Actions"]);
        assert.deepEqual(await marks(page, "documents"), { button: "Columns", title: "", marked: [] });
    }));

    it("gives the rows not ready a menu of their own, without marks", () => onDocuments(async (page) => {
        assert.deepEqual(await shownColumns(page, "not-ready"), NOT_READY_COLUMNS);
        assert.deepEqual(await offered(page, "not-ready"), [["Stage", true], ["State", true], ["Reason", true]]);
        for (const column of ["Stage", "State", "Reason"]) await toggle(page, "not-ready", column);
        assert.deepEqual(await shownColumns(page, "not-ready"), ["DOI", "Rendition", "Actions"]);
        assert.deepEqual(await marks(page, "not-ready"), { button: "Columns", title: "", marked: [] });
        assert.deepEqual(await shownColumns(page, "documents"), DOCUMENTS_COLUMNS);
    }));

    it("remembers the columns of each table, apart from the Analysis page", () => onDocuments(async (page) => {
        await toggle(page, "documents", "OCR");
        await toggle(page, "not-ready", "Stage");
        await page.open("/document/");
        assert.deepEqual(await shownColumns(page, "documents"),
            ["DOI", "Ground Truth", "pypdf", "OCR with figures", "Actions"]);
        assert.deepEqual(await shownColumns(page, "not-ready"), ["DOI", "Rendition", "State", "Reason", "Actions"]);
        assert.deepEqual(await page.run(() => Object.keys({ ...localStorage, ...sessionStorage }).sort()), [
            "darc-el.documents.columns", "darc-el.documents.page",
            "darc-el.not-ready.columns", "darc-el.not-ready.page",
        ]);
    }));

    it("hides the whole column, on every page", () => onDocuments(async (page) => {
        await toggle(page, "documents", "pypdf");
        await next(page, "documents");
        assert.deepEqual(await page.run(() => {
            const row = Array.from(document.querySelectorAll('table[data-pages="documents"] tbody tr'))
                .find((candidate) => candidate.offsetParent);
            return Array.from(row.cells).map((cell) => cell.offsetParent !== null);
        }), [true, true, false, true, true, true]);
    }));
});

describe("The Document page at phone width", { concurrency: 1 }, () => {
    it("scrolls the tables in their frames, not the page", () => onDocuments(async (page) => {
        const widths = await page.run(() => ({
            page: document.documentElement.scrollWidth,
            frames: Array.from(document.querySelectorAll("table[data-pages]"))
                .map(({ parentElement }) => parentElement.scrollWidth > parentElement.clientWidth),
        }));
        assert.deepEqual(widths, { page: 360, frames: [true, true] });
    }, (page) => page.send("Emulation.setDeviceMetricsOverride", {
        width: 360, height: 740, deviceScaleFactor: 1, mobile: true,
    })));
});

describe("The Document page with something missing", { concurrency: 1 }, () => {
    it("works without rows not ready", () => {
        Object.assign(data, { stale: 0, failed: false });
        return onDocuments(async (page) => {
            assert.deepEqual(await shown(page, "not-ready"), []);
            await next(page, "documents");
            await toggle(page, "documents", "OCR");
            assert.equal((await shown(page, "documents"))[0], "10.1/d26");
            assert.ok(!(await shownColumns(page, "documents")).includes("OCR"));
        });
    });

    it("works without a possibly incomplete Document", () => {
        data.incomplete = 0;
        return ui.visit("/document/?show=incomplete", async (page) => {
            assert.deepEqual(await shown(page, "documents"), []);
            await next(page, "not-ready");
            await toggle(page, "not-ready", "Stage");
            assert.equal((await shown(page, "not-ready"))[0], "10.1/d25");
            assert.ok(!(await shownColumns(page, "not-ready")).includes("Stage"));
        });
    });

    it("works without any Document", () => {
        data.documents = 0;
        return onDocuments(async (page) => {
            assert.equal(await page.run(() => document.querySelectorAll("table[data-pages]").length), 0);
        });
    });

    it("works when the browser blocks storage", () => onDocuments(async (page) => {
        await next(page, "documents");
        await toggle(page, "documents", "OCR");
        assert.equal((await shown(page, "documents"))[0], "10.1/d26");
        assert.ok(!(await shownColumns(page, "documents")).includes("OCR"));
    }, (page) => page.send("Page.addScriptToEvaluateOnNewDocument", {
        source: `for (const name of ["localStorage", "sessionStorage"])
            Object.defineProperty(window, name, { get() { throw new Error("blocked"); } });`,
    })));

    it("shows every row and column, and no controls, without JavaScript", () => onDocuments(async (page) => {
        assert.equal((await shown(page, "documents")).length, 60);
        assert.equal((await shown(page, "not-ready")).length, 31);
        assert.deepEqual(await shownColumns(page, "documents"), DOCUMENTS_COLUMNS);
        assert.deepEqual(await shownColumns(page, "not-ready"), NOT_READY_COLUMNS);
        assert.deepEqual(await page.run(() =>
            Array.from(document.querySelectorAll(".table-pager, .column-menu"))
                .filter((element) => element.offsetParent).length), 0);
    }, (page) => page.send("Emulation.setScriptExecutionDisabled", { value: true })));
});
