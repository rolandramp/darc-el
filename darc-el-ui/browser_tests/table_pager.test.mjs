// The paging that tables share: what it remembers under which key, and tables next to each other.
import assert from "node:assert/strict";
import { after, before, describe, it } from "node:test";
import { start } from "./harness.mjs";

const analysisRun = (number) => ({
    id: `r${String(number).padStart(2, "0")}`,
    method: "prompted", rendition: "ocr", model: "ministral", scope: "ground_truth", state: "completed",
    settings: "", group: `g${number}`, chunk_version: "v1", prompt_versions: {}, prompt_numbers: {},
    started_at: "2026-12-08T10:00:00+00:00", dois: ["10.1/a"],
    summary: { analysed: 1, reused: 0, failed: 0 },
});
const answers = {
    "GET /analysis/runs": { runs: Array.from({ length: 60 }, (_, index) => analysisRun(60 - index)) },
    "GET /pipeline/status": { state: "idle", message: "" },
    "GET /analysis/status": { state: "idle" },
    "GET /documents": { documents: [{ doi: "10.1/a", in_ground_truth: true }] },
};

let ui;
before(async () => { ui = await start((method, path) => answers[`${method} ${path}`]); });
after(() => ui?.stop());

/** Run `body` on a tab with the Analysis page and its 60 runs open. */
const onAnalysis = (body) => ui.visit("/analysis", body);

const pagerText = (page, name) =>
    page.run((id) => document.querySelector(`#${id} .note`).textContent, `${name}-pager`);
const pageSize = (page, name, size) => page.run((id, value) => {
    const select = document.querySelector(`#${id} select`);
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
}, `${name}-pager`, size);
const stored = (page) => page.run(() => ({ ...localStorage, ...sessionStorage }));

const shownRows = (page, name) => page.run((table) =>
    Array.from(document.querySelectorAll(`table[data-pages="${table}"] tbody tr`))
        .filter((row) => row.offsetParent).length, name);
/** Put two copies of the runs table and its controls on the page, and page them: "first" belongs to
 * the filter ?show=, "second" to none. The runs table itself is no longer paged by the script. */
const addPagedTables = (page) => page.run(() => {
    const runs = document.querySelector("#runs-form table");
    const controls = document.getElementById("runs-pager");
    for (const [name, rows, filter] of [["first", "papers", "show"], ["second", "rows"]]) {
        const table = runs.cloneNode(true);
        table.dataset.pages = name;
        table.dataset.pagesRows = rows;
        delete table.dataset.pagesFilter;
        if (filter) table.dataset.pagesFilter = filter;
        const pager = controls.cloneNode(true);
        pager.id = `${name}-pager`;
        document.body.append(pager, table);
    }
    delete runs.dataset.pages;
    const script = document.createElement("script");
    script.textContent = Array.from(document.scripts)
        .find(({ textContent }) => textContent.includes("table[data-pages]"))?.textContent ?? "";
    document.body.append(script);
});

describe("Table pager", { concurrency: 1 }, () => {
    it("applies a page size and page that an earlier version remembered for the runs", () =>
        onAnalysis(async (page) => {
            assert.equal(await pagerText(page, "runs"), "Page 1 of 3 (60 runs)");
            await page.run(() => {
                localStorage.setItem("darc-el.runs.page-size", '"10"');
                sessionStorage.setItem("darc-el.runs.page", '"ground_truth:4"');
            });
            await page.open("/analysis?scope=ground_truth");
            assert.equal(await pagerText(page, "runs"), "Page 4 of 6 (60 runs)");
        }));

    it("remembers the runs' page size and page as earlier versions did", () => onAnalysis(async (page) => {
        await pageSize(page, "runs", "50");
        await page.click('#runs-pager [data-page-step="1"]');
        assert.deepEqual(await stored(page), {
            "darc-el.runs.page-size": '"50"',
            "darc-el.runs.page": '"all:2"',
        });
    }));

    it("shows the controls with the table's own label", () => onAnalysis(async (page) => {
        assert.deepEqual(await page.run(() => {
            const label = document.querySelector("#runs-pager label");
            return [label.offsetParent !== null, label.firstChild.textContent.trim()];
        }), [true, "Runs per page"]);
    }));

    it("pages two tables on one page apart from each other", () => onAnalysis(async (page) => {
        await addPagedTables(page);
        assert.equal(await pagerText(page, "first"), "Page 1 of 3 (60 papers)");
        await page.click('#first-pager [data-page-step="1"]');
        await pageSize(page, "second", "10");
        await page.click('#second-pager [data-page-step="1"]');
        await page.click('#second-pager [data-page-step="1"]');
        assert.equal(await pagerText(page, "first"), "Page 2 of 3 (60 papers)");
        assert.equal(await pagerText(page, "second"), "Page 3 of 6 (60 rows)");
        assert.deepEqual([await shownRows(page, "first"), await shownRows(page, "second")], [25, 10]);
        assert.deepEqual(await stored(page), {
            "darc-el.runs.page": '"all:1"',
            "darc-el.first.page": '"all:2"',
            "darc-el.second.page-size": '"10"',
            "darc-el.second.page": '"all:3"',
        });
    }));

    it("starts at page 1 only for the tables that the changed filter belongs to", () => onAnalysis(async (page) => {
        await page.run(() => {
            sessionStorage.setItem("darc-el.first.page", '"all:2"');
            sessionStorage.setItem("darc-el.second.page", '"all:2"');
        });
        await page.open("/analysis?show=incomplete");
        await addPagedTables(page);
        assert.equal(await pagerText(page, "first"), "Page 1 of 3 (60 papers)");
        assert.equal(await pagerText(page, "second"), "Page 2 of 3 (60 rows)");
    }));
});
