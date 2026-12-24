// The Analysis Runs and Benchmark tables of the Analysis page: paging, ticks and Columns menus.
// The groups run side by side, each with a backend, UI and browser of its own.
import assert from "node:assert/strict";
import { after, before, beforeEach, describe, it } from "node:test";
import { start } from "./harness.mjs";

const PARAMETERS = [
    "Temperature", "Max tokens", "Top P", "Reasoning effort", "Seed", "Presence penalty", "Top K", "JSON schema",
];
const SHOWN_AT_FIRST = [
    "Select", "Run", "Method / Rendition", "Scope", "Model", "Prompt Set Versions", "State", "Started", "Documents",
    "Analysed / reused / failed", "Findings CSV", "Latest",
];
const COLUMNS_KEY = "darc-el.runs.columns";

const parameters = (temperature, seed) => ({
    temperature, seed, max_tokens: 2048, top_p: null, reasoning_effort: null, presence_penalty: null,
    top_k: null, use_json_schema: true,
});

// Run r01 is the oldest, so on the last page. Only it has another temperature; every seed differs.
// The five newest cover the Corpus, the others the Ground Truth.
const analysisRun = (number, newest) => ({
    id: `r${String(number).padStart(2, "0")}`,
    method: number % 2 ? "prompted" : "retrieval",
    rendition: "ocr",
    model: "ministral",
    scope: number > newest - 5 ? "corpus" : "ground_truth",
    state: "completed",
    settings: "",
    group: `g${number}`,
    chunk_version: "v1",
    prompt_versions: { stability: "v3+abc" },
    prompt_numbers: { stability: 3 },
    started_at: `2026-12-08T10:${String(number % 60).padStart(2, "0")}:00+00:00`,
    dois: ["10.1/a"],
    summary: { analysed: 1, reused: 0, failed: 0 },
    ...parameters(number === 1 ? 0.7 : 0, number),
});

const benchmarkRow = (run_id, temperature) => ({
    run_id, method: "prompted", rendition: "ocr", model: "ministral", settings: "", property: "overpotential",
    documents: 8, missing: 0, precision: 1, recall: 0.5, f1: 0.7, accuracy: 1, found_rate: 1,
    value_precision: 0.8, value_recall: 0.5, unverified_rate: 0, ...parameters(temperature, 1),
});

/** A group of tests with its own servers; `test(name, body)` gives the body a fresh tab `page` on
 * the Analysis page with 60 runs, and `data` to change what the backend answers. */
function group(name, define) {
    describe(name, { concurrency: 1 }, () => { // one at a time: they share `data`
        const data = {};
        let ui;
        const routes = (method, path) => ({
            "GET /analysis/runs": {
                runs: Array.from({ length: data.runs }, (_, index) => analysisRun(data.runs - index, data.runs)),
            },
            "GET /pipeline/status": { state: data.state, message: "" },
            "GET /analysis/status": { state: "idle" },
            "GET /documents": {
                documents: ["10.1/a", "10.1/b"].map((doi) => ({ doi, in_ground_truth: true })),
            },
            "GET /prompt-sets/stability/versions": {
                property: "stability",
                versions: [3, 2].map((number) => ({
                    property: "stability", number, tag: `v${number}+abc`, created_at: "2026-12-20T17:27:51+00:00",
                    note: "a note that is much longer than a phone is wide ".repeat(5),
                })),
            },
            "POST /benchmark": {
                created_at: "2026-12-08T11:00:00", excluded_dois: [],
                rows: [benchmarkRow("r01", 0.7), benchmarkRow("r02", 0)],
            },
        })[`${method} ${path}`];
        before(async () => { ui = await start(routes); });
        after(() => ui?.stop());
        beforeEach(() => Object.assign(data, { runs: 60, state: "idle" }));
        define((title, body) => it(title, async () => {
            const page = await ui.page();
            try {
                await page.open("/analysis");
                await body(page, data);
                assert.deepEqual(page.errors, []);
            } finally {
                await page.close();
            }
        }));
    });
}

const shownRuns = (page) => page.run(() =>
    Array.from(document.querySelectorAll("#runs-form tbody tr"))
        .filter((row) => row.offsetParent).map((row) => row.dataset.run));
const shownColumns = (page, table = "runs") => page.run((name) =>
    Array.from(document.querySelectorAll(`table[data-columns="${name}"] thead th`))
        .filter((header) => header.offsetParent).map((header) => header.textContent.trim()), table);
const click = (page, selector) => page.run((css) => document.querySelector(css).click(), selector);
const next = (page) => click(page, '#runs-pager [data-page-step="1"]');
const previous = (page) => click(page, '#runs-pager [data-page-step="-1"]');
const tick = (page, run) => click(page, `input[name="run_ids"][value="${run}"]`);
const pageSize = (page, size) => page.run((value) => {
    const select = document.querySelector("#runs-pager select");
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
}, size);
const counter = (page) => page.run(() => document.getElementById("runs-count").textContent);
const canStep = (page) => page.run(() =>
    Array.from(document.querySelectorAll("#runs-pager button")).map((button) => !button.disabled));
const clickDelete = async (page) => {
    await click(page, 'button[value="delete_runs"]');
    return page.dialogs.at(-1);
};
const menu = (table) => `[data-columns-menu="${table}"]`;
const menuButton = (page, table = "runs") =>
    page.run((css) => document.querySelector(css).textContent, `${menu(table)} summary`);
const toggle = (page, column, table = "runs") => click(page, `${menu(table)} input[value="${column}"]`);
/** The columns the menu offers, as [name, ticked, marked as differing]. */
const offered = (page, table = "runs") => page.run((css) =>
    Array.from(document.querySelectorAll(`${css} label`)).map((label) => {
        const box = label.querySelector("input");
        return [box.value, box.checked, !label.querySelector("span").hidden];
    }), menu(table));

async function assertShown(page, expected) {
    const columns = await shownColumns(page);
    for (const [column, shown] of Object.entries(expected)) {
        assert.equal(columns.includes(column), shown, `${column} shown`);
    }
}

describe("Analysis page tables", { concurrency: true }, () => {
    group("paging", (test) => {
        test("shows 25 runs per page, with Previous and Next stopping at the ends", async (page) => {
            let runs = await shownRuns(page);
            assert.deepEqual([runs.length, runs[0]], [25, "r60"]);
            assert.deepEqual(await canStep(page), [false, true]);
            await next(page);
            assert.equal((await shownRuns(page))[0], "r35");
            await next(page);
            runs = await shownRuns(page);
            assert.deepEqual([runs.length, runs.at(-1)], [10, "r01"]);
            assert.deepEqual(await canStep(page), [true, false]);
            await previous(page);
            assert.equal((await shownRuns(page))[0], "r35");
        });

        test("another page size starts at page 1 and is remembered", async (page) => {
            await next(page);
            await pageSize(page, "10");
            const runs = await shownRuns(page);
            assert.deepEqual([runs.length, runs[0]], [10, "r60"]);
            await page.open("/analysis");
            assert.equal((await shownRuns(page)).length, 10);
            await pageSize(page, "all");
            assert.equal((await shownRuns(page)).length, 60);
        });

        test("the page survives the automatic reload while work runs", async (page, data) => {
            data.state = "running";
            await page.open("/analysis");
            await next(page);
            await page.loads();
            assert.equal((await shownRuns(page))[0], "r35");
        });
    });

    group("paging and ticked runs", (test) => {
        test("a page that no longer exists becomes the last one", async (page, data) => {
            await next(page);
            await next(page);
            data.runs = 30;
            await page.open("/analysis");
            assert.equal((await shownRuns(page)).length, 5);
        });

        test("another scope starts at page 1", async (page) => {
            await next(page);
            await page.open("/analysis?scope=ground_truth");
            assert.equal((await shownRuns(page))[0], "r55");
            await page.open("/analysis");
            assert.equal((await shownRuns(page))[0], "r60");
        });

        test("ticked runs on other pages are counted, also when deleting", async (page) => {
            await tick(page, "r60");
            assert.equal(await counter(page), "1 selected");
            await next(page);
            await tick(page, "r35");
            assert.equal(await counter(page), "2 selected, 1 on other pages");
            assert.match(await clickDelete(page), /^Delete 2 .* 1 of them on other pages\./);
            await pageSize(page, "all");
            assert.equal(await counter(page), "2 selected");
            assert.doesNotMatch(await clickDelete(page), /other pages/);
        });

        test("Select latest ticks the runs of every page", async (page) => {
            await click(page, "#select-latest");
            assert.equal(await counter(page), "60 selected, 35 on other pages");
        });

        test("the counter and buttons match the restored ticks after Back", async (page) => {
            await tick(page, "r60");
            await next(page);
            await page.loads(() => click(page, 'tr[data-run="r35"] a'));
            await page.loads(() => page.run(() => history.back()));
            assert.equal((await shownRuns(page))[0], "r35");
            assert.equal(await counter(page), "1 selected, 1 on other pages");
            assert.equal(await page.run(() => document.querySelector('button[value="benchmark"]').disabled), false);
        });
    });

    group("columns", (test) => {
        test("hides the Model Parameters, Chunk version and Not covered at first", async (page) => {
            assert.deepEqual(await shownColumns(page), SHOWN_AT_FIRST);
            assert.equal(await page.run(() =>
                Array.from(document.querySelector("#runs-form tbody tr").cells)
                    .filter((cell) => cell.offsetParent).length), SHOWN_AT_FIRST.length);
            const names = (await offered(page)).map(([name]) => name);
            for (const fixed of ["Select", "Run", "Method / Rendition"]) assert.ok(!names.includes(fixed), fixed);
        });

        test("flags hidden columns that differ between the runs of all pages", async (page) => {
            await page.open("/analysis?scope=ground_truth");
            assert.equal(await menuButton(page), "Columns (3 hidden differ)");
            assert.deepEqual(
                (await offered(page)).filter(([, , differs]) => differs).map(([name]) => name),
                ["Chunk version", "Temperature", "Seed"],
            );
            await toggle(page, "Seed");
            await toggle(page, "Temperature");
            assert.equal(await menuButton(page), "Columns (1 hidden differs)");
            await toggle(page, "Chunk version");
            assert.equal(await menuButton(page), "Columns");
        });

        test("the Benchmark has a menu of its own", async (page) => {
            await tick(page, "r60");
            await page.loads(() => click(page, 'button[value="benchmark"]'));
            const columns = await shownColumns(page, "benchmark");
            assert.equal(columns.length, 17);
            assert.deepEqual(columns.filter((column) => PARAMETERS.includes(column)), []);
            const names = (await offered(page, "benchmark")).map(([name]) => name);
            for (const fixed of ["Method / Rendition", "Property"]) assert.ok(!names.includes(fixed), fixed);
            assert.equal(await menuButton(page, "benchmark"), "Columns (1 hidden differs)");
            await toggle(page, "Temperature", "benchmark");
            assert.ok((await shownColumns(page, "benchmark")).includes("Temperature"));
            await page.open("/analysis");
            assert.deepEqual(await shownColumns(page), SHOWN_AT_FIRST);
        });

        test("without JavaScript every run and column shows", async (page) => {
            await page.send("Emulation.setScriptExecutionDisabled", { value: true });
            await page.open("/analysis");
            assert.equal((await shownRuns(page)).length, 60);
            assert.equal((await shownColumns(page)).length, SHOWN_AT_FIRST.length + PARAMETERS.length + 2);
            assert.equal(await page.run(() => document.getElementById("runs-pager").offsetParent), null);
        });
    });

    group("the start form at phone width", (test) => {
        test("the Prompt Set Version dropdowns fit the screen", async (page) => {
            await page.send("Emulation.setDeviceMetricsOverride", {
                width: 360, height: 740, deviceScaleFactor: 1, mobile: true,
            });
            await page.open("/analysis");
            const { selects, content } = await page.run(() => ({
                selects: Array.from(document.querySelectorAll("#prompt-set-versions select")).map((select) => {
                    const { left, right, width } = select.getBoundingClientRect();
                    return { left, right, width };
                }),
                content: document.documentElement.scrollWidth,
            }));
            assert.equal(selects.length, 4);
            for (const { left, right, width } of selects) {
                assert.ok(left >= 0 && right <= 360 && width >= 200, `${left} to ${right}`);
            }
            assert.equal(content, 360);
        });
    });

    group("remembered columns", (test) => {
        test("switched columns are remembered until reset", async (page) => {
            await toggle(page, "Seed");
            await toggle(page, "Scope");
            await page.open("/analysis");
            await assertShown(page, { Seed: true, Scope: false });
            await click(page, `${menu("runs")} button`);
            assert.deepEqual(await shownColumns(page), SHOWN_AT_FIRST);
            await page.open("/analysis");
            assert.deepEqual(await shownColumns(page), SHOWN_AT_FIRST);
        });

        test("an open menu stays open when the page reloads", async (page) => {
            await click(page, `${menu("runs")} summary`);
            await page.open("/analysis");
            assert.equal(await page.run((css) => document.querySelector(css).open, `${menu("runs")} details`), true);
        });

        test("columns switched in another tab are kept", async (page) => {
            await page.run((key) => localStorage.setItem(key, '{"Seed": true}'), COLUMNS_KEY);
            await toggle(page, "Top K");
            await page.open("/analysis");
            await assertShown(page, { Seed: true, "Top K": true });
        });

        test("the menu matches the columns after Back", async (page) => {
            await page.loads(() => click(page, 'a[href="?scope=ground_truth"]'));
            await toggle(page, "Seed");
            await page.loads(() => page.run(() => history.back()));
            await assertShown(page, { Seed: true });
            assert.equal((await offered(page)).find(([name]) => name === "Seed")[1], true);
            await toggle(page, "Seed");
            await assertShown(page, { Seed: false });
        });

        test("a page shown again from the back/forward cache picks up switched columns", async (page) => {
            await page.run((key) => {
                localStorage.setItem(key, '{"Seed": true}');
                dispatchEvent(new Event("pageshow"));
            }, COLUMNS_KEY);
            await assertShown(page, { Seed: true });
        });

        test("paging and menus work when the browser blocks storage", async (page) => {
            await page.send("Page.addScriptToEvaluateOnNewDocument", {
                source: `for (const name of ["localStorage", "sessionStorage"])
                    Object.defineProperty(window, name, { get() { throw new Error("blocked"); } });`,
            });
            await page.open("/analysis");
            await next(page);
            assert.equal((await shownRuns(page))[0], "r35");
            await toggle(page, "Seed");
            await toggle(page, "Top K");
            await assertShown(page, { Seed: true, "Top K": true });
        });
    });
});
