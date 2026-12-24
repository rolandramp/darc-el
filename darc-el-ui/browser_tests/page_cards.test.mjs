// The cards that a page loads after it has opened (data-card), which share one script.
import assert from "node:assert/strict";
import { after, before, describe, it } from "node:test";
import { start, until } from "./harness.mjs";

const answers = {
    "GET /services/health": { services: [] },
    "GET /documents": { documents: [{ in_ground_truth: true }, { in_ground_truth: false }], count: 2 },
    // GET /analysis/runs is missing, so it answers 404.
    "GET /llm/status": { chat_model: "ministral", providers: {}, models: {} },
};

let ui;
before(async () => { ui = await start((method, path) => answers[`${method} ${path}`]); });
after(() => ui?.stop());

/** Run `body` on a tab with `path` open and its cards loaded or failed; `prepare` sees the tab first. */
async function onPage(path, body, prepare = () => {}) {
    const page = await ui.page();
    try {
        await prepare(page);
        await page.open(path);
        await until("the cards", () => page.run(() => !document.querySelector("[data-card][aria-busy]")));
        await body(page);
        assert.deepEqual(page.errors, []);
    } finally {
        await page.close();
    }
}

const block = (pattern) => async (page) => {
    await page.send("Network.enable");
    await page.send("Network.setBlockedURLs", { urls: [pattern] });
};
const cardText = (page, url) =>
    page.run((path) => document.querySelector(`[data-card="${path}"]`).innerText, url);

describe("Monitor page cards", { concurrency: 1 }, () => {
    it("loads both cards", () => onPage("/monitor/", async (page) => {
        assert.match(await cardText(page, "/monitor/services/"), /\d+ \/ \d+ up/);
        assert.match(await cardText(page, "/monitor/models/"), /ministral/);
    }));

    it("says that a card could not be loaded, and still loads the other", () =>
        onPage("/monitor/", async (page) => {
            const services = await cardText(page, "/monitor/services/");
            assert.match(services, /Not loaded/);
            assert.match(services, /Could not load this/);
            assert.match(await cardText(page, "/monitor/models/"), /ministral/);
        }, block("*/monitor/services/")));
});

describe("Entry page numbers", { concurrency: 1 }, () => {
    it("replaces the loading state with the numbers, each on its own", () => onPage("/", async (page) => {
        const card = await cardText(page, "/numbers/");
        assert.match(card, /At a glance\s+Documents\s+2\s+Ground Truth Documents\s+1\s/);
        assert.match(card, /Completed Analysis Runs\s+unavailable: .*not in the fake backend/);
    }));

    it("says without JavaScript that the numbers need it, not that they are loading", async () => {
        const page = await ui.page();
        try {
            await page.send("Emulation.setScriptExecutionDisabled", { value: true });
            await page.open("/");
            const card = await cardText(page, "/numbers/");
            assert.match(card, /loaded with JavaScript, which is turned off/);
            assert.doesNotMatch(card, /Loading/);
        } finally {
            await page.close();
        }
    });
});
