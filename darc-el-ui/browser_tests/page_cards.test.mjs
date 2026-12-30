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
const onPage = (path, body, prepare) => ui.visit(path, async (page) => {
    await until("the cards", () => page.run(() => !document.querySelector("[data-card][aria-busy]")));
    await body(page);
}, prepare);

const block = (pattern) => async (page) => {
    await page.send("Network.enable");
    await page.send("Network.setBlockedURLs", { urls: [pattern] });
};
/** Answer everything the page's scripts load with this status, and note in `loads` how they asked. */
const answerWith = (status) => (page) => page.send("Page.addScriptToEvaluateOnNewDocument", {
    source: `window.loads = [];
        window.fetch = async (url, options) => {
            loads.push([url, options.cache]);
            return new Response("<b>the UI's own page</b>", { status: ${status} });
        };`,
});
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

describe("A card that the UI answers with an error", { concurrency: 1 }, () => {
    for (const [path, urls] of [
        ["/", ["/numbers/"]],
        ["/monitor/", ["/monitor/services/", "/monitor/models/"]],
        ["/document/view/10.1/a/", ["/document/ground-truth/values/10.1/a"]],
    ]) {
        it(`says so under what it already showed, on ${path}`, () => onPage(path, async (page) => {
            assert.deepEqual(await page.run(() => loads), urls.map((url) => [url, "no-store"]));
            for (const url of urls) {
                const { shown, last, error } = await page.run((address) => {
                    const { innerText, lastElementChild } = document.querySelector(`[data-card="${address}"]`);
                    return { shown: innerText, last: lastElementChild.innerText, error: lastElementChild.className };
                }, url);
                assert.equal(last, "Could not load this: the UI returned 500. Reload the page to try again.");
                assert.equal(error, "error");
                assert.notEqual(shown, last, "what the card showed before is still there");
                assert.doesNotMatch(shown, /the UI's own page/);
            }
        }, answerWith(500)));
    }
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
