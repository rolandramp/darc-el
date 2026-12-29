// The page of one Document: its PDF beside the Ground Truth stored for it.
import assert from "node:assert/strict";
import { after, before, describe, it } from "node:test";
import { start, until } from "./harness.mjs";

const FULL = "10.1/full"; // a PDF and many materials
const NO_GROUND_TRUTH = "10.1/no-ground-truth";
const NO_PDF = "10.1/no-pdf";

const PDF = Buffer.from(`%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 300]>>endobj
trailer<</Root 1 0 R>>
%%EOF`);
const groundTruth = (doi, count) => ({
    doi, material_count: count, covered_properties: ["overpotential"],
    source_file: "first.xlsx", imported_at: "2026-12-10T09:00:00+00:00",
    materials: Array.from({ length: count }, (_, index) => ({
        material: `M${index + 1}`, values: { overpotential_mV: 300 + index }, unparsed: {}, economic_viability: null,
    })),
});

let ui;
before(async () => {
    ui = await start((method, path) => ({
        [`GET /documents/${FULL}/pdf`]: PDF,
        [`GET /documents/${NO_GROUND_TRUTH}/pdf`]: PDF,
        [`GET /ground-truth/${FULL}`]: groundTruth(FULL, 80),
        [`GET /ground-truth/${NO_PDF}`]: groundTruth(NO_PDF, 1),
    })[`${method} ${path}`]);
});
after(() => ui?.stop());

/** Run `body` on a tab with the Document's page open and its values loaded or failed. */
const onDocument = (doi, body, prepare) => ui.visit(`/document/view/${doi}/`, async (page) => {
    await until("the values", () => page.run(() => !document.querySelector("[data-card][aria-busy]")));
    await body(page);
}, prepare);

const windowSize = (width, height) => (page) => page.send("Emulation.setDeviceMetricsOverride", {
    width, height, deviceScaleFactor: 1, mobile: false,
});
const valuesText = (page) => page.run(() => document.querySelector("[data-card]").innerText);
const frameText = (page) => page.run(() => document.querySelector("iframe").contentDocument.body.innerText);
/** Where the PDF and the card with the values are, and how large the window and the page are. */
const layout = (page) => page.run(() => {
    const box = (css) => {
        const { left, top, right, bottom, width, height } = document.querySelector(css).getBoundingClientRect();
        return { left, top, right, bottom, width, height };
    };
    const { clientHeight, clientWidth, scrollHeight, scrollWidth } = document.documentElement;
    return { pdf: box("iframe"), card: box(".document-view .card"), clientHeight, clientWidth, scrollHeight, scrollWidth };
});

describe("The page of one Document", { concurrency: 1 }, () => {
    it("keeps the PDF in view, beside the values, while a long list of rows scrolls", () =>
        onDocument(FULL, async (page) => {
            const { pdf, card, clientHeight, scrollHeight } = await layout(page);
            assert.ok(pdf.right <= card.left && pdf.width > card.width, "side by side, the PDF larger");
            assert.ok(pdf.top >= 0 && pdf.bottom <= clientHeight, "the whole PDF is in the window");
            assert.ok(pdf.height > 0.7 * clientHeight, "the PDF fills the window's height");
            assert.ok(card.bottom <= clientHeight && scrollHeight <= clientHeight, "the page itself does not scroll");
            const lastRow = await page.run(() => {
                const row = document.querySelector(".data-table tbody tr:last-child");
                row.scrollIntoView();
                const { top, bottom } = row.getBoundingClientRect();
                const heading = document.querySelector(".data-table th").getBoundingClientRect();
                return { top, bottom, headingBottom: heading.bottom, headingTop: heading.top };
            });
            assert.ok(lastRow.bottom <= clientHeight + 1, "the last row can be scrolled to");
            assert.ok(lastRow.headingTop > 0 && lastRow.headingBottom <= lastRow.top + 1, "the headings stay");
            assert.deepEqual((await layout(page)).pdf, pdf);
        }, windowSize(1400, 900)));

    it("gives the PDF most of a wide window", () => onDocument(FULL, async (page) => {
        const { pdf, clientHeight, clientWidth } = await layout(page);
        assert.ok(pdf.width > 0.55 * clientWidth, `the PDF is ${pdf.width} px wide`);
        assert.ok(pdf.height > 0.8 * clientHeight, `the PDF is ${pdf.height} px high`);
    }, windowSize(1920, 950)));

    it("gives the PDF the room that a Document without Ground Truth leaves", () =>
        onDocument(NO_GROUND_TRUTH, async (page) => {
            const { pdf, card, clientWidth } = await layout(page);
            assert.ok(pdf.right <= card.left, "side by side");
            assert.ok(pdf.width > 0.75 * clientWidth, `the PDF is ${pdf.width} px wide`);
        }, windowSize(1920, 950)));

    it("stacks on a narrow window, the PDF first, without widening the page", () =>
        onDocument(FULL, async (page) => {
            const { pdf, card, clientHeight, clientWidth, scrollWidth } = await layout(page);
            assert.ok(pdf.bottom <= card.top);
            assert.ok(pdf.height > 0.7 * clientHeight);
            assert.equal(scrollWidth, clientWidth);
        }, windowSize(600, 900)));

    it("says that there is no Ground Truth", () => onDocument(NO_GROUND_TRUTH, async (page) => {
        assert.equal(await valuesText(page), "No Ground Truth for this Document");
    }));

    it("says in place of the PDF that there is none, beside the values", () => onDocument(NO_PDF, async (page) => {
        assert.equal(await frameText(page), "No PDF for this Document");
        assert.match(await valuesText(page), /M1\s+300/);
    }));

    it("keeps the frame's messages light where the system is dark, like the rest of the page", () =>
        onDocument(NO_PDF, async (page) => {
            assert.ok(await page.run(() => matchMedia("(prefers-color-scheme: dark)").matches));
            assert.equal(await page.run(() => getComputedStyle(document.querySelector("iframe")).colorScheme), "light");
        }, (page) => page.send("Emulation.setEmulatedMedia", {
            features: [{ name: "prefers-color-scheme", value: "dark" }],
        })));

    it("shows the PDF without JavaScript, and says that the values need it", async () => {
        const page = await ui.page();
        try {
            await page.send("Emulation.setScriptExecutionDisabled", { value: true });
            await page.open(`/document/view/${FULL}/`);
            assert.ok((await layout(page)).pdf.height > 0);
            const text = await valuesText(page);
            assert.match(text, /loaded with JavaScript, which is turned off/);
            assert.doesNotMatch(text, /Loading/);
        } finally {
            await page.close();
        }
    });
});
