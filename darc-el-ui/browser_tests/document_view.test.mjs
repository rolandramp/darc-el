// The page of one Document: its PDF beside the Ground Truth stored for it or one of its Renditions.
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

/** A Rendition as stored: frontmatter, HTML and lines longer than the panel; `pages` of 40 lines. */
const markdown = (rendition, pages = 5) => `
---
method: "${rendition}"
---

<table><tr><td>η &amp; $E_a$</td></tr></table>
<img src="images/${rendition}.png">

` + Array.from({ length: pages }, (_, page) => `## Page ${page + 1}\n${`${"word ".repeat(60)}\n`.repeat(40)}`).join("\n");
const text = (body) => new Response(body, { headers: { "content-type": "text/markdown; charset=utf-8" } });

let asked = []; // the backend's paths that the page open now has asked for, in order
let answers = {}; // what a test makes the backend answer instead, by path

let ui;
before(async () => {
    ui = await start((method, path) => (asked.push(path), answers[path]?.() ?? {
        [`GET /documents/${FULL}/renditions/pypdf`]: text(markdown("pypdf")),
        [`GET /documents/${FULL}/renditions/ocr`]: text(markdown("ocr")),
        [`GET /documents/${FULL}/renditions/ocr_figures`]: text(markdown("ocr_figures")),
        [`GET /documents/${FULL}/pdf`]: PDF,
        [`GET /documents/${NO_GROUND_TRUTH}/pdf`]: PDF,
        [`GET /documents/${NO_GROUND_TRUTH}/renditions/pypdf`]: text(markdown("pypdf")),
        [`GET /documents/${NO_PDF}/renditions/pypdf`]: text(markdown("pypdf")),
        [`GET /ground-truth/${FULL}`]: groundTruth(FULL, 80),
        [`GET /ground-truth/${NO_PDF}`]: groundTruth(NO_PDF, 1),
    }[`${method} ${path}`]));
});
after(() => ui?.stop());

/** Run `body` on a tab with the Document's page open and its values loaded or failed. */
const onDocument = (doi, body, prepare, query = "") => (asked = [], answers = {}, ui.visit(`/document/view/${doi}/${query}`, async (page) => {
    await until("the values", () => page.run(() => !document.querySelector("[data-card][aria-busy]")));
    await body(page);
}, prepare));

const windowSize = (width, height) => (page) => page.send("Emulation.setDeviceMetricsOverride", {
    width, height, deviceScaleFactor: 1, mobile: false,
});
const valuesText = (page) => page.run(() => document.querySelector("[data-card]").innerText);
/** The switch: each button's name and whether it is marked as the chosen one. */
const switchState = (page) => page.run(() => Object.fromEntries(
    [...document.querySelectorAll('[role="group"] button')].map((button) => [button.innerText, button.ariaPressed]),
));
const pick = (page, name) => page.run((text) => {
    [...document.querySelectorAll("button")].find((button) => button.innerText === text).click();
}, name);
/** The text on show, as stored, once it has loaded. */
const shownText = (page) => until("the text", () => page.run(() =>
    [...document.querySelectorAll("pre")].filter((text) => text.checkVisibility()).map((text) => text.textContent)[0]));
/** How often the page open now has asked the backend for this. */
const timesAsked = (path) => asked.filter((one) => one === path).length;
/** What the panel shows under the switch. */
const panelText = (page) => page.run(() => [...document.querySelectorAll(".document-view .card > div:not([role])")]
    .filter((part) => part.checkVisibility()).map((part) => part.innerText.trim()).join("|"));
/** Where the box in which the texts scroll is, and where the text on show ends in it. */
const textBox = (page) => page.run(() => {
    const { top, bottom, height } = document.querySelector(".document-texts").getBoundingClientRect();
    const text = [...document.querySelectorAll("pre")].find((one) => one.checkVisibility());
    return { top, bottom, height, lastLine: text.getBoundingClientRect().bottom };
});
const scrollText = (page, to) => page.run((y) => { document.querySelector(".document-texts").scrollTop = y; }, to);
const textPlace = (page) => page.run(() => document.querySelector(".document-texts").scrollTop);
/** The line at the top of the box in which the texts scroll. */
const topLine = (page) => page.run(() => {
    const box = document.querySelector(".document-texts").getBoundingClientRect();
    // Just below the box's edge, in the middle of the first line's first letters.
    const { offsetNode, offset } = document.caretPositionFromPoint(box.left + 20, box.top + 8);
    const before = offsetNode.data.lastIndexOf("\n", offset - 1) + 1;
    return offsetNode.data.slice(before).split("\n")[0];
});
/** Scroll the window until the switch is right below its top, and return how far that is. */
const scrollToSwitch = (page) => page.run(() => {
    scrollBy(0, document.querySelector('[role="group"]').getBoundingClientRect().top - 10);
    return scrollY;
});
const windowPlace = (page) => page.run(() => scrollY);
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

    it("opens with the Ground Truth and asks for no Rendition until one is picked", () =>
        onDocument(FULL, async (page) => {
            assert.deepEqual(await switchState(page), {
                "Ground Truth": "true", pypdf: "false", OCR: "false", "OCR with figures": "false",
            });
            assert.match(await valuesText(page), /M80\s+379/);
            assert.deepEqual(asked.filter((path) => path.includes("/renditions/")), []);
        }));

    it("shows the picked view alone, a Rendition as stored with its HTML as text, and marks its button", () =>
        onDocument(FULL, async (page) => {
            for (const [name, rendition] of [["OCR", "ocr"], ["pypdf", "pypdf"], ["OCR with figures", "ocr_figures"]]) {
                await pick(page, name);
                assert.equal(await shownText(page), markdown(rendition));
                assert.equal(await page.run(() => document.querySelector("[data-card]").checkVisibility()), false);
                const pressed = Object.entries(await switchState(page)).filter(([, state]) => state === "true");
                assert.deepEqual(pressed, [[name, "true"]]);
            }
            await pick(page, "Ground Truth");
            assert.match(await valuesText(page), /M80\s+379/);
            assert.equal(await panelText(page), (await valuesText(page)).trim(), "nothing but the values");
            assert.equal((await switchState(page))["Ground Truth"], "true");
        }));

    it("loads a text once, and never the PDF again, when the reader switches away and back", () =>
        onDocument(FULL, async (page) => {
            for (const name of ["OCR", "pypdf", "OCR", "Ground Truth", "OCR"]) {
                await pick(page, name);
                if (name !== "Ground Truth") await shownText(page);
            }
            await pick(page, "OCR with figures"); // whatever the picks before it asked for has been asked by now
            assert.equal(await shownText(page), markdown("ocr_figures"));
            assert.equal(timesAsked(`/documents/${FULL}/renditions/ocr`), 1);
            assert.equal(timesAsked(`/documents/${FULL}/pdf`), 1);
        }));

    it("asks once for a text that is picked again while it loads, and says that it loads", () =>
        onDocument(FULL, async (page) => {
            const path = `/documents/${FULL}/renditions/ocr`;
            let answer;
            answers[path] = () => new Promise((resolve) => { answer = resolve; });
            await pick(page, "OCR");
            await until("the request", () => answer);
            assert.equal(await panelText(page), "Loading…");
            await pick(page, "Ground Truth");
            await pick(page, "OCR");
            await pick(page, "pypdf");
            await shownText(page);
            assert.equal(timesAsked(path), 1);
            // The slow answer must not take the place of the text picked last.
            answer(text("late"));
            await until("the slow text", () => page.run(() => document.querySelector("#ocr pre")));
            assert.equal(await shownText(page), markdown("pypdf"));
            await pick(page, "OCR");
            assert.equal(await shownText(page), "late");
        }));

    it("shows why a text failed, tries again when it is picked again, and keeps the rest", () =>
        onDocument(FULL, async (page) => {
            answers[`/documents/${FULL}/renditions/ocr`] = () =>
                Response.json({ detail: "the disk is <gone>" }, { status: 500 });
            await pick(page, "OCR");
            await until("the error", async () => (await panelText(page)).includes("the disk is <gone>"));
            await pick(page, "pypdf");
            assert.equal(await shownText(page), markdown("pypdf"));
            answers = {};
            await pick(page, "OCR");
            assert.equal(await shownText(page), markdown("ocr"));
        }));

    it("shows an error too when the UI itself does not answer, and tries again", () =>
        onDocument(FULL, async (page) => {
            const offline = (on) => page.send("Network.emulateNetworkConditions", {
                offline: on, latency: 0, downloadThroughput: -1, uploadThroughput: -1,
            });
            await page.send("Network.enable");
            await offline(true);
            await pick(page, "OCR");
            await until("the error", async () => /could not be loaded/.test(await panelText(page)));
            await offline(false);
            await pick(page, "OCR");
            assert.equal(await shownText(page), markdown("ocr"));
        }));

    it("does not take the UI's own error page for a text", () => onDocument(FULL, async (page) => {
        await page.run(() => {
            window.fetch = async () => new Response("<pre>Server Error</pre>", { status: 500 });
        });
        await pick(page, "OCR");
        await until("the end of loading", async () => await panelText(page) !== "Loading…");
        assert.match(await panelText(page), /could not be loaded: the UI returned 500/);
        // The error takes the place of "Loading…".
        assert.deepEqual(await page.run(() => [...document.querySelector("#ocr").children].map((part) =>
            [part.className, part.innerText])), [["error", "The text could not be loaded: the UI returned 500"]]);
    }));

    for (const [name, width, height] of [["beside", 1400, 900], ["beside", 1920, 950], ["below", 600, 900]]) {
        it(`scrolls a text in its own box ${name} the PDF, which stays where it is, at ${width} px`, () =>
            onDocument(FULL, async (page) => {
                await pick(page, "OCR");
                await shownText(page);
                const before = await layout(page);
                const { pdf, card, clientWidth } = before;
                if (name === "beside") {
                    assert.ok(pdf.right <= card.left, "side by side");
                    assert.ok(card.width <= 0.4 * clientWidth, `the panel is ${card.width} px wide`);
                    assert.equal(card.height, pdf.height, "the text uses the whole height");
                    assert.ok(card.width > 0.38 * clientWidth, `the panel is only ${card.width} px wide`);
                    assert.ok(card.bottom <= before.clientHeight && before.scrollHeight <= before.clientHeight);
                } else {
                    assert.ok(pdf.bottom <= card.top, "below");
                    assert.ok((await textBox(page)).height <= pdf.height, "no higher than the PDF");
                }
                assert.equal(before.scrollWidth, clientWidth);
                await scrollText(page, 1e6);
                const { top, bottom, lastLine } = await textBox(page);
                assert.ok(lastLine > top && lastLine <= bottom, "the end of the text can be scrolled to");
                assert.deepEqual(await layout(page), before);
            }, windowSize(width, height)));
    }

    it("gives a text of short lines the same width as any other", () => onDocument(FULL, async (page) => {
        answers[`/documents/${FULL}/renditions/pypdf`] = () => text("short\n");
        await pick(page, "OCR");
        await shownText(page);
        const { width } = (await layout(page)).card;
        await pick(page, "pypdf");
        await shownText(page);
        assert.equal((await layout(page)).card.width, width);
    }, windowSize(1400, 900)));

    it("keeps the reader's place in each text", () => onDocument(FULL, async (page) => {
        await pick(page, "OCR");
        await shownText(page);
        await scrollText(page, 1500);
        await pick(page, "pypdf");
        await shownText(page);
        assert.equal(await textPlace(page), 0, "another text starts at its top");
        await scrollText(page, 700);
        await pick(page, "OCR");
        assert.equal(await textPlace(page), 1500);
        await pick(page, "Ground Truth");
        await pick(page, "pypdf");
        assert.equal(await textPlace(page), 700);
    }));

    for (const [what, doi] of [["Ground Truth", NO_GROUND_TRUTH], ["PDF", NO_PDF]]) {
        it(`shows the Renditions of a Document without ${what}, and says which one is missing`, () =>
            onDocument(doi, async (page) => {
                await pick(page, "OCR with figures");
                await until("the answer", async () => await panelText(page) !== "Loading…");
                assert.equal(await panelText(page), "No OCR with figures Rendition for this Document");
                await pick(page, "pypdf");
                assert.equal(await shownText(page), markdown("pypdf"));
            }));
    }

    it("can be switched with the keyboard", () => onDocument(FULL, async (page) => {
        const press = async (key, code, text) => {
            const event = { key, code: key, windowsVirtualKeyCode: code };
            await page.send("Input.dispatchKeyEvent", { type: "keyDown", text, ...event });
            await page.send("Input.dispatchKeyEvent", { type: "keyUp", ...event });
        };
        await page.run(() => document.querySelector('[role="group"] button').focus());
        await press("Tab", 9);
        await press("Tab", 9);
        await press("Enter", 13, "\r");
        assert.equal(await shownText(page), markdown("ocr"));
        assert.equal((await switchState(page)).OCR, "true");
    }));

    it("starts each text at the page in the address when it is first picked", () =>
        onDocument(FULL, async (page) => {
            for (const [name, rendition] of [["pypdf", "pypdf"], ["OCR", "ocr"], ["OCR with figures", "ocr_figures"]]) {
                await pick(page, name);
                assert.equal(await shownText(page), markdown(rendition));
                assert.equal(await topLine(page), "## Page 3");
            }
            assert.match(await page.run(() => document.querySelector("iframe").src), /#page=3&/);
        }, undefined, "?page=3"));

    it("starts at the page in the address when a text was left before it had loaded", () =>
        onDocument(FULL, async (page) => {
            let answer;
            answers[`/documents/${FULL}/renditions/ocr`] = () => new Promise((resolve) => { answer = resolve; });
            await pick(page, "OCR");
            await until("the request", () => answer);
            await pick(page, "pypdf");
            await shownText(page);
            await scrollText(page, 100);
            answer(text(markdown("ocr")));
            await until("the slow text", () => page.run(() => document.querySelector("#ocr pre")));
            assert.equal(await textPlace(page), 100, "the text on show does not move");
            await pick(page, "OCR");
            assert.equal(await topLine(page), "## Page 3");
        }, undefined, "?page=3"));

    it("starts at the page in the address when a text loads after an error", () =>
        onDocument(FULL, async (page) => {
            answers[`/documents/${FULL}/renditions/ocr`] = () => Response.json({ detail: "gone" }, { status: 500 });
            await pick(page, "OCR");
            await until("the error", async () => (await panelText(page)).includes("gone"));
            await pick(page, "Ground Truth");
            answers = {};
            await pick(page, "OCR");
            await shownText(page);
            assert.equal(await topLine(page), "## Page 3");
        }, undefined, "?page=3"));

    it("keeps the reader's place in a text that started at the page in the address", () =>
        onDocument(FULL, async (page) => {
            await pick(page, "OCR");
            await shownText(page);
            for (const place of [1500, 0]) { // the top is a place too
                await scrollText(page, place);
                await pick(page, "pypdf");
                await shownText(page);
                assert.equal(await topLine(page), "## Page 3");
                await pick(page, "OCR");
                assert.equal(await textPlace(page), place);
                await pick(page, "Ground Truth");
                await pick(page, "OCR");
                assert.equal(await textPlace(page), place);
            }
        }, undefined, "?page=3"));

    it("starts at the top without a valid page in the address, or with one that the text lacks", async () => {
        for (const query of ["", "?page=x", "?page=0", "?page=99"]) {
            await onDocument(FULL, async (page) => {
                await pick(page, "OCR");
                await shownText(page);
                assert.equal(await textPlace(page), 0, query);
            }, undefined, query);
        }
    });

    for (const [width, height] of [[600, 900], [1400, 900]]) {
        it(`moves only the text's box to the page in the address, at ${width} px`, () =>
            onDocument(FULL, async (page) => {
                const before = await layout(page);
                await pick(page, "OCR");
                await shownText(page);
                assert.ok(await textPlace(page) > 0);
                assert.deepEqual(await page.run(() => [scrollX, scrollY]), [0, 0]);
                assert.equal((await layout(page)).pdf.top, before.pdf.top);
            }, windowSize(width, height), "?page=3"));
    }

    it("does not move a scrolled narrow window while a text loads, nor when it has", () =>
        onDocument(FULL, async (page) => {
            let answer;
            answers[`/documents/${FULL}/renditions/ocr`] = () => new Promise((resolve) => { answer = resolve; });
            const place = await scrollToSwitch(page);
            assert.ok(place > 900, "the switch is at the top of the window");
            await pick(page, "OCR");
            await until("the request", () => answer);
            assert.equal(await panelText(page), "Loading…");
            assert.equal(await windowPlace(page), place);
            answer(text(markdown("ocr")));
            await shownText(page);
            assert.equal(await windowPlace(page), place);
        }, windowSize(600, 900)));

    for (const [what, status] of [["is missing", 404], ["failed", 500]]) {
        it(`does not move a scrolled narrow window when a text ${what}`, () => onDocument(FULL, async (page) => {
            answers[`/documents/${FULL}/renditions/ocr`] = () => Response.json({ detail: "gone" }, { status });
            const place = await scrollToSwitch(page);
            await pick(page, "OCR");
            await until("the answer", async () => await panelText(page) !== "Loading…");
            assert.equal(await windowPlace(page), place);
        }, windowSize(600, 900)));
    }

    it("does not move a phone's window when only the last button is still in it", () =>
        onDocument(FULL, async (page) => {
            const place = await page.run(() => {
                const [first, , , last] = [...document.querySelectorAll('[role="group"] button')]
                    .map((button) => button.getBoundingClientRect());
                scrollBy(0, last.top);
                return first.bottom < last.top && scrollY;
            });
            assert.ok(place > 0, "the buttons take two lines");
            answers[`/documents/${FULL}/renditions/ocr_figures`] = () => Response.json({}, { status: 404 });
            await pick(page, "OCR with figures");
            await until("the answer", async () => await panelText(page) !== "Loading…");
            assert.equal(await windowPlace(page), place);
        }, windowSize(375, 800)));

    it("does not move a scrolled narrow window on the way back to a short Ground Truth", () =>
        onDocument(NO_PDF, async (page) => {
            const height = () => page.run(() => document.querySelector(".document-view .card").offsetHeight);
            await pick(page, "Ground Truth");
            assert.ok(await height() < 400, "the card is only as high as the values until a text is picked");
            await pick(page, "pypdf");
            await shownText(page);
            const place = await scrollToSwitch(page);
            await pick(page, "Ground Truth");
            assert.equal(await windowPlace(page), place);
        }, windowSize(600, 900)));

    it("shows the PDF without JavaScript, and says that the values need it", async () => {
        const page = await ui.page();
        try {
            asked = [];
            answers = {};
            await page.send("Emulation.setScriptExecutionDisabled", { value: true });
            await page.open(`/document/view/${FULL}/`);
            assert.ok((await layout(page)).pdf.height > 0);
            const text = await valuesText(page);
            assert.match(text, /loaded with JavaScript, which is turned off/);
            assert.doesNotMatch(text, /Loading/);
            const card = await page.run(() => document.querySelector(".document-view .card").innerText);
            assert.match(card, /^Ground Truth\s+GET \/ground-truth/);
            assert.ok(!(await page.run(() => document.querySelector('[role="group"]').checkVisibility())), "no switch");
        } finally {
            await page.close();
        }
    });
});
