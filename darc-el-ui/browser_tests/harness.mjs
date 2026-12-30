// Runs the UI's pages in a real browser: a fake backend, the Django UI on free ports, and headless
// Chrome driven over its DevTools protocol. Needs Node 22+ and Chrome; installs nothing.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const UI_DIR = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const LOAD_TIMEOUT_MS = 20_000;

// By default Ctrl+C ends Node without its "exit" event, on which start() cleans up.
for (const signal of ["SIGINT", "SIGTERM"]) process.once(signal, () => process.exit(1));

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** The first truthy result of `attempt`, which is repeated until then. */
export async function until(what, attempt) {
    const deadline = Date.now() + LOAD_TIMEOUT_MS;
    while (Date.now() < deadline) {
        try {
            const result = await attempt();
            if (result) return result;
        } catch { /* not there yet */ }
        await sleep(100);
    }
    throw new Error(`timed out waiting for ${what}`);
}

const listen = (server) =>
    new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server.address().port)));

async function freePort() {
    const server = http.createServer();
    const port = await listen(server);
    await new Promise((resolve) => server.close(resolve));
    return port;
}

function chromePath() {
    const candidates = process.env.CHROME ? [process.env.CHROME] : [
        "C:/Program Files/Google/Chrome/Application/chrome.exe",
        "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ];
    const found = candidates.find((candidate) => fs.existsSync(candidate));
    if (!found) throw new Error("Chrome not found; set CHROME to its executable");
    return found;
}

let python; // the project's interpreter, so the server is our child and not uv's
const pythonPath = () => (python ??= execFileSync(
    "uv", ["run", "python", "-c", "import sys; print(sys.executable)"], { cwd: UI_DIR, encoding: "utf8" },
).trim());

// Django's development server without `runserver`, which would create an empty db.sqlite3.
const SERVE = `
import os, sys
os.environ["DJANGO_SETTINGS_MODULE"] = "darc_el_ui.settings"
from django.contrib.staticfiles.handlers import StaticFilesHandler
from django.core.servers.basehttp import run
from django.core.wsgi import get_wsgi_application
run("127.0.0.1", int(sys.argv[1]), StaticFilesHandler(get_wsgi_application()), threading=True)
`;

/** Start the UI and a browser. `routes(method, path)` answers the UI's backend calls with a JSON
 * value, a Buffer that holds a PDF, a Response for anything else, or undefined for a 404; or with a
 * promise of one of these. */
export async function start(routes) {
    const backend = http.createServer(async (request, response) => {
        request.resume();
        const body = await routes(request.method, request.url.split("?")[0]);
        if (body instanceof Response) {
            response.writeHead(body.status, Object.fromEntries(body.headers));
            return response.end(await body.text());
        }
        const pdf = Buffer.isBuffer(body);
        response.writeHead(body === undefined ? 404 : 200, {
            "content-type": pdf ? "application/pdf" : "application/json",
        });
        response.end(pdf ? body : JSON.stringify(body ?? { detail: "not in the fake backend" }));
    });
    const backendPort = await listen(backend);
    const uiPort = await freePort();
    const origin = `http://127.0.0.1:${uiPort}`;
    const profile = fs.mkdtempSync(path.join(os.tmpdir(), "darc-el-chrome-"));
    const processes = [];
    const removeProfile = () =>
        fs.rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
    // For an interrupted run, which skips the tests' `after`; an exit handler cannot wait.
    const abandon = () => {
        processes.forEach((child) => child.kill());
        removeProfile();
    };
    process.once("exit", abandon);
    const stop = async () => {
        await Promise.all(processes.map((child) => new Promise((resolve) => {
            if (child.exitCode !== null || child.signalCode !== null) return resolve();
            child.once("exit", resolve);
            child.kill();
        })));
        backend.closeAllConnections();
        backend.close();
        removeProfile();
        process.off("exit", abandon);
    };

    try {
        processes.push(spawn(pythonPath(), ["-c", SERVE, String(uiPort)], {
            cwd: UI_DIR,
            stdio: "ignore",
            env: { ...process.env, BACKEND_BASE_URL: `http://127.0.0.1:${backendPort}` },
        }));
        // Without the back/forward cache Back loads the page again and restores its form fields.
        processes.push(spawn(chromePath(), [
            "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
            "--no-first-run", "--disable-features=BackForwardCache", "--window-size=1500,1000", "about:blank",
        ], { stdio: "ignore" }));
        const [port, browserPath] = await until("Chrome", () => {
            const lines = fs.readFileSync(path.join(profile, "DevToolsActivePort"), "utf8").split("\n");
            return lines.length > 1 && lines;
        });
        await until("the UI", async () => (await fetch(origin)).ok);
        const browser = await connect(`ws://127.0.0.1:${port}${browserPath}`);
        const page = () => openPage(browser, port, origin);
        /** Run `body` on a fresh tab with `path` open, and check that the page raised no JavaScript
         * error; `prepare` sees the tab first. */
        const visit = async (path, body, prepare = () => {}) => {
            const tab = await page();
            try {
                await prepare(tab);
                await tab.open(path);
                await body(tab);
                assert.deepEqual(tab.errors, []);
            } finally {
                await tab.close();
            }
        };
        return { stop, page, visit };
    } catch (error) {
        await stop();
        throw error;
    }
}

/** A DevTools connection: send(method, params), and on[method] to handle an event. */
async function connect(url) {
    const socket = new WebSocket(url);
    await new Promise((resolve, reject) => {
        socket.onopen = resolve;
        socket.onerror = () => reject(new Error(`cannot connect to ${url}`));
    });
    const pending = new Map();
    const on = {};
    let lastId = 0;
    socket.onmessage = ({ data }) => {
        const message = JSON.parse(data);
        if (!message.id) return on[message.method]?.(message.params);
        const { resolve, reject } = pending.get(message.id);
        pending.delete(message.id);
        if (message.error) reject(new Error(message.error.message));
        else resolve(message.result);
    };
    // Without this a crashed browser would leave the tests waiting forever.
    let closed = false;
    socket.onclose = () => {
        closed = true;
        pending.forEach(({ reject }) => reject(new Error("the browser closed the connection")));
        pending.clear();
    };
    const send = (method, params = {}) => new Promise((resolve, reject) => {
        if (closed) return reject(new Error("the browser closed the connection"));
        pending.set(++lastId, { resolve, reject });
        socket.send(JSON.stringify({ id: lastId, method, params }));
    });
    return { send, on, close: () => socket.close() };
}

/** A tab with storage of its own. */
async function openPage(browser, port, origin) {
    const { browserContextId } = await browser.send("Target.createBrowserContext");
    const { targetId } = await browser.send("Target.createTarget", { url: "about:blank", browserContextId });
    const { send, on, close } = await connect(`ws://127.0.0.1:${port}/devtools/page/${targetId}`);
    const dialogs = [];
    const errors = [];
    let loaded = () => {};
    on["Page.loadEventFired"] = () => loaded();
    on["Page.javascriptDialogOpening"] = ({ message }) => {
        dialogs.push(message);
        send("Page.handleJavaScriptDialog", { accept: false });
    };
    on["Runtime.exceptionThrown"] = ({ exceptionDetails }) =>
        errors.push(exceptionDetails.exception?.description ?? exceptionDetails.text);
    await send("Page.enable");
    await send("Runtime.enable");

    const page = {
        send,
        dialogs, // the messages of the dialogs shown; every one is cancelled
        errors, // uncaught JavaScript errors
        /** Run a function in the page, with JSON arguments, and return its result. */
        async run(fn, ...args) {
            const { result, exceptionDetails } = await send("Runtime.evaluate", {
                expression: `(${fn})(...${JSON.stringify(args)})`, returnByValue: true,
            });
            if (exceptionDetails) throw new Error(exceptionDetails.exception.description);
            return result.value;
        },
        /** Do something that loads a page, and wait for it; without an action, for the next load. */
        async loads(action = () => {}) {
            let timer;
            const load = new Promise((resolve, reject) => {
                loaded = resolve;
                timer = setTimeout(() => reject(new Error("no page load")), LOAD_TIMEOUT_MS);
            });
            await Promise.all([load, action()]).finally(() => clearTimeout(timer));
            await sleep(100); // the pageshow event follows the load event
        },
        click: (selector) => page.run((css) => document.querySelector(css).click(), selector),
        open: (url) => page.loads(() => send("Page.navigate", { url: origin + url })),
        async close() {
            close();
            await browser.send("Target.disposeBrowserContext", { browserContextId });
        },
    };
    return page;
}
