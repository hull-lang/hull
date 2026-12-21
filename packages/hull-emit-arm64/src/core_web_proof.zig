//! Pure Layer 1 M73 Direct Zero-Dylib ARM64 Mach-O Full-Stack HTML+CSS+JS App Compiler Proof.
//! Compiles `core_web_emit_src.SLAB_WEB_CORE_SOURCE` directly into a standalone Apple Silicon
//! ARM64 Mach-O CLI binary (`./slab-arm64-web <any-file.hull>`) with ZERO embedded source,
//! ZERO dylib dependencies, and live headless Chrome (`--headless=new`) CDP verification helpers.

const std = @import("std");
const cg = @import("core_codegen.zig");
const web_src = @import("core_web_emit_src.zig");

pub const SLAB_WEB_CORE_SOURCE = web_src.SLAB_WEB_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 262_144;
pub const DEFAULT_CLI_OUT_BUF: usize = 524_288;

/// Compiles `SLAB_WEB_CORE_SOURCE` into a single standalone general-purpose native ARM64 CLI
/// web app compiler executable (`./slab-arm64-web <any-file.hull>`) with ZERO embedded source.
pub fn compileNativeWebCliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_WEB_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_html",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Extracts the inline `<script type="module">...</script>` source from an emitted HTML document
/// so it can also be syntax-checked directly via `node --check`.
pub fn extractModuleScript(html: []const u8) ?[]const u8 {
    const open_tag = "<script type=\"module\">\n";
    const close_tag = "</script>";
    const start_idx = std.mem.indexOf(u8, html, open_tag) orelse return null;
    const body_start = start_idx + open_tag.len;
    const end_rel = std.mem.indexOf(u8, html[body_start..], close_tag) orelse return null;
    return html[body_start .. body_start + end_rel];
}

/// Self-contained Node ES module harness that serves `<dir>` over loopback HTTP and runs live
/// headless Chrome (`--headless=new`) via CDP over Node's built-in `WebSocket` against both
/// `counter.html` and `flow.html`, asserting 0 console errors, 0 JS exceptions, live DOM
/// rendering, and real DOM button clicks mutating the SoA TypedArray slabs.
pub const CHROME_VERIFY_SCRIPT =
    \\import assert from "node:assert/strict";
    \\import { spawn } from "node:child_process";
    \\import fs from "node:fs";
    \\import http from "node:http";
    \\import path from "node:path";
    \\
    \\const proofDir = path.resolve(process.argv[1]);
    \\const chromeBin = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
    \\const profileDir = path.join(proofDir, "chrome-profile-" + process.pid);
    \\fs.rmSync(profileDir, { recursive: true, force: true });
    \\fs.mkdirSync(profileDir, { recursive: true });
    \\
    \\const server = http.createServer((req, res) => {
    \\  const name = path.basename((req.url || "/").split("?")[0]);
    \\  const filePath = path.join(proofDir, name);
    \\  if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
    \\    res.writeHead(404);
    \\    res.end("not found");
    \\    return;
    \\  }
    \\  res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    \\  res.end(fs.readFileSync(filePath));
    \\});
    \\
    \\await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
    \\const port = server.address().port;
    \\const baseUrl = `http://127.0.0.1:${port}`;
    \\
    \\const chrome = spawn(
    \\  chromeBin,
    \\  [
    \\    "--headless=new",
    \\    "--disable-gpu",
    \\    "--no-first-run",
    \\    "--no-default-browser-check",
    \\    "--remote-debugging-port=0",
    \\    `--user-data-dir=${profileDir}`,
    \\    "about:blank",
    \\  ],
    \\  { stdio: ["ignore", "pipe", "pipe"] },
    \\);
    \\
    \\let ws = null;
    \\try {
    \\  const wsBrowserUrl = await new Promise((resolve, reject) => {
    \\    let stderr = "";
    \\    const timer = setTimeout(() => reject(new Error("Chrome startup timeout: " + stderr)), 15000);
    \\    chrome.stderr.on("data", (chunk) => {
    \\      stderr += chunk.toString();
    \\      const m = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
    \\      if (m) {
    \\        clearTimeout(timer);
    \\        resolve(m[1]);
    \\      }
    \\    });
    \\    chrome.once("exit", (code) => {
    \\      clearTimeout(timer);
    \\      reject(new Error(`Chrome exited early (${code}): ${stderr}`));
    \\    });
    \\  });
    \\
    \\  const debugPort = new URL(wsBrowserUrl).port;
    \\  let pageTarget = null;
    \\  for (let attempt = 0; attempt < 40; attempt++) {
    \\    const list = await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json();
    \\    pageTarget = list.find((t) => t.type === "page" && t.webSocketDebuggerUrl);
    \\    if (pageTarget) break;
    \\    await new Promise((r) => setTimeout(r, 50));
    \\  }
    \\  assert.ok(pageTarget, "No headless Chrome page target found");
    \\
    \\  ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
    \\  await new Promise((resolve, reject) => {
    \\    ws.addEventListener("open", resolve, { once: true });
    \\    ws.addEventListener("error", reject, { once: true });
    \\  });
    \\
    \\  let nextId = 1;
    \\  const pending = new Map();
    \\  let consoleErrors = [];
    \\  let jsErrors = [];
    \\  let loadResolve = null;
    \\
    \\  ws.addEventListener("message", (ev) => {
    \\    const msg = JSON.parse(String(ev.data));
    \\    if (msg.id && pending.has(msg.id)) {
    \\      const { resolve, reject } = pending.get(msg.id);
    \\      pending.delete(msg.id);
    \\      if (msg.error) reject(new Error(JSON.stringify(msg.error)));
    \\      else resolve(msg.result);
    \\      return;
    \\    }
    \\    if (msg.method === "Page.loadEventFired" && loadResolve) {
    \\      const r = loadResolve;
    \\      loadResolve = null;
    \\      r();
    \\    } else if (msg.method === "Runtime.exceptionThrown") {
    \\      jsErrors.push(msg.params?.exceptionDetails?.text || "exception");
    \\    } else if (msg.method === "Runtime.consoleAPICalled" && msg.params?.type === "error") {
    \\      consoleErrors.push(JSON.stringify(msg.params.args || []));
    \\    } else if (msg.method === "Log.entryAdded" && msg.params?.entry?.level === "error") {
    \\      consoleErrors.push(msg.params.entry.text || "log error");
    \\    }
    \\  });
    \\
    \\  function send(method, params = {}) {
    \\    const id = nextId++;
    \\    return new Promise((resolve, reject) => {
    \\      pending.set(id, { resolve, reject });
    \\      ws.send(JSON.stringify({ id, method, params }));
    \\    });
    \\  }
    \\
    \\  async function evalJson(expression) {
    \\    const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    \\    if (r.exceptionDetails) {
    \\      throw new Error("Eval exception: " + JSON.stringify(r.exceptionDetails));
    \\    }
    \\    return r.result.value;
    \\  }
    \\
    \\  async function openPage(fileName) {
    \\    consoleErrors = [];
    \\    jsErrors = [];
    \\    const loaded = new Promise((resolve, reject) => {
    \\      const t = setTimeout(() => reject(new Error("Page load timeout: " + fileName)), 10000);
    \\      loadResolve = () => {
    \\        clearTimeout(t);
    \\        resolve();
    \\      };
    \\    });
    \\    await send("Page.navigate", { url: `${baseUrl}/${fileName}` });
    \\    await loaded;
    \\    for (let i = 0; i < 40; i++) {
    \\      if (await evalJson("Boolean(window.__SLAB__)")) break;
    \\      await new Promise((r) => setTimeout(r, 25));
    \\    }
    \\    assert.equal(await evalJson("Boolean(window.__SLAB__)"), true, fileName + " missing window.__SLAB__");
    \\  }
    \\
    \\  await send("Page.enable");
    \\  await send("Runtime.enable");
    \\  await send("Log.enable");
    \\
    \\  // 1. Verify counter.html live in headless Chrome
    \\  await openPage("counter.html");
    \\  const counterRes = await evalJson(`(() => {
    \\    const b = window.__SLAB__;
    \\    const cell = document.querySelector('[data-cell="Counter.value"]');
    \\    const incBtn = document.querySelector('button[data-action="increment"]');
    \\    const rstBtn = document.querySelector('button[data-action="reset"]');
    \\    const before = b.TABLES.Counter.value[0];
    \\    const domBefore = cell.textContent;
    \\    incBtn.click();
    \\    const afterInc = b.TABLES.Counter.value[0];
    \\    const domAfterInc = cell.textContent;
    \\    rstBtn.click();
    \\    const afterReset = b.TABLES.Counter.value[0];
    \\    const domAfterReset = cell.textContent;
    \\    return {
    \\      capacity: b.TABLES.Counter.capacity,
    \\      tableNames: b.TABLE_NAMES,
    \\      actionNames: b.ACTION_NAMES,
    \\      slabBytes: b.totalSlabBytes(),
    \\      before,
    \\      domBefore,
    \\      afterInc,
    \\      domAfterInc,
    \\      afterReset,
    \\      domAfterReset,
    \\    };
    \\  })()`);
    \\  assert.equal(consoleErrors.length, 0, "counter.html console errors: " + JSON.stringify(consoleErrors));
    \\  assert.equal(jsErrors.length, 0, "counter.html JS errors: " + JSON.stringify(jsErrors));
    \\  assert.equal(counterRes.capacity, 1);
    \\  assert.deepStrictEqual(counterRes.tableNames, ["Counter"]);
    \\  assert.deepStrictEqual(counterRes.actionNames, ["increment", "reset"]);
    \\  assert.equal(counterRes.slabBytes, 8);
    \\  assert.equal(counterRes.before, 0);
    \\  assert.equal(counterRes.domBefore, "0");
    \\  assert.equal(counterRes.afterInc, 1);
    \\  assert.equal(counterRes.domAfterInc, "1");
    \\  assert.equal(counterRes.afterReset, 0);
    \\  assert.equal(counterRes.domAfterReset, "0");
    \\
    \\  // 2. Verify flow.html live in headless Chrome
    \\  await openPage("flow.html");
    \\  const flowRes = await evalJson(`(() => {
    \\    const b = window.__SLAB__;
    \\    const cards = Array.from(document.querySelectorAll('article[data-table]')).map((e) => e.dataset.table);
    \\    const btns = Array.from(document.querySelectorAll('button[data-action]')).map((e) => e.dataset.action);
    \\    const vxCell = document.querySelector('[data-cell="Particles.vx"]');
    \\    document.querySelector('button[data-action="set_vortex"]').click();
    \\    const afterSet = b.TABLES.Particles.vx[0];
    \\    const domAfterSet = vxCell.textContent;
    \\    document.querySelector('button[data-action="reset_particles"]').click();
    \\    const afterReset = b.TABLES.Particles.vx[0];
    \\    const domAfterReset = vxCell.textContent;
    \\    return {
    \\      tableNames: b.TABLE_NAMES,
    \\      cards,
    \\      actionNames: b.ACTION_NAMES,
    \\      btns,
    \\      slabBytes: b.totalSlabBytes(),
    \\      afterSet,
    \\      domAfterSet,
    \\      afterReset,
    \\      domAfterReset,
    \\    };
    \\  })()`);
    \\  assert.equal(consoleErrors.length, 0, "flow.html console errors: " + JSON.stringify(consoleErrors));
    \\  assert.equal(jsErrors.length, 0, "flow.html JS errors: " + JSON.stringify(jsErrors));
    \\  assert.deepStrictEqual(flowRes.tableNames, ["Particles", "FieldGrid", "FlowHud"]);
    \\  assert.deepStrictEqual(flowRes.cards, ["Particles", "FieldGrid", "FlowHud"]);
    \\  assert.equal(flowRes.actionNames.length, 5);
    \\  assert.equal(flowRes.btns.length, 5);
    \\  assert.equal(flowRes.slabBytes, 1572882);
    \\  assert.equal(flowRes.afterSet, 1);
    \\  assert.equal(flowRes.domAfterSet, "1");
    \\  assert.equal(flowRes.afterReset, 0);
    \\  assert.equal(flowRes.domAfterReset, "0");
    \\
    \\  console.log(JSON.stringify({
    \\    ok: true,
    \\    counter: {
    \\      capacity: counterRes.capacity,
    \\      before: counterRes.before,
    \\      afterInc: counterRes.afterInc,
    \\      afterReset: counterRes.afterReset,
    \\      slabBytes: counterRes.slabBytes,
    \\      consoleErrors: 0,
    \\      jsErrors: 0,
    \\    },
    \\    flow: {
    \\      tables: flowRes.cards.length,
    \\      actions: flowRes.btns.length,
    \\      slabBytes: flowRes.slabBytes,
    \\      afterSet: flowRes.afterSet,
    \\      afterReset: flowRes.afterReset,
    \\      consoleErrors: 0,
    \\      jsErrors: 0,
    \\    },
    \\  }));
    \\} finally {
    \\  try { if (ws) ws.close(); } catch {}
    \\  server.close();
    \\  chrome.kill("SIGTERM");
    \\  await new Promise((resolve) => {
    \\    const t = setTimeout(() => { chrome.kill("SIGKILL"); resolve(); }, 3000);
    \\    chrome.once("exit", () => { clearTimeout(t); resolve(); });
    \\  });
    \\  try { fs.rmSync(profileDir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }); } catch {}
    \\}
;
