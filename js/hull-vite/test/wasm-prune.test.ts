import { describe, expect, test } from "bun:test";
import { chmodSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { build as viteBuild, createServer as createViteServer } from "vite";
import { hull } from "../src/plugin";
import type { HullTreeShakeWasmConfig } from "../src/wasm_prune";

const REPO_ROOT = resolve(import.meta.dir, "..", "..", "..");
const HULL_BIN = resolve(REPO_ROOT, "zig-out", "bin", "hull");

const SAMPLE_SIM = `hull Bodies[16] {
  x: [16]f32
  y: [16]f32
}

fn helper_scale(v: f32) -> f32 {
  return v * 2.0
}

fn dead_trig(v: f32) -> f32 {
  return sin(v) + cos(v) + exp(v) + atan2(v, 1.0) + pow(v, 2.0)
}

pub action step(b: mut Bodies, dt: f32) {
  b.x[0] = b.x[0] + helper_scale(dt)
}

pub action debug_trig(b: mut Bodies, v: f32) {
  b.y[0] = dead_trig(v)
}

pub action reset_all(b: mut Bodies) {
  b.x[0] = 0.0
  b.y[0] = 0.0
}
`;

const OTHER_SIM = `hull Counter[4] {
  n: [4]i32
}

pub action tick(c: mut Counter) {
  c.n[0] = c.n[0] + 1
}

pub action unused_other(c: mut Counter) {
  c.n[0] = 0
}
`;

interface BuildSummary {
  readonly wasmAssets: ReadonlyMap<string, Uint8Array>;
  readonly jsCode: string;
}

function fnv1a64Hex(bytes: Uint8Array): string {
  let h = 0xcbf29ce484222325n;
  const prime = 0x00000100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < bytes.length; i++) {
    h ^= BigInt(bytes[i] ?? 0);
    h = (h * prime) & mask;
  }
  return h.toString(16).padStart(16, "0");
}

function singleWasmAsset(summary: BuildSummary): { readonly fileName: string; readonly bytes: Uint8Array } {
  const entries = Array.from(summary.wasmAssets.entries());
  expect(entries.length).toBe(1);
  const first = entries[0];
  if (!first) throw new Error("expected 1 wasm asset");
  return { fileName: first[0], bytes: first[1] };
}

async function runBundle(opts: {
  readonly tmpDir: string;
  readonly entryCode: string;
  readonly extraFiles?: Readonly<Record<string, string>>;
  readonly shakeWasm?: HullTreeShakeWasmConfig;
  readonly minify?: boolean;
  readonly hullBin?: string;
}): Promise<BuildSummary> {
  rmSync(opts.tmpDir, { recursive: true, force: true });
  mkdirSync(join(opts.tmpDir, "src"), { recursive: true });
  writeFileSync(join(opts.tmpDir, "src", "sim.hull"), SAMPLE_SIM, "utf8");
  writeFileSync(join(opts.tmpDir, "src", "main.ts"), opts.entryCode, "utf8");
  if (opts.extraFiles) {
    for (const [rel, content] of Object.entries(opts.extraFiles)) {
      const full = join(opts.tmpDir, rel);
      mkdirSync(resolve(full, ".."), { recursive: true });
      writeFileSync(full, content, "utf8");
    }
  }
  writeFileSync(
    join(opts.tmpDir, "index.html"),
    '<!doctype html><html><body><script type="module" src="/src/main.ts"></script></body></html>',
    "utf8",
  );

  const pluginOpts = {
    hullBin: opts.hullBin ?? HULL_BIN,
    dts: false as const,
    ...(opts.shakeWasm !== undefined ? { shakeWasm: opts.shakeWasm } : {}),
  };

  const result = await viteBuild({
    root: opts.tmpDir,
    configFile: false,
    logLevel: "silent",
    build: {
      write: false,
      minify: opts.minify ?? true,
    },
    plugins: [hull(pluginOpts)],
    worker: {
      plugins: () => [hull(pluginOpts)],
    },
  });

  const outputs = Array.isArray(result) ? result : [result];
  const wasmAssets = new Map<string, Uint8Array>();
  let jsCode = "";
  for (const out of outputs) {
    if (!("output" in out)) continue;
    for (const item of out.output) {
      if (item.type === "asset" && item.fileName.endsWith(".wasm")) {
        wasmAssets.set(
          item.fileName,
          item.source instanceof Uint8Array
            ? item.source
            : new Uint8Array(Buffer.from(item.source)),
        );
      } else if (item.type === "chunk" && item.fileName.endsWith(".js")) {
        jsCode += item.code;
      }
    }
  }
  return { wasmAssets, jsCode };
}

function getExportNames(wasmBytes: Uint8Array): string[] {
  const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
    env: { memory: new WebAssembly.Memory({ initial: 2 }) },
  });
  return Object.keys(inst.exports).sort();
}

describe("Layer 1 build-time .hull?wasm tree-shaking in @hull-lang/vite", () => {
  test("default minified build prunes exports, strips SIMD, updates buildHash, emits distinct content-hashed filenames, and executes bit-identically", async () => {
    const tmpFull = "/tmp/hull-vite-prune-full";
    const tmpA = "/tmp/hull-vite-prune-a";
    const tmpB = "/tmp/hull-vite-prune-b";
    const entryA = `import { createProgramStreaming, HULL_LAYOUT } from "./sim.hull?wasm";
async function boot() {
  const prog = await createProgramStreaming();
  prog.actions.step(1.5);
  console.log(prog.tables.Bodies.x[0], HULL_LAYOUT.buildHash);
}
void boot();
`;
    const entryB = `import { createProgramStreaming, HULL_LAYOUT } from "./sim.hull?wasm";
async function boot() {
  const prog = await createProgramStreaming();
  prog.actions.step(1.5);
  prog.actions.reset_all();
  console.log(prog.tables.Bodies.x[0], HULL_LAYOUT.buildHash);
}
void boot();
`;
    try {
      const full = await runBundle({ tmpDir: tmpFull, entryCode: entryA, shakeWasm: false, minify: true });
      const buildA = await runBundle({ tmpDir: tmpA, entryCode: entryA, shakeWasm: true, minify: true });
      const buildB = await runBundle({ tmpDir: tmpB, entryCode: entryB, shakeWasm: true, minify: true });

      const fullWasm = singleWasmAsset(full);
      const wasmA = singleWasmAsset(buildA);
      const wasmB = singleWasmAsset(buildB);

      expect(WebAssembly.validate(wasmA.bytes)).toBe(true);
      expect(WebAssembly.validate(wasmB.bytes)).toBe(true);
      expect(wasmA.bytes.byteLength).toBeLessThan(wasmB.bytes.byteLength);
      expect(wasmB.bytes.byteLength).toBeLessThan(fullWasm.bytes.byteLength);

      // Distinct shaken contents MUST get distinct content-hashed filenames!
      expect(wasmA.fileName).not.toBe(fullWasm.fileName);
      expect(wasmB.fileName).not.toBe(fullWasm.fileName);
      expect(wasmA.fileName).not.toBe(wasmB.fileName);
      expect(buildA.jsCode).toContain(wasmA.fileName);
      expect(buildA.jsCode).not.toContain(fullWasm.fileName);

      // Even under Vite 8 default minification (backtick strings), SIMD payload is stripped and buildHash matches!
      expect(buildA.jsCode.length + 2500).toBeLessThan(full.jsCode.length);
      expect(buildA.jsCode).not.toContain("AGFzbQ");
      expect(buildA.jsCode).toContain(fnv1a64Hex(wasmA.bytes));
      expect(buildB.jsCode).toContain(fnv1a64Hex(wasmB.bytes));

      expect(getExportNames(fullWasm.bytes)).toEqual([
        "debug_trig",
        "hull_reset_authoritative",
        "hull_slab_hash",
        "memory",
        "reset_all",
        "step",
      ]);
      expect(getExportNames(wasmA.bytes)).toEqual(["memory", "step"]);
      expect(getExportNames(wasmB.bytes)).toEqual(["memory", "reset_all", "step"]);

      // Prove bit-exact memory equality between full and shaken execution!
      const fullMem = new WebAssembly.Memory({ initial: 2 });
      const autoMem = new WebAssembly.Memory({ initial: 2 });
      const fullInst = new WebAssembly.Instance(new WebAssembly.Module(fullWasm.bytes), {
        env: { memory: fullMem },
      });
      const autoInst = new WebAssembly.Instance(new WebAssembly.Module(wasmA.bytes), {
        env: { memory: autoMem },
      });
      const fullStep = fullInst.exports.step;
      const autoStep = autoInst.exports.step;
      if (typeof fullStep !== "function" || typeof autoStep !== "function") {
        throw new Error("expected step export");
      }
      fullStep(1.5);
      autoStep(1.5);
      expect(new Uint8Array(autoMem.buffer)).toEqual(new Uint8Array(fullMem.buffer));
      // Also confirm non-zero mutation actually occurred (64 + header bytes).
      const hasNonZero = new Uint8Array(autoMem.buffer).some((b) => b !== 0);
      expect(hasNonZero).toBe(true);
    } finally {
      rmSync(tmpFull, { recursive: true, force: true });
      rmSync(tmpA, { recursive: true, force: true });
      rmSync(tmpB, { recursive: true, force: true });
    }
  });

  test("main thread and Web Worker emit separate content-hashed .wasm assets without overwriting each other", async () => {
    const tmp = "/tmp/hull-vite-prune-worker";
    try {
      const res = await runBundle({
        tmpDir: tmp,
        minify: true,
        shakeWasm: true,
        entryCode: `import { createProgramStreaming } from "./sim.hull?wasm";
const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
async function run() {
  const prog = await createProgramStreaming();
  prog.actions.step(2.0);
  worker.postMessage(prog.tables.Bodies.x[0]);
}
void run();
`,
        extraFiles: {
          "src/worker.ts": `import { createProgramStreaming } from "./sim.hull?wasm";
self.onmessage = async () => {
  const prog = await createProgramStreaming();
  prog.actions.reset_all();
  self.postMessage(prog.tables.Bodies.x[0]);
};
`,
        },
      });

      const entries = Array.from(res.wasmAssets.entries());
      expect(entries.length).toBe(2);
      const exportSets = entries
        .map(([, bytes]) => getExportNames(bytes))
        .sort((a, b) => (a[1] ?? "").localeCompare(b[1] ?? ""));
      expect(exportSets).toEqual([
        ["memory", "reset_all"],
        ["memory", "step"],
      ]);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("preserves embedded SIMD payload when prog.simd or ns['SIMD_WASM_BYTES'] is used", async () => {
    const tmp1 = "/tmp/hull-vite-prune-simd-1";
    const tmp2 = "/tmp/hull-vite-prune-simd-2";
    try {
      const r1 = await runBundle({
        tmpDir: tmp1,
        shakeWasm: true,
        minify: true,
        entryCode: `import { createProgramStreaming } from "./sim.hull?wasm";
async function run() {
  const prog = await createProgramStreaming();
  prog.actions.step(0.5);
  console.log(prog.simd.simd_count_zero_u8(0, 16));
}
void run();
`,
      });
      expect(r1.jsCode).toContain("AGFzbQ");
      expect(getExportNames(singleWasmAsset(r1).bytes)).toEqual(["memory", "step"]);

      const r2 = await runBundle({
        tmpDir: tmp2,
        shakeWasm: true,
        minify: true,
        entryCode: `import * as sim from "./sim.hull?wasm";
async function run() {
  const prog = await sim.createProgramStreaming();
  prog.actions.step(0.5);
  console.log(sim["SIMD_WASM_BYTES"].byteLength);
}
void run();
`,
      });
      expect(r2.jsCode).toContain("AGFzbQ");
    } finally {
      rmSync(tmp1, { recursive: true, force: true });
      rmSync(tmp2, { recursive: true, force: true });
    }
  });

  test("inverted fail-open whitelist keeps all exports across every escape pattern", async () => {
    const cases: ReadonlyArray<readonly [string, string]> = [
      [
        "arrow-return-actions",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(name: string) {
  const prog = await createProgramStreaming();
  const get = () => prog.actions;
  console.log((get() as Record<string, unknown>)[name]);
}
void run("debug_trig");
`,
      ],
      [
        "optional-nullish-actions",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(name: string) {
  const prog = await createProgramStreaming();
  console.log(((prog?.actions ?? {}) as Record<string, unknown>)[name]);
}
void run("debug_trig");
`,
      ],
      [
        "ternary-actions",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(c: boolean) {
  const prog = await createProgramStreaming();
  const a = c ? prog.actions : null;
  console.log(a);
}
void run(true);
`,
      ],
      [
        "alias-of-alias",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(name: string) {
  const prog = await createProgramStreaming();
  const a = prog.actions;
  const b = a;
  console.log((b as Record<string, unknown>)[name]);
}
void run("debug_trig");
`,
      ],
      [
        "array-and-class-field",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run() {
  const prog = await createProgramStreaming();
  class Holder { acts = prog.actions; }
  console.log(new Holder(), [prog.actions]);
}
void run();
`,
      ],
      [
        "in-operator",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(name: string) {
  const prog = await createProgramStreaming();
  console.log(name in prog.actions);
}
void run("debug_trig");
`,
      ],
      [
        "dynamic-prog-index",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(k: string) {
  const prog = await createProgramStreaming();
  console.log((prog as unknown as Record<string, unknown>)[k]);
}
void run("simd");
`,
      ],
      [
        "wasm-url-import",
        `import { wasmUrl } from "./sim.hull?wasm";
console.log(wasmUrl);
`,
      ],
      [
        "param-destructured-actions",
        `import { createProgramStreaming } from "./sim.hull?wasm";
const call = ({ actions }: { actions: Record<string, (v: number) => void> }, n: string) => actions[n]?.(1);
async function run(name: string) {
  const prog = await createProgramStreaming();
  call(prog as unknown as { actions: Record<string, (v: number) => void> }, name);
}
void run("debug_trig");
`,
      ],
      [
        "assign-destructured-actions",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run(name: string) {
  const prog = await createProgramStreaming();
  let actions: Record<string, unknown>;
  ({ actions } = prog as unknown as { actions: Record<string, unknown> });
  console.log(actions[name]);
}
void run("debug_trig");
`,
      ],
      [
        "object-values-prog",
        `import { createProgramStreaming } from "./sim.hull?wasm";
async function run() {
  const prog = await createProgramStreaming();
  console.log(Object.values(prog));
}
void run();
`,
      ],
      [
        "ns-wasm-url",
        `import * as sim from "./sim.hull?wasm";
console.log(sim.wasmUrl);
`,
      ],
      [
        "dynamic-import-wasm-url",
        `async function run() {
  const { wasmUrl } = await import("./sim.hull?wasm");
  console.log(wasmUrl);
}
void run();
`,
      ],
      [
        "return-prog-helper",
        `import { createProgramStreaming } from "./sim.hull?wasm";
export async function make() {
  return { prog: await createProgramStreaming() };
}
void make();
`,
      ],
    ];

    for (const [label, entryCode] of cases) {
      const tmp = `/tmp/hull-vite-prune-escape-${label}`;
      try {
        const res = await runBundle({ tmpDir: tmp, entryCode, shakeWasm: true, minify: true });
        const exports = getExportNames(singleWasmAsset(res).bytes);
        expect(exports).toContain("debug_trig");
        expect(exports).toContain("reset_all");
        if (label === "dynamic-prog-index" || label === "wasm-url-import") {
          expect(res.jsCode).toContain("AGFzbQ");
        }
      } finally {
        rmSync(tmp, { recursive: true, force: true });
      }
    }
  });

  test("supports multi-module keep (flat array & per-module map), rejects empty/unknown keep, and strips columns", async () => {
    const tmpFlat = "/tmp/hull-vite-prune-multi-flat";
    const tmpMap = "/tmp/hull-vite-prune-multi-map";
    const tmpBad = "/tmp/hull-vite-prune-multi-bad";
    const entryCode = `import { createProgramStreaming as bootA, HULL_LAYOUT as layoutA } from "./sim.hull?wasm";
import { createProgramStreaming as bootB } from "./other.hull?wasm";
async function run() {
  const a = await bootA();
  const b = await bootB();
  a.actions.step(1.0);
  b.actions.tick();
  console.log(layoutA.tables.Bodies.totalBytes);
}
void run();
`;
    try {
      const flat = await runBundle({
        tmpDir: tmpFlat,
        entryCode,
        extraFiles: { "src/other.hull": OTHER_SIM },
        shakeWasm: { keep: ["step", "tick"], stripSimd: true, stripColumns: true },
        minify: false,
      });
      const flatExports = Array.from(flat.wasmAssets.values())
        .map(getExportNames)
        .sort((a, b) => (a[1] ?? "").localeCompare(b[1] ?? ""));
      expect(flatExports).toEqual([
        ["memory", "step"],
        ["memory", "tick"],
      ]);
      expect(flat.jsCode).not.toContain("_simdB64");
      expect(flat.jsCode).toContain("columns: Object.freeze({})");

      const mapped = await runBundle({
        tmpDir: tmpMap,
        entryCode,
        extraFiles: { "src/other.hull": OTHER_SIM },
        shakeWasm: { keep: { "sim.hull": ["step", "reset_all"], "other.hull": ["tick"] } },
        minify: true,
      });
      const mappedExports = Array.from(mapped.wasmAssets.values())
        .map(getExportNames)
        .sort((a, b) => a.length - b.length);
      expect(mappedExports).toEqual([
        ["memory", "tick"],
        ["memory", "reset_all", "step"],
      ]);

      // Worker importing only a subset of modules succeeds with shared multi-module keep list & map.
      const tmpWorkerKeep = "/tmp/hull-vite-prune-worker-keep";
      try {
        const wkRes = await runBundle({
          tmpDir: tmpWorkerKeep,
          entryCode: `import { createProgramStreaming as bootA } from "./sim.hull?wasm";
import { createProgramStreaming as bootB } from "./other.hull?wasm";
const w = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
async function run() {
  const a = await bootA();
  const b = await bootB();
  a.actions.step(1.0);
  b.actions.tick();
  w.postMessage(1);
}
void run();
`,
          extraFiles: {
            "src/other.hull": OTHER_SIM,
            "src/worker.ts": `import { createProgramStreaming } from "./sim.hull?wasm";
self.onmessage = async () => {
  const prog = await createProgramStreaming();
  prog.actions.step(1.0);
};
`,
          },
          shakeWasm: { keep: { "sim.hull": ["step"], "other.hull": ["tick"] } },
        });
        expect(wkRes.wasmAssets.size).toBeGreaterThanOrEqual(2);
      } finally {
        rmSync(tmpWorkerKeep, { recursive: true, force: true });
      }

      // Reject empty keep array at plugin construction time.
      expect(() => hull({ hullBin: HULL_BIN, shakeWasm: { keep: [] } })).toThrow(/non-empty/);

      // Reject unknown keep export across all modules.
      await expect(
        runBundle({
          tmpDir: tmpBad,
          entryCode,
          extraFiles: { "src/other.hull": OTHER_SIM },
          shakeWasm: { keep: ["step", "does_not_exist"] },
        }),
      ).rejects.toThrow(/does_not_exist/);
    } finally {
      rmSync(tmpFlat, { recursive: true, force: true });
      rmSync(tmpMap, { recursive: true, force: true });
      rmSync(tmpBad, { recursive: true, force: true });
    }
  });

  test("degrades gracefully with older hull binary in auto mode and fails clearly with explicit options", async () => {
    const tmp = "/tmp/hull-vite-prune-oldbin";
    const fakeBin = join(tmp, "fake-hull");
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(tmp, { recursive: true });
    // Wrapper that strips `--keep=` from `--help` (simulating hull 0.6.0) while delegating real commands.
    writeFileSync(
      fakeBin,
      `#!/bin/sh
if [ "$1" = "--help" ]; then
  echo "hull 0.6.0"
  echo "  hull build <file.hull> [--out=<dir>] [--target=wasm]"
  exit 0
fi
exec "${HULL_BIN}" "$@"
`,
      "utf8",
    );
    chmodSync(fakeBin, 0o755);

    const entryCode = `import { createProgramStreaming } from "./sim.hull?wasm";
async function run() {
  const prog = await createProgramStreaming();
  prog.actions.step(1.0);
}
void run();
`;
    try {
      const autoRes = await runBundle({
        tmpDir: join(tmp, "auto"),
        entryCode,
        shakeWasm: true,
        hullBin: fakeBin,
      });
      expect(getExportNames(singleWasmAsset(autoRes).bytes)).toContain("debug_trig");

      await expect(
        runBundle({
          tmpDir: join(tmp, "explicit"),
          entryCode,
          shakeWasm: { keep: ["step"] },
          hullBin: fakeBin,
        }),
      ).rejects.toThrow(/--keep=/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("leaves vite dev untouched with all exports and SIMD intact", async () => {
    const tmp = "/tmp/hull-vite-prune-dev";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    const simPath = join(tmp, "src", "sim.hull");
    writeFileSync(simPath, SAMPLE_SIM, "utf8");

    const server = await createViteServer({
      root: tmp,
      configFile: false,
      mode: "development",
      logLevel: "silent",
      plugins: [hull({ hullBin: HULL_BIN, dts: false, shakeWasm: true })],
      server: { middlewareMode: true, ws: false, watch: null },
    });
    try {
      const loaded = await server.pluginContainer.load(`\0hull:${simPath}?wasm`);
      const code = typeof loaded === "string" ? loaded : loaded?.code ?? "";
      expect(code).toContain("_simdB64");
      expect(code).toContain("debug_trig");
      expect(code).toContain("reset_all");
    } finally {
      await server.close();
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
