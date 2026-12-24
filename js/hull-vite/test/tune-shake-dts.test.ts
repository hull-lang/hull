import { describe, expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { build as viteBuild } from "vite";
import { generateHullTypes } from "../src/dts";
import { hull } from "../src/plugin";

const REPO_ROOT = resolve(import.meta.dir, "..", "..", "..");
const HULL_BIN = resolve(REPO_ROOT, "zig-out", "bin", "hull");
const require = createRequire(import.meta.url);
const TSC_JS = require.resolve("typescript/bin/tsc");

const DUAL_TUNE_SIM = `hull Bodies[64] {
  x: [64]f32
  vx: [64]f32
}

@tune(tile: [32, 0], unroll: [1, 2, 4])
pub action step(n: u32, dt: f32) {
  for i in 0..n {
    Bodies.x[i] += Bodies.vx[i] * dt + 1.0
  }
}

@tune(tile: [32, 0], unroll: [1, 2, 4])
pub action step_multi(steps: u32, n: u32, dt: f32) {
  for s in 0..steps {
    for i in 0..n {
      Bodies.x[i] += Bodies.vx[i] * dt + 1.0
    }
  }
}

pub action init() {
  Bodies.x[0] = 0.0
}
`;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function buildAndRunTuneBundle(opts: {
  readonly tmpDir: string;
  readonly entryCode: string;
  readonly minify: boolean;
}): Promise<{
  readonly wasmExports: readonly string[];
  readonly result: Record<string, unknown>;
}> {
  rmSync(opts.tmpDir, { recursive: true, force: true });
  mkdirSync(join(opts.tmpDir, "src"), { recursive: true });
  writeFileSync(join(opts.tmpDir, "src", "sim.hull"), DUAL_TUNE_SIM, "utf8");
  writeFileSync(join(opts.tmpDir, "src", "main.ts"), opts.entryCode, "utf8");
  writeFileSync(
    join(opts.tmpDir, "index.html"),
    '<!doctype html><html><body><script type="module" src="/src/main.ts"></script></body></html>',
    "utf8",
  );

  const built = await viteBuild({
    root: opts.tmpDir,
    configFile: false,
    logLevel: "silent",
    build: {
      write: false,
      minify: opts.minify,
      modulePreload: { polyfill: false },
    },
    plugins: [hull({ hullBin: HULL_BIN, dts: false })],
  });

  const outputs = Array.isArray(built) ? built : [built];
  const wasmAssets = new Map<string, Uint8Array>();
  let chunkCode = "";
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
        chunkCode += item.code;
      }
    }
  }

  expect(wasmAssets.size).toBe(1);
  const firstWasm = Array.from(wasmAssets.entries())[0];
  if (!firstWasm) throw new Error("expected 1 wasm asset");
  const [wasmFileName, wasmBytes] = firstWasm;
  const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes), {
    env: { memory: new WebAssembly.Memory({ initial: 2 }) },
  });
  const wasmExports = Object.keys(inst.exports).sort();

  // Execute the real Vite-bundled JS chunk in Node with a custom fetch serving the emitted .wasm asset.
  const bundlePath = join(opts.tmpDir, "bundle.mjs");
  writeFileSync(bundlePath, chunkCode, "utf8");
  const runnerPath = join(opts.tmpDir, "run.mjs");
  const wasmB64 = Buffer.from(wasmBytes).toString("base64");
  writeFileSync(
    runnerPath,
    `import { readFileSync } from "node:fs";
const wasmBytes = Uint8Array.from(Buffer.from(${JSON.stringify(wasmB64)}, "base64"));
globalThis.fetch = async (url) => {
  const s = String(url);
  if (!s.includes(${JSON.stringify(wasmFileName.split("/").pop() ?? "")})) {
    throw new Error("unexpected fetch url: " + s);
  }
  return new Response(wasmBytes, { status: 200, headers: { "content-type": "application/wasm" } });
};
let resolveReport;
const reportPromise = new Promise((resolve) => { resolveReport = resolve; });
globalThis.__report = (val) => { resolveReport(val); };
await import(${JSON.stringify(bundlePath)});
const reported = await reportPromise;
process.stdout.write(JSON.stringify(reported));
`,
    "utf8",
  );

  const proc = spawnSync("node", [runnerPath], { encoding: "utf8" });
  if (proc.status !== 0) {
    throw new Error(`Bundled JS execution failed (exit ${proc.status}):\n${proc.stderr}`);
  }
  const parsed: unknown = JSON.parse(proc.stdout);
  if (!isRecord(parsed)) {
    throw new Error(`Unexpected runner output: ${proc.stdout}`);
  }
  return { wasmExports, result: parsed };
}

describe("Vite 8 default shakeWasm keeps HULL_TUNE_SPACES synchronized", () => {
  test("prunes unreferenced @tune kernel from both Wasm and HULL_TUNE_SPACES under default minify: true and minify: false", async () => {
    const entryCode = `import { createProgramStreaming, HULL_TUNE_SPACES } from "./sim.hull?wasm";
declare const __report: (v: unknown) => void;
async function main() {
  const prog = await createProgramStreaming();
  const keys = Object.keys(HULL_TUNE_SPACES);
  const frozen = Object.isFrozen(HULL_TUNE_SPACES) && keys.every((k) => {
    const sp = HULL_TUNE_SPACES[k];
    return Boolean(sp && Object.isFrozen(sp) && Object.isFrozen(sp.tiles) && Object.isFrozen(sp.unrolls));
  });
  const configs: Record<string, unknown> = {};
  for (const fn of keys) {
    const before = prog.getTuneConfig(fn);
    prog.setTuneConfig(fn, { tile: 32, unroll: 4 });
    const after = prog.getTuneConfig(fn);
    configs[fn] = { before, after };
  }
  prog.actions.step(16, 0.5);
  const x0 = prog.tables.Bodies.x[0];
  prog.dispose();
  __report({ keys, frozen, configs, x0 });
}
void main();
`;

    for (const minify of [true, false]) {
      const tmpDir = `/tmp/hull-vite-tune-sync-${minify ? "min" : "raw"}`;
      try {
        const { wasmExports, result } = await buildAndRunTuneBundle({ tmpDir, entryCode, minify });
        expect(wasmExports).toEqual([
          "__hull_get_tune_tile_step",
          "__hull_get_tune_unroll_step",
          "__hull_set_tune_tile_step",
          "__hull_set_tune_unroll_step",
          "memory",
          "step",
        ]);
        expect(result.keys).toEqual(["step"]);
        expect(result.frozen).toBe(true);
        expect(result.x0).toBe(1);
        expect(result.configs).toEqual({
          step: {
            before: { tile: 0, unroll: 2 },
            after: { tile: 32, unroll: 4 },
          },
        });
      } finally {
        rmSync(tmpDir, { recursive: true, force: true });
      }
    }
  });

  test("empties HULL_TUNE_SPACES when all @tune functions are pruned", async () => {
    const tmpDir = "/tmp/hull-vite-tune-sync-empty";
    const entryCode = `import { createProgramStreaming, HULL_TUNE_SPACES } from "./sim.hull?wasm";
declare const __report: (v: unknown) => void;
async function main() {
  const prog = await createProgramStreaming();
  prog.actions.init();
  const keys = Object.keys(HULL_TUNE_SPACES);
  const frozen = Object.isFrozen(HULL_TUNE_SPACES);
  prog.dispose();
  __report({ keys, frozen });
}
void main();
`;
    try {
      const { wasmExports, result } = await buildAndRunTuneBundle({
        tmpDir,
        entryCode,
        minify: true,
      });
      expect(wasmExports).toEqual(["init", "memory"]);
      expect(result.keys).toEqual([]);
      expect(result.frozen).toBe(true);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});

describe("hull-vite types emits TS1038-free ambient modules under skipLibCheck: false", () => {
  test("generated .hull-types/hull-modules.d.ts passes tsc --noEmit --skipLibCheck false with 0 errors", () => {
    const tmpDir = "/tmp/hull-vite-dts-skip-lib-check";
    rmSync(tmpDir, { recursive: true, force: true });
    mkdirSync(join(tmpDir, "src"), { recursive: true });
    try {
      writeFileSync(
        join(tmpDir, "src", "sim.hull"),
        `${DUAL_TUNE_SIM}
@layout(aosoa4)
hull Packed[16] {
  a: [16]f32
  b: [16]i32
}
`,
        "utf8",
      );
      writeFileSync(
        join(tmpDir, "src", "consumer.ts"),
        `import {
  createProgramStreaming,
  HULL_LAYOUT,
  HULL_TUNE_SPACES,
  SIMD_WASM_BYTES,
  WASM_BYTES,
  WASM_MODULE,
  wasmUrl,
} from "./sim.hull?wasm";

export async function run(): Promise<number> {
  const prog = await createProgramStreaming(wasmUrl);
  const space = HULL_TUNE_SPACES.step;
  if (space) prog.setTuneConfig("step", { tile: space.defaultTile, unroll: space.defaultUnroll });
  prog.actions.step(16, 0.016);
  const v = prog.tables.Packed.get_a(0) + HULL_LAYOUT.totalBytes + WASM_BYTES.byteLength + SIMD_WASM_BYTES.byteLength + (WASM_MODULE ? 1 : 0);
  prog.dispose();
  return v;
}
`,
        "utf8",
      );
      writeFileSync(
        join(tmpDir, "tsconfig.json"),
        JSON.stringify(
          {
            compilerOptions: {
              target: "ES2022",
              module: "ESNext",
              moduleResolution: "bundler",
              strict: true,
              noEmit: true,
              skipLibCheck: false,
              lib: ["ES2022", "DOM"],
            },
            include: ["src/**/*.ts", ".hull-types/**/*.d.ts"],
          },
          null,
          2,
        ),
        "utf8",
      );

      const dtsRes = generateHullTypes({ root: tmpDir, hullBin: HULL_BIN });
      expect(dtsRes.count).toBe(1);
      const dtsText = readFileSync(dtsRes.outFile, "utf8");
      expect(dtsText).not.toMatch(/^\s*export\s+declare\s+/m);
      expect(dtsText).toContain("export const HULL_TUNE_SPACES:");

      const proc = spawnSync(
        process.execPath,
        [TSC_JS, "-p", join(tmpDir, "tsconfig.json"), "--noEmit", "--skipLibCheck", "false"],
        { encoding: "utf8" },
      );
      if (proc.status !== 0) {
        throw new Error(`tsc --skipLibCheck false failed:\n${proc.stdout}\n${proc.stderr}`);
      }
      expect(proc.status).toBe(0);
    } finally {
      rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
