import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { build as viteBuild } from "vite";
import { compileHullFile } from "../src/compiler";
import { pruneWasm } from "../src/wasm_asset_prune";

const REPO_ROOT = resolve(import.meta.dir, "..", "..", "..");
const HULL_BIN = resolve(REPO_ROOT, "zig-out", "bin", "hull");

describe("Layer 2 standalone pruneWasm() Vite plugin + hull shake", () => {
  test("tree-shakes a standalone .wasm?url asset during vite build, emits content-hashed asset and .d.ts, and executes identically", async () => {
    const tmp = "/tmp/hull-vite-standalone-prune-wasm";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    // Produce a real standalone .wasm binary with live + dead exports (using hull as fixture generator).
    const fixtureHull = join(tmp, "fixture.hull");
    writeFileSync(
      fixtureHull,
      `hull Data[8] { x: [8]f32, y: [8]f32 }
pub action compute(v: f32) -> f32 {
  Data.x[0] = Data.x[0] + v * 2.0
  return Data.x[0]
}
pub action dead_trig(v: f32) -> f32 {
  Data.y[0] = sin(v) + cos(v) + exp(v) + atan2(v, 1.0) + pow(v, 2.0)
  return Data.y[0]
}
`,
      "utf8",
    );
    const compiled = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: fixtureHull,
      target: "wasm",
      check: false,
    });
    if (!compiled.wasmPath) throw new Error("expected fixture wasm");
    const rawWasm = readFileSync(compiled.wasmPath);
    writeFileSync(join(tmp, "src", "codec.wasm"), rawWasm);
    writeFileSync(
      join(tmp, "src", "main.ts"),
      `import codecUrl from "./codec.wasm?url";\nconsole.log(codecUrl);\n`,
      "utf8",
    );
    writeFileSync(
      join(tmp, "index.html"),
      '<!doctype html><html><body><script type="module" src="/src/main.ts"></script></body></html>',
      "utf8",
    );

    try {
      const result = await viteBuild({
        root: tmp,
        configFile: false,
        logLevel: "silent",
        build: { write: false, minify: true },
        plugins: [
          pruneWasm({
            hullBin: HULL_BIN,
            modules: {
              "codec.wasm": {
                keep: ["compute"],
                traceCalls: ["compute(1.5)"],
                stripCustom: true,
                dts: "src/codec.wasm.d.ts",
              },
            },
          }),
        ],
      });

      const outputs = Array.isArray(result) ? result : [result];
      let shakenBytes: Uint8Array | null = null;
      let wasmFileName = "";
      let jsCode = "";
      for (const out of outputs) {
        if (!("output" in out)) continue;
        for (const item of out.output) {
          if (item.type === "asset" && item.fileName.endsWith(".wasm")) {
            wasmFileName = item.fileName;
            shakenBytes =
              item.source instanceof Uint8Array
                ? item.source
                : new Uint8Array(Buffer.from(item.source));
          } else if (item.type === "chunk" && item.fileName.endsWith(".js")) {
            jsCode += item.code;
          }
        }
      }
      if (!shakenBytes) throw new Error("expected shaken wasm asset");
      expect(WebAssembly.validate(shakenBytes)).toBe(true);
      expect(shakenBytes.byteLength).toBeLessThan(rawWasm.byteLength);
      expect(jsCode).toContain(wasmFileName);

      const mem = new WebAssembly.Memory({ initial: 2 });
      const inst = new WebAssembly.Instance(new WebAssembly.Module(shakenBytes), {
        env: { memory: mem },
      });
      expect(Object.keys(inst.exports).sort()).toEqual(["compute", "memory"]);
      const computeFn = inst.exports.compute;
      expect(typeof computeFn).toBe("function");
      if (typeof computeFn === "function") {
        expect(computeFn(1.5)).toBe(3.0);
      }

      const dtsFile = join(tmp, "src", "codec.wasm.d.ts");
      expect(existsSync(dtsFile)).toBe(true);
      const dts = readFileSync(dtsFile, "utf8");
      expect(dts).toContain("readonly compute: (arg0: number) => number;");
      expect(dts).not.toContain("dead_trig");

      // Validation errors fail fast.
      expect(() => pruneWasm({ hullBin: HULL_BIN, modules: {} })).toThrow(/at least one/);
      expect(() =>
        pruneWasm({ hullBin: HULL_BIN, modules: { "a.wasm": { keep: [] } } }),
      ).toThrow(/non-empty/);

      // Relative cacheRoot + toggling keep updates .d.ts without stale declarations.
      await viteBuild({
        root: tmp,
        configFile: false,
        logLevel: "silent",
        build: { write: false },
        plugins: [
          pruneWasm({
            hullBin: HULL_BIN,
            cacheRoot: ".rel-cache",
            modules: {
              "codec.wasm": {
                keep: ["compute", "dead_trig"],
                dts: "src/codec.wasm.d.ts",
              },
            },
          }),
        ],
      });
      expect(readFileSync(dtsFile, "utf8")).toContain("dead_trig");

      await viteBuild({
        root: tmp,
        configFile: false,
        logLevel: "silent",
        build: { write: false },
        plugins: [
          pruneWasm({
            hullBin: HULL_BIN,
            cacheRoot: ".rel-cache",
            modules: {
              "codec.wasm": {
                keep: ["compute"],
                dts: "src/codec.wasm.d.ts",
              },
            },
          }),
        ],
      });
      expect(readFileSync(dtsFile, "utf8")).not.toContain("dead_trig");

      // Unknown export surfaces the real hull stdout diagnostic (UnknownKeepExport).
      await expect(
        viteBuild({
          root: tmp,
          configFile: false,
          logLevel: "silent",
          build: { write: false },
          plugins: [
            pruneWasm({
              hullBin: HULL_BIN,
              modules: { "codec.wasm": { keep: ["does_not_exist"] } },
            }),
          ],
        }),
      ).rejects.toThrow(/UnknownKeepExport/);
    } finally {
      rmSync(tmp, { recursive: true, force: true });
    }
  });
});
