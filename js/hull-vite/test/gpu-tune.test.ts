import { describe, expect, test } from "bun:test";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { specializeComputeWgsl, type HullGpuTuneSpace } from "@hull-lang/sdk";
import { compileHullFile, resolveHullBin } from "../src/compiler.ts";
import { generateHullTypes } from "../src/dts.ts";
import { loadHullComputeJs } from "../src/plugin.ts";
import {
  buildWgslModuleDtsBody,
  buildWgslModuleJs,
  minifyWgsl,
  parseWgslCheckJson,
  processWgslFile,
} from "../src/wgsl.ts";

import { TUNED_HULL_SRC } from "./gpu-tune-fixture.ts";

const PLUGIN_DIR = join(import.meta.dir, "..");
const HULL_BIN = resolveHullBin(PLUGIN_DIR);

describe("@hull-lang/vite Track 9B: GPU @tune TUNE_SPACES export, .d.ts & validation", () => {
  test(".hull?compute exports frozen TUNE_SPACES matching HullGpuTuneSpace, preserves markers when minified, and emits strict .d.ts", async () => {
    const root = "/tmp/hull-vite-test-gpu-tune";
    rmSync(root, { recursive: true, force: true });
    mkdirSync(join(root, "src"), { recursive: true });

    const entryFile = join(root, "src", "sim.hull");
    writeFileSync(entryFile, TUNED_HULL_SRC, "utf8");
    const plainFile = join(root, "src", "plain.hull");
    writeFileSync(
      plainFile,
      "hull B[64] { x: [64]f32 }\n@compute(64) fn step(i: u32, b: mut B) { b.x[i] += 1.0 }\n",
      "utf8",
    );
    writeFileSync(
      join(root, "src", "app.ts"),
      'import wgsl, { TUNE_SPACES } from "./sim.hull?compute";\nimport plainWgsl, { TUNE_SPACES as PLAIN_SPACES } from "./plain.hull?compute";\nexport { wgsl, TUNE_SPACES, plainWgsl, PLAIN_SPACES };\n',
      "utf8",
    );

    const compiled = compileHullFile({ hullBin: HULL_BIN, root, entryFile, target: "compute", check: false });
    expect(compiled.wgslComputePath).not.toBeNull();
    const jsUnminified = loadHullComputeJs({
      hullBin: HULL_BIN,
      root,
      entryFile,
      check: false,
      wgslComputePath: compiled.wgslComputePath,
      minify: false,
    });
    const jsMinified = loadHullComputeJs({
      hullBin: HULL_BIN,
      root,
      entryFile,
      check: false,
      wgslComputePath: compiled.wgslComputePath,
      minify: true,
    });
    expect(jsMinified.length).toBeLessThan(jsUnminified.length * 0.85);
    const modPath = join(root, "sim-compute.mjs");
    writeFileSync(modPath, jsMinified, "utf8");
    const mod: {
      default: string;
      TUNE_SPACES: { readonly integrate: HullGpuTuneSpace; readonly clamp_hp: HullGpuTuneSpace };
    } = await import(`${modPath}?t=${Date.now()}`);

    expect(Object.isFrozen(mod.TUNE_SPACES)).toBe(true);
    expect(Object.isFrozen(mod.TUNE_SPACES.integrate)).toBe(true);
    expect(Object.isFrozen(mod.TUNE_SPACES.integrate.workgroups)).toBe(true);

    const sp: HullGpuTuneSpace = mod.TUNE_SPACES.integrate;
    expect(sp.entryPoint).toBe("integrate");
    expect(sp.itemsEntryPoint).toBe("integrate_items");
    expect(sp.vec4EntryPoint).toBe("integrate_vec4");
    expect(sp.workgroups).toEqual([32, 64, 128]);
    expect(sp.items).toEqual([1, 2, 4]);
    expect(sp.vecs).toEqual([1, 4]);
    expect(sp.defaultWorkgroup).toBe(64);
    expect(sp.defaultItems).toBe(1);
    expect(sp.defaultVec).toBe(1);
    expect(sp.bitExact).toBe(true);

    // Minified build MUST preserve markers, strip regular comments, and specialize all 3 entry points cleanly.
    expect(mod.default).not.toContain("// @hull-tune-meta");
    expect(mod.default).toContain("/* @hull-tune:integrate */");
    const spec1 = specializeComputeWgsl(mod.default, sp, { workgroup: 64, items: 1, vec: 1 });
    expect(spec1.entryPoint).toBe("integrate");
    const spec2 = specializeComputeWgsl(mod.default, sp, { workgroup: 64, items: 2, vec: 1 });
    expect(spec2.entryPoint).toBe("integrate_items");
    const spec128 = specializeComputeWgsl(mod.default, sp, { workgroup: 128, items: 4, vec: 4 });
    expect(spec128.entryPoint).toBe("integrate_vec4");
    expect(spec128.workgroupSize).toBe(128);
    expect(spec128.elementsPerInvocation).toBe(16);
    expect(spec128.code).toContain("@workgroup_size(128)/* @hull-tune:integrate */");
    expect(spec128.code).toContain("const _hull_items_integrate:u32 = 4u;");

    // Direct minifyWgsl preserveTuneMarkers unit check (strips regular + nested block comments)
    const minSample = minifyWgsl(
      "// strip me\n/* outer /* @hull-tune:nested */ outer */\n@compute @workgroup_size(64) /* @hull-tune:ok */\nfn ok() {}\n",
      { preserveTuneMarkers: true },
    );
    expect(minSample).toBe("@compute @workgroup_size(64)/* @hull-tune:ok */ fn ok(){}");

    // Fail-closed fallback: if markers are missing/corrupted, buildWgslModuleJs warns and keeps unminified source & markers intact.
    const warnings: string[] = [];
    const corruptedJs = buildWgslModuleJs(
      {
        code: "// unminified fallback\n@compute @workgroup_size(64) fn ok() {}",
        entryPoints: [{ name: "ok", stage: "compute" }],
        bindings: [],
        entryPointBindings: [],
        structs: [],
        tuneSpaces: [
          {
            entryPoint: "ok",
            workgroups: [64],
            items: [1],
            vecs: [1],
            defaultWorkgroup: 64,
            defaultItems: 1,
            defaultVec: 1,
            wgMarker: "@workgroup_size(64) /* @hull-tune:ok */",
            itemsMarker: "const _hull_items_ok: u32 = 1u;",
            bitExact: true,
          },
        ],
        hullDeps: [],
      },
      { minify: true, warn: (m) => warnings.push(m) },
    );
    expect(corruptedJs).toContain("// unminified fallback");
    expect(corruptedJs).toContain("@workgroup_size(64) /* @hull-tune:ok */");
    expect(warnings.some((w) => w.includes("Skipped WGSL minification"))).toBe(true);

    // Untuned .hull?compute still exports empty frozen TUNE_SPACES: {}
    const plainCompiled = compileHullFile({ hullBin: HULL_BIN, root, entryFile: plainFile, target: "compute", check: false });
    const plainJs = loadHullComputeJs({
      hullBin: HULL_BIN,
      root,
      entryFile: plainFile,
      check: false,
      wgslComputePath: plainCompiled.wgslComputePath,
    });
    expect(plainJs).toContain("export const TUNE_SPACES = Object.freeze({});");

    // Generated .d.ts has exact literal HullGpuTuneSpace fields AND empty TUNE_SPACES: {} for plain
    const { outFile } = generateHullTypes({ root, hullBin: HULL_BIN });
    const dtsText = readFileSync(outFile, "utf8");
    expect(dtsText).toContain('readonly "integrate": {');
    expect(dtsText).toContain('readonly itemsEntryPoint: "integrate_items";');
    expect(dtsText).toContain('readonly vec4EntryPoint: "integrate_vec4";');
    expect(dtsText).toContain("readonly workgroups: readonly [32, 64, 128];");
    expect(dtsText).toContain("readonly items: readonly [1, 2, 4];");
    expect(dtsText).toContain("readonly vecs: readonly [1, 4];");
    expect(dtsText).toContain("readonly wgMarker: string;");
    expect(dtsText).toContain("readonly itemsMarker: string;");
    expect(dtsText).toContain("readonly bitExact: true;");
    expect(dtsText).toContain("export const TUNE_SPACES: {};");

    // Plain .wgsl file containing @hull-tune-meta also reflects TUNE_SPACES
    const rawWgslPath = join(root, "src", "manual.wgsl");
    writeFileSync(rawWgslPath, readFileSync(compiled.wgslComputePath ?? "", "utf8"), "utf8");
    const processed = processWgslFile({ hullBin: HULL_BIN, root, wgslFile: rawWgslPath });
    expect(processed.tuneSpaces?.length).toBe(2);
    expect(buildWgslModuleJs(processed)).toContain("export const TUNE_SPACES = Object.freeze(");
    expect(buildWgslModuleDtsBody(processed)).toContain("export const TUNE_SPACES:");

    // Negative oracles: missing tune_spaces fails fast with upgrade guidance; bad markers fail closed
    expect(() =>
      parseWgslCheckJson({ ok: true, entry_point_bindings: [] }, "old.wgsl"),
    ).toThrow(/upgrade hull/);
    const validSpace = {
      entryPoint: "ok",
      workgroups: [64],
      items: [1],
      vecs: [1],
      defaultWorkgroup: 64,
      defaultItems: 1,
      defaultVec: 1,
      wgMarker: "@workgroup_size(64) /* @hull-tune:ok */",
      itemsMarker: "const _hull_items_ok: u32 = 1u;",
      bitExact: true,
    };
    expect(() =>
      parseWgslCheckJson(
        { ok: true, entry_point_bindings: [], tune_spaces: [{ ...validSpace, wgMarker: "not_a_wg" }] },
        "bad-wg.wgsl",
      ),
    ).toThrow(/invalid wgMarker/);
    expect(() =>
      parseWgslCheckJson(
        { ok: true, entry_point_bindings: [], tune_spaces: [{ ...validSpace, itemsMarker: "not_items" }] },
        "bad-items.wgsl",
      ),
    ).toThrow(/invalid itemsMarker/);
    expect(() =>
      parseWgslCheckJson(
        { ok: true, entry_point_bindings: [], tune_spaces: [{ ...validSpace, items: [1, 2, 4] }] },
        "missing-items-ep.wgsl",
      ),
    ).toThrow(/without itemsEntryPoint/);

    rmSync(root, { recursive: true, force: true });
  });
});
