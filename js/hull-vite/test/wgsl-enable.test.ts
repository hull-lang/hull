import { describe, expect, test } from "bun:test";
import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { compileHullFile, resolveHullBin } from "../src/compiler.ts";
import { processWgslFile } from "../src/wgsl.ts";

const PLUGIN_DIR = join(import.meta.dir, "..");
const HULL_BIN = resolveHullBin(PLUGIN_DIR);

function countOccurrences(haystack: string, needle: string): number {
  return haystack.split(needle).length - 1;
}

describe("@hull-lang/vite: WGSL enable hoisting and nested block-comment handling", () => {
  test("handles standalone f16, mid-file hoisting, deduplication, inline block comments in enable, and commented-out @hull-structs", () => {
    const tmp = "/tmp/hull-vite-test-wgsl-enable";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    const halfPath = join(tmp, "src", "half.hull");
    writeFileSync(
      halfPath,
      `gpu hull HalfWeights[16] {
  w: [16]Vec4h
}
`,
      "utf8",
    );

    const half2Path = join(tmp, "src", "half2.hull");
    writeFileSync(
      half2Path,
      `gpu hull HalfBias[8] {
  b: [8]Vec2h
}
`,
      "utf8",
    );

    // 1. Standalone f16 structs.wgsl contains `enable f16;` and validates cleanly.
    const compiled = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: halfPath,
      target: "wasm",
      check: false,
    });
    expect(compiled.wgslStructsPath).not.toBeNull();
    if (!compiled.wgslStructsPath) throw new Error("expected structs.wgsl");
    const standaloneStructs = readFileSync(compiled.wgslStructsPath, "utf8");
    expect(standaloneStructs.startsWith("enable f16;\n\n")).toBe(true);
    const standaloneRes = processWgslFile({
      hullBin: HULL_BIN,
      root: tmp,
      wgslFile: compiled.wgslStructsPath,
    });
    expect(standaloneRes.code).toContain("enable f16;");

    // 2. Mid-file @hull-structs (after const) + two f16 modules -> hoists ONE `enable f16;` to top.
    const midWgsl = join(tmp, "src", "mid.wgsl");
    writeFileSync(
      midWgsl,
      `const SCALE: f32 = 2.0;
// @hull-structs "./half.hull"
// @hull-structs "./half2.hull"
@group(0) @binding(0) var<storage, read> hw: HalfWeightsSlab;
@group(0) @binding(1) var<storage, read> hb: HalfBiasSlab;
@compute @workgroup_size(16)
fn cs_mid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let _v = f32(hw.w[gid.x].x) * SCALE + f32(hb.b[gid.x & 7u].x);
}
`,
      "utf8",
    );
    const midRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: midWgsl });
    expect(midRes.code.startsWith("enable f16;\nconst SCALE")).toBe(true);
    expect(countOccurrences(midRes.code, "enable f16;")).toBe(1);
    const beginIdx = midRes.code.indexOf("// --- begin @hull-structs");
    expect(beginIdx).toBeGreaterThan(0);
    expect(midRes.code.indexOf("enable f16;", beginIdx)).toBe(-1);

    // 3. Consumer shader already declaring `enable f16;` -> zero duplicate `enable f16;`.
    const dupWgsl = join(tmp, "src", "dup.wgsl");
    writeFileSync(
      dupWgsl,
      `enable f16;
// @hull-structs "./half.hull"
@group(0) @binding(0) var<storage, read> hw: HalfWeightsSlab;
@compute @workgroup_size(1) fn cs_dup() { let _v = hw.w[0]; }
`,
      "utf8",
    );
    const dupRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: dupWgsl });
    expect(countOccurrences(dupRes.code, "enable f16;")).toBe(1);

    // 4. Consumer shader declaring `enable f16, subgroups;` -> does not hoist a second `enable f16;`.
    const comboWgsl = join(tmp, "src", "combo.wgsl");
    writeFileSync(
      comboWgsl,
      `enable f16, subgroups;
// @hull-structs "./half.hull"
@group(0) @binding(0) var<storage, read> hw: HalfWeightsSlab;
@compute @workgroup_size(1) fn cs_combo() { let _v = subgroupAdd(f32(hw.w[0].x)); }
`,
      "utf8",
    );
    const comboRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: comboWgsl });
    expect(comboRes.code.startsWith("enable f16, subgroups;\n")).toBe(true);
    expect(countOccurrences(comboRes.code, "enable f16;")).toBe(0);

    // 5. Inline block comments inside `enable /* half */ f16;` (and nested comments) -> zero duplicate `enable f16;`.
    const inlineCommentWgsl = join(tmp, "src", "inline_comment.wgsl");
    writeFileSync(
      inlineCommentWgsl,
      `enable /* half */ f16;
// @hull-structs "./half.hull"
@group(0) @binding(0) var<storage, read> hw: HalfWeightsSlab;
@compute @workgroup_size(1) fn cs_ic() { let _v = hw.w[0]; }
`,
      "utf8",
    );
    const inlineCommentRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: inlineCommentWgsl });
    expect(inlineCommentRes.code.startsWith("enable /* half */ f16;\n")).toBe(true);
    expect(countOccurrences(inlineCommentRes.code, "enable f16;")).toBe(0);

    const nestedEnableWgsl = join(tmp, "src", "nested_enable.wgsl");
    writeFileSync(
      nestedEnableWgsl,
      `enable /* outer /* inner */ */ f16, /* sg */ subgroups;
// @hull-structs "./half.hull"
@group(0) @binding(0) var<storage, read> hw: HalfWeightsSlab;
@compute @workgroup_size(1) fn cs_ne() { let _v = subgroupAdd(f32(hw.w[0].x)); }
`,
      "utf8",
    );
    const nestedEnableRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: nestedEnableWgsl });
    expect(nestedEnableRes.code.startsWith("enable /* outer /* inner */ */ f16, /* sg */ subgroups;\n")).toBe(true);
    expect(countOccurrences(nestedEnableRes.code, "enable f16;")).toBe(0);

    // 6. Commented-out `@hull-structs` inside multiline / nested `/* ... */` block comment -> zero expansion, zero hoisted `enable f16;`.
    const commentedWgsl = join(tmp, "src", "commented.wgsl");
    const commentedSrc = `/*
/* nested block */
// @hull-structs "./half.hull"
*/
@compute @workgroup_size(1) fn cs_none() {}
`;
    writeFileSync(commentedWgsl, commentedSrc, "utf8");
    const commentedRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: commentedWgsl });
    expect(commentedRes.code).toBe(commentedSrc);
    expect(countOccurrences(commentedRes.code, "enable f16;")).toBe(0);
    expect(commentedRes.hullDeps).toEqual([]);

    // 7. Line comment containing `/*` does NOT suppress a subsequent active `@hull-structs`.
    const lineCommentWgsl = join(tmp, "src", "line_comment.wgsl");
    writeFileSync(
      lineCommentWgsl,
      `// /* not a block comment
// @hull-structs "./half.hull"
@group(0) @binding(0) var<storage, read> hw: HalfWeightsSlab;
@compute @workgroup_size(1) fn cs_lc() { let _v = hw.w[0]; }
`,
      "utf8",
    );
    const lineCommentRes = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: lineCommentWgsl });
    expect(countOccurrences(lineCommentRes.code, "enable f16;")).toBe(1);
    expect(lineCommentRes.code).toContain("struct HalfWeightsSlab");
    expect(lineCommentRes.hullDeps.length).toBe(1);

    rmSync(tmp, { recursive: true, force: true });
  });
});
