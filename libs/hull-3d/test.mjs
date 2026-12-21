#!/usr/bin/env node
// Comprehensive unit, fail-closed gate, exporter, and cross-instance determinism tests
// for hull-3d's 100% pure-.hull WebAssembly 2.0 geometry kernel.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = dirname(fileURLToPath(import.meta.url));
const HULL_BIN = process.env.HULL_BIN || "hull";
const DIST_DIR = join(ROOT, "dist/wasm");
const WASM_PATH = join(DIST_DIR, "program.wasm");
const OUT_DIR = join(ROOT, "out");

// Step 0: Compile pure-.hull kernel directly to WebAssembly 2.0 before importing
execFileSync(HULL_BIN, ["build", "src/kernel.hull", "--target=wasm", "--out=dist/wasm"], {
  cwd: ROOT,
  encoding: "utf8",
});

const { createProgram, HULL_LAYOUT, WASM_MODULE } = await import("./dist/wasm/program.js");
const {
  computeMeshSha256,
  readFnv64Hex,
  exportGlbBuffer,
  exportStlBuffer,
  verifyGlbBuffer,
  verifyStlBuffer,
  verifyPngBuffer,
  runScene,
} = await import("./cli.mjs");

let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    passed += 1;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed += 1;
    console.error(`FAIL  ${name}\n  ${err?.stack ?? err}`);
  }
}

test("Wasm32 binary validates, stays compact, and has ZERO JS Math imports", () => {
  const wasmBytes = readFileSync(WASM_PATH);
  assert.equal(WebAssembly.validate(wasmBytes), true, "program.wasm must pass WebAssembly.validate");
  assert.ok(wasmBytes.byteLength > 0 && wasmBytes.byteLength < 64 * 1024, `unexpected wasm size ${wasmBytes.byteLength}`);
  const imports = WebAssembly.Module.imports(WASM_MODULE);
  assert.equal(imports.length, 1, `expected only [env.memory], got ${JSON.stringify(imports)}`);
  assert.equal(imports[0].module, "env");
  assert.equal(imports[0].name, "memory");
});

test("All watertight primitives & CSG ops pass all 3 Wasm32 gates with exact volume & Euler chi", () => {
  const prog = createProgram();
  const a = prog.actions;
  const ks = prog.tables.KernelState;

  assert.equal(a.build_unit_box(), 1);
  assert.equal(ks.open_edges[0], 0);
  assert.equal(ks.non_manifold_edges[0], 0);
  assert.equal(ks.euler_characteristic[0], 2);
  assert.ok(Math.abs(ks.total_volume[0] - 3.0) < 1e-4, `box vol=${ks.total_volume[0]}`);
  const boxVol = ks.total_volume[0];

  assert.equal(a.build_unit_beveled_box(), 1);
  assert.equal(ks.euler_characteristic[0], 2);
  assert.ok(ks.total_volume[0] > 0 && ks.total_volume[0] < boxVol);

  assert.equal(a.build_unit_shell(), 1);
  assert.equal(ks.euler_characteristic[0], 2);
  assert.ok(ks.total_volume[0] > 0 && ks.total_volume[0] < boxVol);

  assert.equal(a.build_unit_cylinder(), 1);
  assert.equal(ks.euler_characteristic[0], 2);

  assert.equal(a.build_unit_ellipsoid(), 1);
  assert.equal(ks.euler_characteristic[0], 2);

  assert.equal(a.build_unit_foil(), 1);
  assert.equal(ks.euler_characteristic[0], 2);

  // Genus-4 plate with 4 bolt holes => Euler chi = 2 - 2*4 = -6
  assert.equal(a.build_unit_plate_4holes(), 1);
  assert.equal(ks.open_edges[0], 0);
  assert.equal(ks.non_manifold_edges[0], 0);
  assert.equal(ks.non_manifold_verts[0], 0);
  assert.equal(ks.euler_characteristic[0], -6);

  // Genus-1 bored boss web => Euler chi = 2 - 2*1 = 0
  assert.equal(a.build_unit_bored_boss(), 1);
  assert.equal(ks.open_edges[0], 0);
  assert.equal(ks.non_manifold_edges[0], 0);
  assert.equal(ks.euler_characteristic[0], 0);
});

test("vessel_clean PASSES all 3 gates and exports valid GLB 2.0, STL, SVG, PNG, JSON", () => {
  const { report, glbBytes, stlBytes, svgStr, pngBytes } = runScene("vessel_clean", OUT_DIR, { writeFiles: true });
  assert.equal(report.export_allowed, true);
  assert.equal(report.gate_status.GATE_MANIFOLD, "PASS");
  assert.equal(report.gate_status.GATE_MATE_CLEARANCE, "PASS");
  assert.equal(report.gate_status.GATE_CONNECTIVITY, "PASS");
  assert.equal(report.open_edges, 0);
  assert.equal(report.non_manifold_edges, 0);
  assert.equal(report.non_manifold_vertices, 0);
  assert.equal(report.connected_components, 1);
  assert.equal(report.euler_characteristic, 26);
  assert.ok(report.volume > 25.0 && report.volume < 45.0, `unexpected vessel vol ${report.volume}`);
  assert.ok(report.surface_area > 50.0);
  assert.equal(report.error_receipts.length, 0);

  assert.ok(glbBytes && verifyGlbBuffer(glbBytes), "vessel_clean.glb must be valid GLB 2.0");
  assert.ok(stlBytes && verifyStlBuffer(stlBytes), "vessel_clean.stl must be valid binary STL");
  assert.ok(svgStr.includes("<svg") && svgStr.includes("3/3 GATES PASS"));
  assert.ok(pngBytes && verifyPngBuffer(pngBytes), "vessel_clean.png must be valid RGBA8 PNG");
  assert.equal(existsSync(join(OUT_DIR, "vessel_clean.glb")), true);
  assert.equal(existsSync(join(OUT_DIR, "vessel_clean.stl")), true);
});

test("bracket_clean PASSES all 3 gates including >= 0.018mm precision bore clearance and exports valid GLB/STL/SVG/PNG", () => {
  const { report, glbBytes, stlBytes, svgStr, pngBytes } = runScene("bracket_clean", OUT_DIR, { writeFiles: true });
  assert.equal(report.export_allowed, true);
  assert.equal(report.gate_status.GATE_MANIFOLD, "PASS");
  assert.equal(report.gate_status.GATE_MATE_CLEARANCE, "PASS");
  assert.equal(report.gate_status.GATE_CONNECTIVITY, "PASS");
  assert.equal(report.open_edges, 0);
  assert.equal(report.non_manifold_edges, 0);
  assert.equal(report.connected_components, 1);
  assert.equal(report.euler_characteristic, 0);
  assert.ok(report.min_bore_clearance >= 0.000018, `bore clearance ${report.min_bore_clearance} < 0.000018`);
  assert.equal(report.max_penetration, 0);
  assert.equal(report.error_receipts.length, 0);

  assert.ok(glbBytes && verifyGlbBuffer(glbBytes), "bracket_clean.glb must be valid GLB 2.0");
  assert.ok(stlBytes && verifyStlBuffer(stlBytes), "bracket_clean.stl must be valid binary STL");
  assert.ok(svgStr.includes("<svg") && svgStr.includes("3/3 GATES PASS"));
  assert.ok(pngBytes && verifyPngBuffer(pngBytes), "bracket_clean.png must be valid RGBA8 PNG");
  assert.equal(existsSync(join(OUT_DIR, "bracket_clean.glb")), true);
  assert.equal(existsSync(join(OUT_DIR, "bracket_clean.stl")), true);
});

test("NEGATIVE: vessel_floating_mast FAILS GATE_CONNECTIVITY and blocks GLB/STL export", () => {
  const { prog, report, glbBytes, stlBytes, pngBytes } = runScene("vessel_floating_mast", OUT_DIR, { writeFiles: true });
  assert.equal(report.export_allowed, false);
  assert.equal(report.gate_status.GATE_MANIFOLD, "PASS");
  assert.equal(report.gate_status.GATE_CONNECTIVITY, "FAIL");
  assert.equal(report.connected_components, 2);
  assert.ok(report.error_receipts.length >= 1);
  const rc = report.error_receipts.find((r) => r.code === "E_DETACHED_COMPONENT");
  assert.ok(rc, "must emit E_DETACHED_COMPONENT receipt");
  assert.ok(Math.abs(rc.metric - 0.45) < 0.02, `expected ~0.45m gap, got ${rc.metric}`);

  assert.equal(glbBytes, null);
  assert.equal(stlBytes, null);
  assert.equal(existsSync(join(OUT_DIR, "vessel_floating_mast.glb")), false);
  assert.equal(existsSync(join(OUT_DIR, "vessel_floating_mast.stl")), false);
  assert.throws(() => exportGlbBuffer(prog, "vessel_floating_mast"), /VerificationGateBlocked/);
  assert.throws(() => exportStlBuffer(prog), /VerificationGateBlocked/);
  assert.ok(pngBytes && verifyPngBuffer(pngBytes));
});

test("NEGATIVE: vessel_overlapping_parts FAILS GATE_MATE_CLEARANCE and blocks GLB/STL export", () => {
  const { prog, report, glbBytes, stlBytes } = runScene("vessel_overlapping_parts", OUT_DIR, { writeFiles: true });
  assert.equal(report.export_allowed, false);
  assert.equal(report.gate_status.GATE_MANIFOLD, "PASS");
  assert.equal(report.gate_status.GATE_MATE_CLEARANCE, "FAIL");
  assert.ok(report.max_penetration > 0.05, `expected penetration > 0.05, got ${report.max_penetration}`);
  const rc = report.error_receipts.find((r) => r.code === "E_INTERPENETRATION");
  assert.ok(rc, "must emit E_INTERPENETRATION receipt");

  assert.equal(glbBytes, null);
  assert.equal(stlBytes, null);
  assert.equal(existsSync(join(OUT_DIR, "vessel_overlapping_parts.glb")), false);
  assert.equal(existsSync(join(OUT_DIR, "vessel_overlapping_parts.stl")), false);
  assert.throws(() => exportGlbBuffer(prog, "vessel_overlapping_parts"), /VerificationGateBlocked/);
  assert.throws(() => exportStlBuffer(prog), /VerificationGateBlocked/);
});

test("NEGATIVE: bracket_open_face FAILS GATE_MANIFOLD and blocks GLB/STL export", () => {
  const { prog, report, glbBytes, stlBytes } = runScene("bracket_open_face", OUT_DIR, { writeFiles: true });
  assert.equal(report.export_allowed, false);
  assert.equal(report.gate_status.GATE_MANIFOLD, "FAIL");
  assert.ok(report.open_edges >= 3, `expected >= 3 open edges, got ${report.open_edges}`);
  const rc = report.error_receipts.find((r) => r.code === "E_NON_MANIFOLD_MESH");
  assert.ok(rc, "must emit E_NON_MANIFOLD_MESH receipt");

  assert.equal(glbBytes, null);
  assert.equal(stlBytes, null);
  assert.equal(existsSync(join(OUT_DIR, "bracket_open_face.glb")), false);
  assert.equal(existsSync(join(OUT_DIR, "bracket_open_face.stl")), false);
  assert.throws(() => exportGlbBuffer(prog, "bracket_open_face"), /VerificationGateBlocked/);
  assert.throws(() => exportStlBuffer(prog), /VerificationGateBlocked/);
});

test("NEGATIVE: vessel_open_face & bracket_overlapping_parts also FAIL closed", () => {
  const vOpen = runScene("vessel_open_face", OUT_DIR, { writeFiles: false });
  assert.equal(vOpen.report.export_allowed, false);
  assert.equal(vOpen.report.gate_status.GATE_MANIFOLD, "FAIL");
  assert.ok(vOpen.report.open_edges >= 3);

  const bOv = runScene("bracket_overlapping_parts", OUT_DIR, { writeFiles: false });
  assert.equal(bOv.report.export_allowed, false);
  assert.equal(bOv.report.gate_status.GATE_MATE_CLEARANCE, "FAIL");
  assert.ok(bOv.report.max_penetration >= 0.005);
});

test("Bit-exact cross-instance determinism (SHA-256 + FNV-1a) across 2 independent Wasm32 instances", () => {
  for (const fnName of ["build_vessel_clean", "build_bracket_clean"]) {
    const p1 = createProgram();
    const p2 = createProgram();
    assert.equal(p1.actions[fnName](), 1);
    assert.equal(p2.actions[fnName](), 1);
    const sha1 = computeMeshSha256(p1);
    const sha2 = computeMeshSha256(p2);
    const fnv1 = readFnv64Hex(p1);
    const fnv2 = readFnv64Hex(p2);
    assert.equal(sha1, sha2, `SHA-256 mismatch across Wasm instances for ${fnName}`);
    assert.equal(fnv1, fnv2, `FNV-1a mismatch across Wasm instances for ${fnName}`);
    console.log(`  DET   ${fnName.padEnd(22)} sha256=${sha1} fnv64=${fnv1}`);
  }
});

// Run full CLI verify-all so out/report.json and all clean/fault inspection artifacts are fresh
test("CLI verify-all writes report.json and respects fail-closed export policy", () => {
  // Clean stale files from earlier runs first
  rmSync(OUT_DIR, { recursive: true, force: true });
  execFileSync(process.execPath, [join(ROOT, "cli.mjs"), "verify-all", "--out", OUT_DIR], {
    cwd: ROOT,
    encoding: "utf8",
  });
  const rep = JSON.parse(readFileSync(join(OUT_DIR, "report.json"), "utf8"));
  assert.equal(rep.kernel, "pure-hull-wasm32");
  assert.equal(rep.scenes.vessel_clean.export_allowed, true);
  assert.equal(rep.scenes.bracket_clean.export_allowed, true);
  assert.equal(rep.scenes.vessel_floating_mast.export_allowed, false);
  assert.equal(rep.scenes.vessel_overlapping_parts.export_allowed, false);
  assert.equal(rep.scenes.bracket_open_face.export_allowed, false);
  assert.equal(existsSync(join(OUT_DIR, "vessel_clean.glb")), true);
  assert.equal(existsSync(join(OUT_DIR, "bracket_clean.glb")), true);
  assert.equal(existsSync(join(OUT_DIR, "vessel_floating_mast.glb")), false);
  assert.equal(existsSync(join(OUT_DIR, "vessel_overlapping_parts.glb")), false);
  assert.equal(existsSync(join(OUT_DIR, "bracket_open_face.glb")), false);
});

const wasmBytes = readFileSync(WASM_PATH);
console.log(`\nSUMMARY: ${passed}/${passed + failed} tests PASSED | Wasm32=${wasmBytes.byteLength} B | SoA=${HULL_LAYOUT.totalBytes} B`);
if (failed > 0) process.exit(1);
