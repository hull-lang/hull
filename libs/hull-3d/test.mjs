#!/usr/bin/env node
// Comprehensive unit, fail-closed gate, blueprint, MCP stdio, exporter, and cross-instance
// determinism tests for hull-3d's 100% pure-.hull WebAssembly 2.0 geometry kernel.

import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

const ROOT = dirname(fileURLToPath(import.meta.url));
const HULL_BIN = process.env.HULL_BIN || "hull";
const DIST_DIR = join(ROOT, "dist/wasm");
const WASM_PATH = join(DIST_DIR, "program.wasm");
const OUT_DIR = mkdtempSync(join(tmpdir(), "hull3d-test-"));

// Step 0: Compile pure-.hull kernel directly to WebAssembly 2.0 before importing
execFileSync(HULL_BIN, ["build", "src/kernel.hull", "--target=wasm", "--out=dist/wasm"], {
  cwd: ROOT,
  encoding: "utf8",
});

const { createProgram, HULL_LAYOUT, WASM_MODULE } = await import("./dist/wasm/program.js");
const {
  computeMeshSha256,
  computeSemanticTagCounts,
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

async function test(name, fn) {
  try {
    await fn();
    passed += 1;
    console.log(`PASS  ${name}`);
  } catch (err) {
    failed += 1;
    console.error(`FAIL  ${name}\n  ${err?.stack ?? err}`);
  }
}

try {
  await test("Wasm32 binary validates, stays compact, and has ZERO JS Math imports", () => {
    const wasmBytes = readFileSync(WASM_PATH);
    assert.equal(WebAssembly.validate(wasmBytes), true, "program.wasm must pass WebAssembly.validate");
    assert.ok(wasmBytes.byteLength > 0 && wasmBytes.byteLength < 64 * 1024, `unexpected wasm size ${wasmBytes.byteLength}`);
    const imports = WebAssembly.Module.imports(WASM_MODULE);
    assert.equal(imports.length, 1, `expected only [env.memory], got ${JSON.stringify(imports)}`);
    assert.equal(imports[0].module, "env");
    assert.equal(imports[0].name, "memory");
  });

  await test("Baseline watertight primitives & CSG ops pass all 3 Wasm32 gates with exact volume & Euler chi", () => {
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

  await test("New modeling ops (chamfered prism, hollow enclosure, extruded profile, pocketed block) hit exact volume, Euler chi & semantic tags", () => {
    const prog = createProgram();
    const a = prog.actions;
    const ks = prog.tables.KernelState;

    // 1. Chamfered prism: 2.0 x 1.5 x 1.0, chamfer=0.1 on OuterRim
    assert.equal(a.build_unit_chamfered_prism(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.non_manifold_verts[0], 0);
    assert.equal(ks.euler_characteristic[0], 2);
    const expectedPrismVol = 2.0 * 1.5 * 1.0 - 2 * 0.1 * 0.1 * (2.0 + 1.5 + 1.0) + (8 / 3) * 0.1 ** 3;
    assert.ok(
      Math.abs(ks.total_volume[0] - expectedPrismVol) < 1e-4,
      `chamfered_prism vol=${ks.total_volume[0]} vs expected=${expectedPrismVol}`,
    );
    const prismTags = computeSemanticTagCounts(prog);
    for (const tag of ["Top", "Bottom", "Port", "Starboard", "Bow", "Stern", "OuterRim"]) {
      assert.ok(prismTags[tag] > 0, `chamfered_prism missing semantic tag ${tag}`);
    }

    // 2. Hollow shelled enclosure: 2.0 x 1.5 x 1.0, wall=0.15, base=0.12
    assert.equal(a.build_unit_hollow_enclosure(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.non_manifold_verts[0], 0);
    assert.equal(ks.euler_characteristic[0], 2);
    const expectedEncVol = 2.0 * 1.5 * 1.0 - (2.0 - 0.3) * (1.5 - 0.3) * (1.0 - 0.12);
    assert.ok(
      Math.abs(ks.total_volume[0] - expectedEncVol) < 1e-4,
      `hollow_enclosure vol=${ks.total_volume[0]} vs expected=${expectedEncVol}`,
    );
    const encTags = computeSemanticTagCounts(prog);
    for (const tag of ["Top", "Bottom", "OuterRim", "InnerBore"]) {
      assert.ok(encTags[tag] > 0, `hollow_enclosure missing semantic tag ${tag}`);
    }

    // 3. Extruded closed L-bracket profile: 1.6 x 1.2 x 0.4, arm_x=0.5, arm_y=0.4, ch=0.1
    assert.equal(a.build_unit_extruded_profile(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.non_manifold_verts[0], 0);
    assert.equal(ks.euler_characteristic[0], 2);
    const expectedExtVol = 0.4 * (1.6 * 0.4 + 0.5 * (1.2 - 0.4) - 1.5 * 0.1 * 0.1);
    assert.ok(
      Math.abs(ks.total_volume[0] - expectedExtVol) < 1e-4,
      `extruded_profile vol=${ks.total_volume[0]} vs expected=${expectedExtVol}`,
    );
    const extTags = computeSemanticTagCounts(prog);
    for (const tag of ["Top", "Bottom", "OuterRim"]) {
      assert.ok(extTags[tag] > 0, `extruded_profile missing semantic tag ${tag}`);
    }

    // 4. Pocketed / through-bored mounting block (genus-1, chi = 0)
    assert.equal(a.build_unit_pocketed_block(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.non_manifold_verts[0], 0);
    assert.equal(ks.euler_characteristic[0], 0);
    const outerVol = 0.1 * 0.08 * 0.04 - 2 * 0.004 ** 2 * 0.22 + (8 / 3) * 0.004 ** 3;
    const expectedBlockVol = outerVol - Math.PI * 0.02 ** 2 * 0.014 - Math.PI * 0.012 ** 2 * (0.04 - 0.014);
    assert.ok(
      Math.abs(ks.total_volume[0] - expectedBlockVol) / expectedBlockVol < 0.002,
      `pocketed_block vol=${ks.total_volume[0]} vs expected=${expectedBlockVol}`,
    );
    const blockTags = computeSemanticTagCounts(prog);
    for (const tag of ["Top", "Bottom", "OuterRim", "InnerBore"]) {
      assert.ok(blockTags[tag] > 0, `pocketed_block missing semantic tag ${tag}`);
    }
  });

  await test("vessel_clean PASSES all 3 gates and exports valid GLB 2.0, STL, SVG, blueprint SVG, PNG, JSON", () => {
    const { report, glbBytes, stlBytes, svgStr, blueprintSvgStr, pngBytes } = runScene("vessel_clean", OUT_DIR, { writeFiles: true });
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
    assert.ok(blueprintSvgStr.includes('viewBox="0 0 1600 1100"') && blueprintSvgStr.includes(report.sha256_mesh.slice(0, 16)));
    assert.ok(pngBytes && verifyPngBuffer(pngBytes), "vessel_clean.png must be valid RGBA8 PNG");
    assert.equal(existsSync(join(OUT_DIR, "vessel_clean.glb")), true);
    assert.equal(existsSync(join(OUT_DIR, "vessel_clean.stl")), true);
    assert.equal(existsSync(join(OUT_DIR, "vessel_clean.blueprint.svg")), true);
  });

  await test("bracket_clean PASSES all 3 gates including >= 0.018mm precision bore clearance and exports valid GLB/STL/SVG/PNG", () => {
    const { report, glbBytes, stlBytes, svgStr, blueprintSvgStr, pngBytes } = runScene("bracket_clean", OUT_DIR, { writeFiles: true });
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
    assert.ok(blueprintSvgStr.includes("Ø 20.00 mm") && blueprintSvgStr.includes("Ø 30.00 mm") && blueprintSvgStr.includes("Ø 12.98 mm"));
    assert.ok(pngBytes && verifyPngBuffer(pngBytes), "bracket_clean.png must be valid RGBA8 PNG");
    assert.equal(existsSync(join(OUT_DIR, "bracket_clean.glb")), true);
    assert.equal(existsSync(join(OUT_DIR, "bracket_clean.stl")), true);
  });

  await test("enclosure_clean PASSES all 3 gates and exports valid GLB 2.0, STL, blueprint SVG & PNG", () => {
    const { report, glbBytes, stlBytes, blueprintSvgStr, pngBytes } = runScene("enclosure_clean", OUT_DIR, { writeFiles: true });
    assert.equal(report.export_allowed, true);
    assert.equal(report.gate_status.GATE_MANIFOLD, "PASS");
    assert.equal(report.gate_status.GATE_MATE_CLEARANCE, "PASS");
    assert.equal(report.gate_status.GATE_CONNECTIVITY, "PASS");
    assert.equal(report.parts, 5);
    assert.equal(report.open_edges, 0);
    assert.equal(report.non_manifold_edges, 0);
    assert.equal(report.non_manifold_vertices, 0);
    assert.equal(report.connected_components, 1);
    assert.equal(report.euler_characteristic, 8);
    assert.equal(report.max_penetration, 0);
    assert.equal(report.error_receipts.length, 0);

    assert.ok(glbBytes && verifyGlbBuffer(glbBytes), "enclosure_clean.glb must be valid GLB 2.0");
    assert.ok(stlBytes && verifyStlBuffer(stlBytes), "enclosure_clean.stl must be valid binary STL");
    assert.ok(pngBytes && verifyPngBuffer(pngBytes), "enclosure_clean.png must be valid RGBA8 PNG");
    assert.ok(blueprintSvgStr.includes("<svg") && blueprintSvgStr.includes("</svg>"));
    assert.ok(blueprintSvgStr.includes('viewBox="0 0 1600 1100"'));
    assert.ok(blueprintSvgStr.includes("Ø 16.00 mm / Ø 28.00 mm"), "must show InnerBore Ø callouts in Top Plan");
    assert.ok(blueprintSvgStr.includes("TITLE BLOCK — enclosure_clean"));
    assert.ok(blueprintSvgStr.includes("chi = 8"));
    assert.ok(blueprintSvgStr.includes(report.sha256_mesh.slice(0, 16)));
    assert.equal(existsSync(join(OUT_DIR, "enclosure_clean.glb")), true);
    assert.equal(existsSync(join(OUT_DIR, "enclosure_clean.stl")), true);
    assert.equal(existsSync(join(OUT_DIR, "enclosure_clean.blueprint.svg")), true);
  });

  await test("NEGATIVE: enclosure_detached_lid FAILS GATE_CONNECTIVITY (E_DETACHED_COMPONENT) and blocks GLB/STL export", () => {
    const { prog, report, glbBytes, stlBytes, blueprintSvgStr } = runScene("enclosure_detached_lid", OUT_DIR, { writeFiles: true });
    assert.equal(report.export_allowed, false);
    assert.equal(report.gate_status.GATE_MANIFOLD, "PASS");
    assert.equal(report.gate_status.GATE_MATE_CLEARANCE, "PASS");
    assert.equal(report.gate_status.GATE_CONNECTIVITY, "FAIL");
    assert.equal(report.connected_components, 2);
    const rc = report.error_receipts.find((r) => r.code === "E_DETACHED_COMPONENT");
    assert.ok(rc, "must emit E_DETACHED_COMPONENT receipt");
    assert.ok(Math.abs(rc.metric - 0.024) < 0.002, `expected ~0.024m lid gap, got ${rc.metric}`);

    assert.equal(glbBytes, null);
    assert.equal(stlBytes, null);
    assert.equal(existsSync(join(OUT_DIR, "enclosure_detached_lid.glb")), false);
    assert.equal(existsSync(join(OUT_DIR, "enclosure_detached_lid.stl")), false);
    assert.throws(() => exportGlbBuffer(prog, "enclosure_detached_lid"), /VerificationGateBlocked/);
    assert.throws(() => exportStlBuffer(prog), /VerificationGateBlocked/);
    assert.ok(blueprintSvgStr.includes("EXPORT BLOCKED"));
  });

  await test("NEGATIVE: vessel_floating_mast FAILS GATE_CONNECTIVITY and blocks GLB/STL export", () => {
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

  await test("NEGATIVE: vessel_overlapping_parts FAILS GATE_MATE_CLEARANCE and blocks GLB/STL export", () => {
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

  await test("NEGATIVE: bracket_open_face FAILS GATE_MANIFOLD and blocks GLB/STL export", () => {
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

  await test("NEGATIVE: vessel_open_face & bracket_overlapping_parts also FAIL closed", () => {
    const vOpen = runScene("vessel_open_face", OUT_DIR, { writeFiles: false });
    assert.equal(vOpen.report.export_allowed, false);
    assert.equal(vOpen.report.gate_status.GATE_MANIFOLD, "FAIL");
    assert.ok(vOpen.report.open_edges >= 3);

    const bOv = runScene("bracket_overlapping_parts", OUT_DIR, { writeFiles: false });
    assert.equal(bOv.report.export_allowed, false);
    assert.equal(bOv.report.gate_status.GATE_MATE_CLEARANCE, "FAIL");
    assert.ok(bOv.report.max_penetration >= 0.005);
  });

  await test("Bit-exact cross-instance determinism (SHA-256 + FNV-1a) across 2 independent Wasm32 instances", () => {
    for (const fnName of ["build_vessel_clean", "build_bracket_clean", "build_enclosure_clean"]) {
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

  await test("CLI blueprint command writes valid 1600x1100 dimensioned SVG with callouts & title block", () => {
    const bpFile = join(OUT_DIR, "cli-enclosure.blueprint.svg");
    const stdout = execFileSync(process.execPath, [join(ROOT, "cli.mjs"), "blueprint", "enclosure_clean", "--out", bpFile], {
      cwd: ROOT,
      encoding: "utf8",
    });
    const meta = JSON.parse(stdout);
    assert.equal(meta.scene, "enclosure_clean");
    assert.equal(meta.export_allowed, true);
    assert.equal(existsSync(bpFile), true);
    const svg = readFileSync(bpFile, "utf8");
    assert.ok(svg.startsWith("<svg ") && svg.trimEnd().endsWith("</svg>"));
    assert.ok(svg.includes('viewBox="0 0 1600 1100"'));
    assert.ok(svg.includes("01 FRONT ELEVATION"));
    assert.ok(svg.includes("02 TOP PLAN"));
    assert.ok(svg.includes("03 SIDE ELEVATION"));
    assert.ok(svg.includes("04 ISOMETRIC SHADED"));
    assert.ok(svg.includes("Ø 16.00 mm / Ø 28.00 mm"));
    assert.ok(svg.includes("TITLE BLOCK — enclosure_clean"));
    assert.ok(svg.includes(meta.sha256_mesh.slice(0, 16)));
  });

  await test("CLI verify-all writes report.json, blueprint SVGs, and respects fail-closed export policy", () => {
    const verifyDir = join(OUT_DIR, "verify-all");
    execFileSync(process.execPath, [join(ROOT, "cli.mjs"), "verify-all", "--out", verifyDir], {
      cwd: ROOT,
      encoding: "utf8",
    });
    const rep = JSON.parse(readFileSync(join(verifyDir, "report.json"), "utf8"));
    assert.equal(rep.kernel, "pure-hull-wasm32");
    assert.equal(rep.scenes.vessel_clean.export_allowed, true);
    assert.equal(rep.scenes.bracket_clean.export_allowed, true);
    assert.equal(rep.scenes.enclosure_clean.export_allowed, true);
    assert.equal(rep.scenes.vessel_floating_mast.export_allowed, false);
    assert.equal(rep.scenes.vessel_overlapping_parts.export_allowed, false);
    assert.equal(rep.scenes.bracket_open_face.export_allowed, false);
    assert.equal(rep.scenes.enclosure_detached_lid.export_allowed, false);

    assert.equal(existsSync(join(verifyDir, "vessel_clean.glb")), true);
    assert.equal(existsSync(join(verifyDir, "bracket_clean.glb")), true);
    assert.equal(existsSync(join(verifyDir, "enclosure_clean.glb")), true);
    assert.equal(existsSync(join(verifyDir, "enclosure_clean.blueprint.svg")), true);
    assert.equal(existsSync(join(verifyDir, "enclosure_detached_lid.blueprint.svg")), true);
    assert.equal(existsSync(join(verifyDir, "vessel_floating_mast.glb")), false);
    assert.equal(existsSync(join(verifyDir, "vessel_overlapping_parts.glb")), false);
    assert.equal(existsSync(join(verifyDir, "bracket_open_face.glb")), false);
    assert.equal(existsSync(join(verifyDir, "enclosure_detached_lid.glb")), false);
    assert.equal(existsSync(join(verifyDir, "enclosure_detached_lid.stl")), false);
  });

  await test("Live stdio MCP server (mcp.mjs): initialize, tools/list, eval_inspect, blueprint, path traversal guard, fail-closed export", async () => {
    const child = spawn(process.execPath, [join(ROOT, "mcp.mjs")], {
      cwd: ROOT,
      env: { ...process.env, HULL3D_MCP_ROOT: OUT_DIR },
      stdio: ["pipe", "pipe", "pipe"],
    });
    const rl = createInterface({ input: child.stdout });
    const pending = new Map();

    rl.on("line", (line) => {
      const msg = JSON.parse(line);
      const resolver = pending.get(msg.id);
      if (resolver) {
        pending.delete(msg.id);
        resolver(msg);
      }
    });

    let nextId = 1;
    const rpc = (method, params) =>
      new Promise((resolveMsg, rejectMsg) => {
        const id = nextId++;
        const timer = setTimeout(() => rejectMsg(new Error(`MCP timeout waiting for ${method}`)), 8000);
        pending.set(id, (msg) => {
          clearTimeout(timer);
          resolveMsg(msg);
        });
        child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
      });

    try {
      // 1. initialize + notifications/initialized
      const initRes = await rpc("initialize", {
        protocolVersion: "2024-11-05",
        capabilities: {},
        clientInfo: { name: "hull3d-test", version: "1.0.0" },
      });
      assert.equal(initRes.result.serverInfo.name, "hull-3d");
      assert.ok(initRes.result.capabilities.tools);
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

      // 2. tools/list
      const listRes = await rpc("tools/list", {});
      const toolNames = listRes.result.tools.map((t) => t.name).sort();
      assert.deepEqual(toolNames, [
        "eval",
        "export",
        "hull3d_blueprint",
        "hull3d_eval_inspect",
        "hull3d_export",
        "hull3d_list_scenes",
        "inspect",
        "tx",
      ]);

      // 3. hull3d_list_scenes
      const scenesRes = await rpc("tools/call", { name: "hull3d_list_scenes", arguments: {} });
      assert.equal(scenesRes.result.isError, false);
      const scenesPayload = JSON.parse(scenesRes.result.content[0].text);
      assert.ok(scenesPayload.scenes.some((s) => s.name === "enclosure_clean"));
      assert.ok(scenesPayload.scenes.some((s) => s.name === "enclosure_detached_lid"));
      assert.ok(scenesPayload.unit_builders.includes("build_unit_pocketed_block"));
      assert.equal(scenesPayload.semantic_tags.length, 10);

      // 4. hull3d_eval_inspect (clean + faulted)
      const inspectCleanRes = await rpc("tools/call", {
        name: "hull3d_eval_inspect",
        arguments: { scene: "enclosure_clean" },
      });
      assert.equal(inspectCleanRes.result.isError, false);
      const cleanData = JSON.parse(inspectCleanRes.result.content[0].text);
      assert.equal(cleanData.export_allowed, true);
      assert.equal(cleanData.euler_characteristic, 8);
      assert.ok(cleanData.semantic_tag_triangles.InnerBore > 0);
      assert.equal(cleanData.sha256_mesh.length, 64);

      const inspectFaultRes = await rpc("tools/call", {
        name: "hull3d_eval_inspect",
        arguments: { scene: "enclosure_detached_lid" },
      });
      assert.equal(inspectFaultRes.result.isError, false);
      const faultData = JSON.parse(inspectFaultRes.result.content[0].text);
      assert.equal(faultData.export_allowed, false);
      assert.equal(faultData.gate_status.GATE_CONNECTIVITY, "FAIL");
      assert.ok(faultData.error_receipts.some((r) => r.code === "E_DETACHED_COMPONENT"));

      // 5. hull3d_blueprint (valid file + inline, and path traversal rejection)
      const mcpBpPath = join(OUT_DIR, "mcp-enclosure.blueprint.svg");
      const bpRes = await rpc("tools/call", {
        name: "hull3d_blueprint",
        arguments: { scene: "enclosure_clean", outPath: mcpBpPath, baseDir: OUT_DIR, inline: true },
      });
      assert.equal(bpRes.result.isError, false);
      const bpData = JSON.parse(bpRes.result.content[0].text);
      assert.equal(existsSync(mcpBpPath), true);
      assert.ok(bpData.svg.includes('viewBox="0 0 1600 1100"') && bpData.svg.includes("Ø 16.00 mm / Ø 28.00 mm"));

      const badBpRes = await rpc("tools/call", {
        name: "hull3d_blueprint",
        arguments: { scene: "enclosure_clean", outPath: "../outside.svg" },
      });
      assert.equal(badBpRes.result.isError, true);
      assert.ok(badBpRes.result.content[0].text.includes("PathTraversalRejected"));

      // 6. hull3d_export (clean succeeds, faulted strictly blocks fail-closed)
      const mcpExportDir = join(OUT_DIR, "mcp-export");
      const expCleanRes = await rpc("tools/call", {
        name: "hull3d_export",
        arguments: { scene: "enclosure_clean", outDir: mcpExportDir, baseDir: OUT_DIR },
      });
      assert.equal(expCleanRes.result.isError, false);
      const expClean = JSON.parse(expCleanRes.result.content[0].text);
      assert.equal(expClean.export_allowed, true);
      assert.equal(expClean.files.length, 2);
      assert.equal(existsSync(join(mcpExportDir, "enclosure_clean.glb")), true);
      assert.equal(existsSync(join(mcpExportDir, "enclosure_clean.stl")), true);

      const expFaultRes = await rpc("tools/call", {
        name: "hull3d_export",
        arguments: { scene: "enclosure_detached_lid", outDir: mcpExportDir, baseDir: OUT_DIR },
      });
      assert.equal(expFaultRes.result.isError, true);
      const expFault = JSON.parse(expFaultRes.result.content[0].text);
      assert.equal(expFault.error, "VerificationGateBlocked");
      assert.equal(expFault.export_allowed, false);
      assert.ok(expFault.error_receipts.some((r) => r.code === "E_DETACHED_COMPONENT"));
      assert.equal(existsSync(join(mcpExportDir, "enclosure_detached_lid.glb")), false);
      assert.equal(existsSync(join(mcpExportDir, "enclosure_detached_lid.stl")), false);
    } finally {
      rl.close();
      child.stdin.end();
      child.kill();
    }
  });

  await test("Live stdio MCP server hardening: baseDir confinement, symlink escape, JSON-RPC null/-32600, protocol negotiation, prototype key, sentinel preservation", async () => {
    const mcpRoot = join(OUT_DIR, "mcp-hardening-root");
    const mcpOutside = join(OUT_DIR, "mcp-hardening-outside");
    mkdirSync(mcpRoot, { recursive: true });
    mkdirSync(mcpOutside, { recursive: true });

    const dirSymlink = join(mcpRoot, "escape-dir-link");
    symlinkSync(mcpOutside, dirSymlink);
    const danglingSymlink = join(mcpRoot, "escape-dangling-link.svg");
    symlinkSync(join(mcpOutside, "dangling-written.svg"), danglingSymlink);

    const child = spawn(process.execPath, [join(ROOT, "mcp.mjs")], {
      cwd: ROOT,
      env: { ...process.env, HULL3D_MCP_ROOT: mcpRoot },
      stdio: ["pipe", "pipe", "pipe"],
    });
    const rl = createInterface({ input: child.stdout });
    const queuedLines = [];
    const lineWaiters = [];

    rl.on("line", (line) => {
      const msg = JSON.parse(line);
      if (lineWaiters.length > 0) {
        const resolveNext = lineWaiters.shift();
        resolveNext(msg);
      } else {
        queuedLines.push(msg);
      }
    });

    const nextMsg = (label) =>
      new Promise((resolveMsg, rejectMsg) => {
        if (queuedLines.length > 0) {
          resolveMsg(queuedLines.shift());
          return;
        }
        const timer = setTimeout(() => rejectMsg(new Error(`MCP timeout waiting for ${label}`)), 8000);
        lineWaiters.push((msg) => {
          clearTimeout(timer);
          resolveMsg(msg);
        });
      });

    let nextId = 1;
    const rpc = async (method, params) => {
      const id = nextId++;
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
      const msg = await nextMsg(method);
      assert.equal(msg.id, id, `unexpected response id for ${method}`);
      return msg;
    };

    try {
      // 1. Unsupported protocolVersion negotiates back to PROTOCOL_VERSION (2024-11-05)
      const initRes = await rpc("initialize", {
        protocolVersion: "1999-01-01",
        capabilities: {},
        clientInfo: { name: "hull3d-hardening-test", version: "1.0.0" },
      });
      assert.equal(initRes.result.protocolVersion, "2024-11-05");
      child.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");

      // 2. JSON-RPC null message returns -32600 (id: null) AND subsequent ping (id: 99) still succeeds
      child.stdin.write('null\n{"jsonrpc":"2.0","id":99,"method":"ping"}\n');
      const nullErr = await nextMsg("null-invalid-request");
      assert.equal(nullErr.id, null);
      assert.equal(nullErr.error.code, -32600);
      const pingRes = await nextMsg("ping-after-null");
      assert.equal(pingRes.id, 99);
      assert.deepEqual(pingRes.result, {});

      // 3. Prototype key scene: "constructor" rejected cleanly as UnknownScene (no crash)
      const protoRes = await rpc("tools/call", {
        name: "hull3d_eval_inspect",
        arguments: { scene: "constructor" },
      });
      assert.equal(protoRes.result.isError, true);
      assert.ok(protoRes.result.content[0].text.includes("UnknownScene"));

      // 4. Caller baseDir CANNOT escape HULL3D_MCP_ROOT
      const escapedBpPath = join(mcpOutside, "escaped-via-basedir.svg");
      const escapeBaseRes = await rpc("tools/call", {
        name: "hull3d_blueprint",
        arguments: { scene: "enclosure_clean", outPath: escapedBpPath, baseDir: mcpOutside },
      });
      assert.equal(escapeBaseRes.result.isError, true);
      assert.ok(escapeBaseRes.result.content[0].text.includes("PathTraversalRejected"));
      assert.equal(existsSync(escapedBpPath), false);

      const escapedExpDir = join(mcpOutside, "escaped-export-dir");
      const escapeExpBaseRes = await rpc("tools/call", {
        name: "hull3d_export",
        arguments: { scene: "enclosure_clean", outDir: escapedExpDir, baseDir: mcpOutside },
      });
      assert.equal(escapeExpBaseRes.result.isError, true);
      assert.ok(escapeExpBaseRes.result.content[0].text.includes("PathTraversalRejected"));
      assert.equal(existsSync(escapedExpDir), false);

      // 5. Symlink inside HULL3D_MCP_ROOT pointing outside CANNOT be written through
      const symlinkBpTarget = join(dirSymlink, "via-dir-symlink.svg");
      const symBpRes = await rpc("tools/call", {
        name: "hull3d_blueprint",
        arguments: { scene: "enclosure_clean", outPath: symlinkBpTarget },
      });
      assert.equal(symBpRes.result.isError, true);
      assert.ok(symBpRes.result.content[0].text.includes("PathTraversalRejected"));
      assert.equal(existsSync(join(mcpOutside, "via-dir-symlink.svg")), false);

      const symlinkExpDir = join(dirSymlink, "via-dir-symlink-export");
      const symExpRes = await rpc("tools/call", {
        name: "hull3d_export",
        arguments: { scene: "enclosure_clean", outDir: symlinkExpDir },
      });
      assert.equal(symExpRes.result.isError, true);
      assert.ok(symExpRes.result.content[0].text.includes("PathTraversalRejected"));
      assert.equal(existsSync(join(mcpOutside, "via-dir-symlink-export")), false);

      const danglingRes = await rpc("tools/call", {
        name: "hull3d_blueprint",
        arguments: { scene: "enclosure_clean", outPath: danglingSymlink },
      });
      assert.equal(danglingRes.result.isError, true);
      assert.ok(danglingRes.result.content[0].text.includes("PathTraversalRejected"));
      assert.equal(existsSync(join(mcpOutside, "dangling-written.svg")), false);

      // 6. Refused fail-closed hull3d_export on enclosure_detached_lid MUST NOT delete pre-existing sentinel files
      const sentinelDir = join(mcpRoot, "sentinel-export");
      mkdirSync(sentinelDir, { recursive: true });
      const sentinelGlb = join(sentinelDir, "enclosure_detached_lid.glb");
      const sentinelStl = join(sentinelDir, "enclosure_detached_lid.stl");
      writeFileSync(sentinelGlb, "SENTINEL_GLB_DO_NOT_DELETE", "utf8");
      writeFileSync(sentinelStl, "SENTINEL_STL_DO_NOT_DELETE", "utf8");

      const refusedRes = await rpc("tools/call", {
        name: "hull3d_export",
        arguments: { scene: "enclosure_detached_lid", outDir: sentinelDir },
      });
      assert.equal(refusedRes.result.isError, true);
      const refusedPayload = JSON.parse(refusedRes.result.content[0].text);
      assert.equal(refusedPayload.error, "VerificationGateBlocked");
      assert.equal(existsSync(sentinelGlb), true, "refused export must not delete pre-existing .glb sentinel");
      assert.equal(existsSync(sentinelStl), true, "refused export must not delete pre-existing .stl sentinel");
      assert.equal(readFileSync(sentinelGlb, "utf8"), "SENTINEL_GLB_DO_NOT_DELETE");
      assert.equal(readFileSync(sentinelStl, "utf8"), "SENTINEL_STL_DO_NOT_DELETE");
    } finally {
      rl.close();
      child.stdin.end();
      child.kill();
    }
  });

  await test("hull-3d v2 new watertight primitives (wedge, gable_roof, gear_wheel) pass all 3 Wasm32 gates", () => {
    const prog = createProgram();
    const a = prog.actions;
    const ks = prog.tables.KernelState;

    assert.equal(a.build_unit_wedge(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.euler_characteristic[0], 2);
    assert.ok(Math.abs(ks.total_volume[0] - 1.6 * 1.0 * 0.8 * 0.5) < 1e-4, `wedge vol=${ks.total_volume[0]}`);

    assert.equal(a.build_unit_gable_roof(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.euler_characteristic[0], 2);
    assert.ok(Math.abs(ks.total_volume[0] - 2.0 * 1.6 * 0.9 * 0.5) < 1e-4, `gable_roof vol=${ks.total_volume[0]}`);

    assert.equal(a.build_unit_gear_wheel(), 1);
    assert.equal(ks.open_edges[0], 0);
    assert.equal(ks.non_manifold_edges[0], 0);
    assert.equal(ks.euler_characteristic[0], 2);
    assert.ok(ks.total_volume[0] > 0.4, `gear_wheel vol=${ks.total_volume[0]}`);
  });

  await test("Sculta-Pipe DSL, @param overrides, tx checkpoints, strict rollback, and game GLB/MegaBuf export", async () => {
    const { readdirSync } = await import("node:fs");
    const { createHull3dSession } = await import("./tx.mjs");
    const { exportGameGlbBuffer, exportMegaBufAsset } = await import("./game_export.mjs");

    const prog = createProgram();
    const session = createHull3dSession(prog);

    const recipesDir = join(ROOT, "recipes");
    const files = readdirSync(recipesDir).filter((f) => f.endsWith(".h3d")).sort();
    assert.ok(files.length >= 7, `expected >= 7 parametric .h3d recipes, found ${files.length}`);

    const decodeGlb = (buf) => {
      assert.equal(buf.readUInt32LE(0), 0x46546c67);
      assert.equal(buf.readUInt32LE(4), 2);
      assert.equal(buf.readUInt32LE(8), buf.byteLength);
      const jsonLen = buf.readUInt32LE(12);
      assert.equal(buf.readUInt32LE(16), 0x4e4f534a);
      const json = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
      const binHdr = 20 + jsonLen;
      const binLen = buf.readUInt32LE(binHdr);
      assert.equal(buf.readUInt32LE(binHdr + 4), 0x004e4942);
      assert.equal(binLen, json.buffers[0].byteLength);
      return { json, bin: buf.subarray(binHdr + 8, binHdr + 8 + binLen) };
    };

    for (const file of files) {
      const src = readFileSync(join(recipesDir, file), "utf8");
      const ev = session.evalRecipe(src);
      assert.equal(ev.ok, true, `${file} failed gates: ${JSON.stringify(ev.result.report.error_receipts)}`);
      const mb = exportMegaBufAsset(prog, ev.result, { groundToY0: true });
      assert.ok(mb.vertexCount > 0 && mb.triangleCount > 0);
      assert.ok(Math.abs(mb.aabbEngine.min[1]) < 1e-4, `${file} minY not grounded: ${mb.aabbEngine.min[1]}`);
      assert.ok(mb.sockets.length >= 1, `${file} must declare at least 1 socket`);
      assert.ok(mb.colliders.length >= 1, `${file} must emit at least 1 collider`);
      const glb = exportGameGlbBuffer(prog, ev.result, { groundToY0: true });
      const { json } = decodeGlb(glb);
      assert.equal(json.asset.version, "2.0");
      assert.ok(json.meshes[0].primitives.length >= 1);
      assert.ok(json.nodes[0].children.length === mb.sockets.length + mb.colliders.length);
      for (const prim of json.meshes[0].primitives) {
        assert.ok(prim.material >= 0 && prim.material < json.materials.length);
      }
    }

    // Preset GLB with zero sockets/colliders MUST omit empty `children` array (glTF 2.0 minItems: 1)
    const presetEv = session.evalPreset("bracket_clean");
    assert.equal(presetEv.ok, true);
    const { json: presetGltf } = decodeGlb(exportGameGlbBuffer(prog, presetEv.result));
    assert.equal("children" in presetGltf.nodes[0], false, "preset root node must omit empty children array");

    // Sphere and capsule colliders emit true non-box convex hulls (>8 vertices), not 8-vertex boxes
    const colliderSrc = `
      @model collider_shapes
      body = box(1, 1, 3) | material(stone_slate) | grounded
      collider sphere auto orb
      collider capsule auto pill
    `;
    const colEv = session.evalRecipe(colliderSrc);
    assert.equal(colEv.ok, true);
    const { json: colGltf } = decodeGlb(exportGameGlbBuffer(prog, colEv.result));
    const ucxOrb = colGltf.meshes.find((m) => m.name === "UCX_orb");
    const ucxPill = colGltf.meshes.find((m) => m.name === "UCX_pill");
    assert.ok(ucxOrb && colGltf.accessors[ucxOrb.primitives[0].attributes.POSITION].count > 8, "sphere UCX must not be an 8-vert box");
    assert.ok(ucxPill && colGltf.accessors[ucxPill.primitives[0].attributes.POSITION].count > 8, "capsule UCX must not be an 8-vert box");

    // Unknown or duplicate named arguments in pipe.mjs MUST fail closed
    assert.throws(
      () => session.evalRecipe(`
        @model typo_arg
        a = box(1, 1, 1) | grounded
        b = box(0.5, 0.5, 0.5) | mate(a.top -> bottom, offest=(0, 0, 1))
      `),
      /unknown named argument 'offest'/
    );
    assert.throws(
      () => session.evalRecipe(`
        @model empty_val
        a = box(1, 1, 1) | grounded
        b = box(0.5, 0.5, 0.5) | mate(a.top -> bottom, offset=)
      `),
      /empty value for named argument 'offset'/
    );
    assert.throws(
      () => session.evalRecipe(`
        @model dup_arg
        a = box(1, 1, 1) | grounded
        b = box(0.5, 0.5, 0.5) | mate(a.top -> bottom, offset=(0,0,0), offset=(0,0,1))
      `),
      /duplicate named argument 'offset'/
    );

    // Verify tx checkpoint + strict rollback restores exact Wasm32 slab SHA-256
    const goodSrc = readFileSync(join(recipesDir, "watchtower.h3d"), "utf8");
    const goodEv = session.evalRecipe(goodSrc, { params: { shaft_h: 3.0 } });
    assert.equal(goodEv.ok, true);
    const cp = session.checkpoint("tall-watchtower");
    const shaBefore = goodEv.result.report.sha256_mesh;

    // Broken floating part recipe with strict: true MUST auto-rollback AND fail export if passed directly
    const brokenSrc = `
      @model broken_tower
      base = box(1, 1, 1) | material(stone_slate) | grounded
      floater = box(0.5, 0.5, 0.5) | material(timber_oak) | mate(base.top -> bottom, offset=(0, 0, 0.5))
    `;
    const badEv = session.evalRecipe(brokenSrc, { strict: true });
    assert.equal(badEv.ok, false);
    assert.equal(badEv.rolled_back, true);
    assert.equal(computeMeshSha256(prog), shaBefore, "strict rollback must restore exact Wasm32 memory");
    assert.throws(() => exportGameGlbBuffer(prog, badEv.result), /VerificationGateBlocked/);

    // Non-strict eval followed by invalid rollback targets (must reject without mutating) then valid rollback(cp.id)
    const diffSrc = goodSrc.replace("shaft_h = 2.4", "shaft_h = 2.8");
    const diffEv = session.evalRecipe(diffSrc);
    const shaDiff = diffEv.result.report.sha256_mesh;
    assert.throws(() => session.rollback(0), /Invalid rollback target/);
    assert.throws(() => session.rollback(-1), /Invalid rollback target/);
    assert.throws(() => session.rollback(1.5), /Invalid rollback target/);
    assert.throws(() => session.rollback(null), /Invalid rollback target/);
    assert.equal(computeMeshSha256(prog), shaDiff, "invalid rollback target must not mutate slab");
    const diff = session.diffCheckpoints(cp.id);
    assert.equal(diff.same_mesh, false);
    const rb = session.rollback(cp.id);
    assert.equal(rb.sha256, shaBefore);
    assert.equal(computeMeshSha256(prog), shaBefore);
  });

  await test("Upgraded stdio MCP 4-tool agent workflow (eval, inspect, tx, export)", async () => {
    const mcpRoot = join(OUT_DIR, "mcp-v2-root");
    mkdirSync(mcpRoot, { recursive: true });

    const child = spawn(process.execPath, [join(ROOT, "mcp.mjs")], {
      cwd: ROOT,
      env: { ...process.env, HULL3D_MCP_ROOT: mcpRoot },
      stdio: ["pipe", "pipe", "pipe"],
    });
    const rl = createInterface({ input: child.stdout });
    const pending = new Map();
    let nextId = 1;
    rl.on("line", (line) => {
      const msg = JSON.parse(line);
      const resolve = pending.get(msg.id);
      if (resolve) {
        pending.delete(msg.id);
        resolve(msg);
      }
    });
    const rpc = (method, params) =>
      new Promise((resolve, reject) => {
        const id = nextId++;
        const timer = setTimeout(() => reject(new Error(`MCP v2 timeout on ${method}`)), 8000);
        pending.set(id, (msg) => {
          clearTimeout(timer);
          resolve(msg);
        });
        child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
      });

    try {
      await rpc("initialize", { protocolVersion: "2025-03-26", capabilities: {}, clientInfo: { name: "test-v2", version: "2.0" } });
      const listRes = await rpc("tools/list", {});
      const names = listRes.result.tools.map((t) => t.name);
      for (const reqTool of ["eval", "inspect", "tx", "export"]) {
        assert.ok(names.includes(reqTool), `missing v2 MCP tool '${reqTool}'`);
      }

      const recipe = readFileSync(join(ROOT, "recipes/waterwheel_mill.h3d"), "utf8");
      const evalRes = await rpc("tools/call", {
        name: "eval",
        arguments: {
          source: recipe,
          params: { wheel_r: 1.2 },
          strict: true,
          autoCheckpoint: true,
          label: "mill-v1",
          blueprintOutPath: join(mcpRoot, "mill.blueprint.svg"),
          contactSheetOutPath: join(mcpRoot, "mill.contact.png"),
        },
      });
      assert.equal(evalRes.result.isError, false);
      const evalBody = JSON.parse(evalRes.result.content[0].text);
      assert.equal(evalBody.ok, true);
      assert.equal(evalBody.checkpoint.id, "cp_1");
      assert.equal(existsSync(join(mcpRoot, "mill.blueprint.svg")), true);
      assert.equal(existsSync(join(mcpRoot, "mill.contact.png")), true);

      const inspectRes = await rpc("tools/call", { name: "inspect", arguments: { lint: true } });
      assert.equal(inspectRes.result.isError, false);
      const inspectBody = JSON.parse(inspectRes.result.content[0].text);
      assert.equal(inspectBody.model, "waterwheel_mill");
      assert.ok(inspectBody.sockets.length === 3);

      const txListRes = await rpc("tools/call", { name: "tx", arguments: { action: "list" } });
      assert.equal(JSON.parse(txListRes.result.content[0].text).checkpoints.length, 1);

      const expRes = await rpc("tools/call", {
        name: "export",
        arguments: { outDir: join(mcpRoot, "out"), formats: ["glb", "manifest"] },
      });
      assert.equal(expRes.result.isError, false);
      const expBody = JSON.parse(expRes.result.content[0].text);
      assert.equal(expBody.files.length, 2);
      assert.equal(existsSync(join(mcpRoot, "out/waterwheel_mill.glb")), true);
      assert.equal(existsSync(join(mcpRoot, "out/waterwheel_mill.manifest.json")), true);
    } finally {
      rl.close();
      child.stdin.end();
      child.kill();
    }
  });
} finally {
  rmSync(OUT_DIR, { recursive: true, force: true });
}

const wasmBytes = readFileSync(WASM_PATH);
console.log(`\nSUMMARY: ${passed}/${passed + failed} tests PASSED | Wasm32=${wasmBytes.byteLength} B | SoA=${HULL_LAYOUT.totalBytes} B`);
if (failed > 0) process.exit(1);
