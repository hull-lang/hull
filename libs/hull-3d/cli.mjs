#!/usr/bin/env node
// hull-3d zero-dep CLI runner & fail-closed exporter over pure-.hull Wasm32 SoA memory.
// Reads Vertices, Triangles, Parts, and Gate receipts directly from WebAssembly.Memory.
// Strictly refuses to write GLB/STL when any of the 3 Wasm32 gates fail.

import crypto from "node:crypto";
import { mkdirSync, readFileSync, unlinkSync, writeFileSync, existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";
import { renderEngineeringBlueprintSvg } from "./blueprint.mjs";
import { createProgram, HULL_LAYOUT, WASM_MODULE } from "./dist/wasm/program.js";

const ROOT = dirname(fileURLToPath(import.meta.url));
const WASM_PATH = join(ROOT, "dist/wasm/program.wasm");

export const SEMANTIC_TAGS = [
  { name: "Top", alias: "Deck", rgb: [0x56, 0xb4, 0xe9] },
  { name: "Bottom", alias: "Bottom", rgb: [0xd5, 0x5e, 0x00] },
  { name: "Port", alias: "Port", rgb: [0x00, 0x9e, 0x73] },
  { name: "Starboard", alias: "Starboard", rgb: [0xcc, 0x79, 0xa7] },
  { name: "Bow", alias: "Bow", rgb: [0xf0, 0xe4, 0x42] },
  { name: "Stern", alias: "Stern", rgb: [0x64, 0x74, 0x8b] },
  { name: "OuterRim", alias: "Rim", rgb: [0xe6, 0x9f, 0x00] },
  { name: "InnerBore", alias: "InnerBore", rgb: [0x00, 0x72, 0xb2] },
  { name: "KeelSeat", alias: "Keel", rgb: [0xe1, 0x1d, 0x48] },
  { name: "MastStep", alias: "MastStep", rgb: [0x8b, 0x5c, 0xf6] },
];

export const MATERIALS = [
  { name: "hull_white", rgb: [0xee, 0xf2, 0xf6], spec: 0.14, roughness: 0.42, metallic: 0.05, emissive: [0, 0, 0] },
  { name: "hull_navy", rgb: [0x3d, 0x6a, 0x94], spec: 0.12, roughness: 0.45, metallic: 0.08, emissive: [0, 0, 0] },
  { name: "deck_teak", rgb: [0xca, 0x9e, 0x6b], spec: 0.05, roughness: 0.72, metallic: 0.0, emissive: [0, 0, 0] },
  { name: "cabin_white", rgb: [0xf7, 0xf9, 0xfb], spec: 0.14, roughness: 0.38, metallic: 0.05, emissive: [0, 0, 0] },
  { name: "glazing", rgb: [0x1b, 0x49, 0x65], spec: 0.36, roughness: 0.12, metallic: 0.15, emissive: [0, 0, 0] },
  { name: "keel_lead", rgb: [0x5a, 0x6e, 0x82], spec: 0.10, roughness: 0.55, metallic: 0.75, emissive: [0, 0, 0] },
  { name: "mast_alloy", rgb: [0xc6, 0xd1, 0xdc], spec: 0.34, roughness: 0.28, metallic: 0.85, emissive: [0, 0, 0] },
  { name: "hardware_bronze", rgb: [0xd4, 0x9b, 0x4b], spec: 0.30, roughness: 0.34, metallic: 0.88, emissive: [0, 0, 0] },
  { name: "cast_steel", rgb: [0x96, 0xaa, 0xbc], spec: 0.24, roughness: 0.40, metallic: 0.82, emissive: [0, 0, 0] },
  { name: "bronze_bushing", rgb: [0xd9, 0x9e, 0x4c], spec: 0.30, roughness: 0.32, metallic: 0.90, emissive: [0, 0, 0] },
  { name: "steel_pin", rgb: [0xc4, 0xcf, 0xda], spec: 0.34, roughness: 0.26, metallic: 0.92, emissive: [0, 0, 0] },
  // Woodpunk & game-prop materials (indices 11..21)
  { name: "timber_oak", rgb: [0xb9, 0x7e, 0x46], spec: 0.06, roughness: 0.76, metallic: 0.0, emissive: [0, 0, 0] },
  { name: "timber_dark", rgb: [0x5c, 0x3b, 0x24], spec: 0.05, roughness: 0.82, metallic: 0.0, emissive: [0, 0, 0] },
  { name: "stone_slate", rgb: [0x6e, 0x77, 0x82], spec: 0.08, roughness: 0.86, metallic: 0.0, emissive: [0, 0, 0] },
  { name: "stone_moss", rgb: [0x58, 0x72, 0x57], spec: 0.06, roughness: 0.88, metallic: 0.0, emissive: [0, 0, 0] },
  { name: "copper_verdigris", rgb: [0x57, 0xa8, 0x93], spec: 0.22, roughness: 0.46, metallic: 0.72, emissive: [0, 0, 0] },
  { name: "iron_forged", rgb: [0x3b, 0x41, 0x4a], spec: 0.24, roughness: 0.44, metallic: 0.86, emissive: [0, 0, 0] },
  { name: "lantern_amber", rgb: [0xff, 0xc8, 0x57], spec: 0.40, roughness: 0.20, metallic: 0.05, emissive: [1.0, 0.72, 0.22] },
  { name: "roof_shingle", rgb: [0x8b, 0x45, 0x33], spec: 0.06, roughness: 0.80, metallic: 0.0, emissive: [0, 0, 0] },
  { name: "blight_core", rgb: [0xa8, 0x55, 0xf7], spec: 0.42, roughness: 0.22, metallic: 0.10, emissive: [0.68, 0.22, 0.98] },
  { name: "brass_gear", rgb: [0xd9, 0xa4, 0x41], spec: 0.34, roughness: 0.30, metallic: 0.90, emissive: [0, 0, 0] },
  { name: "water_foam", rgb: [0xc8, 0xeb, 0xf4], spec: 0.18, roughness: 0.25, metallic: 0.0, emissive: [0, 0, 0] },
];

export function resolveMaterialId(nameOrId) {
  if (typeof nameOrId === "number" && Number.isInteger(nameOrId) && nameOrId >= 0 && nameOrId < MATERIALS.length) {
    return nameOrId;
  }
  const key = String(nameOrId).trim().toLowerCase();
  const idx = MATERIALS.findIndex((m) => m.name === key);
  if (idx >= 0) return idx;
  throw new Error(`Unknown material '${nameOrId}'. Available: ${MATERIALS.map((m) => m.name).join(", ")}`);
}

export function resolveSemanticTagId(nameOrId) {
  if (typeof nameOrId === "number" && Number.isInteger(nameOrId) && nameOrId >= 0 && nameOrId < SEMANTIC_TAGS.length) {
    return nameOrId;
  }
  const key = String(nameOrId).trim().toLowerCase().replace(/[^a-z0-9]/g, "");
  const aliasMap = {
    top: 0,
    deck: 0,
    bottom: 1,
    bot: 1,
    base: 1,
    port: 2,
    left: 2,
    starboard: 3,
    stbd: 3,
    right: 3,
    bow: 4,
    front: 4,
    stern: 5,
    back: 5,
    rear: 5,
    outerrim: 6,
    rim: 6,
    sides: 6,
    outer: 6,
    innerbore: 7,
    bore: 7,
    keelseat: 8,
    keel: 8,
    maststep: 9,
    mast: 9,
  };
  if (key in aliasMap) return aliasMap[key];
  throw new Error(`Unknown semantic tag '${nameOrId}'. Available: ${SEMANTIC_TAGS.map((t) => t.name).join(", ")}`);
}

const PART_NAMES = {
  1: "hull",
  2: "fin_keel",
  3: "keel_bulb",
  4: "spade_rudder",
  5: "cabin_coachroof",
  6: "mast",
  7: "boom",
  8: "spreader_port_lo",
  9: "spreader_stbd_lo",
  10: "spreader_port_hi",
  11: "spreader_stbd_hi",
  12: "winch_port",
  13: "winch_stbd",
  21: "base_flange",
  22: "vertical_web_boss",
  23: "gusset_port",
  24: "gusset_stbd",
  25: "bronze_bushing",
  26: "steel_pin",
  31: "box",
  32: "beveled_box",
  33: "shelled_box",
  35: "cylinder",
  36: "ellipsoid",
  37: "foil_loft",
  38: "plate_4holes",
  39: "bored_boss_web",
  40: "chamfered_prism",
  41: "enclosure_body",
  42: "enclosure_lid",
  43: "mounting_ear_bow",
  44: "mounting_ear_stern",
  45: "bulkhead_boss",
  46: "hollow_enclosure",
  47: "extruded_profile",
  48: "pocketed_block",
  49: "wedge",
  50: "gable_roof",
  51: "gear_wheel",
};

export const UNIT_BUILDERS = [
  "build_unit_box",
  "build_unit_beveled_box",
  "build_unit_shell",
  "build_unit_cylinder",
  "build_unit_ellipsoid",
  "build_unit_foil",
  "build_unit_plate_4holes",
  "build_unit_bored_boss",
  "build_unit_chamfered_prism",
  "build_unit_hollow_enclosure",
  "build_unit_extruded_profile",
  "build_unit_pocketed_block",
  "build_unit_wedge",
  "build_unit_gable_roof",
  "build_unit_gear_wheel",
];

const GATE_NAMES = {
  1: "GATE_MANIFOLD",
  2: "GATE_MATE_CLEARANCE",
  3: "GATE_CONNECTIVITY",
};

const CODE_NAMES = {
  1: "E_NON_MANIFOLD_MESH",
  2: "E_MATE_RESIDUAL",
  3: "E_BORE_CLEARANCE_VIOLATION",
  4: "E_INTERPENETRATION",
  5: "E_DETACHED_COMPONENT",
};

export const SCENES = {
  vessel_clean: {
    action: "build_vessel_clean",
    unit: "m",
    unitScale: 1.0,
    views: [
      { title: "01 BOW ELEVATION (+X)", dir: [1, 0, 0], up: [0, 0, 1], fitZCap: 2.8, fixedAabb: [[-5.05, -1.65, -2.02], [5.05, 1.65, 3.25]] },
      { title: "02 PORT ELEVATION (-Y)", dir: [0, -1, 0], up: [0, 0, 1], fitZCap: 3.2, fixedAabb: [[-5.05, -1.65, -2.02], [5.05, 1.65, 3.25]] },
      { title: "03 DECK PLAN (+Z)", dir: [0, 0, 1], up: [0, 1, 0], fitZCap: 2.0, fixedAabb: [[-5.05, -1.65, -0.60], [5.05, 1.65, 2.00]] },
      { title: "04 ISOMETRIC (FULL RIG)", dir: [0.85, -1.0, 0.60], up: [0, 0, 1], fixedAabb: [[-5.05, -1.65, -2.02], [5.05, 1.65, 14.65]] },
    ],
  },
  bracket_clean: {
    action: "build_bracket_clean",
    unit: "mm",
    unitScale: 1000.0,
    views: [
      { title: "01 FRONT ELEVATION (-Y)", dir: [0, -1, 0], up: [0, 0, 1] },
      { title: "02 RIGHT ELEVATION (+X)", dir: [1, 0, 0], up: [0, 0, 1] },
      { title: "03 TOP PLAN (+Z)", dir: [0, 0, 1], up: [0, 1, 0] },
      { title: "04 ISOMETRIC", dir: [1.0, -1.0, 0.85], up: [0, 0, 1] },
    ],
  },
  vessel_floating_mast: {
    action: "build_vessel_floating_mast",
    unit: "m",
    unitScale: 1.0,
    views: null, // inherits vessel_clean views
  },
  vessel_overlapping_parts: {
    action: "build_vessel_overlapping_parts",
    unit: "m",
    unitScale: 1.0,
    views: null,
  },
  bracket_open_face: {
    action: "build_bracket_open_face",
    unit: "mm",
    unitScale: 1000.0,
    views: null, // inherits bracket_clean views
  },
  vessel_open_face: {
    action: "build_vessel_open_face",
    unit: "m",
    unitScale: 1.0,
    views: null,
  },
  bracket_overlapping_parts: {
    action: "build_bracket_overlapping_parts",
    unit: "mm",
    unitScale: 1000.0,
    views: null,
  },
  enclosure_clean: {
    action: "build_enclosure_clean",
    unit: "mm",
    unitScale: 1000.0,
    views: [
      { title: "01 FRONT ELEVATION (-Y)", dir: [0, -1, 0], up: [0, 0, 1] },
      { title: "02 SIDE ELEVATION (+X)", dir: [1, 0, 0], up: [0, 0, 1] },
      { title: "03 TOP PLAN (+Z)", dir: [0, 0, 1], up: [0, 1, 0] },
      { title: "04 ISOMETRIC", dir: [1.0, -1.0, 0.82], up: [0, 0, 1] },
    ],
  },
  enclosure_detached_lid: {
    action: "build_enclosure_detached_lid",
    unit: "mm",
    unitScale: 1000.0,
    views: null,
  },
};

SCENES.vessel_floating_mast.views = SCENES.vessel_clean.views;
SCENES.vessel_overlapping_parts.views = SCENES.vessel_clean.views;
SCENES.vessel_open_face.views = SCENES.vessel_clean.views;
SCENES.bracket_open_face.views = SCENES.bracket_clean.views;
SCENES.bracket_overlapping_parts.views = SCENES.bracket_clean.views;
SCENES.enclosure_detached_lid.views = SCENES.enclosure_clean.views;

// ============================================================================
// Deterministic SHA-256 directly over active SoA vertex & triangle regions
// ============================================================================

export function computeMeshSha256(prog) {
  const ks = prog.tables.KernelState;
  const vc = ks.vert_count[0] >>> 0;
  const tc = ks.tri_count[0] >>> 0;
  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const h = crypto.createHash("sha256");
  const hdr = new Uint32Array([vc, tc, ks.gate_mask[0] >>> 0, ks.export_allowed[0] >>> 0]);
  h.update(new Uint8Array(hdr.buffer));
  h.update(new Uint8Array(v.px.buffer, v.px.byteOffset, vc * 4));
  h.update(new Uint8Array(v.py.buffer, v.py.byteOffset, vc * 4));
  h.update(new Uint8Array(v.pz.buffer, v.pz.byteOffset, vc * 4));
  h.update(new Uint8Array(v.nx.buffer, v.nx.byteOffset, vc * 4));
  h.update(new Uint8Array(v.ny.buffer, v.ny.byteOffset, vc * 4));
  h.update(new Uint8Array(v.nz.buffer, v.nz.byteOffset, vc * 4));
  h.update(new Uint8Array(t.v0.buffer, t.v0.byteOffset, tc * 4));
  h.update(new Uint8Array(t.v1.buffer, t.v1.byteOffset, tc * 4));
  h.update(new Uint8Array(t.v2.buffer, t.v2.byteOffset, tc * 4));
  h.update(new Uint8Array(t.face_tag.buffer, t.face_tag.byteOffset, tc * 4));
  h.update(new Uint8Array(t.mat_id.buffer, t.mat_id.byteOffset, tc * 4));
  h.update(new Uint8Array(t.part_id.buffer, t.part_id.byteOffset, tc * 4));
  return h.digest("hex");
}

export function readFnv64Hex(prog) {
  const ks = prog.tables.KernelState;
  const hi = (ks.hash_hi[0] >>> 0).toString(16).padStart(8, "0");
  const lo = (ks.hash_lo[0] >>> 0).toString(16).padStart(8, "0");
  return hi + lo;
}

export function computeSemanticTagCounts(prog) {
  const tc = prog.tables.KernelState.tri_count[0] >>> 0;
  const faceTag = prog.tables.Triangles.face_tag;
  const counts = {};
  for (const tag of SEMANTIC_TAGS) counts[tag.name] = 0;
  for (let ti = 0; ti < tc; ti++) {
    const idx = faceTag[ti] >>> 0;
    const tag = SEMANTIC_TAGS[idx];
    if (tag) counts[tag.name] += 1;
  }
  return counts;
}

export function readPartName(prog, partIdx, customPartNames = null) {
  if (partIdx === 0xffffffff || partIdx >= prog.tables.KernelState.part_count[0]) return "";
  if (customPartNames && typeof customPartNames[partIdx] === "string") return customPartNames[partIdx];
  const nid = prog.tables.Parts.name_id[partIdx] >>> 0;
  return PART_NAMES[nid] ?? `part_${partIdx}`;
}

export function readGateReport(prog, sceneName, unit, evalMs, renderMs = 0, customPartNames = null) {
  const ks = prog.tables.KernelState;
  const parts = prog.tables.Parts;
  const rcpt = prog.tables.Receipts;
  const np = ks.part_count[0] >>> 0;
  const nr = ks.receipt_count[0] >>> 0;

  const partList = [];
  for (let i = 0; i < np; i++) {
    partList.push({
      index: i,
      name: readPartName(prog, i, customPartNames),
      vertices: parts.v_count[i] >>> 0,
      triangles: parts.t_count[i] >>> 0,
      open_edges: parts.open_edges[i] >>> 0,
      non_manifold_edges: parts.non_manifold_edges[i] >>> 0,
      euler_characteristic: parts.euler[i] | 0,
      volume: Number(parts.volume[i].toFixed(6)),
    });
  }

  const receipts = [];
  for (let i = 0; i < nr; i++) {
    const gid = rcpt.gate_id[i] >>> 0;
    const cid = rcpt.code_id[i] >>> 0;
    const pa = rcpt.part_a[i] >>> 0;
    const pb = rcpt.part_b[i] >>> 0;
    const paName = readPartName(prog, pa, customPartNames);
    const pbName = readPartName(prog, pb, customPartNames);
    const metric = rcpt.metric[i];
    const auxA = rcpt.aux_a[i];
    const auxB = rcpt.aux_b[i];
    const gx = rcpt.gap_x[i];
    const gy = rcpt.gap_y[i];
    const gz = rcpt.gap_z[i];
    let detail = "";
    if (cid === 1) {
      detail = `open_edges=${Math.round(auxA)}, non_manifold_edges=${Math.round(auxB)}`;
    } else if (cid === 2) {
      detail = `mate residual exceeded: pos_err=${metric.toFixed(6)} (tol=${auxB.toFixed(6)}), normal_err=${auxA.toFixed(6)} rad`;
    } else if (cid === 3) {
      detail = `bore clearance ${metric.toFixed(6)} < required ${auxA.toFixed(6)} (ecc=${auxB.toFixed(6)})`;
    } else if (cid === 4) {
      detail = `interpenetration depth=${metric.toFixed(6)} > tol=${auxA.toFixed(6)}`;
    } else if (cid === 5) {
      detail = `detached part '${paName}' separated from '${pbName}' by gap=${metric.toFixed(6)} (close_delta=[${gx.toFixed(4)}, ${gy.toFixed(4)}, ${gz.toFixed(4)}])`;
    }
    receipts.push({
      gate: GATE_NAMES[gid] ?? `GATE_${gid}`,
      code: CODE_NAMES[cid] ?? `E_${cid}`,
      part_a: paName,
      part_a_index: pa,
      part_b: pbName,
      detail,
      metric: Number(metric.toFixed(6)),
      gap_vector: [Number(gx.toFixed(6)), Number(gy.toFixed(6)), Number(gz.toFixed(6))],
    });
  }

  const minX = ks.aabb_min_x[0];
  const minY = ks.aabb_min_y[0];
  const minZ = ks.aabb_min_z[0];
  const maxX = ks.aabb_max_x[0];
  const maxY = ks.aabb_max_y[0];
  const maxZ = ks.aabb_max_z[0];

  return {
    model: sceneName,
    kernel: "pure-hull-wasm32",
    unit,
    eval_ms: Number(evalMs.toFixed(3)),
    render_ms: Number(renderMs.toFixed(3)),
    parts: np,
    part_list: partList,
    mates: ks.mate_count[0] >>> 0,
    vertices: ks.vert_count[0] >>> 0,
    triangles: ks.tri_count[0] >>> 0,
    watertight: ks.manifold_passed[0] === 1,
    open_edges: ks.open_edges[0] >>> 0,
    non_manifold_edges: ks.non_manifold_edges[0] >>> 0,
    non_manifold_vertices: ks.non_manifold_verts[0] >>> 0,
    degenerate_tris: ks.degenerate_tris[0] >>> 0,
    euler_characteristic: ks.euler_characteristic[0] | 0,
    volume: Number(ks.total_volume[0].toFixed(6)),
    surface_area: Number(ks.total_surface_area[0].toFixed(6)),
    mass_kg: Number(ks.total_mass_kg[0].toFixed(3)),
    aabb: {
      min: [Number(minX.toFixed(6)), Number(minY.toFixed(6)), Number(minZ.toFixed(6))],
      max: [Number(maxX.toFixed(6)), Number(maxY.toFixed(6)), Number(maxZ.toFixed(6))],
      size: [Number((maxX - minX).toFixed(6)), Number((maxY - minY).toFixed(6)), Number((maxZ - minZ).toFixed(6))],
    },
    centroid: [
      Number(ks.centroid_x[0].toFixed(6)),
      Number(ks.centroid_y[0].toFixed(6)),
      Number(ks.centroid_z[0].toFixed(6)),
    ],
    connected_components: ks.connected_components[0] >>> 0,
    max_mate_pos_err: Number(ks.max_mate_pos_err[0].toFixed(6)),
    max_mate_ang_err_rad: Number(ks.max_mate_ang_err[0].toFixed(6)),
    max_penetration: Number(ks.max_penetration[0].toFixed(6)),
    min_bore_clearance: Number(ks.min_bore_clearance[0].toFixed(6)),
    gate_status: {
      GATE_MANIFOLD: ks.manifold_passed[0] === 1 ? "PASS" : "FAIL",
      GATE_MATE_CLEARANCE: ks.mate_clearance_passed[0] === 1 ? "PASS" : "FAIL",
      GATE_CONNECTIVITY: ks.connectivity_passed[0] === 1 ? "PASS" : "FAIL",
    },
    export_allowed: ks.export_allowed[0] === 1,
    sha256_mesh: computeMeshSha256(prog),
    fnv64_mesh: readFnv64Hex(prog),
    error_receipts: receipts,
  };
}

// ============================================================================
// Fail-Closed Binary GLB 2.0 & STL Exporters
// ============================================================================

export function exportStlBuffer(prog) {
  const ks = prog.tables.KernelState;
  if (ks.export_allowed[0] !== 1) {
    throw new Error("VerificationGateBlocked: refusing to export STL because Wasm32 gates failed");
  }
  const tc = ks.tri_count[0] >>> 0;
  if (tc === 0) throw new Error("EmptyMesh");

  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const buf = Buffer.alloc(84 + tc * 50);
  buf.write("hull-3d pure-.hull Wasm32 verified manifold STL", 0, "ascii");
  buf.writeUInt32LE(tc, 80);

  let pos = 84;
  for (let ti = 0; ti < tc; ti++) {
    const a = t.v0[ti];
    const b = t.v1[ti];
    const c = t.v2[ti];
    const ax = v.px[a], ay = v.py[a], az = v.pz[a];
    const bx = v.px[b], by = v.py[b], bz = v.pz[b];
    const cx = v.px[c], cy = v.py[c], cz = v.pz[c];
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    let nx = aby * acz - abz * acy;
    let ny = abz * acx - abx * acz;
    let nz = abx * acy - aby * acx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    buf.writeFloatLE(nx, pos); pos += 4;
    buf.writeFloatLE(ny, pos); pos += 4;
    buf.writeFloatLE(nz, pos); pos += 4;
    buf.writeFloatLE(ax, pos); pos += 4;
    buf.writeFloatLE(ay, pos); pos += 4;
    buf.writeFloatLE(az, pos); pos += 4;
    buf.writeFloatLE(bx, pos); pos += 4;
    buf.writeFloatLE(by, pos); pos += 4;
    buf.writeFloatLE(bz, pos); pos += 4;
    buf.writeFloatLE(cx, pos); pos += 4;
    buf.writeFloatLE(cy, pos); pos += 4;
    buf.writeFloatLE(cz, pos); pos += 4;
    buf.writeUInt16LE(0, pos); pos += 2;
  }
  return buf;
}

export function verifyStlBuffer(buf) {
  if (buf.byteLength < 84) return false;
  const tc = buf.readUInt32LE(80);
  return tc > 0 && buf.byteLength === 84 + tc * 50;
}

export function exportGlbBuffer(prog, sceneName) {
  const ks = prog.tables.KernelState;
  if (ks.export_allowed[0] !== 1) {
    throw new Error("VerificationGateBlocked: refusing to export GLB because Wasm32 gates failed");
  }
  const tc = ks.tri_count[0] >>> 0;
  if (tc === 0) throw new Error("EmptyMesh");

  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const vcount = tc * 3;
  const posBytes = vcount * 12;
  const normBytes = vcount * 12;
  const colBytes = vcount * 12;
  const idxBytes = vcount * 4;
  const binRaw = posBytes + normBytes + colBytes + idxBytes;
  const binPadded = (binRaw + 3) & ~3;

  const bin = Buffer.alloc(binPadded);
  const normOff = posBytes;
  const colOff = posBytes + normBytes;
  const idxOff = posBytes + normBytes + colBytes;

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let ti = 0; ti < tc; ti++) {
    const ids = [t.v0[ti], t.v1[ti], t.v2[ti]];
    const ax = v.px[ids[0]], ay = v.py[ids[0]], az = v.pz[ids[0]];
    const bx = v.px[ids[1]], by = v.py[ids[1]], bz = v.pz[ids[1]];
    const cx = v.px[ids[2]], cy = v.py[ids[2]], cz = v.pz[ids[2]];
    let nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
    let ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    let nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    const mat = MATERIALS[t.mat_id[ti] % MATERIALS.length];
    const lr = Math.pow(mat.rgb[0] / 255, 2.2);
    const lg = Math.pow(mat.rgb[1] / 255, 2.2);
    const lb = Math.pow(mat.rgb[2] / 255, 2.2);

    // CAD Z-up right-handed -> glTF Y-up right-handed: (x, z, -y)
    const gnx = nx, gny = nz, gnz = -ny;
    for (let k = 0; k < 3; k++) {
      const vi = ti * 3 + k;
      const pid = ids[k];
      const gx = v.px[pid];
      const gy = v.pz[pid];
      const gz = -v.py[pid];
      if (gx < minX) minX = gx;
      if (gy < minY) minY = gy;
      if (gz < minZ) minZ = gz;
      if (gx > maxX) maxX = gx;
      if (gy > maxY) maxY = gy;
      if (gz > maxZ) maxZ = gz;

      bin.writeFloatLE(gx, vi * 12);
      bin.writeFloatLE(gy, vi * 12 + 4);
      bin.writeFloatLE(gz, vi * 12 + 8);
      bin.writeFloatLE(gnx, normOff + vi * 12);
      bin.writeFloatLE(gny, normOff + vi * 12 + 4);
      bin.writeFloatLE(gnz, normOff + vi * 12 + 8);
      bin.writeFloatLE(lr, colOff + vi * 12);
      bin.writeFloatLE(lg, colOff + vi * 12 + 4);
      bin.writeFloatLE(lb, colOff + vi * 12 + 8);
      bin.writeUInt32LE(vi, idxOff + vi * 4);
    }
  }

  const gltf = {
    asset: { version: "2.0", generator: "hull-3d (pure-.hull wasm32)" },
    scene: 0,
    scenes: [{ name: sceneName, nodes: [0] }],
    nodes: [{ name: sceneName, mesh: 0 }],
    materials: [
      {
        name: "hull_pbr",
        pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0.18, roughnessFactor: 0.52 },
      },
    ],
    meshes: [
      {
        name: sceneName,
        primitives: [{ attributes: { POSITION: 0, NORMAL: 1, COLOR_0: 2 }, indices: 3, material: 0 }],
      },
    ],
    buffers: [{ byteLength: binRaw }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes, target: 34962 },
      { buffer: 0, byteOffset: normOff, byteLength: normBytes, target: 34962 },
      { buffer: 0, byteOffset: colOff, byteLength: colBytes, target: 34962 },
      { buffer: 0, byteOffset: idxOff, byteLength: idxBytes, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: vcount, type: "VEC3", min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      { bufferView: 1, componentType: 5126, count: vcount, type: "VEC3" },
      { bufferView: 2, componentType: 5126, count: vcount, type: "VEC3" },
      { bufferView: 3, componentType: 5125, count: vcount, type: "SCALAR" },
    ],
  };

  let jsonStr = JSON.stringify(gltf);
  while (Buffer.byteLength(jsonStr, "utf8") % 4 !== 0) jsonStr += " ";
  const jsonBuf = Buffer.from(jsonStr, "utf8");
  const totalLen = 12 + 8 + jsonBuf.byteLength + 8 + binPadded;
  const glb = Buffer.alloc(totalLen);

  glb.writeUInt32LE(0x46546c67, 0);
  glb.writeUInt32LE(2, 4);
  glb.writeUInt32LE(totalLen, 8);
  glb.writeUInt32LE(jsonBuf.byteLength, 12);
  glb.writeUInt32LE(0x4e4f534a, 16);
  jsonBuf.copy(glb, 20);
  const binHdr = 20 + jsonBuf.byteLength;
  glb.writeUInt32LE(binPadded, binHdr);
  glb.writeUInt32LE(0x004e4942, binHdr + 4);
  bin.copy(glb, binHdr + 8);
  return glb;
}

export function verifyGlbBuffer(buf) {
  if (buf.byteLength < 28) return false;
  if (buf.readUInt32LE(0) !== 0x46546c67) return false;
  if (buf.readUInt32LE(4) !== 2) return false;
  if (buf.readUInt32LE(8) !== buf.byteLength) return false;
  const jsonLen = buf.readUInt32LE(12);
  if (buf.readUInt32LE(16) !== 0x4e4f534a || jsonLen % 4 !== 0) return false;
  const binHdr = 20 + jsonLen;
  if (binHdr + 8 > buf.byteLength) return false;
  const binLen = buf.readUInt32LE(binHdr);
  if (buf.readUInt32LE(binHdr + 4) !== 0x004e4942 || binLen % 4 !== 0) return false;
  if (binHdr + 8 + binLen !== buf.byteLength) return false;
  const parsed = JSON.parse(buf.subarray(20, 20 + jsonLen).toString("utf8"));
  return parsed.asset?.version === "2.0" && parsed.accessors?.length === 4;
}

// ============================================================================
// Dimensioned 4-View Orthographic/Isometric SVG Blueprint
// ============================================================================

function norm3(a) {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}
function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function extractEdges(prog) {
  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const tc = prog.tables.KernelState.tri_count[0] >>> 0;
  const map = new Map();
  for (let ti = 0; ti < tc; ti++) {
    const a = t.v0[ti], b = t.v1[ti], c = t.v2[ti];
    const n = norm3(cross3(
      [v.px[b] - v.px[a], v.py[b] - v.py[a], v.pz[b] - v.pz[a]],
      [v.px[c] - v.px[a], v.py[c] - v.py[a], v.pz[c] - v.pz[a]],
    ));
    const pairs = [[a, b], [b, c], [c, a]];
    for (const [u, w] of pairs) {
      const lo = u < w ? u : w;
      const hi = u < w ? w : u;
      const key = lo * 65536 + hi;
      const prev = map.get(key);
      if (!prev) {
        map.set(key, { lo, hi, n0: n, n1: n, count: 1 });
      } else {
        prev.n1 = n;
        prev.count += 1;
      }
    }
  }
  return Array.from(map.values());
}

export function buildSvgBlueprint(prog, report, sceneCfg) {
  const v = prog.tables.Vertices;
  const vc = prog.tables.KernelState.vert_count[0] >>> 0;
  const edges = extractEdges(prog);
  const unitScale = sceneCfg.unitScale;
  const unitStr = sceneCfg.unit;
  const L = report.aabb.size[0] * unitScale;
  const W = report.aabb.size[1] * unitScale;
  const H = report.aabb.size[2] * unitScale;

  const lines = [];
  lines.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 840" width="1200" height="840" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">`);
  lines.push(`  <rect width="1200" height="840" fill="#f8fafc"/>`);
  lines.push(`  <rect x="0" y="0" width="1200" height="48" fill="#0f172a"/>`);
  lines.push(`  <text x="20" y="30" fill="#f8fafc" font-size="16" font-weight="700">HULL-3D PURE-WASM BLUEPRINT — ${report.model}</text>`);
  lines.push(`  <rect x="1020" y="10" width="160" height="28" rx="4" fill="${report.export_allowed ? "#059669" : "#dc2626"}"/>`);
  lines.push(`  <text x="1100" y="29" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="700">${report.export_allowed ? "3/3 GATES PASS" : "EXPORT BLOCKED"}</text>`);

  const boxes = [
    [20, 68, 560, 340],
    [600, 68, 580, 340],
    [20, 424, 560, 320],
    [600, 424, 580, 320],
  ];

  for (let vi = 0; vi < 4; vi++) {
    const [bx, by, bw, bh] = boxes[vi];
    const vs = sceneCfg.views[vi];
    const d = norm3(vs.dir);
    const r = norm3(cross3(vs.up, d));
    const u = norm3(cross3(d, r));

    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < vc; i++) {
      const pz = v.pz[i];
      if (vs.fitZCap !== undefined && pz > vs.fitZCap) continue;
      const p = [v.px[i], v.py[i], pz];
      const pu = dot3(p, r);
      const pv = dot3(p, u);
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }
    const spanU = Math.max(1e-5, maxU - minU);
    const spanV = Math.max(1e-5, maxV - minV);
    const sc = 0.74 * Math.min((bw - 40) / spanU, (bh - 66) / spanV);
    const cx = bx + bw * 0.5;
    const cy = by + 26 + (bh - 26) * 0.5;
    const midU = 0.5 * (minU + maxU);
    const midV = 0.5 * (minV + maxV);

    lines.push(`  <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>`);
    lines.push(`  <rect x="${bx}" y="${by}" width="${bw}" height="26" fill="#e2e8f0"/>`);
    lines.push(`  <text x="${bx + 10}" y="${by + 17}" fill="#0f172a" font-size="12" font-weight="700">${vs.title}</text>`);
    lines.push(`  <g stroke="#1e293b" stroke-width="0.9" fill="none">`);

    for (const e of edges) {
      const dot0 = dot3(e.n0, d);
      const dot1 = dot3(e.n1, d);
      const isSil = e.count === 1 || dot0 * dot1 <= 0;
      const isCrease = e.count >= 2 && dot3(e.n0, e.n1) < 0.85;
      if (!isSil && !isCrease) continue;
      const pa = [v.px[e.lo], v.py[e.lo], v.pz[e.lo]];
      const pb = [v.px[e.hi], v.py[e.hi], v.pz[e.hi]];
      const x0 = cx + sc * (dot3(pa, r) - midU);
      const y0 = cy - sc * (dot3(pa, u) - midV);
      const x1 = cx + sc * (dot3(pb, r) - midU);
      const y1 = cy - sc * (dot3(pb, u) - midV);
      if ((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) < 0.8) continue;
      lines.push(`    <line x1="${x0.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}"/>`);
    }

    const xl = cx - sc * spanU * 0.5;
    const xr = cx + sc * spanU * 0.5;
    const yb = cy + sc * spanV * 0.5 + 16;
    lines.push(`  </g>`);
    lines.push(`  <g stroke="#0369a1" stroke-width="1" fill="#0369a1" font-size="11">`);
    lines.push(`    <line x1="${xl.toFixed(1)}" y1="${yb.toFixed(1)}" x2="${xr.toFixed(1)}" y2="${yb.toFixed(1)}"/>`);
    lines.push(`    <text x="${cx.toFixed(1)}" y="${(yb + 13).toFixed(1)}" text-anchor="middle">${(spanU * unitScale).toFixed(2)} ${unitStr}</text>`);
    lines.push(`    <text x="${(bx + bw - 12).toFixed(1)}" y="${(by + 44).toFixed(1)}" text-anchor="end">H: ${(spanV * unitScale).toFixed(2)} ${unitStr}</text>`);
    lines.push(`  </g>`);
  }

  const partNames = report.part_list.map((p) => p.name).join(", ");
  lines.push(`  <rect x="20" y="758" width="1160" height="66" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>`);
  lines.push(`  <text x="34" y="780" fill="#0f172a" font-size="13" font-weight="700">DIMENSIONS: L ${L.toFixed(2)} ${unitStr} x W ${W.toFixed(2)} ${unitStr} x H ${H.toFixed(2)} ${unitStr}   |   TRIS: ${report.triangles}   |   VOL: ${report.volume.toFixed(5)} m^3   |   OPEN_EDGES: ${report.open_edges}   |   COMPONENTS: ${report.connected_components}</text>`);
  lines.push(`  <text x="34" y="806" fill="#334155" font-size="11">PARTS (${report.parts}): ${partNames}</text>`);
  lines.push(`</svg>\n`);
  return lines.join("\n");
}

// ============================================================================
// Zero-Dep 4-View Software Rasterizer + RFC-Compliant RGBA8 PNG Encoder
// ============================================================================

const CRC_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    tbl[n] = c >>> 0;
  }
  return tbl;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const tbuf = Buffer.from(type, "ascii");
  const body = Buffer.concat([tbuf, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

export function encodePngRgba8(width, height, rgba) {
  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter None
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const idat = deflateSync(raw, { level: 6 });
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", idat),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

export function verifyPngBuffer(buf) {
  if (buf.byteLength < 33) return false;
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  for (let i = 0; i < 8; i++) if (buf[i] !== sig[i]) return false;
  return buf.subarray(12, 16).toString("ascii") === "IHDR";
}

function fillRect(rgba, w, h, x0, y0, rw, rh, r, g, b) {
  const x1 = Math.min(w, x0 + rw);
  const y1 = Math.min(h, y0 + rh);
  for (let y = Math.max(0, y0); y < y1; y++) {
    for (let x = Math.max(0, x0); x < x1; x++) {
      const o = (y * w + x) * 4;
      rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255;
    }
  }
}

export function renderContactSheetPng(prog, report, sceneCfg, width = 960, height = 720, mode = "material") {
  const rgba = Buffer.alloc(width * height * 4);
  // Background slate-light
  fillRect(rgba, width, height, 0, 0, width, height, 241, 245, 249);
  // Top header bar
  fillRect(rgba, width, height, 0, 0, width, 40, 15, 23, 42);
  // Status badge (green pass / red fail)
  if (report.export_allowed) {
    fillRect(rgba, width, height, width - 160, 8, 148, 24, 5, 150, 105);
  } else {
    fillRect(rgba, width, height, width - 160, 8, 148, 24, 220, 38, 38);
  }

  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const vc = prog.tables.KernelState.vert_count[0] >>> 0;
  const tc = prog.tables.KernelState.tri_count[0] >>> 0;
  const highlightPart = !report.export_allowed && report.error_receipts.length > 0
    ? report.error_receipts[0].part_a_index
    : -1;

  const pad = 12;
  const pw = Math.floor((width - pad * 3) / 2);
  const ph = Math.floor((height - 40 - pad * 3) / 2);
  const zbuf = new Float32Array(pw * ph);

  const keyDir = norm3([0.55, -0.45, 0.70]);
  const fillDir = norm3([-0.6, 0.5, 0.35]);

  for (let vi = 0; vi < 4; vi++) {
    const col = vi % 2;
    const row = Math.floor(vi / 2);
    const ox = pad + col * (pw + pad);
    const oy = 40 + pad + row * (ph + pad);
    fillRect(rgba, width, height, ox, oy, pw, ph, 255, 255, 255);
    fillRect(rgba, width, height, ox, oy, pw, 22, 226, 232, 240);
    zbuf.fill(-Infinity);

    const vs = sceneCfg.views[vi];
    const d = norm3(vs.dir);
    const r = norm3(cross3(vs.up, d));
    const u = norm3(cross3(d, r));

    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    if (vs.fixedAabb) {
      const [mn, mx] = vs.fixedAabb;
      for (const x of [mn[0], mx[0]]) {
        for (const y of [mn[1], mx[1]]) {
          for (const z of [mn[2], mx[2]]) {
            const pu = dot3([x, y, z], r);
            const pv = dot3([x, y, z], u);
            if (pu < minU) minU = pu;
            if (pu > maxU) maxU = pu;
            if (pv < minV) minV = pv;
            if (pv > maxV) maxV = pv;
          }
        }
      }
    } else {
      for (let i = 0; i < vc; i++) {
        const pz = v.pz[i];
        if (vs.fitZCap !== undefined && pz > vs.fitZCap) continue;
        const pu = dot3([v.px[i], v.py[i], pz], r);
        const pv = dot3([v.px[i], v.py[i], pz], u);
        if (pu < minU) minU = pu;
        if (pu > maxU) maxU = pu;
        if (pv < minV) minV = pv;
        if (pv > maxV) maxV = pv;
      }
    }
    const spanU = Math.max(1e-5, maxU - minU);
    const spanV = Math.max(1e-5, maxV - minV);
    const sc = 0.86 * Math.min((pw - 24) / spanU, (ph - 44) / spanV);
    const cx = pw * 0.5;
    const cy = 22 + (ph - 22) * 0.5;
    const midU = 0.5 * (minU + maxU);
    const midV = 0.5 * (minV + maxV);

    for (let ti = 0; ti < tc; ti++) {
      const a = t.v0[ti], b = t.v1[ti], c = t.v2[ti];
      const ax = v.px[a], ay = v.py[a], az = v.pz[a];
      const bx = v.px[b], by = v.py[b], bz = v.pz[b];
      const cx3 = v.px[c], cy3 = v.py[c], cz3 = v.pz[c];

      const n = norm3(cross3([bx - ax, by - ay, bz - az], [cx3 - ax, cy3 - ay, cz3 - az]));
      const ndotd = dot3(n, d);
      if (ndotd < -0.05) continue; // backface cull

      const x0 = cx + sc * (dot3([ax, ay, az], r) - midU);
      const y0 = cy - sc * (dot3([ax, ay, az], u) - midV);
      const z0 = dot3([ax, ay, az], d);
      const x1 = cx + sc * (dot3([bx, by, bz], r) - midU);
      const y1 = cy - sc * (dot3([bx, by, bz], u) - midV);
      const z1 = dot3([bx, by, bz], d);
      const x2 = cx + sc * (dot3([cx3, cy3, cz3], r) - midU);
      const y2 = cy - sc * (dot3([cx3, cy3, cz3], u) - midV);
      const z2 = dot3([cx3, cy3, cz3], d);

      const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      if (Math.abs(area) < 1e-4) continue;
      const invArea = 1 / area;

      const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
      const maxX = Math.min(pw - 1, Math.ceil(Math.max(x0, x1, x2)));
      const minY = Math.max(22, Math.floor(Math.min(y0, y1, y2)));
      const maxY = Math.min(ph - 1, Math.ceil(Math.max(y0, y1, y2)));

      let baseRgb;
      let spec = 0.15;
      if (t.part_id[ti] === highlightPart) {
        baseRgb = [220, 38, 38];
      } else if (mode === "semantic") {
        baseRgb = SEMANTIC_TAGS[t.face_tag[ti] % SEMANTIC_TAGS.length].rgb;
      } else {
        const mat = MATERIALS[t.mat_id[ti] % MATERIALS.length];
        baseRgb = mat.rgb;
        spec = mat.spec;
      }

      const diff1 = Math.max(0, dot3(n, keyDir));
      const diff2 = Math.max(0, dot3(n, fillDir)) * 0.35;
      const hvec = norm3([keyDir[0] + d[0], keyDir[1] + d[1], keyDir[2] + d[2]]);
      const sp = Math.pow(Math.max(0, dot3(n, hvec)), 24) * spec;
      const shade = 0.28 + 0.62 * diff1 + diff2;
      const cr = Math.min(255, Math.round(baseRgb[0] * shade + 255 * sp));
      const cg = Math.min(255, Math.round(baseRgb[1] * shade + 255 * sp));
      const cb = Math.min(255, Math.round(baseRgb[2] * shade + 255 * sp));

      for (let py = minY; py <= maxY; py++) {
        const fy = py + 0.5;
        for (let px = minX; px <= maxX; px++) {
          const fx = px + 0.5;
          const w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * invArea;
          const w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * invArea;
          const w2 = 1 - w0 - w1;
          if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4) continue;
          const z = w0 * z0 + w1 * z1 + w2 * z2;
          const zi = py * pw + px;
          if (z > zbuf[zi]) {
            zbuf[zi] = z;
            const o = ((oy + py) * width + (ox + px)) * 4;
            rgba[o] = cr;
            rgba[o + 1] = cg;
            rgba[o + 2] = cb;
            rgba[o + 3] = 255;
          }
        }
      }
    }
  }
  return encodePngRgba8(width, height, rgba);
}

// ============================================================================
// Scene Runner & CLI Entrypoint
// ============================================================================

export function runScene(sceneName, outDir, { writeFiles = true } = {}) {
  const cfg = SCENES[sceneName];
  if (!cfg) throw new Error(`Unknown scene '${sceneName}'. Available: ${Object.keys(SCENES).join(", ")}`);

  const prog = createProgram();
  const t0 = performance.now();
  prog.actions[cfg.action]();
  const evalMs = performance.now() - t0;

  let report = readGateReport(prog, sceneName, cfg.unit, evalMs, 0);
  let glbBytes = null;
  let stlBytes = null;
  let svgStr = null;
  let blueprintSvgStr = null;
  let pngBytes = null;

  if (writeFiles) {
    mkdirSync(outDir, { recursive: true });
    const glbPath = join(outDir, `${sceneName}.glb`);
    const stlPath = join(outDir, `${sceneName}.stl`);

    // Fail-closed export: NEVER write GLB or STL if ANY Wasm32 gate failed!
    if (report.export_allowed) {
      glbBytes = exportGlbBuffer(prog, sceneName);
      stlBytes = exportStlBuffer(prog);
      writeFileSync(glbPath, glbBytes);
      writeFileSync(stlPath, stlBytes);
    } else {
      if (existsSync(glbPath)) unlinkSync(glbPath);
      if (existsSync(stlPath)) unlinkSync(stlPath);
    }

    const r0 = performance.now();
    svgStr = buildSvgBlueprint(prog, report, cfg);
    blueprintSvgStr = renderEngineeringBlueprintSvg(prog, report, cfg, MATERIALS);
    pngBytes = renderContactSheetPng(prog, report, cfg);
    const renderMs = performance.now() - r0;
    report = readGateReport(prog, sceneName, cfg.unit, evalMs, renderMs);

    writeFileSync(join(outDir, `${sceneName}.svg`), svgStr, "utf8");
    writeFileSync(join(outDir, `${sceneName}.blueprint.svg`), blueprintSvgStr, "utf8");
    writeFileSync(join(outDir, `${sceneName}.png`), pngBytes);
    writeFileSync(join(outDir, `${sceneName}.json`), JSON.stringify(report, null, 2) + "\n", "utf8");
  }

  return { prog, report, glbBytes, stlBytes, svgStr, blueprintSvgStr, pngBytes };
}

export function generateSceneBlueprint(sceneName) {
  const cfg = SCENES[sceneName];
  if (!cfg) throw new Error(`Unknown scene '${sceneName}'. Available: ${Object.keys(SCENES).join(", ")}`);
  const prog = createProgram();
  const t0 = performance.now();
  prog.actions[cfg.action]();
  const evalMs = performance.now() - t0;
  const report = readGateReport(prog, sceneName, cfg.unit, evalMs, 0);
  const svg = renderEngineeringBlueprintSvg(prog, report, cfg, MATERIALS);
  return { prog, report, svg };
}

function main() {
  const args = process.argv.slice(2);
  const cmd = args[0] ?? "verify-all";
  let outArg = null;
  const outIdx = args.indexOf("--out");
  if (outIdx >= 0 && args[outIdx + 1]) outArg = args[outIdx + 1];
  const outDir = outArg ?? join(ROOT, "out");

  const wasmBytes = readFileSync(WASM_PATH);
  const imports = WebAssembly.Module.imports(WASM_MODULE);

  if (cmd === "blueprint") {
    const sceneName = args[1];
    if (!sceneName || !SCENES[sceneName]) {
      console.error(`Usage: node cli.mjs blueprint <scene> --out <file.svg>\nAvailable scenes: ${Object.keys(SCENES).join(", ")}`);
      process.exit(1);
    }
    const outFile = outArg ?? join(ROOT, "out", `${sceneName}.blueprint.svg`);
    const { report, svg } = generateSceneBlueprint(sceneName);
    mkdirSync(dirname(outFile), { recursive: true });
    writeFileSync(outFile, svg, "utf8");
    console.log(
      JSON.stringify(
        {
          scene: sceneName,
          out_file: outFile,
          bytes: Buffer.byteLength(svg, "utf8"),
          export_allowed: report.export_allowed,
          gate_status: report.gate_status,
          sha256_mesh: report.sha256_mesh,
        },
        null,
        2,
      ),
    );
    return;
  }

  if (cmd === "verify-all") {
    const targets = [
      "vessel_clean",
      "bracket_clean",
      "enclosure_clean",
      "vessel_floating_mast",
      "vessel_overlapping_parts",
      "bracket_open_face",
      "enclosure_detached_lid",
    ];
    const summary = {
      kernel: "pure-hull-wasm32",
      wasm_bytes: wasmBytes.byteLength,
      soa_bytes: HULL_LAYOUT.totalBytes,
      wasm_imports: imports,
      scenes: {},
    };
    console.log(`=== hull-3d Pure-.hull WebAssembly 2.0 Verification (${wasmBytes.byteLength} B Wasm32, ${imports.length} import) ===`);
    for (const name of targets) {
      const res = runScene(name, outDir, { writeFiles: true });
      const r = res.report;
      summary.scenes[name] = r;
      const status = r.export_allowed ? "PASS [GLB/STL EXPORTED]" : "BLOCKED [FAIL-CLOSED]";
      console.log(
        `${name.padEnd(26)} ${status.padEnd(24)} verts=${String(r.vertices).padStart(4)} tris=${String(r.triangles).padStart(4)} open=${r.open_edges} chi=${String(r.euler_characteristic).padStart(3)} comp=${r.connected_components} pen=${r.max_penetration.toFixed(4)} sha256=${r.sha256_mesh.slice(0, 16)}... (${r.eval_ms.toFixed(1)}ms)`,
      );
      for (const rc of r.error_receipts) {
        console.log(`  RECEIPT [${rc.gate} / ${rc.code}] ${rc.part_a}${rc.part_b ? " <-> " + rc.part_b : ""}: ${rc.detail}`);
      }
    }
    writeFileSync(join(outDir, "report.json"), JSON.stringify(summary, null, 2) + "\n", "utf8");
    return;
  }

  if (SCENES[cmd]) {
    const res = runScene(cmd, outDir, { writeFiles: true });
    console.log(JSON.stringify(res.report, null, 2));
    if (!res.report.export_allowed) process.exitCode = 2;
    return;
  }

  console.error(`Usage: node cli.mjs [verify-all|blueprint <scene> --out <file.svg>|${Object.keys(SCENES).join("|")}] [--out <dir>]`);
  process.exit(1);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main();
}
