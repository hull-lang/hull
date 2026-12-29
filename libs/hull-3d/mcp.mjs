#!/usr/bin/env node
// Zero-dependency headless stdio MCP server for hull-3d (JSON-RPC 2.0 over newline-delimited stdin/stdout).
// Exposes Wasm32 parametric solid evaluation, dimensioned blueprint rendering, and fail-closed GLB/STL export.

import { lstatSync, mkdirSync, realpathSync, writeFileSync } from "node:fs";
import { basename, dirname, join, parse, resolve, sep } from "node:path";
import { performance } from "node:perf_hooks";
import { createInterface } from "node:readline";
import {
  SCENES,
  SEMANTIC_TAGS,
  MATERIALS,
  UNIT_BUILDERS,
  computeSemanticTagCounts,
  exportGlbBuffer,
  exportStlBuffer,
  readGateReport,
  renderContactSheetPng,
  verifyGlbBuffer,
  verifyStlBuffer,
} from "./cli.mjs";
import { renderEngineeringBlueprintSvg } from "./blueprint.mjs";
import { exportGameGlbBuffer, exportGameManifest } from "./game_export.mjs";
import { createHull3dSession } from "./tx.mjs";
import { createProgram } from "./dist/wasm/program.js";

const SERVER_INFO = {
  name: "hull-3d",
  version: "0.2.0",
};

const sessionProg = createProgram();
const session = createHull3dSession(sessionProg);

const PROTOCOL_VERSION = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS = new Set(["2024-11-05", "2025-03-26", "2025-06-18"]);

const TOOLS = [
  {
    name: "hull3d_list_scenes",
    description:
      "List all available hull-3d parametric assembly scenes, semantic face/edge tags, and unit primitive builders compiled into the Wasm32 kernel.",
    inputSchema: {
      type: "object",
      properties: {},
      additionalProperties: false,
    },
  },
  {
    name: "hull3d_eval_inspect",
    description:
      "Evaluate a named hull-3d scene inside the pure-.hull Wasm32 kernel and return structured gate pass/fail status, error receipts, part manifest, mesh metrics, bounding box, Euler chi, semantic tag triangle counts, and deterministic SHA-256/FNV-1a hashes.",
    inputSchema: {
      type: "object",
      properties: {
        scene: {
          type: "string",
          description: "Scene name (e.g. enclosure_clean, enclosure_detached_lid, vessel_clean, bracket_clean).",
        },
      },
      required: ["scene"],
      additionalProperties: false,
    },
  },
  {
    name: "hull3d_blueprint",
    description:
      "Generate a zero-GPU 1600x1100 dimensioned 4-view engineering blueprint SVG (Front, Top with InnerBore centerlines & diameter callouts, Side, Isometric shaded, and Title Block). Writes to outPath when provided and/or returns inline SVG when inline is true.",
    inputSchema: {
      type: "object",
      properties: {
        scene: {
          type: "string",
          description: "Scene name to evaluate and render.",
        },
        outPath: {
          type: "string",
          description: "Optional destination .svg file path (path traversal segments '..' are rejected).",
        },
        baseDir: {
          type: "string",
          description: "Optional root directory boundary that outPath must resolve within.",
        },
        inline: {
          type: "boolean",
          description: "When true, include the full SVG string in the JSON response payload.",
        },
      },
      required: ["scene"],
      additionalProperties: false,
    },
  },
  {
    name: "hull3d_export",
    description:
      "Fail-closed binary GLB 2.0 and/or STL export for a named hull-3d scene. Strictly refuses export with isError: true and structured gate failure receipts if any of GATE_MANIFOLD, GATE_MATE_CLEARANCE, or GATE_CONNECTIVITY fails.",
    inputSchema: {
      type: "object",
      properties: {
        scene: {
          type: "string",
          description: "Scene name to evaluate and export.",
        },
        outDir: {
          type: "string",
          description: "Destination directory for exported .glb / .stl files (path traversal segments '..' are rejected).",
        },
        baseDir: {
          type: "string",
          description: "Optional root directory boundary that outDir must resolve within.",
        },
        formats: {
          type: "array",
          items: { type: "string", enum: ["glb", "stl"] },
          description: "Mesh formats to export (defaults to ['glb', 'stl']).",
        },
      },
      required: ["scene", "outDir"],
      additionalProperties: false,
    },
  },
  {
    name: "eval",
    description:
      "Evaluate a hull-3d Sculta-Pipe (.h3d) recipe (or named preset scene) inside the Wasm32 kernel. Supports @param overrides, strict: true auto-rollback on gate failure, and optional fused blueprint/contact-sheet emission in one turn.",
    inputSchema: {
      type: "object",
      properties: {
        source: { type: "string", description: "Sculta-Pipe .h3d recipe text." },
        scene: { type: "string", description: "Optional preset scene name if source is omitted." },
        params: { type: "object", description: "Optional numeric @param overrides." },
        strict: { type: "boolean", description: "Rollback Wasm32 slab if any gate fails." },
        label: { type: "string", description: "Optional checkpoint label when autoCheckpoint is true." },
        autoCheckpoint: { type: "boolean", description: "Automatically create a tx checkpoint when gates pass." },
        blueprintOutPath: { type: "string", description: "Optional .svg output path for fused blueprint render." },
        contactSheetOutPath: { type: "string", description: "Optional .png output path for fused 4-view contact sheet." },
        baseDir: { type: "string", description: "Optional output directory confinement boundary." },
      },
      additionalProperties: false,
    },
  },
  {
    name: "inspect",
    description:
      "Inspect the currently evaluated model in the hull-3d session without mutating state: part manifest, AABB, semantic tag counts, mate graph, sockets, colliders, gate receipts, and craftsmanship lint warnings.",
    inputSchema: {
      type: "object",
      properties: {
        part: { type: "string", description: "Optional part name to drill into." },
        lint: { type: "boolean", description: "Include craftsmanship & budget lint checks (default true)." },
      },
      additionalProperties: false,
    },
  },
  {
    name: "tx",
    description:
      "Manage bounded full-slab (~1.86 MB, max 32 retained) Wasm32 checkpoints: checkpoint, rollback, list, diff, or clear.",
    inputSchema: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["checkpoint", "rollback", "list", "diff", "clear"] },
        label: { type: "string", description: "Label for action='checkpoint'." },
        target: { description: "Checkpoint ID (e.g. 'cp_1') or step count for action='rollback'." },
        from: { type: "string", description: "Base checkpoint ID for action='diff'." },
        to: { type: "string", description: "Optional comparison checkpoint ID for action='diff' (defaults to current)." },
      },
      required: ["action"],
      additionalProperties: false,
    },
  },
  {
    name: "export",
    description:
      "Fail-closed export for the active evaluated model in session. Supports 'glb' (game-ready UV/PBR/sockets/colliders), 'stl', 'manifest' (JSON), 'blueprint' (SVG), and 'contact_sheet' (PNG).",
    inputSchema: {
      type: "object",
      properties: {
        outDir: { type: "string", description: "Destination output directory." },
        baseDir: { type: "string", description: "Optional confinement root." },
        formats: {
          type: "array",
          items: { type: "string", enum: ["glb", "stl", "manifest", "blueprint", "contact_sheet"] },
        },
        groundToY0: { type: "boolean", description: "Ground Y-up GLB mesh to minY = 0 (default true)." },
      },
      required: ["outDir"],
      additionalProperties: false,
    },
  },
];

function isWithinRoot(targetPath, rootPath) {
  if (targetPath === rootPath) return true;
  const prefix = rootPath.endsWith(sep) ? rootPath : rootPath + sep;
  return targetPath.startsWith(prefix);
}

function assertCleanPathString(value, label) {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`InvalidPath: ${label} must be a non-empty string`);
  }
  if (value.includes("\0")) {
    throw new Error(`InvalidPath: null bytes are not permitted in ${label}`);
  }
  if (value.split(/[\\/]+/).includes("..")) {
    throw new Error(`PathTraversalRejected: ${label} '${value}' contains forbidden '..' traversal segment`);
  }
}

function resolveCanonicalPath(absPath) {
  const tail = [];
  let cur = absPath;
  while (true) {
    try {
      lstatSync(cur);
      break;
    } catch (err) {
      if (err?.code !== "ENOENT" && err?.code !== "ENOTDIR") {
        throw err;
      }
      const parent = dirname(cur);
      if (parent === cur) {
        break;
      }
      tail.push(basename(cur));
      cur = parent;
    }
  }

  let realAncestor;
  try {
    realAncestor = realpathSync(cur);
  } catch (err) {
    if (err?.code === "ENOENT" || err?.code === "ELOOP") {
      throw new Error(`PathTraversalRejected: cannot resolve symlink '${cur}'`);
    }
    throw err;
  }

  return tail.length > 0 ? join(realAncestor, ...tail.reverse()) : realAncestor;
}

function assertEveryComponentWithinRoot(absPath, canonicalRoot) {
  const parsed = parse(absPath);
  const relFromFsRoot = absPath.slice(parsed.root.length);
  const parts = relFromFsRoot.split(/[\\/]+/).filter(Boolean);

  let cur = parsed.root;
  let enteredRoot = false;
  try {
    if (realpathSync(cur) === canonicalRoot) {
      enteredRoot = true;
    }
  } catch {
    // Root filesystem prefix is not canonicalRoot
  }

  for (const part of parts) {
    cur = join(cur, part);
    try {
      lstatSync(cur);
    } catch (err) {
      if (err?.code === "ENOENT" || err?.code === "ENOTDIR") {
        break;
      }
      throw err;
    }
    let realCur;
    try {
      realCur = realpathSync(cur);
    } catch (err) {
      if (err?.code === "ENOENT" || err?.code === "ELOOP") {
        throw new Error(`PathTraversalRejected: cannot resolve symlink '${cur}'`);
      }
      throw err;
    }
    if (!enteredRoot) {
      if (realCur === canonicalRoot) {
        enteredRoot = true;
      }
    } else if (!isWithinRoot(realCur, canonicalRoot)) {
      throw new Error(`PathTraversalRejected: symlink '${cur}' escapes allowed root '${canonicalRoot}'`);
    }
  }
}

function validateOutputPath(rawPath, baseDir) {
  assertCleanPathString(rawPath, "output path");

  const rawOperatorRoot = process.env.HULL3D_MCP_ROOT || process.cwd();
  if (typeof rawOperatorRoot !== "string" || rawOperatorRoot.trim().length === 0 || rawOperatorRoot.includes("\0")) {
    throw new Error("InvalidPath: invalid HULL3D_MCP_ROOT");
  }
  const canonicalOperatorRoot = resolveCanonicalPath(resolve(rawOperatorRoot));

  let effectiveBase = canonicalOperatorRoot;
  if (baseDir !== undefined) {
    assertCleanPathString(baseDir, "baseDir");
    const absBase = resolve(canonicalOperatorRoot, baseDir);
    const canonicalBase = resolveCanonicalPath(absBase);
    assertEveryComponentWithinRoot(absBase, canonicalOperatorRoot);
    if (!isWithinRoot(canonicalBase, canonicalOperatorRoot)) {
      throw new Error(
        `PathTraversalRejected: baseDir '${canonicalBase}' escapes allowed root '${canonicalOperatorRoot}'`,
      );
    }
    effectiveBase = canonicalBase;
  }

  const absTarget = resolve(effectiveBase, rawPath);
  const canonicalTarget = resolveCanonicalPath(absTarget);
  assertEveryComponentWithinRoot(absTarget, canonicalOperatorRoot);
  if (effectiveBase !== canonicalOperatorRoot) {
    assertEveryComponentWithinRoot(absTarget, effectiveBase);
  }
  if (!isWithinRoot(canonicalTarget, effectiveBase)) {
    throw new Error(`PathTraversalRejected: '${canonicalTarget}' escapes allowed baseDir '${effectiveBase}'`);
  }
  if (!isWithinRoot(canonicalTarget, canonicalOperatorRoot)) {
    throw new Error(
      `PathTraversalRejected: '${canonicalTarget}' escapes allowed root '${canonicalOperatorRoot}'`,
    );
  }
  return canonicalTarget;
}

function evaluateScene(sceneName) {
  if (typeof sceneName !== "string" || !Object.hasOwn(SCENES, sceneName)) {
    throw new Error(`UnknownScene: '${sceneName}'. Available scenes: ${Object.keys(SCENES).join(", ")}`);
  }
  const cfg = SCENES[sceneName];
  const prog = createProgram();
  const t0 = performance.now();
  prog.actions[cfg.action]();
  const evalMs = performance.now() - t0;
  const report = readGateReport(prog, sceneName, cfg.unit, evalMs, 0);
  const semanticTagTriangles = computeSemanticTagCounts(prog);
  return { prog, cfg, report, semanticTagTriangles };
}

function toolOk(payload) {
  return {
    content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
    isError: false,
  };
}

function toolErr(payload) {
  return {
    content: [{ type: "text", text: JSON.stringify(payload, null, 2) }],
    isError: true,
  };
}

function handleToolCall(name, args = {}) {
  if (name === "hull3d_list_scenes") {
    const scenes = Object.entries(SCENES).map(([sceneName, cfg]) => ({
      name: sceneName,
      action: cfg.action,
      unit: cfg.unit,
      unit_scale: cfg.unitScale,
    }));
    return toolOk({
      kernel: "pure-hull-wasm32",
      scenes,
      semantic_tags: SEMANTIC_TAGS.map((t, idx) => ({ id: idx, name: t.name, alias: t.alias })),
      unit_builders: UNIT_BUILDERS,
    });
  }

  if (name === "hull3d_eval_inspect") {
    const scene = args?.scene;
    const { report, semanticTagTriangles } = evaluateScene(scene);
    return toolOk({
      scene: report.model,
      kernel: report.kernel,
      unit: report.unit,
      eval_ms: report.eval_ms,
      export_allowed: report.export_allowed,
      gate_status: report.gate_status,
      error_receipts: report.error_receipts,
      parts: report.parts,
      part_list: report.part_list,
      mates: report.mates,
      vertices: report.vertices,
      triangles: report.triangles,
      aabb: report.aabb,
      centroid: report.centroid,
      volume: report.volume,
      surface_area: report.surface_area,
      mass_kg: report.mass_kg,
      euler_characteristic: report.euler_characteristic,
      watertight: report.watertight,
      open_edges: report.open_edges,
      non_manifold_edges: report.non_manifold_edges,
      non_manifold_vertices: report.non_manifold_vertices,
      connected_components: report.connected_components,
      max_penetration: report.max_penetration,
      min_bore_clearance: report.min_bore_clearance,
      semantic_tag_triangles: semanticTagTriangles,
      sha256_mesh: report.sha256_mesh,
      fnv64_mesh: report.fnv64_mesh,
    });
  }

  if (name === "hull3d_blueprint") {
    const scene = args?.scene;
    const outPath = args?.outPath;
    const baseDir = args?.baseDir;
    const inline = args?.inline === true;

    if (!outPath && !inline) {
      return toolErr({
        error: "InvalidArguments",
        message: "Provide outPath and/or set inline: true for hull3d_blueprint.",
      });
    }

    let resolvedOut = null;
    if (outPath !== undefined) {
      resolvedOut = validateOutputPath(outPath, baseDir);
    }

    const { prog, cfg, report } = evaluateScene(scene);
    const svg = renderEngineeringBlueprintSvg(prog, report, cfg, MATERIALS);
    const bytes = Buffer.byteLength(svg, "utf8");

    if (resolvedOut) {
      mkdirSync(dirname(resolvedOut), { recursive: true });
      writeFileSync(resolvedOut, svg, "utf8");
    }

    const res = {
      scene: report.model,
      width: 1600,
      height: 1100,
      bytes,
      export_allowed: report.export_allowed,
      gate_status: report.gate_status,
      sha256_mesh: report.sha256_mesh,
      fnv64_mesh: report.fnv64_mesh,
    };
    if (resolvedOut) res.outPath = resolvedOut;
    if (inline) res.svg = svg;
    return toolOk(res);
  }

  if (name === "hull3d_export") {
    const scene = args?.scene;
    const outDir = args?.outDir;
    const baseDir = args?.baseDir;
    const formats = Array.isArray(args?.formats) && args.formats.length > 0 ? args.formats : ["glb", "stl"];

    for (const f of formats) {
      if (f !== "glb" && f !== "stl") {
        return toolErr({ error: "InvalidFormat", message: `Unsupported format '${f}'. Expected 'glb' or 'stl'.` });
      }
    }

    const resolvedDir = validateOutputPath(outDir, baseDir);
    const { prog, report } = evaluateScene(scene);

    const glbPath = join(resolvedDir, `${scene}.glb`);
    const stlPath = join(resolvedDir, `${scene}.stl`);

    // Strictly fail-closed: refuse export and return gate receipts whenever any Wasm32 gate fails
    if (!report.export_allowed) {
      return toolErr({
        error: "VerificationGateBlocked",
        message: `Refusing to export '${scene}': one or more Wasm32 verification gates failed.`,
        scene: report.model,
        export_allowed: false,
        gate_status: report.gate_status,
        error_receipts: report.error_receipts,
        sha256_mesh: report.sha256_mesh,
      });
    }

    mkdirSync(resolvedDir, { recursive: true });
    const files = [];
    if (formats.includes("glb")) {
      const safeGlbPath = validateOutputPath(glbPath, baseDir);
      const glbBuf = exportGlbBuffer(prog, scene);
      if (!verifyGlbBuffer(glbBuf)) throw new Error("ExportVerificationFailed: invalid GLB buffer");
      writeFileSync(safeGlbPath, glbBuf);
      files.push({ format: "glb", path: safeGlbPath, bytes: glbBuf.byteLength });
    }
    if (formats.includes("stl")) {
      const safeStlPath = validateOutputPath(stlPath, baseDir);
      const stlBuf = exportStlBuffer(prog);
      if (!verifyStlBuffer(stlBuf)) throw new Error("ExportVerificationFailed: invalid STL buffer");
      writeFileSync(safeStlPath, stlBuf);
      files.push({ format: "stl", path: safeStlPath, bytes: stlBuf.byteLength });
    }

    return toolOk({
      scene: report.model,
      export_allowed: true,
      gate_status: report.gate_status,
      outDir: resolvedDir,
      files,
      sha256_mesh: report.sha256_mesh,
      fnv64_mesh: report.fnv64_mesh,
    });
  }

  if (name === "eval") {
    const hasSource = typeof args?.source === "string" && args.source.trim().length > 0;
    const hasScene = typeof args?.scene === "string" && args.scene.trim().length > 0;
    if (!hasSource && !hasScene) {
      return toolErr({ error: "InvalidArguments", message: "Provide 'source' (.h3d pipe recipe) or 'scene' (preset name)." });
    }
    const baseDir = args?.baseDir;
    const blueprintOut = args?.blueprintOutPath !== undefined ? validateOutputPath(args.blueprintOutPath, baseDir) : null;
    const sheetOut = args?.contactSheetOutPath !== undefined ? validateOutputPath(args.contactSheetOutPath, baseDir) : null;

    const ev = hasSource
      ? session.evalRecipe(args.source, {
          params: args?.params ?? null,
          strict: args?.strict === true,
          label: typeof args?.label === "string" ? args.label : "",
        })
      : session.evalPreset(args.scene, {
          strict: args?.strict === true,
          label: typeof args?.label === "string" ? args.label : "",
        });

    let cp = null;
    if (ev.ok && args?.autoCheckpoint === true) {
      cp = session.checkpoint(typeof args?.label === "string" ? args.label : "");
    }

    const artifacts = [];
    if (blueprintOut && !ev.rolled_back) {
      const svg = renderEngineeringBlueprintSvg(sessionProg, ev.result.report, ev.result.sceneCfg, MATERIALS);
      mkdirSync(dirname(blueprintOut), { recursive: true });
      writeFileSync(blueprintOut, svg, "utf8");
      artifacts.push({ format: "blueprint", path: blueprintOut, bytes: Buffer.byteLength(svg, "utf8") });
    }
    if (sheetOut && !ev.rolled_back) {
      const png = renderContactSheetPng(sessionProg, ev.result.report, ev.result.sceneCfg, 960, 720, "material");
      mkdirSync(dirname(sheetOut), { recursive: true });
      writeFileSync(sheetOut, png);
      artifacts.push({ format: "contact_sheet", path: sheetOut, bytes: png.byteLength });
    }

    const payload = {
      ok: ev.ok,
      rolled_back: ev.rolled_back,
      checkpoint: cp,
      model: ev.result.report.model,
      unit: ev.result.report.unit,
      look: ev.result.meta.look,
      eval_ms: ev.result.report.eval_ms,
      export_allowed: ev.result.report.export_allowed,
      gate_status: ev.result.report.gate_status,
      error_receipts: ev.result.report.error_receipts,
      parts: ev.result.report.parts,
      vertices: ev.result.report.vertices,
      triangles: ev.result.report.triangles,
      aabb: ev.result.report.aabb,
      sockets: ev.result.sockets,
      colliders: ev.result.colliders,
      params: ev.result.params,
      resolved_params: ev.result.resolvedParams,
      sha256_mesh: ev.result.report.sha256_mesh,
      artifacts,
    };
    return ev.ok || !args?.strict ? toolOk(payload) : toolErr(payload);
  }

  if (name === "inspect") {
    const data = session.inspect({
      part: typeof args?.part === "string" ? args.part : null,
      lint: args?.lint !== false,
    });
    return toolOk(data);
  }

  if (name === "tx") {
    const act = args?.action;
    if (act === "checkpoint") {
      return toolOk(session.checkpoint(typeof args?.label === "string" ? args.label : ""));
    }
    if (act === "rollback") {
      return toolOk(session.rollback(args?.target));
    }
    if (act === "list") {
      return toolOk({ checkpoints: session.listCheckpoints() });
    }
    if (act === "diff") {
      if (typeof args?.from !== "string") {
        return toolErr({ error: "InvalidArguments", message: "tx diff requires 'from' checkpoint ID." });
      }
      return toolOk(session.diffCheckpoints(args.from, typeof args?.to === "string" ? args.to : null));
    }
    if (act === "clear") {
      return toolOk(session.clearCheckpoints());
    }
    return toolErr({ error: "InvalidArguments", message: `Unknown tx action '${act}'.` });
  }

  if (name === "export") {
    const cur = session.getCurrent();
    if (!cur) {
      return toolErr({ error: "NoActiveModel", message: "No evaluated model in session. Call eval first." });
    }
    const outDir = args?.outDir;
    const baseDir = args?.baseDir;
    const formats = Array.isArray(args?.formats) && args.formats.length > 0 ? args.formats : ["glb", "manifest"];
    const validFormats = new Set(["glb", "stl", "manifest", "blueprint", "contact_sheet"]);
    for (const f of formats) {
      if (!validFormats.has(f)) {
        return toolErr({ error: "InvalidFormat", message: `Unsupported export format '${f}'.` });
      }
    }
    const resolvedDir = validateOutputPath(outDir, baseDir);
    const report = cur.result.report;
    if (!report.export_allowed && (formats.includes("glb") || formats.includes("stl"))) {
      return toolErr({
        error: "VerificationGateBlocked",
        message: `Refusing to export '${report.model}': Wasm32 gates failed.`,
        export_allowed: false,
        gate_status: report.gate_status,
        error_receipts: report.error_receipts,
      });
    }
    mkdirSync(resolvedDir, { recursive: true });
    const files = [];
    const safeName = report.model.replace(/[^a-zA-Z0-9_-]/g, "_");
    const groundToY0 = args?.groundToY0 !== false;

    if (formats.includes("glb")) {
      const p = validateOutputPath(join(resolvedDir, `${safeName}.glb`), baseDir);
      const glb = exportGameGlbBuffer(sessionProg, cur.result, { groundToY0 });
      writeFileSync(p, glb);
      files.push({ format: "glb", path: p, bytes: glb.byteLength });
    }
    if (formats.includes("stl")) {
      const p = validateOutputPath(join(resolvedDir, `${safeName}.stl`), baseDir);
      const stl = exportStlBuffer(sessionProg);
      if (!verifyStlBuffer(stl)) throw new Error("ExportVerificationFailed: invalid STL buffer");
      writeFileSync(p, stl);
      files.push({ format: "stl", path: p, bytes: stl.byteLength });
    }
    if (formats.includes("manifest")) {
      const p = validateOutputPath(join(resolvedDir, `${safeName}.manifest.json`), baseDir);
      const json = JSON.stringify(exportGameManifest(cur.result, { groundToY0 }), null, 2);
      writeFileSync(p, json, "utf8");
      files.push({ format: "manifest", path: p, bytes: Buffer.byteLength(json, "utf8") });
    }
    if (formats.includes("blueprint")) {
      const p = validateOutputPath(join(resolvedDir, `${safeName}.blueprint.svg`), baseDir);
      const svg = renderEngineeringBlueprintSvg(sessionProg, report, cur.result.sceneCfg, MATERIALS);
      writeFileSync(p, svg, "utf8");
      files.push({ format: "blueprint", path: p, bytes: Buffer.byteLength(svg, "utf8") });
    }
    if (formats.includes("contact_sheet")) {
      const p = validateOutputPath(join(resolvedDir, `${safeName}.contact.png`), baseDir);
      const png = renderContactSheetPng(sessionProg, report, cur.result.sceneCfg, 960, 720, "material");
      writeFileSync(p, png);
      files.push({ format: "contact_sheet", path: p, bytes: png.byteLength });
    }

    return toolOk({
      model: report.model,
      export_allowed: report.export_allowed,
      gate_status: report.gate_status,
      outDir: resolvedDir,
      files,
      sha256_mesh: report.sha256_mesh,
    });
  }

  return toolErr({ error: "UnknownTool", message: `Unknown tool '${name}'` });
}

function sendJson(msg) {
  process.stdout.write(JSON.stringify(msg) + "\n");
}

function handleMessage(rawLine) {
  const trimmed = rawLine.trim();
  if (!trimmed) return;

  let req;
  try {
    req = JSON.parse(trimmed);
  } catch (err) {
    sendJson({
      jsonrpc: "2.0",
      id: null,
      error: { code: -32700, message: `Parse error: ${err?.message ?? err}` },
    });
    return;
  }

  if (typeof req !== "object" || req === null || Array.isArray(req)) {
    sendJson({
      jsonrpc: "2.0",
      id: null,
      error: { code: -32600, message: "Invalid Request" },
    });
    return;
  }

  const hasId = Object.hasOwn(req, "id") && req.id !== undefined;
  const method = req.method;

  if (method === "notifications/initialized" || method === "notifications/cancelled") {
    return;
  }

  if (!hasId) {
    return;
  }

  if (method === "initialize") {
    const requestedVersion = req.params?.protocolVersion;
    const protocolVersion =
      typeof requestedVersion === "string" && SUPPORTED_PROTOCOL_VERSIONS.has(requestedVersion)
        ? requestedVersion
        : PROTOCOL_VERSION;
    sendJson({
      jsonrpc: "2.0",
      id: req.id,
      result: {
        protocolVersion,
        capabilities: { tools: { listChanged: false } },
        serverInfo: SERVER_INFO,
      },
    });
    return;
  }

  if (method === "ping") {
    sendJson({ jsonrpc: "2.0", id: req.id, result: {} });
    return;
  }

  if (method === "tools/list") {
    sendJson({
      jsonrpc: "2.0",
      id: req.id,
      result: { tools: TOOLS },
    });
    return;
  }

  if (method === "tools/call") {
    const toolName = req.params?.name;
    const toolArgs = req.params?.arguments ?? {};
    try {
      const result = handleToolCall(toolName, toolArgs);
      sendJson({ jsonrpc: "2.0", id: req.id, result });
    } catch (err) {
      sendJson({
        jsonrpc: "2.0",
        id: req.id,
        result: toolErr({
          error: "ToolExecutionError",
          message: err?.message ?? String(err),
        }),
      });
    }
    return;
  }

  sendJson({
    jsonrpc: "2.0",
    id: req.id,
    error: { code: -32601, message: `Method not found: ${method}` },
  });
}

const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", handleMessage);
