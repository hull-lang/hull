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
  verifyGlbBuffer,
  verifyStlBuffer,
} from "./cli.mjs";
import { renderEngineeringBlueprintSvg } from "./blueprint.mjs";
import { createProgram } from "./dist/wasm/program.js";

const SERVER_INFO = {
  name: "hull-3d",
  version: "0.1.0",
};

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
