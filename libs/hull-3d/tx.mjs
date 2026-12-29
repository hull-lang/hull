// Transactional slab snapshot & inspect manager over hull-3d Wasm32 SoA memory.
// Stores bounded full-slab snapshots (~1.86 MB each, max 32 retained) for exact rollback
// on strict gate failures or evaluation exceptions.

import { evaluatePipeRecipe } from "./pipe.mjs";
import {
  SCENES,
  computeMeshSha256,
  computeSemanticTagCounts,
  readGateReport,
} from "./cli.mjs";

const MAX_CHECKPOINTS = 32;

export function createHull3dSession(prog) {
  let seq = 0;
  let current = null;
  const checkpoints = [];
  const checkpointMap = new Map();

  function captureMemory() {
    return new Uint8Array(prog.memory.buffer).slice();
  }

  function restoreMemory(bytes) {
    new Uint8Array(prog.memory.buffer).set(bytes);
  }

  function runTransactional(execFn, { strict = false, label = "", makeNextState }) {
    const prevMem = captureMemory();
    const prevState = current;
    let result;
    try {
      result = execFn();
    } catch (err) {
      restoreMemory(prevMem);
      current = prevState;
      throw err;
    }
    const passed = result.report.export_allowed === true;
    if (strict && !passed) {
      restoreMemory(prevMem);
      current = prevState;
      return {
        ok: false,
        rolled_back: true,
        label,
        result,
      };
    }
    current = makeNextState(result);
    return {
      ok: passed,
      rolled_back: false,
      label,
      result,
    };
  }

  function evalRecipe(source, { params = null, strict = false, label = "" } = {}) {
    return runTransactional(
      () => evaluatePipeRecipe(prog, source, params),
      {
        strict,
        label,
        makeNextState: (result) => ({
          kind: "pipe",
          source,
          params: result.resolvedParams,
          result,
          sha256: result.report.sha256_mesh,
        }),
      }
    );
  }

  function evalPreset(sceneName, { strict = false, label = "" } = {}) {
    const cfg = SCENES[sceneName];
    if (!cfg) throw new Error(`Unknown preset scene '${sceneName}'`);
    return runTransactional(
      () => {
        const t0 = performance.now();
        prog.actions[cfg.action]();
        const evalMs = performance.now() - t0;
        const report = readGateReport(prog, sceneName, cfg.unit, evalMs);
        return {
          meta: { model: sceneName, unit: cfg.unit, look: "pbr", budget: { maxTris: 16384, maxVerts: 8192, maxExtent: 32 } },
          params: [],
          resolvedParams: {},
          partNames: report.part_list.map((p) => p.name),
          minZ: prog.tables.KernelState.aabb_min_z[0],
          report,
          semanticTags: computeSemanticTagCounts(prog),
          sockets: [],
          colliders: [],
          mateGraph: [],
          sceneCfg: cfg,
        };
      },
      {
        strict,
        label,
        makeNextState: (result) => ({
          kind: "preset",
          sceneName,
          source: null,
          params: {},
          result,
          sha256: result.report.sha256_mesh,
        }),
      }
    );
  }

  function checkpoint(label = "") {
    if (!current) throw new Error("No active evaluated model to checkpoint");
    seq += 1;
    const id = `cp_${seq}`;
    const snap = {
      id,
      label: label || `checkpoint ${seq}`,
      timestamp: new Date().toISOString(),
      kind: current.kind,
      sceneName: current.sceneName ?? null,
      source: current.source,
      params: { ...current.params },
      result: structuredClone(current.result),
      sha256: computeMeshSha256(prog),
      memoryBytes: captureMemory(),
    };
    checkpoints.push(snap);
    checkpointMap.set(id, snap);
    while (checkpoints.length > MAX_CHECKPOINTS) {
      const evicted = checkpoints.shift();
      if (evicted) checkpointMap.delete(evicted.id);
    }
    return {
      id: snap.id,
      label: snap.label,
      sha256: snap.sha256,
      snapshot_bytes: snap.memoryBytes.byteLength,
      parts: snap.result.report.parts,
      triangles: snap.result.report.triangles,
      export_allowed: snap.result.report.export_allowed,
    };
  }

  function rollback(target) {
    let snap = null;
    if (target === undefined || target === null) {
      snap = checkpoints.length > 0 ? checkpoints[checkpoints.length - 1] : null;
    } else if (typeof target === "string") {
      snap = checkpointMap.get(target) ?? null;
    } else if (typeof target === "number" && Number.isInteger(target) && target >= 1) {
      const idx = checkpoints.length - target;
      snap = idx >= 0 ? checkpoints[idx] : null;
    } else {
      throw new Error(`Invalid rollback target '${target}' (expected checkpoint ID string or positive integer step count)`);
    }
    if (!snap) throw new Error(`Checkpoint '${target ?? "latest"}' not found`);
    restoreMemory(snap.memoryBytes);
    current = {
      kind: snap.kind,
      sceneName: snap.sceneName,
      source: snap.source,
      params: { ...snap.params },
      result: structuredClone(snap.result),
      sha256: snap.sha256,
    };
    return {
      restored: snap.id,
      label: snap.label,
      sha256: snap.sha256,
      export_allowed: snap.result.report.export_allowed,
    };
  }

  function clearCheckpoints() {
    const removed = checkpoints.length;
    checkpoints.length = 0;
    checkpointMap.clear();
    return { cleared: removed };
  }

  function listCheckpoints() {
    return checkpoints.map((c) => ({
      id: c.id,
      label: c.label,
      timestamp: c.timestamp,
      model: c.result.report.model,
      parts: c.result.report.parts,
      triangles: c.result.report.triangles,
      export_allowed: c.result.report.export_allowed,
      snapshot_bytes: c.memoryBytes.byteLength,
      sha256: c.sha256,
    }));
  }

  function diffCheckpoints(fromId, toId = null) {
    const a = checkpointMap.get(fromId);
    if (!a) throw new Error(`Checkpoint '${fromId}' not found`);
    const bResult = toId ? checkpointMap.get(toId)?.result : current?.result;
    const bSha = toId ? checkpointMap.get(toId)?.sha256 : current?.sha256;
    if (!bResult) throw new Error(toId ? `Checkpoint '${toId}' not found` : "No active model to diff against");
    const ra = a.result.report;
    const rb = bResult.report;
    return {
      from: fromId,
      to: toId ?? "current",
      same_mesh: a.sha256 === bSha,
      delta_parts: rb.parts - ra.parts,
      delta_vertices: rb.vertices - ra.vertices,
      delta_triangles: rb.triangles - ra.triangles,
      delta_volume: Number((rb.volume - ra.volume).toFixed(6)),
      gate_before: ra.gate_status,
      gate_after: rb.gate_status,
    };
  }

  function inspect({ part = null, lint = true } = {}) {
    if (!current) throw new Error("No active model in session. Call eval first.");
    const { result } = current;
    const r = result.report;
    const aabb = r.aabb;
    const maxExtent = Math.max(aabb.size[0], aabb.size[1], aabb.size[2]);

    const partDetail = part ? r.part_list.find((p) => p.name === part) ?? null : null;
    if (part && !partDetail) {
      throw new Error(`Part '${part}' not found. Available: ${r.part_list.map((p) => p.name).join(", ")}`);
    }

    const lintWarnings = [];
    if (lint) {
      const budget = result.meta.budget ?? { maxTris: 4096, maxVerts: 8192, maxExtent: 16 };
      if (r.triangles > budget.maxTris) {
        lintWarnings.push({ code: "W_BUDGET_TRIS", message: `triangles ${r.triangles} > budget ${budget.maxTris}` });
      }
      if (r.vertices > budget.maxVerts) {
        lintWarnings.push({ code: "W_BUDGET_VERTS", message: `vertices ${r.vertices} > budget ${budget.maxVerts}` });
      }
      if (maxExtent > budget.maxExtent) {
        lintWarnings.push({ code: "W_BUDGET_EXTENT", message: `max extent ${maxExtent.toFixed(3)} > budget ${budget.maxExtent}` });
      }
      if (Math.abs(r.centroid[0]) > aabb.size[0] * 0.25 && aabb.size[0] > 0.05) {
        lintWarnings.push({ code: "W_ASYMMETRY_X", message: `centroid X (${r.centroid[0].toFixed(3)}) shifted >25% of width` });
      }
      if (r.degenerate_tris > 0) {
        lintWarnings.push({ code: "W_DEGENERATE_TRIS", message: `${r.degenerate_tris} degenerate triangles detected` });
      }
    }

    return {
      model: r.model,
      unit: r.unit,
      look: result.meta.look ?? "pbr",
      params: result.params,
      resolved_params: result.resolvedParams,
      export_allowed: r.export_allowed,
      gate_status: r.gate_status,
      error_receipts: r.error_receipts,
      metrics: {
        parts: r.parts,
        mates: r.mates,
        vertices: r.vertices,
        triangles: r.triangles,
        euler_characteristic: r.euler_characteristic,
        volume: r.volume,
        surface_area: r.surface_area,
        mass_kg: r.mass_kg,
        aabb: r.aabb,
        centroid: r.centroid,
        max_extent: Number(maxExtent.toFixed(5)),
        sha256: r.sha256_mesh,
        fnv64: r.fnv64_mesh,
      },
      semantic_tags: result.semanticTags,
      mate_graph: result.mateGraph,
      sockets: result.sockets,
      colliders: result.colliders,
      part_detail: partDetail,
      parts: part ? undefined : r.part_list,
      lint_warnings: lintWarnings,
    };
  }

  return {
    getCurrent: () => current,
    evalRecipe,
    evalPreset,
    checkpoint,
    rollback,
    clearCheckpoints,
    listCheckpoints,
    diffCheckpoints,
    inspect,
  };
}
