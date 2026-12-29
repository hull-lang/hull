// Fail-closed game-ready asset exporters for hull-3d:
// - Exact @hull-lang/engine MegaBufMeshInput ABI (name, vec4 positions/normals, vec4 uvsColors, indices)
// - Multi-primitive per-material PBR GLB 2.0 (preserving roughness/metallic/emissive) + UCX_* collider nodes
// - Unified CAD Z-up -> Engine Y-up coordinate projection across mesh, sockets, colliders, and manifest

import { MATERIALS, computeMeshSha256 } from "./cli.mjs";

const PACK_U32 = new Uint32Array(1);
const PACK_F32 = new Float32Array(PACK_U32.buffer);

function packLinearRgba8ToFloat(r, g, b, a = 1.0) {
  const rb = Math.max(0, Math.min(255, Math.round(r * 255))) & 255;
  const gb = Math.max(0, Math.min(255, Math.round(g * 255))) & 255;
  const bb = Math.max(0, Math.min(255, Math.round(b * 255))) & 255;
  const abRaw = Math.max(0, Math.min(255, Math.round(a * 255))) & 255;
  // Match @hull-lang/engine packRgba8Safe: avoid IEEE-754 NaN/Inf float bit patterns (exponent all-1s).
  const ab = (abRaw & 127) === 127 ? abRaw - 1 : abRaw;
  PACK_U32[0] = (rb | (gb << 8) | (bb << 16) | (ab << 24)) >>> 0;
  return PACK_F32[0];
}

function assertExportAllowed(prog, evalResult) {
  if (evalResult?.report?.export_allowed === false) {
    throw new Error("VerificationGateBlocked: refusing to export failed evaluation result");
  }
  const ks = prog.tables.KernelState;
  if (ks.export_allowed[0] !== 1) {
    throw new Error("VerificationGateBlocked: refusing to export because Wasm32 gates failed");
  }
  if ((ks.tri_count[0] >>> 0) === 0) {
    throw new Error("EmptyMesh: evaluated model contains 0 triangles");
  }
  const expectedSha = evalResult?.report?.sha256_mesh;
  if (typeof expectedSha === "string" && expectedSha.length > 0) {
    const activeSha = computeMeshSha256(prog);
    if (activeSha !== expectedSha) {
      throw new Error(
        `StaleMeshState: active Wasm32 slab SHA (${activeSha.slice(0, 12)}) does not match evalResult (${expectedSha.slice(0, 12)})`
      );
    }
  }
}

function boxProjectUv(x, y, z, nx, ny, nz, scale = 1.0) {
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);
  if (ay >= ax && ay >= az) return [x * scale, z * scale];
  if (ax >= ay && ax >= az) return [z * scale, y * scale];
  return [x * scale, y * scale];
}

function shiftAttachments(evalResult, groundToY0, minZ) {
  // evalResult.sockets / colliders were computed grounded (subtracting minZ).
  // When groundToY0 is false, add minZ back so mesh, sockets, and colliders share one frame.
  const dy = groundToY0 ? 0 : minZ;
  const sockets = (evalResult?.sockets ?? []).map((s) => ({
    ...s,
    positionEngine: [
      s.positionEngine[0],
      Number((s.positionEngine[1] + dy).toFixed(5)),
      s.positionEngine[2],
    ],
  }));
  const colliders = (evalResult?.colliders ?? []).map((c) => ({
    ...c,
    center: [
      c.center[0],
      Number((c.center[1] + dy).toFixed(5)),
      c.center[2],
    ],
  }));
  return { sockets, colliders };
}

// Extracts an exact @hull-lang/engine/core/mesh/codec.ts MegaBufMeshInput alongside metadata.
export function exportMegaBufAsset(prog, evalResult, { groundToY0 = true, uvScale = 0.5 } = {}) {
  assertExportAllowed(prog, evalResult);
  const ks = prog.tables.KernelState;
  const tc = ks.tri_count[0] >>> 0;
  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const rawMinZ = ks.aabb_min_z[0];
  const minZ = groundToY0 ? rawMinZ : 0;

  const vcount = tc * 3;
  // Exact engine MegaBufMeshInput ABI: vec4 positions, vec4 normals, vec4 uvsColors, u32 indices.
  const positions = new Float32Array(vcount * 4);
  const normals = new Float32Array(vcount * 4);
  const uvsColors = new Float32Array(vcount * 4);
  const indices = new Uint32Array(vcount);
  const materialIds = new Uint32Array(vcount);
  const faceTags = new Uint32Array(vcount);

  const usedMatIndices = new Set();
  let minX = Infinity, minY = Infinity, minZOut = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZOut = -Infinity;

  for (let ti = 0; ti < tc; ti++) {
    const i0 = t.v0[ti];
    const i1 = t.v1[ti];
    const i2 = t.v2[ti];
    const ids = [i0, i1, i2];

    const ax = v.px[i0], ay = v.py[i0], az = v.pz[i0];
    const bx = v.px[i1], by = v.py[i1], bz = v.pz[i1];
    const cx = v.px[i2], cy = v.py[i2], cz = v.pz[i2];
    let nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
    let ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
    let nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    // CAD Z-up -> Engine Y-up right-handed: (x, z - minZ, -y)
    const gnx = nx;
    const gny = nz;
    const gnz = -ny;

    const matId = (t.mat_id[ti] >>> 0) % MATERIALS.length;
    usedMatIndices.add(matId);
    const mat = MATERIALS[matId];
    const lr = Math.pow(mat.rgb[0] / 255, 2.2);
    const lg = Math.pow(mat.rgb[1] / 255, 2.2);
    const lb = Math.pow(mat.rgb[2] / 255, 2.2);
    const packedColor = packLinearRgba8ToFloat(lr, lg, lb, 1.0);
    const ftag = t.face_tag[ti] >>> 0;

    for (let k = 0; k < 3; k++) {
      const vi = ti * 3 + k;
      const vid = ids[k];
      const gx = v.px[vid];
      const gy = v.pz[vid] - minZ;
      const gz = -v.py[vid];

      if (gx < minX) minX = gx;
      if (gy < minY) minY = gy;
      if (gz < minZOut) minZOut = gz;
      if (gx > maxX) maxX = gx;
      if (gy > maxY) maxY = gy;
      if (gz > maxZOut) maxZOut = gz;

      positions[vi * 4 + 0] = gx;
      positions[vi * 4 + 1] = gy;
      positions[vi * 4 + 2] = gz;
      positions[vi * 4 + 3] = 1.0;

      normals[vi * 4 + 0] = gnx;
      normals[vi * 4 + 1] = gny;
      normals[vi * 4 + 2] = gnz;
      normals[vi * 4 + 3] = 0.0;

      const [u, w] = boxProjectUv(gx, gy, gz, gnx, gny, gnz, uvScale);
      uvsColors[vi * 4 + 0] = u;
      uvsColors[vi * 4 + 1] = w;
      uvsColors[vi * 4 + 2] = packedColor;
      uvsColors[vi * 4 + 3] = matId;

      materialIds[vi] = matId;
      faceTags[vi] = ftag;
      indices[vi] = vi;
    }
  }

  const materialList = [...usedMatIndices].sort((a, b) => a - b).map((id) => ({
    id,
    ...MATERIALS[id],
  }));
  const name = evalResult?.meta?.model ?? "hull3d_asset";
  const { sockets, colliders } = shiftAttachments(evalResult, groundToY0, rawMinZ);

  const mesh = {
    name,
    positions,
    normals,
    uvsColors,
    indices,
  };

  return {
    id: name,
    name,
    look: evalResult?.meta?.look ?? "pbr",
    sha256: computeMeshSha256(prog),
    vertexCount: vcount,
    triangleCount: tc,
    mesh,
    positions,
    normals,
    uvsColors,
    indices,
    materialIds,
    faceTags,
    groundToY0,
    aabbEngine: {
      min: [Number(minX.toFixed(5)), Number(minY.toFixed(5)), Number(minZOut.toFixed(5))],
      max: [Number(maxX.toFixed(5)), Number(maxY.toFixed(5)), Number(maxZOut.toFixed(5))],
    },
    materials: materialList,
    sockets,
    colliders,
  };
}

function buildLatheConvexHull(cx, cy, cz, rings, topY, botY, segs = 12) {
  const coords = [];
  const indices = [];
  const pushV = (x, y, z) => {
    const idx = coords.length / 3;
    coords.push(x, y, z);
    return idx;
  };
  const topIdx = pushV(cx, cy + topY, cz);
  const ringStarts = [];
  for (const [ry, rad] of rings) {
    ringStarts.push(coords.length / 3);
    for (let s = 0; s < segs; s++) {
      const a = (s / segs) * Math.PI * 2;
      pushV(cx + Math.cos(a) * rad, cy + ry, cz + Math.sin(a) * rad);
    }
  }
  const botIdx = pushV(cx, cy + botY, cz);

  // Top cap
  const firstRing = ringStarts[0];
  for (let s = 0; s < segs; s++) {
    const n = (s + 1) % segs;
    indices.push(topIdx, firstRing + n, firstRing + s);
  }
  // Middle bands
  for (let r = 0; r < ringStarts.length - 1; r++) {
    const a0 = ringStarts[r];
    const b0 = ringStarts[r + 1];
    for (let s = 0; s < segs; s++) {
      const n = (s + 1) % segs;
      indices.push(a0 + s, a0 + n, b0 + n, a0 + s, b0 + n, b0 + s);
    }
  }
  // Bottom cap
  const lastRing = ringStarts[ringStarts.length - 1];
  for (let s = 0; s < segs; s++) {
    const n = (s + 1) % segs;
    indices.push(botIdx, lastRing + s, lastRing + n);
  }

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < coords.length; i += 3) {
    const x = coords[i], y = coords[i + 1], z = coords[i + 2];
    if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
    if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
  }
  return {
    verts: new Float32Array(coords),
    indices: new Uint32Array(indices),
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
  };
}

function buildColliderMeshData(collider) {
  const [cx, cy, cz] = collider.center;
  if (collider.kind === "sphere") {
    const r = collider.radius;
    const s45 = r * Math.SQRT1_2;
    return buildLatheConvexHull(cx, cy, cz, [[s45, s45], [0, r], [-s45, s45]], r, -r, 12);
  }
  if (collider.kind === "capsule") {
    const r = collider.radius;
    const hh = collider.halfHeight;
    const s45 = r * Math.SQRT1_2;
    return buildLatheConvexHull(
      cx,
      cy,
      cz,
      [[hh + s45, s45], [hh, r], [-hh, r], [-hh - s45, s45]],
      hh + r,
      -(hh + r),
      12
    );
  }
  const [hx, hy, hz] = collider.halfExtents;
  const verts = new Float32Array([
    cx - hx, cy - hy, cz - hz,
    cx + hx, cy - hy, cz - hz,
    cx + hx, cy + hy, cz - hz,
    cx - hx, cy + hy, cz - hz,
    cx - hx, cy - hy, cz + hz,
    cx + hx, cy - hy, cz + hz,
    cx + hx, cy + hy, cz + hz,
    cx - hx, cy + hy, cz + hz,
  ]);
  const indices = new Uint32Array([
    0, 2, 1, 0, 3, 2,
    4, 5, 6, 4, 6, 7,
    0, 1, 5, 0, 5, 4,
    2, 3, 7, 2, 7, 6,
    1, 2, 6, 1, 6, 5,
    3, 0, 4, 3, 4, 7,
  ]);
  return {
    verts,
    indices,
    min: [cx - hx, cy - hy, cz - hz],
    max: [cx + hx, cy + hy, cz + hz],
  };
}

// Fail-closed multi-primitive per-material PBR GLB 2.0 with TEXCOORD_0 UVs, vertex colors,
// emissive factors, socket nodes, and UCX_* collider meshes consumed by @hull-lang/engine's adaptGlbScene.
export function exportGameGlbBuffer(prog, evalResult, { groundToY0 = true, uvScale = 0.5 } = {}) {
  const asset = exportMegaBufAsset(prog, evalResult, { groundToY0, uvScale });
  const tc = asset.triangleCount;

  // Group triangles by material ID so each material keeps its own PBR roughness/metallic/emissive.
  const trisByMat = new Map();
  for (let ti = 0; ti < tc; ti++) {
    const matId = asset.materialIds[ti * 3];
    let list = trisByMat.get(matId);
    if (!list) {
      list = [];
      trisByMat.set(matId, list);
    }
    list.push(ti);
  }
  const sortedMatIds = [...trisByMat.keys()].sort((a, b) => a - b);

  const chunks = [];
  let byteCursor = 0;
  const bufferViews = [];
  const accessors = [];

  const appendView = (typedArray, target) => {
    const pad = (4 - (byteCursor % 4)) % 4;
    if (pad > 0) {
      chunks.push(Buffer.alloc(pad));
      byteCursor += pad;
    }
    const buf = Buffer.from(typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
    const viewIndex = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: byteCursor, byteLength: buf.byteLength, target });
    chunks.push(buf);
    byteCursor += buf.byteLength;
    return viewIndex;
  };

  const gltfMaterials = [];
  const primitives = [];

  for (const matId of sortedMatIds) {
    const mat = MATERIALS[matId] ?? MATERIALS[0];
    const matIndex = gltfMaterials.length;
    const lr = Math.pow(mat.rgb[0] / 255, 2.2);
    const lg = Math.pow(mat.rgb[1] / 255, 2.2);
    const lb = Math.pow(mat.rgb[2] / 255, 2.2);
    const emissive = mat.emissive ?? [0, 0, 0];
    gltfMaterials.push({
      name: mat.name,
      pbrMetallicRoughness: {
        baseColorFactor: [Number(lr.toFixed(4)), Number(lg.toFixed(4)), Number(lb.toFixed(4)), 1.0],
        metallicFactor: Number((mat.metallic ?? 0.1).toFixed(3)),
        roughnessFactor: Number((mat.roughness ?? 0.6).toFixed(3)),
      },
      ...(emissive[0] > 0 || emissive[1] > 0 || emissive[2] > 0 ? { emissiveFactor: emissive } : {}),
    });

    const triList = trisByMat.get(matId);
    const vc = triList.length * 3;
    const pos3 = new Float32Array(vc * 3);
    const nrm3 = new Float32Array(vc * 3);
    const uv2 = new Float32Array(vc * 2);
    const col3 = new Float32Array(vc * 3);
    const idx = new Uint32Array(vc);
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    for (let tIdx = 0; tIdx < triList.length; tIdx++) {
      const srcTi = triList[tIdx];
      for (let k = 0; k < 3; k++) {
        const srcVi = srcTi * 3 + k;
        const dstVi = tIdx * 3 + k;
        const x = asset.positions[srcVi * 4 + 0];
        const y = asset.positions[srcVi * 4 + 1];
        const z = asset.positions[srcVi * 4 + 2];
        if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
        if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
        pos3[dstVi * 3 + 0] = x;
        pos3[dstVi * 3 + 1] = y;
        pos3[dstVi * 3 + 2] = z;
        nrm3[dstVi * 3 + 0] = asset.normals[srcVi * 4 + 0];
        nrm3[dstVi * 3 + 1] = asset.normals[srcVi * 4 + 1];
        nrm3[dstVi * 3 + 2] = asset.normals[srcVi * 4 + 2];
        uv2[dstVi * 2 + 0] = asset.uvsColors[srcVi * 4 + 0];
        uv2[dstVi * 2 + 1] = asset.uvsColors[srcVi * 4 + 1];
        col3[dstVi * 3 + 0] = 1.0;
        col3[dstVi * 3 + 1] = 1.0;
        col3[dstVi * 3 + 2] = 1.0;
        idx[dstVi] = dstVi;
      }
    }

    const posView = appendView(pos3, 34962);
    const nrmView = appendView(nrm3, 34962);
    const uvView = appendView(uv2, 34962);
    const colView = appendView(col3, 34962);
    const idxView = appendView(idx, 34963);

    const posAcc = accessors.length;
    accessors.push({ bufferView: posView, componentType: 5126, count: vc, type: "VEC3", min: [minX, minY, minZ], max: [maxX, maxY, maxZ] });
    const nrmAcc = accessors.length;
    accessors.push({ bufferView: nrmView, componentType: 5126, count: vc, type: "VEC3" });
    const uvAcc = accessors.length;
    accessors.push({ bufferView: uvView, componentType: 5126, count: vc, type: "VEC2" });
    const colAcc = accessors.length;
    accessors.push({ bufferView: colView, componentType: 5126, count: vc, type: "VEC3" });
    const idxAcc = accessors.length;
    accessors.push({ bufferView: idxView, componentType: 5125, count: vc, type: "SCALAR" });

    primitives.push({
      attributes: { POSITION: posAcc, NORMAL: nrmAcc, TEXCOORD_0: uvAcc, COLOR_0: colAcc },
      indices: idxAcc,
      material: matIndex,
    });
  }

  const meshes = [{ name: asset.name, primitives }];
  const childIndices = [];
  const rootNode = {
    name: asset.name,
    mesh: 0,
    extras: {
      hull3d: {
        version: 2,
        look: asset.look,
        sha256: asset.sha256,
        groundToY0,
        colliders: asset.colliders,
        sockets: asset.sockets,
        materials: asset.materials.map((m) => m.name),
      },
    },
  };
  const nodes = [rootNode];

  // Emit socket nodes.
  for (const s of asset.sockets) {
    childIndices.push(nodes.length);
    nodes.push({
      name: `socket_${s.name}`,
      translation: s.positionEngine,
      extras: { hull3d_socket: s },
    });
  }

  // Emit UCX_* collider hull nodes so @hull-lang/engine's parseGlbScene/adaptGlbScene extracts them natively.
  for (const c of asset.colliders) {
    const hull = buildColliderMeshData(c);
    const cPosView = appendView(hull.verts, 34962);
    const cIdxView = appendView(hull.indices, 34963);
    const cPosAcc = accessors.length;
    accessors.push({ bufferView: cPosView, componentType: 5126, count: hull.verts.length / 3, type: "VEC3", min: hull.min, max: hull.max });
    const cIdxAcc = accessors.length;
    accessors.push({ bufferView: cIdxView, componentType: 5125, count: hull.indices.length, type: "SCALAR" });
    const cMeshIdx = meshes.length;
    meshes.push({
      name: `UCX_${c.name}`,
      primitives: [{ attributes: { POSITION: cPosAcc }, indices: cIdxAcc }],
    });
    childIndices.push(nodes.length);
    nodes.push({
      name: `UCX_${c.name}`,
      mesh: cMeshIdx,
      extras: { hull3d_collider: c },
    });
  }
  if (childIndices.length > 0) {
    rootNode.children = childIndices;
  }

  const padEnd = (4 - (byteCursor % 4)) % 4;
  if (padEnd > 0) {
    chunks.push(Buffer.alloc(padEnd));
    byteCursor += padEnd;
  }
  const bin = Buffer.concat(chunks);

  const gltf = {
    asset: { version: "2.0", generator: "hull-3d v2 (pure-.hull wasm32)" },
    scene: 0,
    scenes: [{ name: asset.name, nodes: [0] }],
    nodes,
    materials: gltfMaterials,
    meshes,
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews,
    accessors,
  };

  let jsonStr = JSON.stringify(gltf);
  while (Buffer.byteLength(jsonStr, "utf8") % 4 !== 0) jsonStr += " ";
  const jsonBuf = Buffer.from(jsonStr, "utf8");
  const totalLen = 12 + 8 + jsonBuf.byteLength + 8 + bin.byteLength;
  const glb = Buffer.alloc(totalLen);

  glb.writeUInt32LE(0x46546c67, 0);
  glb.writeUInt32LE(2, 4);
  glb.writeUInt32LE(totalLen, 8);
  glb.writeUInt32LE(jsonBuf.byteLength, 12);
  glb.writeUInt32LE(0x4e4f534a, 16);
  jsonBuf.copy(glb, 20);
  const binHdr = 20 + jsonBuf.byteLength;
  glb.writeUInt32LE(bin.byteLength, binHdr);
  glb.writeUInt32LE(0x004e4942, binHdr + 4);
  bin.copy(glb, binHdr + 8);
  return glb;
}

export function exportGameManifest(evalResult, { groundToY0 = true } = {}) {
  const { sockets, colliders } = shiftAttachments(evalResult, groundToY0, evalResult?.minZ ?? 0);
  return {
    format: "hull3d-game-asset-v2",
    id: evalResult.meta.model,
    unit: evalResult.meta.unit,
    look: evalResult.meta.look,
    groundToY0,
    sha256: evalResult.report.sha256_mesh,
    fnv64: evalResult.report.fnv64_mesh,
    vertices: evalResult.report.vertices,
    triangles: evalResult.report.triangles,
    params: evalResult.params,
    resolvedParams: evalResult.resolvedParams,
    colliders,
    sockets,
    parts: evalResult.report.part_list,
    gateStatus: evalResult.report.gate_status,
  };
}
