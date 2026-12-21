// Zero-GPU, zero-dependency dimensioned engineering blueprint SVG renderer for hull-3d.
// Reads WebAssembly.Memory SoA vertex, triangle, part, and gate buffers directly.

function norm3(a) {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function escXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtDim(valMeters, unitScale, unitStr) {
  const scaled = valMeters * unitScale;
  const decimals = unitStr === "mm" ? (Math.abs(scaled) >= 100 ? 1 : 2) : 2;
  return `${scaled.toFixed(decimals)} ${unitStr}`;
}

function extractMeshEdges(prog) {
  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const tc = prog.tables.KernelState.tri_count[0] >>> 0;
  const map = new Map();
  for (let ti = 0; ti < tc; ti++) {
    const a = t.v0[ti];
    const b = t.v1[ti];
    const c = t.v2[ti];
    const n = norm3(
      cross3(
        [v.px[b] - v.px[a], v.py[b] - v.py[a], v.pz[b] - v.pz[a]],
        [v.px[c] - v.px[a], v.py[c] - v.py[a], v.pz[c] - v.pz[a]],
      ),
    );
    const tag = t.face_tag[ti] >>> 0;
    const partId = t.part_id[ti] >>> 0;
    const pairs = [
      [a, b],
      [b, c],
      [c, a],
    ];
    for (const [u, w] of pairs) {
      const lo = u < w ? u : w;
      const hi = u < w ? w : u;
      const key = lo * 65536 + hi;
      const prev = map.get(key);
      if (!prev) {
        map.set(key, { lo, hi, n0: n, n1: n, count: 1, isBore: tag === 7, partId });
      } else {
        prev.n1 = n;
        prev.count += 1;
        if (tag === 7) prev.isBore = true;
      }
    }
  }
  return Array.from(map.values());
}

// Detect cylindrical InnerBore (face_tag === 7, face_role === 2) features aligned with view axis d.
function detectCircularBoresForView(prog, d, r, u) {
  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const tc = prog.tables.KernelState.tri_count[0] >>> 0;

  // Union-find over vertices belonging to axis-aligned InnerBore wall triangles
  const parent = new Map();
  const find = (x) => {
    let cur = x;
    while (parent.get(cur) !== cur) cur = parent.get(cur);
    let p = x;
    while (p !== cur) {
      const nxt = parent.get(p);
      parent.set(p, cur);
      p = nxt;
    }
    return cur;
  };
  const union = (a, b) => {
    if (!parent.has(a)) parent.set(a, a);
    if (!parent.has(b)) parent.set(b, b);
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent.set(ra, rb);
  };

  // 1. Group ALL cylindrical InnerBore wall triangles (face_tag === 7, face_role === 2)
  //    into connected components first, then check that the ENTIRE cylinder's axis aligns with d.
  const boreTris = [];
  for (let ti = 0; ti < tc; ti++) {
    if ((t.face_tag[ti] >>> 0) !== 7 || (t.face_role[ti] >>> 0) !== 2) continue;
    const a = t.v0[ti];
    const b = t.v1[ti];
    const c = t.v2[ti];
    union(a, b);
    union(b, c);
    boreTris.push(ti);
  }

  const compVerts = new Map();
  const compTris = new Map();
  for (const vid of parent.keys()) {
    const root = find(vid);
    let list = compVerts.get(root);
    if (!list) {
      list = [];
      compVerts.set(root, list);
    }
    list.push(vid);
  }
  for (const ti of boreTris) {
    const root = find(t.v0[ti]);
    let list = compTris.get(root);
    if (!list) {
      list = [];
      compTris.set(root, list);
    }
    list.push(ti);
  }

  const rawBores = [];
  for (const [root, verts] of compVerts.entries()) {
    if (verts.length < 8) continue;
    const tris = compTris.get(root) ?? [];
    if (tris.length < 8) continue;

    // Verify the entire cylindrical surface is perpendicular to view axis d (looking down bore axis)
    let aligned = 0;
    for (const ti of tris) {
      const a = t.v0[ti];
      const b = t.v1[ti];
      const c = t.v2[ti];
      const n = norm3(
        cross3(
          [v.px[b] - v.px[a], v.py[b] - v.py[a], v.pz[b] - v.pz[a]],
          [v.px[c] - v.px[a], v.py[c] - v.py[a], v.pz[c] - v.pz[a]],
        ),
      );
      if (Math.abs(dot3(n, d)) < 0.25) aligned += 1;
    }
    if (aligned / tris.length < 0.95) continue;

    let minU = Infinity,
      maxU = -Infinity,
      minV = Infinity,
      maxV = -Infinity;
    const pts = [];
    for (const vi of verts) {
      const p = [v.px[vi], v.py[vi], v.pz[vi]];
      const pu = dot3(p, r);
      const pv = dot3(p, u);
      pts.push([pu, pv]);
      if (pu < minU) minU = pu;
      if (pu > maxU) maxU = pu;
      if (pv < minV) minV = pv;
      if (pv > maxV) maxV = pv;
    }
    const spanU = maxU - minU;
    const spanV = maxV - minV;
    if (spanU < 1e-5 || spanV < 1e-5) continue;
    const aspect = spanU / spanV;
    if (aspect < 0.85 || aspect > 1.18) continue;

    const cu = 0.5 * (minU + maxU);
    const cv = 0.5 * (minV + maxV);
    let rSum = 0;
    for (const [pu, pv] of pts) rSum += Math.hypot(pu - cu, pv - cv);
    const meanR = rSum / pts.length;
    if (meanR < 1e-5) continue;
    let maxDev = 0;
    for (const [pu, pv] of pts) {
      const dev = Math.abs(Math.hypot(pu - cu, pv - cv) - meanR);
      if (dev > maxDev) maxDev = dev;
    }
    if (maxDev / meanR > 0.12) continue;
    rawBores.push({ cu, cv, radius: meanR, diameter: 2 * meanR });
  }

  // Merge concentric bores sharing the same (cu, cv) center
  const grouped = [];
  for (const b of rawBores) {
    let found = null;
    for (const g of grouped) {
      if (Math.hypot(g.cu - b.cu, g.cv - b.cv) < 1e-4) {
        found = g;
        break;
      }
    }
    if (found) {
      if (!found.diameters.some((d0) => Math.abs(d0 - b.diameter) < 1e-4)) {
        found.diameters.push(b.diameter);
      }
      found.maxRadius = Math.max(found.maxRadius, b.radius);
    } else {
      grouped.push({
        cu: b.cu,
        cv: b.cv,
        maxRadius: b.radius,
        diameters: [b.diameter],
      });
    }
  }
  for (const g of grouped) g.diameters.sort((a, b) => a - b);
  return grouped;
}

function getBlueprintViews(sceneName, sceneCfg) {
  if (sceneCfg.blueprintViews) return sceneCfg.blueprintViews;
  if (sceneName.startsWith("vessel")) {
    return [
      {
        title: "01 FRONT / BOW ELEVATION (+X)",
        dir: [1, 0, 0],
        up: [0, 0, 1],
        fitZCap: 3.2,
        mode: "ortho",
      },
      {
        title: "02 TOP / DECK PLAN (+Z)",
        dir: [0, 0, 1],
        up: [0, 1, 0],
        fitZCap: 2.2,
        mode: "ortho",
        showBores: true,
      },
      {
        title: "03 SIDE / PORT ELEVATION (-Y)",
        dir: [0, -1, 0],
        up: [0, 0, 1],
        fitZCap: 3.2,
        mode: "ortho",
      },
      {
        title: "04 ISOMETRIC SHADED VIEW",
        dir: [0.85, -1.0, 0.6],
        up: [0, 0, 1],
        mode: "iso",
      },
    ];
  }
  return [
    {
      title: "01 FRONT ELEVATION (-Y)",
      dir: [0, -1, 0],
      up: [0, 0, 1],
      mode: "ortho",
      showBores: true,
    },
    {
      title: "02 TOP PLAN (+Z)",
      dir: [0, 0, 1],
      up: [0, 1, 0],
      mode: "ortho",
      showBores: true,
    },
    {
      title: "03 SIDE ELEVATION (+X)",
      dir: [1, 0, 0],
      up: [0, 0, 1],
      mode: "ortho",
      showBores: true,
    },
    {
      title: "04 ISOMETRIC SHADED VIEW",
      dir: [1.0, -1.0, 0.82],
      up: [0, 0, 1],
      mode: "iso",
    },
  ];
}

function renderOrthoPanel(lines, prog, edges, report, vs, box, unitScale, unitStr, highlightPart) {
  const [bx, by, bw, bh] = box;
  const v = prog.tables.Vertices;
  const vc = prog.tables.KernelState.vert_count[0] >>> 0;
  const d = norm3(vs.dir);
  const r = norm3(cross3(vs.up, d));
  const u = norm3(cross3(d, r));

  let minU = Infinity,
    maxU = -Infinity,
    minV = Infinity,
    maxV = -Infinity;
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

  const headerH = 28;
  const padL = 54;
  const padR = 96; // room for right vertical dimension line + callout
  const padT = 36;
  const padB = 64; // room for bottom horizontal dimension line + callout
  const availW = bw - padL - padR;
  const availH = bh - headerH - padT - padB;
  const sc = 0.88 * Math.min(availW / spanU, availH / spanV);

  const cx = bx + padL + availW * 0.5;
  const cy = by + headerH + padT + availH * 0.5;
  const midU = 0.5 * (minU + maxU);
  const midV = 0.5 * (minV + maxV);

  const clipId = `clip_${bx}_${by}`;
  lines.push(`  <defs><clipPath id="${clipId}"><rect x="${bx + 1}" y="${by + headerH}" width="${bw - 2}" height="${bh - headerH - 1}"/></clipPath></defs>`);
  lines.push(`  <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="url(#bp-grid)" stroke="#334155" stroke-width="1.2"/>`);
  lines.push(`  <rect x="${bx}" y="${by}" width="${bw}" height="${headerH}" fill="#17253f" stroke="#334155" stroke-width="1"/>`);
  lines.push(`  <text x="${bx + 12}" y="${by + 19}" fill="#e2e8f0" font-size="12" font-weight="700" letter-spacing="0.6">${escXml(vs.title)}</text>`);
  lines.push(`  <text x="${bx + bw - 12}" y="${by + 19}" text-anchor="end" fill="#64748b" font-size="10">ORTHOGRAPHIC</text>`);

  // Geometry silhouette & crease edges
  lines.push(`  <g clip-path="url(#${clipId})" fill="none" stroke-linecap="round">`);
  for (const e of edges) {
    if (vs.fitZCap !== undefined && (v.pz[e.lo] > vs.fitZCap || v.pz[e.hi] > vs.fitZCap)) continue;
    const dot0 = dot3(e.n0, d);
    const dot1 = dot3(e.n1, d);
    const isSil = e.count === 1 || dot0 * dot1 <= 0;
    const isCrease = e.count >= 2 && dot3(e.n0, e.n1) < 0.86;
    if (!isSil && !isCrease) continue;
    const pa = [v.px[e.lo], v.py[e.lo], v.pz[e.lo]];
    const pb = [v.px[e.hi], v.py[e.hi], v.pz[e.hi]];
    const x0 = cx + sc * (dot3(pa, r) - midU);
    const y0 = cy - sc * (dot3(pa, u) - midV);
    const x1 = cx + sc * (dot3(pb, r) - midU);
    const y1 = cy - sc * (dot3(pb, u) - midV);
    if ((x1 - x0) * (x1 - x0) + (y1 - y0) * (y1 - y0) < 0.6) continue;

    let stroke = isSil ? "#e2e8f0" : "#7dd3fc";
    let sw = isSil ? "1.35" : "0.85";
    let dash = "";
    if (e.partId === highlightPart) {
      stroke = "#f87171";
      sw = "1.4";
    } else if (e.isBore && !isSil) {
      stroke = "#38bdf8";
      sw = "0.9";
      dash = ` stroke-dasharray="4 3"`;
    }
    lines.push(`    <line x1="${x0.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="${stroke}" stroke-width="${sw}"${dash}/>`);
  }

  // Centerlines & Ø diameter callouts for InnerBore features when present
  if (vs.showBores) {
    const bores = detectCircularBoresForView(prog, d, r, u);
    for (let bi = 0; bi < bores.length; bi++) {
      const b = bores[bi];
      const sx = cx + sc * (b.cu - midU);
      const sy = cy - sc * (b.cv - midV);
      const sr = sc * b.maxRadius;
      const ext = Math.max(12, sr + 10);
      lines.push(`    <line x1="${(sx - ext).toFixed(1)}" y1="${sy.toFixed(1)}" x2="${(sx + ext).toFixed(1)}" y2="${sy.toFixed(1)}" stroke="#f59e0b" stroke-width="0.9" stroke-dasharray="8 4 2 4"/>`);
      lines.push(`    <line x1="${sx.toFixed(1)}" y1="${(sy - ext).toFixed(1)}" x2="${sx.toFixed(1)}" y2="${(sy + ext).toFixed(1)}" stroke="#f59e0b" stroke-width="0.9" stroke-dasharray="8 4 2 4"/>`);

      // Leader line & Ø callout (place toward nearest clear quadrant)
      const dirX = sx >= cx ? 1 : -1;
      const dirY = sy <= cy ? -1 : 1;
      const lx0 = sx + dirX * sr * 0.707;
      const ly0 = sy + dirY * sr * 0.707;
      const lx1 = sx + dirX * (sr + 22);
      const ly1 = sy + dirY * (sr + 18 + (bi % 2) * 10);
      const lx2 = lx1 + dirX * 26;
      const anchor = dirX > 0 ? "start" : "end";
      const tx = lx2 + dirX * 4;
      const label = b.diameters.map((dm) => `Ø ${fmtDim(dm, unitScale, unitStr)}`).join(" / ");
      lines.push(`    <polyline points="${lx0.toFixed(1)},${ly0.toFixed(1)} ${lx1.toFixed(1)},${ly1.toFixed(1)} ${lx2.toFixed(1)},${ly1.toFixed(1)}" stroke="#fbbf24" stroke-width="1"/>`);
      lines.push(`    <text x="${tx.toFixed(1)}" y="${(ly1 + 3.5).toFixed(1)}" text-anchor="${anchor}" fill="#fbbf24" font-size="10.5" font-weight="700">${escXml(label)}</text>`);
    }
  }
  lines.push(`  </g>`);

  // Outer Width (Horizontal) Dimension Line + Extension Lines + Arrows
  const xL = cx - sc * spanU * 0.5;
  const xR = cx + sc * spanU * 0.5;
  const yTop = cy - sc * spanV * 0.5;
  const yBot = cy + sc * spanV * 0.5;
  const dimY = Math.min(by + bh - 22, yBot + 28);
  const dimX = Math.min(bx + bw - 34, xR + 30);

  lines.push(`  <g stroke="#38bdf8" stroke-width="1" fill="none">`);
  // Horizontal extension lines
  lines.push(`    <line x1="${xL.toFixed(1)}" y1="${(yBot + 4).toFixed(1)}" x2="${xL.toFixed(1)}" y2="${(dimY + 6).toFixed(1)}" stroke-opacity="0.7"/>`);
  lines.push(`    <line x1="${xR.toFixed(1)}" y1="${(yBot + 4).toFixed(1)}" x2="${xR.toFixed(1)}" y2="${(dimY + 6).toFixed(1)}" stroke-opacity="0.7"/>`);
  // Horizontal dimension arrow line
  lines.push(`    <line x1="${xL.toFixed(1)}" y1="${dimY.toFixed(1)}" x2="${xR.toFixed(1)}" y2="${dimY.toFixed(1)}" marker-start="url(#dim-arrow-start)" marker-end="url(#dim-arrow-end)"/>`);

  // Vertical extension lines
  lines.push(`    <line x1="${(xR + 4).toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${(dimX + 6).toFixed(1)}" y2="${yTop.toFixed(1)}" stroke-opacity="0.7"/>`);
  lines.push(`    <line x1="${(xR + 4).toFixed(1)}" y1="${yBot.toFixed(1)}" x2="${(dimX + 6).toFixed(1)}" y2="${yBot.toFixed(1)}" stroke-opacity="0.7"/>`);
  // Vertical dimension arrow line
  lines.push(`    <line x1="${dimX.toFixed(1)}" y1="${yTop.toFixed(1)}" x2="${dimX.toFixed(1)}" y2="${yBot.toFixed(1)}" marker-start="url(#dim-arrow-start)" marker-end="url(#dim-arrow-end)"/>`);
  lines.push(`  </g>`);

  const hLabel = fmtDim(spanU, unitScale, unitStr);
  const vLabel = fmtDim(spanV, unitScale, unitStr);
  lines.push(`  <rect x="${(cx - 46).toFixed(1)}" y="${(dimY - 8).toFixed(1)}" width="92" height="16" rx="2" fill="#0f1a30"/>`);
  lines.push(`  <text x="${cx.toFixed(1)}" y="${(dimY + 4).toFixed(1)}" text-anchor="middle" fill="#7dd3fc" font-size="11" font-weight="700">${escXml(hLabel)}</text>`);
  lines.push(`  <g transform="translate(${(dimX + 14).toFixed(1)}, ${cy.toFixed(1)}) rotate(-90)">`);
  lines.push(`    <rect x="-46" y="-8" width="92" height="16" rx="2" fill="#0f1a30"/>`);
  lines.push(`    <text x="0" y="4" text-anchor="middle" fill="#7dd3fc" font-size="11" font-weight="700">${escXml(vLabel)}</text>`);
  lines.push(`  </g>`);
}

function renderIsometricPanel(lines, prog, materials, report, vs, box, highlightPart) {
  const [bx, by, bw, bh] = box;
  const v = prog.tables.Vertices;
  const t = prog.tables.Triangles;
  const vc = prog.tables.KernelState.vert_count[0] >>> 0;
  const tc = prog.tables.KernelState.tri_count[0] >>> 0;

  const d = norm3(vs.dir);
  const r = norm3(cross3(vs.up, d));
  const u = norm3(cross3(d, r));

  let minU = Infinity,
    maxU = -Infinity,
    minV = Infinity,
    maxV = -Infinity;
  for (let i = 0; i < vc; i++) {
    const p = [v.px[i], v.py[i], v.pz[i]];
    const pu = dot3(p, r);
    const pv = dot3(p, u);
    if (pu < minU) minU = pu;
    if (pu > maxU) maxU = pu;
    if (pv < minV) minV = pv;
    if (pv > maxV) maxV = pv;
  }
  const spanU = Math.max(1e-5, maxU - minU);
  const spanV = Math.max(1e-5, maxV - minV);
  const headerH = 28;
  const sc = 0.82 * Math.min((bw - 40) / spanU, (bh - headerH - 28) / spanV);
  const cx = bx + bw * 0.5;
  const cy = by + headerH + (bh - headerH) * 0.5;
  const midU = 0.5 * (minU + maxU);
  const midV = 0.5 * (minV + maxV);

  const keyDir = norm3([0.55, -0.45, 0.7]);
  const fillDir = norm3([-0.6, 0.5, 0.35]);

  const polys = [];
  for (let ti = 0; ti < tc; ti++) {
    const a = t.v0[ti];
    const b = t.v1[ti];
    const c = t.v2[ti];
    const pa = [v.px[a], v.py[a], v.pz[a]];
    const pb = [v.px[b], v.py[b], v.pz[b]];
    const pc = [v.px[c], v.py[c], v.pz[c]];
    const n = norm3(
      cross3(
        [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]],
        [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]],
      ),
    );
    if (dot3(n, d) < -0.02) continue;

    const x0 = cx + sc * (dot3(pa, r) - midU);
    const y0 = cy - sc * (dot3(pa, u) - midV);
    const x1 = cx + sc * (dot3(pb, r) - midU);
    const y1 = cy - sc * (dot3(pb, u) - midV);
    const x2 = cx + sc * (dot3(pc, r) - midU);
    const y2 = cy - sc * (dot3(pc, u) - midV);
    const depth = (dot3(pa, d) + dot3(pb, d) + dot3(pc, d)) / 3;

    const partId = t.part_id[ti] >>> 0;
    let rgb;
    if (partId === highlightPart) {
      rgb = [239, 68, 68];
    } else {
      const mat = materials[(t.mat_id[ti] >>> 0) % materials.length];
      rgb = mat.rgb;
    }
    const diff1 = Math.max(0, dot3(n, keyDir));
    const diff2 = Math.max(0, dot3(n, fillDir)) * 0.35;
    const shade = 0.32 + 0.58 * diff1 + diff2;
    const cr = Math.min(255, Math.round(rgb[0] * shade));
    const cg = Math.min(255, Math.round(rgb[1] * shade));
    const cb = Math.min(255, Math.round(rgb[2] * shade));
    polys.push({
      depth,
      pts: `${x0.toFixed(1)},${y0.toFixed(1)} ${x1.toFixed(1)},${y1.toFixed(1)} ${x2.toFixed(1)},${y2.toFixed(1)}`,
      fill: `rgb(${cr},${cg},${cb})`,
    });
  }
  polys.sort((a, b) => a.depth - b.depth);

  const clipId = `clip_iso_${bx}_${by}`;
  lines.push(`  <defs><clipPath id="${clipId}"><rect x="${bx + 1}" y="${by + headerH}" width="${bw - 2}" height="${bh - headerH - 1}"/></clipPath></defs>`);
  lines.push(`  <rect x="${bx}" y="${by}" width="${bw}" height="${bh}" fill="url(#bp-grid)" stroke="#334155" stroke-width="1.2"/>`);
  lines.push(`  <rect x="${bx}" y="${by}" width="${bw}" height="${headerH}" fill="#17253f" stroke="#334155" stroke-width="1"/>`);
  lines.push(`  <text x="${bx + 12}" y="${by + 19}" fill="#e2e8f0" font-size="12" font-weight="700" letter-spacing="0.6">${escXml(vs.title)}</text>`);
  lines.push(`  <text x="${bx + bw - 12}" y="${by + 19}" text-anchor="end" fill="#64748b" font-size="10">SHADED ORTHO</text>`);

  lines.push(`  <g clip-path="url(#${clipId})">`);
  for (const p of polys) {
    lines.push(`    <polygon points="${p.pts}" fill="${p.fill}" stroke="${p.fill}" stroke-width="0.35" stroke-linejoin="round"/>`);
  }
  lines.push(`  </g>`);
}

export function renderEngineeringBlueprintSvg(prog, report, sceneCfg, materials) {
  const unitScale = sceneCfg.unitScale;
  const unitStr = sceneCfg.unit;
  const edges = extractMeshEdges(prog);
  const views = getBlueprintViews(report.model, sceneCfg);
  const highlightPart =
    !report.export_allowed && report.error_receipts.length > 0
      ? report.error_receipts[0].part_a_index
      : -1;

  const L = report.aabb.size[0];
  const W = report.aabb.size[1];
  const H = report.aabb.size[2];
  const passColor = report.export_allowed ? "#10b981" : "#ef4444";
  const statusText = report.export_allowed ? "3/3 GATES PASS — EXPORT ALLOWED" : "GATE FAILED — EXPORT BLOCKED";

  const lines = [];
  lines.push(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 1100" width="1600" height="1100" font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace">`);
  lines.push(`  <defs>`);
  lines.push(`    <pattern id="bp-minor" width="20" height="20" patternUnits="userSpaceOnUse">`);
  lines.push(`      <path d="M 20 0 L 0 0 0 20" fill="none" stroke="#16233d" stroke-width="0.6"/>`);
  lines.push(`    </pattern>`);
  lines.push(`    <pattern id="bp-grid" width="100" height="100" patternUnits="userSpaceOnUse">`);
  lines.push(`      <rect width="100" height="100" fill="#0f1a30"/>`);
  lines.push(`      <rect width="100" height="100" fill="url(#bp-minor)"/>`);
  lines.push(`      <path d="M 100 0 L 0 0 0 100" fill="none" stroke="#1e3054" stroke-width="1"/>`);
  lines.push(`    </pattern>`);
  lines.push(`    <marker id="dim-arrow-end" viewBox="0 0 10 6" refX="10" refY="3" markerWidth="8" markerHeight="6" orient="auto">`);
  lines.push(`      <path d="M 0 0 L 10 3 L 0 6 z" fill="#38bdf8"/>`);
  lines.push(`    </marker>`);
  lines.push(`    <marker id="dim-arrow-start" viewBox="0 0 10 6" refX="0" refY="3" markerWidth="8" markerHeight="6" orient="auto">`);
  lines.push(`      <path d="M 10 0 L 0 3 L 10 6 z" fill="#38bdf8"/>`);
  lines.push(`    </marker>`);
  lines.push(`  </defs>`);

  // Sheet background & outer frame
  lines.push(`  <rect width="1600" height="1100" fill="#0b1324"/>`);
  lines.push(`  <rect x="14" y="14" width="1572" height="1072" fill="none" stroke="#334155" stroke-width="1.6"/>`);

  // Header strip
  lines.push(`  <rect x="14" y="14" width="1572" height="44" fill="#111d36" stroke="#334155" stroke-width="1.2"/>`);
  lines.push(`  <text x="30" y="41" fill="#f8fafc" font-size="16" font-weight="700" letter-spacing="1">HULL-3D ENGINEERING BLUEPRINT — ${escXml(report.model.toUpperCase())}</text>`);
  lines.push(`  <rect x="1250" y="22" width="322" height="28" rx="4" fill="${passColor}"/>`);
  lines.push(`  <text x="1411" y="40" text-anchor="middle" fill="#ffffff" font-size="12" font-weight="700">${escXml(statusText)}</text>`);

  // 4 Panels: 1=Front, 2=Top, 3=Side, 4=Isometric Shaded
  const panelBoxes = [
    [28, 68, 764, 456], // 01 Front Elevation
    [808, 68, 764, 456], // 02 Top Plan (+Z)
    [28, 540, 764, 456], // 03 Side Elevation
    [808, 540, 764, 332], // 04 Isometric Shaded
  ];

  for (let i = 0; i < 4; i++) {
    const vs = views[i];
    if (vs.mode === "iso") {
      renderIsometricPanel(lines, prog, materials, report, vs, panelBoxes[i], highlightPart);
    } else {
      renderOrthoPanel(lines, prog, edges, report, vs, panelBoxes[i], unitScale, unitStr, highlightPart);
    }
  }

  // Bottom-Left Part Manifest & Envelope Notes
  const partNames = report.part_list.map((p) => p.name).join(", ");
  lines.push(`  <rect x="28" y="1008" width="764" height="66" fill="#0f1a30" stroke="#334155" stroke-width="1.2"/>`);
  lines.push(`  <text x="42" y="1031" fill="#94a3b8" font-size="11" font-weight="700">ENVELOPE: L ${escXml(fmtDim(L, unitScale, unitStr))} × W ${escXml(fmtDim(W, unitScale, unitStr))} × H ${escXml(fmtDim(H, unitScale, unitStr))}   |   UNITS: ${escXml(unitStr)}   |   KERNEL: pure-hull-wasm32</text>`);
  lines.push(`  <text x="42" y="1055" fill="#cbd5e1" font-size="10.5">PARTS (${report.parts}): ${escXml(partNames.length > 94 ? partNames.slice(0, 91) + "..." : partNames)}</text>`);

  // Bottom-Right Engineering Title Block (x=808, y=884, w=764, h=190)
  const tx = 808;
  const ty = 884;
  const tw = 764;
  const th = 190;
  lines.push(`  <rect x="${tx}" y="${ty}" width="${tw}" height="${th}" fill="#0f1a30" stroke="#475569" stroke-width="1.5"/>`);
  lines.push(`  <rect x="${tx}" y="${ty}" width="${tw}" height="32" fill="#17253f" stroke="#475569" stroke-width="1"/>`);
  lines.push(`  <text x="${tx + 14}" y="${ty + 21}" fill="#f8fafc" font-size="13" font-weight="700" letter-spacing="0.8">TITLE BLOCK — ${escXml(report.model)}</text>`);
  lines.push(`  <text x="${tx + tw - 14}" y="${ty + 21}" text-anchor="end" fill="#94a3b8" font-size="11">UNIT: ${escXml(unitStr)}  |  EVAL: ${report.eval_ms.toFixed(2)} ms</text>`);

  // Grid dividers inside title block
  lines.push(`  <line x1="${tx}" y1="${ty + 84}" x2="${tx + tw}" y2="${ty + 84}" stroke="#334155" stroke-width="1"/>`);
  lines.push(`  <line x1="${tx}" y1="${ty + 138}" x2="${tx + tw}" y2="${ty + 138}" stroke="#334155" stroke-width="1"/>`);
  lines.push(`  <line x1="${tx + 190}" y1="${ty + 32}" x2="${tx + 190}" y2="${ty + 138}" stroke="#334155" stroke-width="1"/>`);
  lines.push(`  <line x1="${tx + 382}" y1="${ty + 32}" x2="${tx + 382}" y2="${ty + 138}" stroke="#334155" stroke-width="1"/>`);
  lines.push(`  <line x1="${tx + 574}" y1="${ty + 32}" x2="${tx + 574}" y2="${ty + 138}" stroke="#334155" stroke-width="1"/>`);

  // Row 1 metrics
  lines.push(`  <text x="${tx + 12}" y="${ty + 50}" fill="#64748b" font-size="9.5" font-weight="700">PARTS / MATES</text>`);
  lines.push(`  <text x="${tx + 12}" y="${ty + 71}" fill="#f1f5f9" font-size="14" font-weight="700">${report.parts} parts / ${report.mates} mates</text>`);

  lines.push(`  <text x="${tx + 202}" y="${ty + 50}" fill="#64748b" font-size="9.5" font-weight="700">VERTICES / TRIANGLES</text>`);
  lines.push(`  <text x="${tx + 202}" y="${ty + 71}" fill="#f1f5f9" font-size="14" font-weight="700">${report.vertices} / ${report.triangles}</text>`);

  lines.push(`  <text x="${tx + 394}" y="${ty + 50}" fill="#64748b" font-size="9.5" font-weight="700">TOTAL VOLUME</text>`);
  const volDisplay =
    unitStr === "mm"
      ? `${(report.volume * 1e6).toFixed(2)} cm^3`
      : `${report.volume.toFixed(4)} m^3`;
  lines.push(`  <text x="${tx + 394}" y="${ty + 71}" fill="#f1f5f9" font-size="14" font-weight="700">${escXml(volDisplay)}</text>`);

  lines.push(`  <text x="${tx + 586}" y="${ty + 50}" fill="#64748b" font-size="9.5" font-weight="700">EULER CHI (V-E+F)</text>`);
  lines.push(`  <text x="${tx + 586}" y="${ty + 71}" fill="#f1f5f9" font-size="14" font-weight="700">chi = ${report.euler_characteristic}</text>`);

  // Row 2: 3 Fail-Closed Gates + Topology
  const g1 = report.gate_status.GATE_MANIFOLD;
  const g2 = report.gate_status.GATE_MATE_CLEARANCE;
  const g3 = report.gate_status.GATE_CONNECTIVITY;
  const gCol = (s) => (s === "PASS" ? "#34d399" : "#f87171");

  lines.push(`  <text x="${tx + 12}" y="${ty + 102}" fill="#64748b" font-size="9.5" font-weight="700">GATE_MANIFOLD</text>`);
  lines.push(`  <text x="${tx + 12}" y="${ty + 124}" fill="${gCol(g1)}" font-size="13.5" font-weight="700">${g1} (open=${report.open_edges})</text>`);

  lines.push(`  <text x="${tx + 202}" y="${ty + 102}" fill="#64748b" font-size="9.5" font-weight="700">GATE_MATE_CLEARANCE</text>`);
  lines.push(`  <text x="${tx + 202}" y="${ty + 124}" fill="${gCol(g2)}" font-size="13.5" font-weight="700">${g2} (pen=${report.max_penetration.toFixed(4)})</text>`);

  lines.push(`  <text x="${tx + 394}" y="${ty + 102}" fill="#64748b" font-size="9.5" font-weight="700">GATE_CONNECTIVITY</text>`);
  lines.push(`  <text x="${tx + 394}" y="${ty + 124}" fill="${gCol(g3)}" font-size="13.5" font-weight="700">${g3} (comp=${report.connected_components})</text>`);

  lines.push(`  <text x="${tx + 586}" y="${ty + 102}" fill="#64748b" font-size="9.5" font-weight="700">EXPORT POLICY</text>`);
  lines.push(`  <text x="${tx + 586}" y="${ty + 124}" fill="${passColor}" font-size="13.5" font-weight="700">${report.export_allowed ? "ALLOWED" : "BLOCKED"}</text>`);

  // Row 3: Deterministic Mesh Digests
  lines.push(`  <text x="${tx + 12}" y="${ty + 157}" fill="#64748b" font-size="9.5" font-weight="700">DETERMINISTIC MESH DIGEST (CROSS-INSTANCE BIT-EXACT)</text>`);
  lines.push(`  <text x="${tx + 12}" y="${ty + 177}" fill="#7dd3fc" font-size="12" font-weight="700">SHA-256: ${escXml(report.sha256_mesh.slice(0, 24))}...   |   FNV-1a: ${escXml(report.fnv64_mesh)}</text>`);

  lines.push(`</svg>\n`);
  return lines.join("\n");
}
