// Companion data hydrator for Hull pure `.hull` WebGPU charts gallery.
// Zero hardcoded hex colors: derives every mark tint live from ChartTheme CSS variables.

function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function hexToLinearRgba(hex, alpha = 1) {
  const s = (hex || '').trim().replace('#', '');
  if (s.length !== 6) return [0.2, 0.4, 0.8, alpha];
  const r = parseInt(s.slice(0, 2), 16) / 255;
  const g = parseInt(s.slice(2, 4), 16) / 255;
  const b = parseInt(s.slice(4, 6), 16) / 255;
  return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b), alpha];
}

function mixRgba(a, b, t) {
  const k = Math.max(0, Math.min(1, t));
  return [
    a[0] + (b[0] - a[0]) * k,
    a[1] + (b[1] - a[1]) * k,
    a[2] + (b[2] - a[2]) * k,
    a[3] + (b[3] - a[3]) * k,
  ];
}

function readPalette() {
  const cs = getComputedStyle(document.documentElement);
  const v = (name, alpha = 1) => hexToLinearRgba(cs.getPropertyValue(name), alpha);
  return {
    fg: v('--fg', 1),
    muted: v('--muted-fg', 0.85),
    border: v('--border', 0.7),
    grid: v('--border', 0.55),
    surface: v('--surface', 1),
    surfaceAlt: v('--surface-alt', 1),
    primary: v('--primary', 1),
    accent: v('--accent', 1),
    bull: v('--bull', 1),
    bear: v('--bear', 1),
    heatLo: v('--heat-lo', 1),
    heatHi: v('--heat-hi', 1),
    series: [
      v('--series-1', 1),
      v('--series-2', 1),
      v('--series-3', 1),
      v('--series-4', 1),
      v('--series-5', 1),
    ],
    seriesSoft: [
      v('--series-1', 0.72),
      v('--series-2', 0.72),
      v('--series-3', 0.72),
      v('--series-4', 0.72),
      v('--series-5', 0.72),
    ],
  };
}

function makePrng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function generateWaveform(offset, count) {
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = (offset + i) * 0.0085;
    out[i] =
      52 +
      Math.sin(t) * 20 +
      Math.sin(t * 2.7 + 0.6) * 9.5 +
      Math.cos(t * 7.3) * 4.5 +
      Math.sin(t * 19.1) * 2.2;
  }
  return out;
}

function makeGridSegments(w, h, pad, rows, cols, color) {
  const segs = [];
  const x0 = pad;
  const x1 = Math.max(pad + 1, w - pad);
  const y0 = pad;
  const y1 = Math.max(pad + 1, h - pad);
  for (let r = 0; r <= rows; r++) {
    const y = y0 + ((y1 - y0) * r) / Math.max(1, rows);
    segs.push({ x0, y0: y, x1, y1: y, color, width: 1 });
  }
  for (let c = 0; c <= cols; c++) {
    const x = x0 + ((x1 - x0) * c) / Math.max(1, cols);
    segs.push({ x0: x, y0, x1: x, y1, color, width: 1 });
  }
  return segs;
}

function canvasDims(api) {
  const st = api.getStats();
  return { w: Math.max(120, st.width || api.scene.w || 540), h: Math.max(48, st.height || api.scene.h || 240) };
}

function buildMultiAreaOverlay(w, h, pal, phase) {
  const pad = 16;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const segs = makeGridSegments(w, h, pad, 4, 0, pal.grid);
  const steps = 64;
  for (let sIdx = 1; sIdx <= 2; sIdx++) {
    const col = pal.series[sIdx];
    let px = 0;
    let py = 0;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const x = pad + u * pw;
      const wave =
        sIdx === 1
          ? 0.42 + Math.sin(u * 9.2 + phase * 0.04) * 0.18 + Math.cos(u * 4.1) * 0.08
          : 0.64 + Math.cos(u * 7.5 - phase * 0.03) * 0.14 + Math.sin(u * 13.0) * 0.05;
      const y = pad + (1 - Math.max(0.05, Math.min(0.95, wave))) * ph;
      if (i > 0) segs.push({ x0: px, y0: py, x1: x, y1: y, color: col, width: 2 });
      px = x;
      py = y;
    }
  }
  return segs;
}

function buildBarChart(w, h, pal, phase) {
  const pad = 18;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const vals = [0.58, 0.72, 0.64, 0.85, 0.91, 0.77, 0.83, 0.95, 0.69, 0.74, 0.88, 0.93];
  const n = vals.length;
  const gap = 8;
  const bw = Math.max(8, (pw - gap * (n - 1)) / n);
  const rects = [];
  for (let i = 0; i < n; i++) {
    const v = Math.max(0.15, Math.min(0.98, vals[i] + Math.sin(phase * 0.05 + i * 0.5) * 0.03));
    const bh = v * ph;
    rects.push({
      x: pad + i * (bw + gap),
      y: pad + ph - bh,
      w: bw,
      h: bh,
      r: [5, 5, 1, 1],
      fill: i === 7 ? pal.accent : pal.series[0],
    });
  }
  return { segs: makeGridSegments(w, h, pad, 4, 0, pal.grid), rects };
}

function buildStackedBar(w, h, pal, phase) {
  const pad = 18;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const n = 10;
  const gap = 10;
  const bw = Math.max(10, (pw - gap * (n - 1)) / n);
  const baseA = [0.28, 0.34, 0.25, 0.41, 0.36, 0.29, 0.38, 0.44, 0.31, 0.35];
  const baseB = [0.24, 0.22, 0.31, 0.25, 0.27, 0.28, 0.21, 0.24, 0.29, 0.26];
  const baseC = [0.18, 0.21, 0.19, 0.16, 0.22, 0.17, 0.23, 0.18, 0.20, 0.21];
  const rects = [];
  for (let i = 0; i < n; i++) {
    const x = pad + i * (bw + gap);
    const pulse = Math.sin(phase * 0.04 + i * 0.7) * 0.02;
    const layers = [
      { v: baseA[i] + pulse, fill: pal.series[0] },
      { v: baseB[i], fill: pal.series[1] },
      { v: baseC[i] - pulse * 0.5, fill: pal.series[2] },
    ];
    let yCur = pad + ph;
    for (let li = 0; li < layers.length; li++) {
      const lh = Math.max(4, layers[li].v * ph);
      yCur -= lh;
      rects.push({
        x,
        y: yCur,
        w: bw,
        h: Math.max(2, lh - 1.5),
        r: li === layers.length - 1 ? [4, 4, 0, 0] : [0, 0, 0, 0],
        fill: layers[li].fill,
      });
    }
  }
  return { segs: makeGridSegments(w, h, pad, 4, 0, pal.grid), rects };
}

function buildHorizontalBar(w, h, pal, phase) {
  const pad = 18;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const vals = [0.94, 0.83, 0.76, 0.68, 0.57, 0.49, 0.38, 0.29];
  const n = vals.length;
  const gap = 7;
  const bh = Math.max(8, (ph - gap * (n - 1)) / n);
  const rects = [];
  for (let i = 0; i < n; i++) {
    const y = pad + i * (bh + gap);
    const v = Math.max(0.1, Math.min(0.98, vals[i] + Math.cos(phase * 0.05 + i) * 0.015));
    rects.push({ x: pad, y, w: pw, h: bh, r: 4, fill: pal.border });
    rects.push({
      x: pad,
      y,
      w: pw * v,
      h: bh,
      r: 4,
      fill: pal.series[i % 4],
    });
  }
  return { segs: makeGridSegments(w, h, pad, 0, 4, pal.grid), rects };
}

function buildScatter(w, h, pal) {
  const pad = 18;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const rng = makePrng(4201);
  const centers = [
    [0.24, 0.34],
    [0.54, 0.58],
    [0.78, 0.30],
  ];
  const circles = [];
  for (let i = 0; i < 320; i++) {
    const c = i % 3;
    const gx = (rng() + rng() + rng() - 1.5) * 0.16;
    const gy = (rng() + rng() + rng() - 1.5) * 0.18;
    const ux = Math.max(0.03, Math.min(0.97, centers[c][0] + gx));
    const uy = Math.max(0.04, Math.min(0.96, centers[c][1] + gy));
    circles.push({
      x: pad + ux * pw,
      y: pad + (1 - uy) * ph,
      r: 3.2 + rng() * 1.4,
      fill: pal.seriesSoft[c],
      stroke: pal.surface,
      strokeW: 0.75,
    });
  }
  return { segs: makeGridSegments(w, h, pad, 4, 4, pal.grid), circles };
}

function buildBubbles(w, h, pal, phase) {
  const pad = 22;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const rng = makePrng(9917);
  const circles = [];
  for (let i = 0; i < 36; i++) {
    const g = i % 5;
    const ux = 0.08 + rng() * 0.84;
    const uy = 0.10 + rng() * 0.80;
    const baseR = 6 + rng() * 16;
    const r = baseR + Math.sin(phase * 0.05 + i) * 0.8;
    circles.push({
      x: pad + ux * pw,
      y: pad + (1 - uy) * ph,
      r,
      fill: pal.seriesSoft[g],
      stroke: pal.series[g],
      strokeW: 1.5,
    });
  }
  return { segs: makeGridSegments(w, h, pad, 4, 4, pal.grid), circles };
}

function buildCandlesticks(w, h, pal, phase) {
  const pad = 18;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const rng = makePrng(7331);
  const n = 48;
  const ohlc = [];
  let price = 142;
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < n; i++) {
    const open = price;
    const drift = (rng() - 0.485) * 6.4 + Math.sin((i + phase * 0.12) * 0.25) * 1.1;
    const close = open + drift;
    const high = Math.max(open, close) + rng() * 3.8;
    const low = Math.min(open, close) - rng() * 3.8;
    price = close;
    lo = Math.min(lo, low);
    hi = Math.max(hi, high);
    ohlc.push({ open, high, low, close });
  }
  const span = Math.max(1e-3, hi - lo);
  const toY = (v) => pad + (1 - (v - lo) / span) * ph;
  const step = pw / n;
  const bw = Math.max(3, step * 0.64);
  const segs = makeGridSegments(w, h, pad, 4, 0, pal.grid);
  const rects = [];
  for (let i = 0; i < n; i++) {
    const c = ohlc[i];
    const cx = pad + (i + 0.5) * step;
    const bull = c.close >= c.open;
    const col = bull ? pal.bull : pal.bear;
    segs.push({ x0: cx, y0: toY(c.high), x1: cx, y1: toY(c.low), color: col, width: 1.4 });
    const yTop = toY(Math.max(c.open, c.close));
    const yBot = toY(Math.min(c.open, c.close));
    rects.push({
      x: cx - bw * 0.5,
      y: yTop,
      w: bw,
      h: Math.max(2, yBot - yTop),
      r: 1.5,
      fill: col,
    });
  }
  return { segs, rects };
}

function buildHeatmap(w, h, pal, phase) {
  const pad = 14;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const cols = 24;
  const rows = 12;
  const gap = 2;
  const cw = Math.max(4, (pw - gap * (cols - 1)) / cols);
  const ch = Math.max(4, (ph - gap * (rows - 1)) / rows);
  const rects = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const peak1 = Math.exp(-((c - 9) * (c - 9) / 22 + (r - 4) * (r - 4) / 10));
      const peak2 = Math.exp(-((c - 18) * (c - 18) / 16 + (r - 8) * (r - 8) / 8));
      const wave = 0.08 * Math.sin(c * 0.45 + r * 0.35 + phase * 0.05);
      const t = Math.max(0, Math.min(1, peak1 * 0.92 + peak2 * 0.78 + 0.12 + wave));
      const fill = t < 0.5 ? mixRgba(pal.heatLo, pal.series[2], t * 2) : mixRgba(pal.series[2], pal.heatHi, (t - 0.5) * 2);
      rects.push({
        x: pad + c * (cw + gap),
        y: pad + r * (ch + gap),
        w: cw,
        h: ch,
        r: 2.5,
        fill,
      });
    }
  }
  return rects;
}

function buildDonut(w, h, pal, phase) {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const rOut = Math.min(w, h) * 0.41;
  const rIn = rOut * 0.58;
  const weights = [0.36, 0.24, 0.18, 0.14, 0.08];
  const arcs = [];
  let a0 = -Math.PI * 0.5 + Math.sin(phase * 0.02) * 0.06;
  for (let i = 0; i < weights.length; i++) {
    const a1 = a0 + weights[i] * Math.PI * 2;
    arcs.push({ cx, cy, rIn, rOut, a0, a1, padAngle: 0.025, fill: pal.series[i] });
    a0 = a1;
  }
  return arcs;
}

function buildGauge(w, h, pal, phase) {
  const cx = w * 0.5;
  const cy = h * 0.58;
  const rOut = Math.min(w, h) * 0.44;
  const rIn = rOut * 0.72;
  const startA = Math.PI * 0.75;
  const sweep = Math.PI * 1.5;
  const ratio = 0.74 + Math.sin(phase * 0.06) * 0.11;
  const valA = startA + sweep * ratio;
  const arcs = [
    { cx, cy, rIn, rOut, a0: startA, a1: startA + sweep, padAngle: 0, fill: pal.border },
    { cx, cy, rIn, rOut, a0: startA, a1: valA, padAngle: 0, fill: pal.series[1] },
  ];
  const segs = [];
  for (let i = 0; i <= 12; i++) {
    const a = startA + (sweep * i) / 12;
    const r0 = rOut + 4;
    const r1 = rOut + (i % 3 === 0 ? 11 : 7);
    segs.push({
      x0: cx + Math.cos(a) * r0,
      y0: cy + Math.sin(a) * r0,
      x1: cx + Math.cos(a) * r1,
      y1: cy + Math.sin(a) * r1,
      color: pal.muted,
      width: i % 3 === 0 ? 2 : 1,
    });
  }
  const needleLen = rIn - 6;
  segs.push({
    x0: cx,
    y0: cy,
    x1: cx + Math.cos(valA) * needleLen,
    y1: cy + Math.sin(valA) * needleLen,
    color: pal.fg,
    width: 3,
  });
  const circles = [
    { x: cx, y: cy, r: 7, fill: pal.accent, stroke: pal.surface, strokeW: 2 },
    { x: cx + Math.cos(valA) * (rIn + rOut) * 0.5, y: cy + Math.sin(valA) * (rIn + rOut) * 0.5, r: 4, fill: pal.surface, stroke: pal.series[1], strokeW: 2 },
  ];
  return { arcs, segs, circles };
}

function buildTreemap(w, h, pal) {
  const pad = 16;
  const gap = 4;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const leftW = pw * 0.56 - gap * 0.5;
  const rightW = pw - leftW - gap;
  const topH = ph * 0.54 - gap * 0.5;
  const botH = ph - topH - gap;
  const subW = (rightW - gap) * 0.5;
  return [
    { x: pad, y: pad, w: leftW, h: topH, r: 6, fill: pal.series[0] },
    { x: pad, y: pad + topH + gap, w: leftW * 0.62 - gap * 0.5, h: botH, r: 6, fill: pal.series[1] },
    { x: pad + leftW * 0.62 + gap * 0.5, y: pad + topH + gap, w: leftW * 0.38 - gap * 0.5, h: botH, r: 6, fill: pal.series[2] },
    { x: pad + leftW + gap, y: pad, w: rightW, h: topH * 0.62, r: 6, fill: pal.series[3] },
    { x: pad + leftW + gap, y: pad + topH * 0.62 + gap, w: subW, h: ph - topH * 0.62 - gap, r: 6, fill: pal.series[4] },
    { x: pad + leftW + gap + subW + gap, y: pad + topH * 0.62 + gap, w: subW, h: ph - topH * 0.62 - gap, r: 6, fill: pal.seriesSoft[0] },
  ];
}

function buildFunnel(w, h, pal) {
  const pad = 16;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const stages = [1.0, 0.72, 0.51, 0.34, 0.21];
  const gap = 8;
  const rowH = Math.max(8, (ph - gap * (stages.length - 1)) / stages.length);
  const rects = [];
  const segs = [];
  for (let i = 0; i < stages.length; i++) {
    const bw = Math.max(18, pw * stages[i]);
    const x = pad + (pw - bw) * 0.5;
    const y = pad + i * (rowH + gap);
    rects.push({ x, y, w: bw, h: rowH, r: 6, fill: pal.series[i % pal.series.length] });
    if (i > 0) {
      const prevBw = Math.max(18, pw * stages[i - 1]);
      const prevX = pad + (pw - prevBw) * 0.5;
      const prevY = pad + (i - 1) * (rowH + gap) + rowH;
      segs.push({ x0: prevX, y0: prevY, x1: x, y1: y, color: pal.border, width: 1.5 });
      segs.push({ x0: prevX + prevBw, y0: prevY, x1: x + bw, y1: y, color: pal.bear, width: 1.5 });
    }
  }
  return { rects, segs };
}

function buildWaterfall(w, h, pal) {
  const pad = 16;
  const pw = Math.max(1, w - pad * 2);
  const ph = Math.max(1, h - pad * 2);
  const deltas = [42, 18, -12, 24, -16, 14, 70];
  const n = deltas.length;
  const gap = 8;
  const bw = Math.max(10, (pw - gap * (n - 1)) / n);
  const maxVal = 96;
  const toY = (v) => pad + ph - (v / maxVal) * ph;
  const rects = [];
  const segs = makeGridSegments(w, h, pad, 4, 0, pal.grid);
  let acc = 0;
  for (let i = 0; i < n; i++) {
    const isTotal = i === n - 1;
    const d = deltas[i];
    const start = isTotal ? 0 : acc;
    const end = isTotal ? d : acc + d;
    const yTop = toY(Math.max(start, end));
    const yBot = toY(Math.min(start, end));
    const x = pad + i * (bw + gap);
    const fill = isTotal ? pal.primary : d >= 0 ? pal.bull : pal.bear;
    rects.push({ x, y: yTop, w: bw, h: Math.max(3, yBot - yTop), r: 4, fill });
    if (!isTotal && i + 1 < n) {
      const cy = toY(end);
      segs.push({ x0: x + bw, y0: cy, x1: x + bw + gap, y1: cy, color: pal.muted, width: 1.5 });
    }
    if (!isTotal) acc = end;
  }
  return { rects, segs };
}

function buildRadar(w, h, pal, phase) {
  const cx = w * 0.5;
  const cy = h * 0.5;
  const rMax = Math.min(w, h) * 0.4;
  const axes = 6;
  const baseVals = [0.84, 0.68, 0.91, 0.62, 0.78, 0.73];
  const segs = [];
  const circles = [];
  const series = new Float32Array(axes + 1);
  for (let ring = 1; ring <= 3; ring++) {
    const rr = (rMax * ring) / 3;
    for (let i = 0; i < axes; i++) {
      const a0 = -Math.PI * 0.5 + (Math.PI * 2 * i) / axes;
      const a1 = -Math.PI * 0.5 + (Math.PI * 2 * ((i + 1) % axes)) / axes;
      segs.push({
        x0: cx + Math.cos(a0) * rr,
        y0: cy + Math.sin(a0) * rr,
        x1: cx + Math.cos(a1) * rr,
        y1: cy + Math.sin(a1) * rr,
        color: pal.grid,
        width: 1,
      });
    }
  }
  const pts = [];
  for (let i = 0; i < axes; i++) {
    const a = -Math.PI * 0.5 + (Math.PI * 2 * i) / axes;
    segs.push({
      x0: cx,
      y0: cy,
      x1: cx + Math.cos(a) * rMax,
      y1: cy + Math.sin(a) * rMax,
      color: pal.border,
      width: 1,
    });
    const v = Math.max(0.2, Math.min(1, baseVals[i] + Math.sin(phase * 0.05 + i) * 0.06));
    series[i] = v * 100;
    const vx = cx + Math.cos(a) * rMax * v;
    const vy = cy + Math.sin(a) * rMax * v;
    pts.push({ x: vx, y: vy });
    circles.push({ x: vx, y: vy, r: 4.5, fill: pal.series[0], stroke: pal.surface, strokeW: 1.5 });
  }
  series[axes] = series[0];
  for (let i = 0; i < axes; i++) {
    const p0 = pts[i];
    const p1 = pts[(i + 1) % axes];
    segs.push({ x0: p0.x, y0: p0.y, x1: p1.x, y1: p1.y, color: pal.series[0], width: 2 });
  }
  return { segs, circles, series };
}

function buildSparklineSeries(index, tick) {
  const n = 128;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const u = (i + tick) * 0.09;
    if (index === 0) out[i] = 1.4 - (i / n) * 0.65 + Math.sin(u * 1.4) * 0.14 + Math.cos(u * 3.1) * 0.05;
    else if (index === 1) out[i] = 59.6 + Math.sin(u * 0.8) * 0.45 + Math.cos(u * 2.5) * 0.18;
    else if (index === 2) out[i] = 48 + Math.sin(u * 0.6) * 14 + Math.sin(u * 2.2) * 5;
    else out[i] = 14.5 + Math.cos(u * 0.7) * 0.9 + Math.sin(u * 1.9) * 0.35;
  }
  return out;
}

export function hydrateChartsGallery(mgr, opts = {}) {
  if (!mgr || !mgr.canvases) return null;
  let streaming = opts.autoStream !== false;
  let tick = 0;
  let waveCursor = 65536;
  let rafId = 0;

  const entries = mgr.canvases.map((api) => {
    const el = document.querySelector(`canvas[data-hull-gpu="${api.id}"]`);
    return { api, el, kind: el?.dataset?.chartKind || '' };
  });

  const sparkEntries = entries.filter((e) => e.kind === 'sparkline');

  const hydrateAll = () => {
    const pal = readPalette();
    sparkEntries.forEach((entry, idx) => {
      entry.api.setSeries(buildSparklineSeries(idx, tick));
    });

    for (const { api, kind } of entries) {
      if (kind === 'sparkline') continue;
      const { w, h } = canvasDims(api);
      if (kind === 'waveform') {
        const ring = api.hull;
        if (ring && ring.count === 0) {
          api.setSeries(generateWaveform(0, ring.cap));
        } else {
          api.renderFrame();
        }
      } else if (kind === 'multi_area') {
        const ring = api.hull;
        if (ring && ring.count === 0) api.setSeries(generateWaveform(1200, ring.cap));
        api.setSegments(buildMultiAreaOverlay(w, h, pal, tick));
      } else if (kind === 'bar') {
        const b = buildBarChart(w, h, pal, tick);
        api.setSegments(b.segs);
        api.setRects(b.rects);
      } else if (kind === 'stacked_bar') {
        const b = buildStackedBar(w, h, pal, tick);
        api.setSegments(b.segs);
        api.setRects(b.rects);
      } else if (kind === 'horizontal_bar') {
        const b = buildHorizontalBar(w, h, pal, tick);
        api.setSegments(b.segs);
        api.setRects(b.rects);
      } else if (kind === 'scatter') {
        const s = buildScatter(w, h, pal);
        api.setSegments(s.segs);
        api.setCircles(s.circles);
      } else if (kind === 'bubble') {
        const b = buildBubbles(w, h, pal, tick);
        api.setSegments(b.segs);
        api.setCircles(b.circles);
      } else if (kind === 'candlestick') {
        const c = buildCandlesticks(w, h, pal, tick);
        api.setSegments(c.segs);
        api.setRects(c.rects);
      } else if (kind === 'heatmap') {
        api.setRects(buildHeatmap(w, h, pal, tick));
      } else if (kind === 'donut') {
        api.setArcs(buildDonut(w, h, pal, tick));
      } else if (kind === 'gauge') {
        const g = buildGauge(w, h, pal, tick);
        api.setArcs(g.arcs);
        api.setSegments(g.segs);
        api.setCircles(g.circles);
      } else if (kind === 'treemap') {
        api.setRects(buildTreemap(w, h, pal));
      } else if (kind === 'funnel') {
        const f = buildFunnel(w, h, pal);
        api.setSegments(f.segs);
        api.setRects(f.rects);
      } else if (kind === 'waterfall') {
        const wf = buildWaterfall(w, h, pal);
        api.setSegments(wf.segs);
        api.setRects(wf.rects);
      } else if (kind === 'radar') {
        const r = buildRadar(w, h, pal, tick);
        if (api.setSeries) api.setSeries(r.series);
        api.setSegments(r.segs);
        api.setCircles(r.circles);
      }
    }
  };

  const stepAll = (batchSize = 256) => {
    tick++;
    const pal = readPalette();
    const waveBatch = generateWaveform(waveCursor, batchSize);
    waveCursor += batchSize;

    for (let i = 0; i < sparkEntries.length; i++) {
      const e = sparkEntries[i];
      const u = (128 + tick) * 0.09;
      const v = i === 0 ? 0.8 + Math.sin(u * 1.4) * 0.14 : i === 1 ? 59.8 + Math.sin(u) * 0.35 : i === 2 ? 52 + Math.sin(u * 0.6) * 14 : 14.8 + Math.cos(u * 0.7) * 0.6;
      e.api.pushSample(v);
      e.api.renderFrame();
    }

    for (const { api, kind } of entries) {
      if (kind === 'sparkline') continue;
      const { w, h } = canvasDims(api);
      if (kind === 'waveform') {
        api.pushBatch(waveBatch);
        api.renderFrame();
      } else if (kind === 'multi_area') {
        api.pushBatch(waveBatch.subarray(0, 16));
        api.setSegments(buildMultiAreaOverlay(w, h, pal, tick));
      } else if (kind === 'gauge') {
        const g = buildGauge(w, h, pal, tick);
        api.setArcs(g.arcs);
        api.setSegments(g.segs);
        api.setCircles(g.circles);
      } else if (kind === 'heatmap') {
        api.setRects(buildHeatmap(w, h, pal, tick));
      } else {
        api.renderFrame();
      }
    }
  };

  const loop = () => {
    if (!streaming) return;
    stepAll(256);
    rafId = requestAnimationFrame(loop);
  };

  const setStreaming = (on) => {
    streaming = !!on;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    const btn = document.querySelector('[data-hull-stream-toggle]');
    if (btn) btn.textContent = streaming ? 'Pause Stream' : 'Resume Stream';
    if (streaming && !location.search.includes('bench')) rafId = requestAnimationFrame(loop);
  };

  const toggleBtn = document.querySelector('[data-hull-stream-toggle]');
  toggleBtn?.addEventListener('click', () => setStreaming(!streaming));

  window.addEventListener('hull:theme', () => hydrateAll());
  if (typeof MutationObserver !== 'undefined') {
    new MutationObserver(() => hydrateAll()).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
  }
  window.addEventListener('resize', () => hydrateAll());

  hydrateAll();
  if (streaming && !location.search.includes('bench')) {
    rafId = requestAnimationFrame(loop);
  }

  const ctrl = {
    canvasCount: entries.length,
    hydrate: hydrateAll,
    recolorAll: hydrateAll,
    stepAll,
    setStreaming,
    get streaming() {
      return streaming;
    },
  };
  window.__hullGallery = ctrl;
  return ctrl;
}

if (typeof window !== 'undefined' && typeof document !== 'undefined') {
  const boot = () => {
    if (window.__hullGpu && !window.__hullGallery) {
      hydrateChartsGallery(window.__hullGpu);
    } else if (!window.__hullGallery) {
      setTimeout(boot, 16);
    }
  };
  boot();
}
