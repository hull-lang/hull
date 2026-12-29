// Zero-dependency HNTC v1 binary codec, IEEE-754 f16 helpers, deterministic CPU reference evaluator,
// pure-JS PNG decoder/encoder (node:zlib), PBR slab packer, and GLB 2.0 embedded PBR extractor.
// Wire-format byte-exact with `@hull-lang/engine` (`parts/pbr/ntc_codec.ts` & `parts/pbr/ntc.hull`).

import { deflateSync, inflateSync } from "node:zlib";

export const NTC_MAGIC = "HNTC";
export const NTC_VERSION = 1;
export const NTC_HEADER_BYTES = 64;
export const NTC_COARSE_RES = 64;
export const NTC_COARSE_CH = 8;
export const NTC_FINE_RES = 128;
export const NTC_FINE_CH = 4;
export const NTC_COARSE_COUNT = NTC_COARSE_RES * NTC_COARSE_RES * NTC_COARSE_CH; // 32,768
export const NTC_FINE_COUNT = NTC_FINE_RES * NTC_FINE_RES * NTC_FINE_CH; // 65,536
export const NTC_TOTAL_LATENTS = NTC_COARSE_COUNT + NTC_FINE_COUNT; // 98,304
export const NTC_MLP_PARAMS = 12 * 32 + 32 + 32 * 32 + 32 + 32 * 8 + 8; // 1,736 f16 params
export const NTC_MLP_BYTES = NTC_MLP_PARAMS * 2; // 3,472 bytes
export const NTC_INT4_LATENT_BYTES = NTC_TOTAL_LATENTS / 2; // 49,152 bytes
export const NTC_INT8_LATENT_BYTES = NTC_TOTAL_LATENTS; // 98,304 bytes
export const NTC_INT4_BYTES = NTC_HEADER_BYTES + NTC_MLP_BYTES + NTC_INT4_LATENT_BYTES; // 52,688 B
export const NTC_INT8_BYTES = NTC_HEADER_BYTES + NTC_MLP_BYTES + NTC_INT8_LATENT_BYTES; // 101,840 B
export const NTC_DEFAULT_RES = 512;
export const NTC_RAW_PBR_BYTES = NTC_DEFAULT_RES * NTC_DEFAULT_RES * 8; // 2,097,152 B

export const MAX_PNG_DIM = 16384;
export const MAX_PNG_PIXELS = 67_108_864; // 8192 x 8192 budget against zip/dimension bombs

export const NTC_RELIGHT_LIGHTS = Object.freeze([
  Object.freeze([0.6, 0.5, 0.8]),
  Object.freeze([-0.7, 0.3, 0.7]),
  Object.freeze([0.2, -0.7, 0.7]),
  Object.freeze([0.0, 0.2, 1.0]),
]);

const F32_BUF = new Float32Array(1);
const U32_BUF = new Uint32Array(F32_BUF.buffer);

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

/** Converts a finite JS number to IEEE-754 binary16 (exact round-to-nearest-even, matching `@hull-lang/engine`). */
export function float32ToFloat16(val) {
  if (!Number.isFinite(val)) return val !== val ? 0x7e00 : val > 0 ? 0x7c00 : 0xfc00;
  F32_BUF[0] = val;
  const bits = U32_BUF[0] ?? 0;
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  const mant = bits & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const shift = 14 - exp;
    const full = mant | 0x800000;
    const half = full >>> shift;
    const rem = full & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    const roundUp = rem > mid || (rem === mid && (half & 1) !== 0);
    return sign | (half + (roundUp ? 1 : 0));
  }
  if (exp >= 31) return sign | 0x7c00;
  const rounded = mant + 0x0fff + ((mant >>> 13) & 1);
  if ((rounded & 0x800000) !== 0) return sign | ((exp + 1) << 10);
  return sign | (exp << 10) | (rounded >>> 13);
}

/** Converts an IEEE-754 binary16 bit pattern to float32. */
export function float16ToFloat32(h) {
  const s = (h & 0x8000) << 16;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x03ff;
  if (e === 0) {
    if (m === 0) return s !== 0 ? -0 : 0;
    let shift = 0;
    let mm = m;
    while ((mm & 0x0400) === 0) {
      mm <<= 1;
      shift += 1;
    }
    U32_BUF[0] = s | ((127 - 14 - shift) << 23) | ((mm & 0x03ff) << 13);
    return F32_BUF[0] ?? 0;
  }
  if (e === 31) {
    U32_BUF[0] = s | 0x7f800000 | (m << 13);
    return F32_BUF[0] ?? 0;
  }
  U32_BUF[0] = s | ((e + (127 - 15)) << 23) | (m << 13);
  return F32_BUF[0] ?? 0;
}

const f16Round = (v) => float16ToFloat32(float32ToFloat16(v));

/** IEEE-754 round-to-nearest-even matching WGSL `round()` semantics over f32 intermediates. */
export function roundTiesToEvenF32(v) {
  const f = Math.fround(v);
  const fl = Math.floor(f);
  const diff = f - fl;
  if (diff < 0.5) return fl;
  if (diff > 0.5) return fl + 1;
  return (fl & 1) === 0 ? fl : fl + 1;
}

/** Exact f32 + ties-to-even latent quantizer matching `ste_quant_f32` in `src/ntc_train_math.hull`. */
export function quantizeLatentScalar(val, qLevels) {
  const xc = Math.fround(clamp(Math.fround(val), -1.0, 1.0));
  const scaled = Math.fround(Math.fround(xc + 1.0) * Math.fround(0.5 * qLevels));
  return clamp(roundTiesToEvenF32(scaled), 0, qLevels);
}

export function validateNtcData(data) {
  if (!data || (data.mode !== "int4" && data.mode !== "int8")) {
    throw new RangeError(`Unsupported NTC mode "${String(data?.mode)}"`);
  }
  if (
    !Number.isFinite(data.coarseScale) ||
    !Number.isFinite(data.coarseMin) ||
    !Number.isFinite(data.fineScale) ||
    !Number.isFinite(data.fineMin)
  ) {
    throw new RangeError("NTC quantization scale/min must be finite numbers");
  }
  if (!(data.weightsF16 instanceof Uint16Array) || data.weightsF16.length !== NTC_MLP_PARAMS) {
    throw new RangeError(`NTC weightsF16 length=${data.weightsF16?.length} != ${NTC_MLP_PARAMS}`);
  }
  if (!(data.coarseLatents instanceof Uint8Array) || data.coarseLatents.length !== NTC_COARSE_COUNT) {
    throw new RangeError(`NTC coarseLatents length=${data.coarseLatents?.length} != ${NTC_COARSE_COUNT}`);
  }
  if (!(data.fineLatents instanceof Uint8Array) || data.fineLatents.length !== NTC_FINE_COUNT) {
    throw new RangeError(`NTC fineLatents length=${data.fineLatents?.length} != ${NTC_FINE_COUNT}`);
  }
}

/** Encodes validated `hull-ntc` material data into a 52,688 B (INT4) or 101,840 B (INT8) HNTC v1 blob. */
export function encodeNtcMaterial(data) {
  validateNtcData(data);
  const isInt8 = data.mode === "int8";
  const out = new Uint8Array(isInt8 ? NTC_INT8_BYTES : NTC_INT4_BYTES);
  const dv = new DataView(out.buffer);
  out[0] = 0x48; // 'H'
  out[1] = 0x4e; // 'N'
  out[2] = 0x54; // 'T'
  out[3] = 0x43; // 'C'
  dv.setUint32(4, NTC_VERSION, true);
  dv.setUint32(8, isInt8 ? 1 : 0, true);
  dv.setUint32(12, NTC_COARSE_RES, true);
  dv.setUint32(16, NTC_FINE_RES, true);
  dv.setUint32(20, NTC_MLP_PARAMS, true);
  dv.setFloat32(24, data.coarseScale, true);
  dv.setFloat32(28, data.coarseMin, true);
  dv.setFloat32(32, data.fineScale, true);
  dv.setFloat32(36, data.fineMin, true);

  let off = NTC_HEADER_BYTES;
  for (let i = 0; i < NTC_MLP_PARAMS; i++) {
    dv.setUint16(off + i * 2, data.weightsF16[i] ?? 0, true);
  }
  off += NTC_MLP_BYTES;

  if (isInt8) {
    out.set(data.coarseLatents, off);
    out.set(data.fineLatents, off + NTC_COARSE_COUNT);
  } else {
    for (let i = 0; i < NTC_COARSE_COUNT; i += 2) {
      out[off++] = ((data.coarseLatents[i] ?? 0) & 0x0f) | (((data.coarseLatents[i + 1] ?? 0) & 0x0f) << 4);
    }
    for (let i = 0; i < NTC_FINE_COUNT; i += 2) {
      out[off++] = ((data.fineLatents[i] ?? 0) & 0x0f) | (((data.fineLatents[i + 1] ?? 0) & 0x0f) << 4);
    }
  }
  return out;
}

/** Strictly parses and validates a binary HNTC v1 blob into typed MLP weights and latent arrays. */
export function decodeNtcMaterial(rawBytes) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  if (bytes.byteLength < NTC_HEADER_BYTES) {
    throw new RangeError(`NTC blob too short (${bytes.byteLength}B)`);
  }
  if (bytes[0] !== 0x48 || bytes[1] !== 0x4e || bytes[2] !== 0x54 || bytes[3] !== 0x43) {
    throw new Error("Invalid NTC blob magic (expected HNTC)");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  if (version !== NTC_VERSION) {
    throw new Error(`Unsupported NTC version ${version}`);
  }
  const modeCode = dv.getUint32(8, true);
  if (modeCode !== 0 && modeCode !== 1) {
    throw new Error(`Invalid NTC quant mode ${modeCode}`);
  }
  const mode = modeCode === 1 ? "int8" : "int4";
  const expected = mode === "int8" ? NTC_INT8_BYTES : NTC_INT4_BYTES;
  if (bytes.byteLength !== expected) {
    throw new RangeError(`NTC ${mode} blob length=${bytes.byteLength} != expected ${expected}`);
  }
  if (
    dv.getUint32(12, true) !== NTC_COARSE_RES ||
    dv.getUint32(16, true) !== NTC_FINE_RES ||
    dv.getUint32(20, true) !== NTC_MLP_PARAMS
  ) {
    throw new Error("NTC blob header grid/MLP dimensions mismatch");
  }
  const coarseScale = dv.getFloat32(24, true);
  const coarseMin = dv.getFloat32(28, true);
  const fineScale = dv.getFloat32(32, true);
  const fineMin = dv.getFloat32(36, true);
  if (
    !Number.isFinite(coarseScale) ||
    !Number.isFinite(coarseMin) ||
    !Number.isFinite(fineScale) ||
    !Number.isFinite(fineMin)
  ) {
    throw new Error("NTC blob contains non-finite quantization scale/min");
  }

  const weightsF16 = new Uint16Array(NTC_MLP_PARAMS);
  let off = NTC_HEADER_BYTES;
  for (let i = 0; i < NTC_MLP_PARAMS; i++) {
    weightsF16[i] = dv.getUint16(off + i * 2, true);
  }
  off += NTC_MLP_BYTES;

  const coarseLatents = new Uint8Array(NTC_COARSE_COUNT);
  const fineLatents = new Uint8Array(NTC_FINE_COUNT);
  if (mode === "int8") {
    coarseLatents.set(bytes.subarray(off, off + NTC_COARSE_COUNT));
    fineLatents.set(bytes.subarray(off + NTC_COARSE_COUNT, off + NTC_COARSE_COUNT + NTC_FINE_COUNT));
  } else {
    for (let i = 0; i < NTC_COARSE_COUNT; i += 2) {
      const b = bytes[off++] ?? 0;
      coarseLatents[i] = b & 0x0f;
      coarseLatents[i + 1] = (b >>> 4) & 0x0f;
    }
    for (let i = 0; i < NTC_FINE_COUNT; i += 2) {
      const b = bytes[off++] ?? 0;
      fineLatents[i] = b & 0x0f;
      fineLatents[i + 1] = (b >>> 4) & 0x0f;
    }
  }
  return { mode, coarseScale, coarseMin, fineScale, fineMin, weightsF16, coarseLatents, fineLatents };
}

/** Returns structured header metadata for an HNTC v1 blob without mutating it. */
export function inspectNtcMaterial(rawBytes) {
  const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
  const data = decodeNtcMaterial(bytes);
  return {
    magic: NTC_MAGIC,
    version: NTC_VERSION,
    mode: data.mode,
    coarseRes: NTC_COARSE_RES,
    coarseChannels: NTC_COARSE_CH,
    fineRes: NTC_FINE_RES,
    fineChannels: NTC_FINE_CH,
    mlpParams: NTC_MLP_PARAMS,
    coarseScale: data.coarseScale,
    coarseMin: data.coarseMin,
    fineScale: data.fineScale,
    fineMin: data.fineMin,
    byteLength: bytes.byteLength,
    rawPbrBytes: NTC_RAW_PBR_BYTES,
    compressionRatio: Number((NTC_RAW_PBR_BYTES / bytes.byteLength).toFixed(2)),
  };
}

/** Quantizes QAT-trained f32 MLP weights & latents (`[-1, 1]`) and packs into a valid HNTC v1 blob. */
export function quantizeAndPackHntc(mlpF32, latF32, mode = "int4") {
  if (mode !== "int4" && mode !== "int8") {
    throw new RangeError(`Unsupported NTC mode "${String(mode)}" (expected "int4" or "int8")`);
  }
  if (mlpF32.length < NTC_MLP_PARAMS) {
    throw new RangeError(`mlpF32 length=${mlpF32.length} < ${NTC_MLP_PARAMS}`);
  }
  if (latF32.length < NTC_TOTAL_LATENTS) {
    throw new RangeError(`latF32 length=${latF32.length} < ${NTC_TOTAL_LATENTS}`);
  }
  const qLevels = mode === "int8" ? 255 : 15;
  const scale = Math.fround(2.0 / qLevels);
  const minV = -1.0;

  const weightsF16 = new Uint16Array(NTC_MLP_PARAMS);
  for (let i = 0; i < NTC_MLP_PARAMS; i++) {
    weightsF16[i] = float32ToFloat16(mlpF32[i] ?? 0);
  }

  const coarseLatents = new Uint8Array(NTC_COARSE_COUNT);
  for (let i = 0; i < NTC_COARSE_COUNT; i++) {
    coarseLatents[i] = quantizeLatentScalar(latF32[i] ?? 0, qLevels);
  }

  const fineLatents = new Uint8Array(NTC_FINE_COUNT);
  for (let i = 0; i < NTC_FINE_COUNT; i++) {
    fineLatents[i] = quantizeLatentScalar(latF32[NTC_COARSE_COUNT + i] ?? 0, qLevels);
  }

  const data = {
    mode,
    coarseScale: scale,
    coarseMin: minV,
    fineScale: scale,
    fineMin: minV,
    weightsF16,
    coarseLatents,
    fineLatents,
  };
  return { data, blob: encodeNtcMaterial(data) };
}

/** Packs decoded NTC latents into `NtcLatents[24576]` u32 words matching `ntc_eval.hull` & `hull-engine`. */
export function packNtcLatentsToWords(data) {
  validateNtcData(data);
  const words = new Uint32Array(24576);
  if (data.mode === "int8") {
    const dv = new DataView(words.buffer);
    for (let i = 0; i < NTC_COARSE_COUNT; i++) dv.setUint8(i, data.coarseLatents[i] ?? 0);
    for (let i = 0; i < NTC_FINE_COUNT; i++) dv.setUint8(NTC_COARSE_COUNT + i, data.fineLatents[i] ?? 0);
    return words;
  }
  for (let p = 0; p < 4096; p++) {
    const b = p * 8;
    let w = 0;
    for (let c = 0; c < 8; c++) w |= ((data.coarseLatents[b + c] ?? 0) & 0x0f) << (c * 4);
    words[p] = w >>> 0;
  }
  for (let p = 0; p < 16384; p += 2) {
    const b0 = p * 4;
    const b1 = (p + 1) * 4;
    let w = 0;
    for (let c = 0; c < 4; c++) {
      w |= ((data.fineLatents[b0 + c] ?? 0) & 0x0f) << (c * 4);
      w |= ((data.fineLatents[b1 + c] ?? 0) & 0x0f) << (16 + c * 4);
    }
    words[4096 + (p >>> 1)] = w >>> 0;
  }
  return words;
}

/** Deterministic CPU reference evaluator matching `evaluateNtcMaterialCpu` in `@hull-lang/engine` `parts/pbr/ntc_codec.ts`. */
export function evaluateNtcMaterialCpu(data, u, v) {
  const sampleGrid = (arr, res, ch, scale, minV, dst, off) => {
    const mask = res - 1;
    const fx = u * res - 0.5;
    const fy = v * res - 0.5;
    const x0 = Math.floor(fx) & mask;
    const y0 = Math.floor(fy) & mask;
    const x1 = (x0 + 1) & mask;
    const y1 = (y0 + 1) & mask;
    const tx = fx - Math.floor(fx);
    const ty = fy - Math.floor(fy);
    const i00 = (y0 * res + x0) * ch;
    const i10 = (y0 * res + x1) * ch;
    const i01 = (y1 * res + x0) * ch;
    const i11 = (y1 * res + x1) * ch;
    for (let c = 0; c < ch; c++) {
      const v00 = (arr[i00 + c] ?? 0) * scale + minV;
      const v10 = (arr[i10 + c] ?? 0) * scale + minV;
      const v01 = (arr[i01 + c] ?? 0) * scale + minV;
      const v11 = (arr[i11 + c] ?? 0) * scale + minV;
      const top = v00 + (v10 - v00) * tx;
      const bot = v01 + (v11 - v01) * tx;
      dst[off + c] = f16Round(top + (bot - top) * ty);
    }
  };
  const x = new Float32Array(12);
  sampleGrid(data.coarseLatents, NTC_COARSE_RES, NTC_COARSE_CH, data.coarseScale, data.coarseMin, x, 0);
  sampleGrid(data.fineLatents, NTC_FINE_RES, NTC_FINE_CH, data.fineScale, data.fineMin, x, 8);

  const w = data.weightsF16;
  const h1 = new Float32Array(32);
  for (let n = 0; n < 32; n++) {
    let acc = float16ToFloat32(w[384 + n] ?? 0);
    for (let k = 0; k < 12; k++) acc += float16ToFloat32(w[n * 12 + k] ?? 0) * (x[k] ?? 0);
    h1[n] = Math.max(0, f16Round(acc));
  }
  const h2 = new Float32Array(32);
  for (let n = 0; n < 32; n++) {
    let acc = float16ToFloat32(w[1440 + n] ?? 0);
    for (let k = 0; k < 32; k++) acc += float16ToFloat32(w[416 + n * 32 + k] ?? 0) * (h1[k] ?? 0);
    h2[n] = Math.max(0, f16Round(acc));
  }
  const out = new Float32Array(8);
  for (let k = 0; k < 8; k++) {
    let acc = float16ToFloat32(w[1728 + k] ?? 0);
    for (let n = 0; n < 32; n++) acc += float16ToFloat32(w[1472 + k * 32 + n] ?? 0) * (h2[n] ?? 0);
    out[k] = 1 / (1 + Math.exp(-Math.max(-12, Math.min(12, acc))));
  }
  const nx = (out[3] ?? 0.5) * 2 - 1;
  const ny = (out[4] ?? 0.5) * 2 - 1;
  const nz = Math.sqrt(Math.max(1 - nx * nx - ny * ny, 0.0001));
  return {
    albedo: [out[0] ?? 0, out[1] ?? 0, out[2] ?? 0],
    normal: [nx, ny, nz],
    ao: out[5] ?? 1,
    roughness: out[6] ?? 0.5,
    metallic: out[7] ?? 0,
    emissive: [0, 0, 0],
  };
}

/** Evaluates a full WxH PBR slab & RGBA8 maps on CPU, preserving exact binary16 rounding points from `evaluateNtcMaterialCpu`. */
export function evaluateNtcGridCpu(data, width = NTC_DEFAULT_RES, height = NTC_DEFAULT_RES) {
  validateNtcData(data);
  const wF32 = new Float32Array(NTC_MLP_PARAMS);
  for (let i = 0; i < NTC_MLP_PARAMS; i++) wF32[i] = float16ToFloat32(data.weightsF16[i] ?? 0);

  const count = width * height;
  const slab = new Float32Array(count * 8);
  const x = new Float32Array(12);
  const h1 = new Float32Array(32);
  const h2 = new Float32Array(32);

  for (let py = 0; py < height; py++) {
    const v = (py + 0.5) / height;
    const cfy = v * 64 - 0.5;
    const cy0 = Math.floor(cfy) & 63;
    const cy1 = (cy0 + 1) & 63;
    const cty = cfy - Math.floor(cfy);

    const ffy = v * 128 - 0.5;
    const fy0 = Math.floor(ffy) & 127;
    const fy1 = (fy0 + 1) & 127;
    const fty = ffy - Math.floor(ffy);

    for (let px = 0; px < width; px++) {
      const u = (px + 0.5) / width;
      const cfx = u * 64 - 0.5;
      const cx0 = Math.floor(cfx) & 63;
      const cx1 = (cx0 + 1) & 63;
      const ctx = cfx - Math.floor(cfx);

      const ci00 = (cy0 * 64 + cx0) * 8;
      const ci10 = (cy0 * 64 + cx1) * 8;
      const ci01 = (cy1 * 64 + cx0) * 8;
      const ci11 = (cy1 * 64 + cx1) * 8;
      for (let c = 0; c < 8; c++) {
        const v00 = data.coarseLatents[ci00 + c] * data.coarseScale + data.coarseMin;
        const v10 = data.coarseLatents[ci10 + c] * data.coarseScale + data.coarseMin;
        const v01 = data.coarseLatents[ci01 + c] * data.coarseScale + data.coarseMin;
        const v11 = data.coarseLatents[ci11 + c] * data.coarseScale + data.coarseMin;
        const top = v00 + (v10 - v00) * ctx;
        const bot = v01 + (v11 - v01) * ctx;
        x[c] = f16Round(top + (bot - top) * cty);
      }

      const ffx = u * 128 - 0.5;
      const fx0 = Math.floor(ffx) & 127;
      const fx1 = (fx0 + 1) & 127;
      const ftx = ffx - Math.floor(ffx);

      const fi00 = (fy0 * 128 + fx0) * 4;
      const fi10 = (fy0 * 128 + fx1) * 4;
      const fi01 = (fy1 * 128 + fx0) * 4;
      const fi11 = (fy1 * 128 + fx1) * 4;
      for (let c = 0; c < 4; c++) {
        const v00 = data.fineLatents[fi00 + c] * data.fineScale + data.fineMin;
        const v10 = data.fineLatents[fi10 + c] * data.fineScale + data.fineMin;
        const v01 = data.fineLatents[fi01 + c] * data.fineScale + data.fineMin;
        const v11 = data.fineLatents[fi11 + c] * data.fineScale + data.fineMin;
        const top = v00 + (v10 - v00) * ftx;
        const bot = v01 + (v11 - v01) * ftx;
        x[8 + c] = f16Round(top + (bot - top) * fty);
      }

      for (let n = 0; n < 32; n++) {
        let acc = wF32[384 + n];
        const r = n * 12;
        for (let k = 0; k < 12; k++) acc += wF32[r + k] * x[k];
        const r16 = f16Round(acc);
        h1[n] = r16 > 0 ? r16 : 0;
      }
      for (let n = 0; n < 32; n++) {
        let acc = wF32[1440 + n];
        const r = 416 + n * 32;
        for (let k = 0; k < 32; k++) acc += wF32[r + k] * h1[k];
        const r16 = f16Round(acc);
        h2[n] = r16 > 0 ? r16 : 0;
      }
      const o = (py * width + px) * 8;
      for (let k = 0; k < 8; k++) {
        let acc = wF32[1728 + k];
        const r = 1472 + k * 32;
        for (let n = 0; n < 32; n++) acc += wF32[r + n] * h2[n];
        slab[o + k] = 1 / (1 + Math.exp(-clamp(acc, -12, 12)));
      }
    }
  }
  return { slab, ...unpackSlabToRgbaMaps(slab, width, height) };
}

// ============================================================================
// Color Space, GGX Relighting & PSNR Evaluation
// ============================================================================

export function srgbToLinear(c) {
  const cl = clamp(c, 0, 1);
  return cl <= 0.04045 ? cl / 12.92 : Math.pow((cl + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c) {
  const cl = clamp(c, 0, 1);
  return cl <= 0.0031308 ? cl * 12.92 : 1.055 * Math.pow(cl, 1 / 2.4) - 0.055;
}

const SRGB_U8_TO_LINEAR = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) lut[i] = srgbToLinear(i / 255);
  return lut;
})();

export function renderGgxPixel(r, g, b, nx01, ny01, aoIn, roughIn, metalIn, ld) {
  const albR = clamp(r, 0, 1);
  const albG = clamp(g, 0, 1);
  const albB = clamp(b, 0, 1);
  const nx = nx01 * 2 - 1;
  const ny = ny01 * 2 - 1;
  const nz = Math.sqrt(Math.max(1 - nx * nx - ny * ny, 0.04));
  const ao = clamp(aoIn, 0, 1);
  const rough = clamp(roughIn, 0.06, 1.0);
  const metal = clamp(metalIn, 0, 1);

  const [lx0, ly0, lz0] = ld;
  const ll = Math.sqrt(lx0 * lx0 + ly0 * ly0 + lz0 * lz0);
  const lx = lx0 / ll;
  const ly = ly0 / ll;
  const lz = lz0 / ll;
  const ndotl = clamp(nx * lx + ny * ly + nz * lz, 0, 1);

  const hx0 = lx;
  const hy0 = ly;
  const hz0 = lz + 1;
  const hl = Math.sqrt(hx0 * hx0 + hy0 * hy0 + hz0 * hz0);
  const hx = hx0 / hl;
  const hy = hy0 / hl;
  const hz = hz0 / hl;
  const ndoth = clamp(nx * hx + ny * hy + nz * hz, 0, 1);
  const vdoth = Math.max(0, hz);

  const a = rough * rough;
  const a2 = a * a;
  const denom = Math.max(ndoth * ndoth * (a2 - 1) + 1, 1e-4);
  const dGgx = a2 / (Math.PI * denom * denom);
  const fPow = (1 - vdoth) ** 5;
  const f0R = 0.04 * (1 - metal) + albR * metal;
  const f0G = 0.04 * (1 - metal) + albG * metal;
  const f0B = 0.04 * (1 - metal) + albB * metal;
  const fR = f0R + (1 - f0R) * fPow;
  const fG = f0G + (1 - f0G) * fPow;
  const fB = f0B + (1 - f0B) * fPow;

  const k = (rough + 1) ** 2 / 8;
  const g1 = ndotl / Math.max(ndotl * (1 - k) + k, 1e-4);
  const g2 = nz / Math.max(nz * (1 - k) + k, 1e-4);
  const spec = (dGgx * g1 * g2) / (4 * nz * ndotl + 0.05);
  const diffS = (1 - metal) / Math.PI;
  const scale = ndotl * 2.6;
  const amb = 0.16 * ao;
  const rgbR = (albR * diffS + spec * fR) * scale + albR * amb;
  const rgbG = (albG * diffS + spec * fG) * scale + albG * amb;
  const rgbB = (albB * diffS + spec * fB) * scale + albB * amb;
  return [
    clamp(rgbR / (1 + 0.5 * rgbR), 0, 1),
    clamp(rgbG / (1 + 0.5 * rgbG), 0, 1),
    clamp(rgbB / (1 + 0.5 * rgbB), 0, 1),
  ];
}

export function evalPbrPsnr(pred8, gt8, width = NTC_DEFAULT_RES, height = width) {
  const count = width * height;
  let mseAll = 0;
  let mseAlb = 0;
  let mseNrm = 0;
  let mseOrm = 0;
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    for (let c = 0; c < 8; c++) {
      const d = (pred8[o + c] ?? 0) - (gt8[o + c] ?? 0);
      const d2 = d * d;
      mseAll += d2;
      if (c < 3) mseAlb += d2;
      else if (c < 5) mseNrm += d2;
      else mseOrm += d2;
    }
  }
  const toPsnr = (mse) => Number((-10 * Math.log10(Math.max(mse, 1e-10))).toFixed(2));
  let relitSum = 0;
  for (const ld of NTC_RELIGHT_LIGHTS) {
    let mseL = 0;
    for (let i = 0; i < count; i++) {
      const o = i * 8;
      const rp = renderGgxPixel(
        pred8[o], pred8[o + 1], pred8[o + 2], pred8[o + 3],
        pred8[o + 4], pred8[o + 5], pred8[o + 6], pred8[o + 7],
        ld,
      );
      const rg = renderGgxPixel(
        gt8[o], gt8[o + 1], gt8[o + 2], gt8[o + 3],
        gt8[o + 4], gt8[o + 5], gt8[o + 6], gt8[o + 7],
        ld,
      );
      const dr = rp[0] - rg[0];
      const dg = rp[1] - rg[1];
      const db = rp[2] - rg[2];
      mseL += dr * dr + dg * dg + db * db;
    }
    relitSum += -10 * Math.log10(Math.max(mseL / (count * 3), 1e-10));
  }
  return {
    chPsnr: toPsnr(mseAll / (count * 8)),
    albPsnr: toPsnr(mseAlb / (count * 3)),
    normalPsnr: toPsnr(mseNrm / (count * 2)),
    ormPsnr: toPsnr(mseOrm / (count * 3)),
    relitPsnr: Number((relitSum / NTC_RELIGHT_LIGHTS.length).toFixed(2)),
  };
}

// ============================================================================
// Pure-JS PNG Encoder & Decoder (node:zlib only, zero external dependencies)
// ============================================================================

const PNG_SIG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);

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

function makePngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const tbuf = Buffer.from(type, "ascii");
  const body = Buffer.concat([tbuf, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

/** Encodes 8-bit Grayscale (1ch), RGB (3ch), or RGBA (4ch) pixels into an RFC-2083 PNG Buffer. */
export function encodePng(width, height, pixels, channels = 4) {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
    throw new RangeError(`Invalid PNG dimensions ${width}x${height}`);
  }
  const colorType = channels === 4 ? 6 : channels === 3 ? 2 : channels === 1 ? 0 : -1;
  if (colorType < 0) {
    throw new RangeError(`Unsupported PNG channel count ${channels} (expected 1, 3, or 4)`);
  }
  const expected = width * height * channels;
  if (!pixels || pixels.length < expected) {
    throw new RangeError(`PNG pixel buffer too short (${pixels?.length ?? 0} < ${expected})`);
  }
  const src = pixels instanceof Uint8Array
    ? pixels
    : ArrayBuffer.isView(pixels)
      ? new Uint8Array(pixels.buffer, pixels.byteOffset, expected)
      : Uint8Array.from(pixels);
  const stride = width * channels;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    const dstOff = y * (stride + 1);
    raw[dstOff] = 0; // filter None
    raw.set(src.subarray(y * stride, (y + 1) * stride), dstOff + 1);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = colorType;
  const idat = deflateSync(raw, { level: 6 });
  return Buffer.concat([
    Buffer.from(PNG_SIG),
    makePngChunk("IHDR", ihdr),
    makePngChunk("IDAT", idat),
    makePngChunk("IEND", Buffer.alloc(0)),
  ]);
}

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

const VALID_PNG_DEPTHS = new Map([
  [0, new Set([1, 2, 4, 8, 16])],
  [2, new Set([8, 16])],
  [3, new Set([1, 2, 4, 8])],
  [4, new Set([8, 16])],
  [6, new Set([8, 16])],
]);

/**
 * Decodes a validated 1/2/4/8/16-bit non-interlaced PNG (Grayscale, RGB, Indexed, Grayscale+Alpha, RGBA)
 * with chunk CRC verification, pixel/inflate budget caps, and full `tRNS` transparency support.
 */
export function decodePng(rawBuf, opts = {}) {
  const maxPixels = opts.maxPixels ?? MAX_PNG_PIXELS;
  const buf = rawBuf instanceof Uint8Array ? rawBuf : new Uint8Array(rawBuf);
  if (buf.byteLength < 33) throw new Error("PNG buffer too short");
  for (let i = 0; i < 8; i++) {
    if (buf[i] !== PNG_SIG[i]) throw new Error("Invalid PNG signature");
  }
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);

  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  let sawIhdr = false;
  let sawIend = false;
  let palette = null;
  let trns = null;
  const idatChunks = [];

  let pos = 8;
  while (pos + 12 <= buf.byteLength) {
    const len = dv.getUint32(pos, false);
    if (len > 0x7fffffff) throw new Error("Invalid PNG chunk length (> 2^31-1)");
    const typeStart = pos + 4;
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > buf.byteLength) throw new Error("Truncated PNG chunk");
    const type = String.fromCharCode(buf[typeStart], buf[typeStart + 1], buf[typeStart + 2], buf[typeStart + 3]);

    const expectedCrc = dv.getUint32(dataEnd, false);
    const actualCrc = crc32(buf.subarray(typeStart, dataEnd));
    if (actualCrc !== expectedCrc) {
      throw new Error(`PNG chunk ${type} CRC mismatch (expected 0x${expectedCrc.toString(16)}, got 0x${actualCrc.toString(16)})`);
    }

    const chunk = buf.subarray(dataStart, dataEnd);
    pos = dataEnd + 4;

    if (type === "IHDR") {
      if (sawIhdr || len !== 13) throw new Error("Invalid PNG IHDR chunk");
      width = dv.getUint32(dataStart, false);
      height = dv.getUint32(dataStart + 4, false);
      bitDepth = buf[dataStart + 8];
      colorType = buf[dataStart + 9];
      const compression = buf[dataStart + 10];
      const filterMethod = buf[dataStart + 11];
      const interlace = buf[dataStart + 12];
      if (width < 1 || height < 1 || width > MAX_PNG_DIM || height > MAX_PNG_DIM || width * height > maxPixels) {
        throw new Error(`PNG dimensions ${width}x${height} exceed supported budget (max ${maxPixels} pixels)`);
      }
      if (compression !== 0 || filterMethod !== 0) throw new Error("Unsupported PNG compression/filter method");
      if (interlace !== 0) throw new Error("Interlaced (Adam7) PNGs are not supported; save as non-interlaced PNG");
      const allowedDepths = VALID_PNG_DEPTHS.get(colorType);
      if (!allowedDepths || !allowedDepths.has(bitDepth)) {
        throw new Error(`Illegal PNG colorType=${colorType} with bitDepth=${bitDepth}`);
      }
      sawIhdr = true;
    } else if (type === "PLTE") {
      if (!sawIhdr || len === 0 || len % 3 !== 0 || len > 768) throw new Error("Invalid PNG PLTE chunk");
      palette = chunk;
    } else if (type === "tRNS") {
      trns = chunk;
    } else if (type === "IDAT") {
      if (!sawIhdr) throw new Error("PNG IDAT before IHDR");
      idatChunks.push(chunk);
    } else if (type === "IEND") {
      if (len !== 0) throw new Error("Invalid PNG IEND length");
      sawIend = true;
      break;
    }
  }

  if (!sawIhdr) throw new Error("Missing PNG IHDR chunk");
  if (!sawIend) throw new Error("Truncated PNG missing IEND chunk");
  if (idatChunks.length === 0) throw new Error("Missing PNG IDAT chunk");
  if (colorType === 3 && !palette) throw new Error("Indexed PNG missing PLTE chunk");

  const samplesPerPixel = colorType === 0 ? 1 : colorType === 2 ? 3 : colorType === 3 ? 1 : colorType === 4 ? 2 : 4;
  const rowBytes = Math.ceil((width * samplesPerPixel * bitDepth) / 8);
  const expectedLen = height * (1 + rowBytes);
  if (!Number.isSafeInteger(expectedLen) || expectedLen <= 0) {
    throw new Error("PNG decoded byte length overflow");
  }

  const compressed = Buffer.concat(idatChunks.map((c) => Buffer.from(c.buffer, c.byteOffset, c.byteLength)));
  let inflated;
  try {
    inflated = inflateSync(compressed, { maxOutputLength: expectedLen });
  } catch (err) {
    throw new Error(`PNG inflate failed or exceeded decoded byte budget (${expectedLen} B): ${err.message}`);
  }
  if (inflated.length !== expectedLen) {
    throw new Error(`Inflated PNG byte length mismatch (${inflated.length} != expected ${expectedLen})`);
  }

  const bpp = Math.max(1, Math.ceil((samplesPerPixel * bitDepth) / 8));
  const recon = new Uint8Array(height * rowBytes);
  for (let y = 0; y < height; y++) {
    const srcRow = y * (1 + rowBytes);
    const filter = inflated[srcRow];
    const dstRow = y * rowBytes;
    const prevRow = (y - 1) * rowBytes;
    for (let i = 0; i < rowBytes; i++) {
      const raw = inflated[srcRow + 1 + i];
      const a = i >= bpp ? recon[dstRow + i - bpp] : 0;
      const b = y > 0 ? recon[prevRow + i] : 0;
      const c = y > 0 && i >= bpp ? recon[prevRow + i - bpp] : 0;
      let val = raw;
      if (filter === 0) val = raw;
      else if (filter === 1) val = (raw + a) & 0xff;
      else if (filter === 2) val = (raw + b) & 0xff;
      else if (filter === 3) val = (raw + ((a + b) >>> 1)) & 0xff;
      else if (filter === 4) val = (raw + paethPredictor(a, b, c)) & 0xff;
      else throw new Error(`Invalid PNG scanline filter ${filter} at row ${y}`);
      recon[dstRow + i] = val;
    }
  }

  const trnsGray = colorType === 0 && trns && trns.length >= 2 ? (trns[0] << 8) | trns[1] : -1;
  const trnsRgb =
    colorType === 2 && trns && trns.length >= 6
      ? [(trns[0] << 8) | trns[1], (trns[2] << 8) | trns[3], (trns[4] << 8) | trns[5]]
      : null;

  const rgba = new Uint8Array(width * height * 4);
  const sample16To8 = (hi, lo) => Math.round(((hi << 8) | lo) / 257);
  const paletteEntries = palette ? palette.length / 3 : 0;

  for (let y = 0; y < height; y++) {
    const rowOff = y * rowBytes;
    for (let x = 0; x < width; x++) {
      const dst = (y * width + x) * 4;
      if (colorType === 6) {
        if (bitDepth === 8) {
          const s = rowOff + x * 4;
          rgba[dst] = recon[s];
          rgba[dst + 1] = recon[s + 1];
          rgba[dst + 2] = recon[s + 2];
          rgba[dst + 3] = recon[s + 3];
        } else {
          const s = rowOff + x * 8;
          rgba[dst] = sample16To8(recon[s], recon[s + 1]);
          rgba[dst + 1] = sample16To8(recon[s + 2], recon[s + 3]);
          rgba[dst + 2] = sample16To8(recon[s + 4], recon[s + 5]);
          rgba[dst + 3] = sample16To8(recon[s + 6], recon[s + 7]);
        }
      } else if (colorType === 2) {
        if (bitDepth === 8) {
          const s = rowOff + x * 3;
          const r = recon[s];
          const g = recon[s + 1];
          const b = recon[s + 2];
          rgba[dst] = r;
          rgba[dst + 1] = g;
          rgba[dst + 2] = b;
          rgba[dst + 3] = trnsRgb && r === trnsRgb[0] && g === trnsRgb[1] && b === trnsRgb[2] ? 0 : 255;
        } else {
          const s = rowOff + x * 6;
          const r16 = (recon[s] << 8) | recon[s + 1];
          const g16 = (recon[s + 2] << 8) | recon[s + 3];
          const b16 = (recon[s + 4] << 8) | recon[s + 5];
          rgba[dst] = Math.round(r16 / 257);
          rgba[dst + 1] = Math.round(g16 / 257);
          rgba[dst + 2] = Math.round(b16 / 257);
          rgba[dst + 3] = trnsRgb && r16 === trnsRgb[0] && g16 === trnsRgb[1] && b16 === trnsRgb[2] ? 0 : 255;
        }
      } else if (colorType === 0) {
        let rawVal = 0;
        let g = 0;
        if (bitDepth === 8) {
          rawVal = recon[rowOff + x];
          g = rawVal;
        } else if (bitDepth === 16) {
          const s = rowOff + x * 2;
          rawVal = (recon[s] << 8) | recon[s + 1];
          g = Math.round(rawVal / 257);
        } else {
          const ppb = 8 / bitDepth;
          const byte = recon[rowOff + Math.floor(x / ppb)];
          const shift = 8 - bitDepth - (x % ppb) * bitDepth;
          const mask = (1 << bitDepth) - 1;
          rawVal = (byte >>> shift) & mask;
          g = Math.round((rawVal / mask) * 255);
        }
        rgba[dst] = g;
        rgba[dst + 1] = g;
        rgba[dst + 2] = g;
        rgba[dst + 3] = trnsGray >= 0 && rawVal === trnsGray ? 0 : 255;
      } else if (colorType === 4) {
        if (bitDepth === 8) {
          const s = rowOff + x * 2;
          const g = recon[s];
          rgba[dst] = g;
          rgba[dst + 1] = g;
          rgba[dst + 2] = g;
          rgba[dst + 3] = recon[s + 1];
        } else {
          const s = rowOff + x * 4;
          const g = sample16To8(recon[s], recon[s + 1]);
          rgba[dst] = g;
          rgba[dst + 1] = g;
          rgba[dst + 2] = g;
          rgba[dst + 3] = sample16To8(recon[s + 2], recon[s + 3]);
        }
      } else if (colorType === 3) {
        let idx = 0;
        if (bitDepth === 8) {
          idx = recon[rowOff + x];
        } else {
          const ppb = 8 / bitDepth;
          const byte = recon[rowOff + Math.floor(x / ppb)];
          const shift = 8 - bitDepth - (x % ppb) * bitDepth;
          idx = (byte >>> shift) & ((1 << bitDepth) - 1);
        }
        if (idx >= paletteEntries) {
          throw new Error(`Indexed PNG palette index ${idx} out of bounds (PLTE has ${paletteEntries} entries)`);
        }
        const pOff = idx * 3;
        rgba[dst] = palette[pOff];
        rgba[dst + 1] = palette[pOff + 1];
        rgba[dst + 2] = palette[pOff + 2];
        rgba[dst + 3] = trns && idx < trns.length ? trns[idx] : 255;
      }
    }
  }
  return { width, height, channels: 4, rgba };
}

/** Resamples an RGBA8 image to dstW x dstH (area-box average when shrinking >=2x, bilinear otherwise). */
export function resampleRgba(rgba, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return new Uint8Array(rgba);
  const out = new Uint8Array(dstW * dstH * 4);

  if (srcW >= dstW * 2 && srcH >= dstH * 2) {
    const sxScale = srcW / dstW;
    const syScale = srcH / dstH;
    for (let y = 0; y < dstH; y++) {
      const y0 = Math.floor(y * syScale);
      const y1 = Math.max(y0 + 1, Math.min(srcH, Math.ceil((y + 1) * syScale)));
      for (let x = 0; x < dstW; x++) {
        const x0 = Math.floor(x * sxScale);
        const x1 = Math.max(x0 + 1, Math.min(srcW, Math.ceil((x + 1) * sxScale)));
        let r = 0, g = 0, b = 0, a = 0, n = 0;
        for (let sy = y0; sy < y1; sy++) {
          for (let sx = x0; sx < x1; sx++) {
            const o = (sy * srcW + sx) * 4;
            r += rgba[o];
            g += rgba[o + 1];
            b += rgba[o + 2];
            a += rgba[o + 3];
            n += 1;
          }
        }
        const di = (y * dstW + x) * 4;
        out[di] = Math.round(r / n);
        out[di + 1] = Math.round(g / n);
        out[di + 2] = Math.round(b / n);
        out[di + 3] = Math.round(a / n);
      }
    }
    return out;
  }

  for (let y = 0; y < dstH; y++) {
    const py = ((y + 0.5) / dstH) * srcH - 0.5;
    const iy0 = Math.floor(py);
    const fy = py - iy0;
    const y0 = clamp(iy0, 0, srcH - 1);
    const y1 = clamp(iy0 + 1, 0, srcH - 1);
    for (let x = 0; x < dstW; x++) {
      const px = ((x + 0.5) / dstW) * srcW - 0.5;
      const ix0 = Math.floor(px);
      const fx = px - ix0;
      const x0 = clamp(ix0, 0, srcW - 1);
      const x1 = clamp(ix0 + 1, 0, srcW - 1);
      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const di = (y * dstW + x) * 4;
      for (let c = 0; c < 4; c++) {
        const top = rgba[i00 + c] * (1 - fx) + rgba[i10 + c] * fx;
        const bot = rgba[i01 + c] * (1 - fx) + rgba[i11 + c] * fx;
        out[di + c] = Math.round(top * (1 - fy) + bot * fy);
      }
    }
  }
  return out;
}

/** Converts sRGB/linear RGBA8 image to linear RGB Float32 BEFORE filtering/resampling (physically accurate albedo filtering). */
function resampleRgbToLinearF32(rgba, srcW, srcH, dstW, dstH, isSrgb) {
  const out = new Float32Array(dstW * dstH * 3);
  const toLin = isSrgb ? (u8) => SRGB_U8_TO_LINEAR[u8] : (u8) => u8 / 255;

  if (srcW === dstW && srcH === dstH) {
    for (let i = 0; i < dstW * dstH; i++) {
      const p = i * 4;
      const d = i * 3;
      out[d] = toLin(rgba[p]);
      out[d + 1] = toLin(rgba[p + 1]);
      out[d + 2] = toLin(rgba[p + 2]);
    }
    return out;
  }

  if (srcW >= dstW * 2 && srcH >= dstH * 2) {
    const sxScale = srcW / dstW;
    const syScale = srcH / dstH;
    for (let y = 0; y < dstH; y++) {
      const y0 = Math.floor(y * syScale);
      const y1 = Math.max(y0 + 1, Math.min(srcH, Math.ceil((y + 1) * syScale)));
      for (let x = 0; x < dstW; x++) {
        const x0 = Math.floor(x * sxScale);
        const x1 = Math.max(x0 + 1, Math.min(srcW, Math.ceil((x + 1) * sxScale)));
        let r = 0, g = 0, b = 0, n = 0;
        for (let sy = y0; sy < y1; sy++) {
          for (let sx = x0; sx < x1; sx++) {
            const o = (sy * srcW + sx) * 4;
            r += toLin(rgba[o]);
            g += toLin(rgba[o + 1]);
            b += toLin(rgba[o + 2]);
            n += 1;
          }
        }
        const di = (y * dstW + x) * 3;
        out[di] = r / n;
        out[di + 1] = g / n;
        out[di + 2] = b / n;
      }
    }
    return out;
  }

  for (let y = 0; y < dstH; y++) {
    const py = ((y + 0.5) / dstH) * srcH - 0.5;
    const iy0 = Math.floor(py);
    const fy = py - iy0;
    const y0 = clamp(iy0, 0, srcH - 1);
    const y1 = clamp(iy0 + 1, 0, srcH - 1);
    for (let x = 0; x < dstW; x++) {
      const px = ((x + 0.5) / dstW) * srcW - 0.5;
      const ix0 = Math.floor(px);
      const fx = px - ix0;
      const x0 = clamp(ix0, 0, srcW - 1);
      const x1 = clamp(ix0 + 1, 0, srcW - 1);
      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const di = (y * dstW + x) * 3;
      for (let c = 0; c < 3; c++) {
        const top = toLin(rgba[i00 + c]) * (1 - fx) + toLin(rgba[i10 + c]) * fx;
        const bot = toLin(rgba[i01 + c]) * (1 - fx) + toLin(rgba[i11 + c]) * fx;
        out[di + c] = top * (1 - fy) + bot * fy;
      }
    }
  }
  return out;
}

function decodeImageInput(img) {
  if (!img) return null;
  if (img instanceof Uint8Array || Buffer.isBuffer(img)) return decodePng(img);
  if (typeof img === "object" && img.rgba instanceof Uint8Array && img.width > 0 && img.height > 0) return img;
  return null;
}

function normalizeLinearImageInput(img, res) {
  const dec = decodeImageInput(img);
  if (!dec) return null;
  return resampleRgba(dec.rgba, dec.width, dec.height, res, res);
}

/**
 * Packs PBR texture maps (or scalar fallbacks) into a `res*res*8` Float32Array in exact HNTC v1 order:
 * `[0..2]` linear albedo RGB, `[3..4]` tangent-space normal XY (`[0,1]`), `[5]` AO, `[6]` roughness, `[7]` metallic.
 * Filters sRGB albedo in linear space to avoid gamma-darkening during resampling.
 */
export function packPbrMapsToSlab({
  albedo = null,
  normal = null,
  ao = null,
  roughness = null,
  metallic = null,
  orm = null,
  res = NTC_DEFAULT_RES,
  albedoIsSrgb = true,
  factors = {},
} = {}) {
  const count = res * res;
  const slab = new Float32Array(count * 8);

  const albDec = decodeImageInput(albedo);
  const albLin = albDec ? resampleRgbToLinearF32(albDec.rgba, albDec.width, albDec.height, res, res, albedoIsSrgb) : null;
  const nrmImg = normalizeLinearImageInput(normal, res);
  const aoImg = normalizeLinearImageInput(ao, res);
  const roughImg = normalizeLinearImageInput(roughness, res);
  const metalImg = normalizeLinearImageInput(metallic, res);
  const ormImg = normalizeLinearImageInput(orm, res);

  const baseColorFactor = Array.isArray(factors.baseColorFactor) ? factors.baseColorFactor : [1, 1, 1, 1];
  const roughnessFactor = typeof factors.roughnessFactor === "number" ? factors.roughnessFactor : 1.0;
  const metallicFactor = typeof factors.metallicFactor === "number" ? factors.metallicFactor : 1.0;
  const occlusionStrength = typeof factors.occlusionStrength === "number" ? factors.occlusionStrength : 1.0;
  const normalScale = typeof factors.normalScale === "number" ? factors.normalScale : 1.0;

  const albConst = Array.isArray(albedo) ? albedo : [0.5, 0.5, 0.5];
  const aoConst = typeof ao === "number" ? ao : 1.0;
  const roughConst = typeof roughness === "number" ? roughness : ormImg ? 1.0 : 0.5;
  const metalConst = typeof metallic === "number" ? metallic : ormImg ? 1.0 : 0.0;

  for (let i = 0; i < count; i++) {
    const p = i * 4;
    const o = i * 8;

    let r = albConst[0] ?? 0.5;
    let g = albConst[1] ?? 0.5;
    let b = albConst[2] ?? 0.5;
    if (albLin) {
      const a3 = i * 3;
      r = albLin[a3];
      g = albLin[a3 + 1];
      b = albLin[a3 + 2];
    }
    slab[o + 0] = clamp(r * (baseColorFactor[0] ?? 1), 0, 1);
    slab[o + 1] = clamp(g * (baseColorFactor[1] ?? 1), 0, 1);
    slab[o + 2] = clamp(b * (baseColorFactor[2] ?? 1), 0, 1);

    let nx01 = 0.5;
    let ny01 = 0.5;
    if (nrmImg) {
      let nx = (nrmImg[p] / 255) * 2 - 1;
      let ny = (nrmImg[p + 1] / 255) * 2 - 1;
      let nz = (nrmImg[p + 2] / 255) * 2 - 1;
      nx *= normalScale;
      ny *= normalScale;
      const len = Math.hypot(nx, ny, Math.max(nz, 0.001)) || 1;
      nx01 = clamp((nx / len) * 0.5 + 0.5, 0, 1);
      ny01 = clamp((ny / len) * 0.5 + 0.5, 0, 1);
    }
    slab[o + 3] = nx01;
    slab[o + 4] = ny01;

    let aoVal = aoConst;
    if (aoImg) aoVal = aoImg[p] / 255;
    else if (ormImg && factors.ormHasAo !== false) aoVal = ormImg[p] / 255;
    aoVal = 1.0 + occlusionStrength * (aoVal - 1.0);
    slab[o + 5] = clamp(aoVal, 0, 1);

    let roughVal = roughConst;
    if (roughImg) roughVal = roughImg[p] / 255;
    else if (ormImg) roughVal = ormImg[p + 1] / 255;
    slab[o + 6] = clamp(roughVal * roughnessFactor, 0, 1);

    let metalVal = metalConst;
    if (metalImg) metalVal = metalImg[p] / 255;
    else if (ormImg) metalVal = ormImg[p + 2] / 255;
    slab[o + 7] = clamp(metalVal * metallicFactor, 0, 1);
  }
  return slab;
}

/** Converts an 8-channel linear PBR slab into packed RGBA8 maps (sRGB albedo, tangent normal XYZ, linear ORM). */
export function unpackSlabToRgbaMaps(slab, width = NTC_DEFAULT_RES, height = width) {
  const count = width * height;
  const albedoRgba = new Uint8Array(count * 4);
  const normalRgba = new Uint8Array(count * 4);
  const ormRgba = new Uint8Array(count * 4);
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    const p = i * 4;
    albedoRgba[p] = Math.round(linearToSrgb(slab[o]) * 255);
    albedoRgba[p + 1] = Math.round(linearToSrgb(slab[o + 1]) * 255);
    albedoRgba[p + 2] = Math.round(linearToSrgb(slab[o + 2]) * 255);
    albedoRgba[p + 3] = 255;

    const nx = slab[o + 3] * 2 - 1;
    const ny = slab[o + 4] * 2 - 1;
    const nz = Math.sqrt(Math.max(1 - nx * nx - ny * ny, 0.0001));
    normalRgba[p] = Math.round(clamp(slab[o + 3], 0, 1) * 255);
    normalRgba[p + 1] = Math.round(clamp(slab[o + 4], 0, 1) * 255);
    normalRgba[p + 2] = Math.round(clamp(nz * 0.5 + 0.5, 0, 1) * 255);
    normalRgba[p + 3] = 255;

    ormRgba[p] = Math.round(clamp(slab[o + 5], 0, 1) * 255);
    ormRgba[p + 1] = Math.round(clamp(slab[o + 6], 0, 1) * 255);
    ormRgba[p + 2] = Math.round(clamp(slab[o + 7], 0, 1) * 255);
    ormRgba[p + 3] = 255;
  }
  return { albedoRgba, normalRgba, ormRgba };
}

// ============================================================================
// Pure-JS GLB 2.0 Embedded PBR Material Extractor
// ============================================================================

function sanitizeSlug(raw, fallback) {
  const s = String(raw ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return s || fallback;
}

function isPngBytes(u8) {
  if (!u8 || u8.byteLength < 8) return false;
  for (let i = 0; i < 8; i++) if (u8[i] !== PNG_SIG[i]) return false;
  return true;
}

function assertNoNonIdentityTextureTransform(texInfo, role) {
  const xform = texInfo?.extensions?.KHR_texture_transform;
  if (!xform) return;
  const off = xform.offset ?? [0, 0];
  const scale = xform.scale ?? [1, 1];
  const rot = xform.rotation ?? 0;
  const isIdentity =
    (off[0] ?? 0) === 0 &&
    (off[1] ?? 0) === 0 &&
    (scale[0] ?? 1) === 1 &&
    (scale[1] ?? 1) === 1 &&
    rot === 0;
  if (!isIdentity) {
    throw new Error(
      `GLB texture (${role}) uses non-identity KHR_texture_transform (offset=${JSON.stringify(off)}, scale=${JSON.stringify(scale)}, rotation=${rot}), which cannot be baked without UV remapping`,
    );
  }
}

/**
 * Extracts all PBR materials and their embedded PNG textures + factors from a GLB 2.0 binary buffer.
 */
export function extractGlbPbrMaterials(rawGlb) {
  const buf = rawGlb instanceof Uint8Array ? rawGlb : new Uint8Array(rawGlb);
  if (buf.byteLength < 20) throw new Error("GLB buffer too short");
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("Invalid GLB magic (expected glTF)");
  const version = dv.getUint32(4, true);
  if (version !== 2) throw new Error(`Unsupported GLB version ${version} (expected 2)`);
  const totalLen = dv.getUint32(8, true);
  if (totalLen > buf.byteLength) throw new Error(`Truncated GLB (${buf.byteLength} < header ${totalLen})`);

  let jsonChunk = null;
  let binChunk = null;
  let pos = 12;
  while (pos + 8 <= totalLen) {
    const chunkLen = dv.getUint32(pos, true);
    const chunkType = dv.getUint32(pos + 4, true);
    const start = pos + 8;
    const end = start + chunkLen;
    if (end > totalLen) throw new Error("Truncated GLB chunk");
    if (chunkType === 0x4e4f534a && !jsonChunk) {
      jsonChunk = buf.subarray(start, end);
    } else if (chunkType === 0x004e4942 && !binChunk) {
      binChunk = buf.subarray(start, end);
    }
    pos = end;
  }
  if (!jsonChunk) throw new Error("GLB missing JSON chunk");

  let gltf;
  try {
    gltf = JSON.parse(new TextDecoder("utf-8").decode(jsonChunk));
  } catch (err) {
    throw new Error(`Invalid GLB JSON chunk: ${err.message}`);
  }
  const materials = Array.isArray(gltf.materials) ? gltf.materials : [];
  const textures = Array.isArray(gltf.textures) ? gltf.textures : [];
  const images = Array.isArray(gltf.images) ? gltf.images : [];
  const bufferViews = Array.isArray(gltf.bufferViews) ? gltf.bufferViews : [];

  const decodedImageCache = new Map();

  function resolveTextureImage(texInfo, role) {
    if (texInfo == null) return null;
    if (typeof texInfo !== "object" || !Number.isInteger(texInfo.index) || texInfo.index < 0 || texInfo.index >= textures.length) {
      throw new Error(`GLB texture reference (${role}) has invalid index ${String(texInfo?.index)}`);
    }
    assertNoNonIdentityTextureTransform(texInfo, role);
    const tex = textures[texInfo.index];
    if (!tex || !Number.isInteger(tex.source) || tex.source < 0 || tex.source >= images.length) {
      throw new Error(`GLB texture[${texInfo.index}] (${role}) references invalid image source ${String(tex?.source)}`);
    }
    const imgIdx = tex.source;
    if (decodedImageCache.has(imgIdx)) return decodedImageCache.get(imgIdx);
    const img = images[imgIdx];
    if (!img || typeof img !== "object") {
      throw new Error(`GLB image[${imgIdx}] (${role}) is missing`);
    }

    let imgBytes = null;
    if (img.bufferView !== undefined) {
      if (!Number.isInteger(img.bufferView) || img.bufferView < 0 || img.bufferView >= bufferViews.length) {
        throw new Error(`GLB image[${imgIdx}] (${role}) references invalid bufferView ${String(img.bufferView)}`);
      }
      const bv = bufferViews[img.bufferView];
      if (!bv || !binChunk) throw new Error(`GLB image[${imgIdx}] (${role}) references missing bufferView/BIN`);
      if (bv.buffer !== undefined && bv.buffer !== 0) {
        throw new Error(`GLB image[${imgIdx}] (${role}) bufferView targets non-embedded buffer[${bv.buffer}]`);
      }
      const off = bv.byteOffset ?? 0;
      const len = bv.byteLength;
      if (!Number.isInteger(off) || off < 0 || !Number.isInteger(len) || len <= 0 || off + len > binChunk.byteLength) {
        throw new Error(`GLB image[${imgIdx}] (${role}) bufferView bounds [${off}, ${off + len}] out of BIN range (${binChunk.byteLength})`);
      }
      imgBytes = binChunk.subarray(off, off + len);
    } else if (typeof img.uri === "string" && img.uri.startsWith("data:")) {
      const comma = img.uri.indexOf(",");
      if (comma < 0) throw new Error(`Invalid data URI on GLB image[${imgIdx}] (${role})`);
      const header = img.uri.slice(0, comma);
      const payload = img.uri.slice(comma + 1);
      imgBytes = header.includes(";base64")
        ? new Uint8Array(Buffer.from(payload, "base64"))
        : new Uint8Array(Buffer.from(decodeURIComponent(payload), "binary"));
    } else {
      throw new Error(`GLB image[${imgIdx}] (${role}) uses external or missing URI "${String(img.uri)}" (not embedded)`);
    }

    if (!isPngBytes(imgBytes)) {
      const mime = img.mimeType || "unknown";
      throw new Error(
        `GLB image[${imgIdx}] (${role}, mime=${mime}) is not PNG; hull-ntc zero-dep extractor requires embedded PNG textures`,
      );
    }
    const decoded = decodePng(imgBytes);
    decodedImageCache.set(imgIdx, decoded);
    return decoded;
  }

  const emittedNames = new Set();
  return materials.map((mat, index) => {
    const baseName = sanitizeSlug(mat?.name, `material_${index}`);
    let name = baseName;
    if (emittedNames.has(name)) {
      let suffix = 2;
      while (emittedNames.has(`${baseName}_${suffix}`)) suffix += 1;
      name = `${baseName}_${suffix}`;
    }
    emittedNames.add(name);

    const pbr = mat?.pbrMetallicRoughness ?? {};
    const albedo = resolveTextureImage(pbr.baseColorTexture, `${name}.baseColor`);
    const orm = resolveTextureImage(pbr.metallicRoughnessTexture, `${name}.metallicRoughness`);
    const normal = resolveTextureImage(mat?.normalTexture, `${name}.normal`);
    const occTex = resolveTextureImage(mat?.occlusionTexture, `${name}.occlusion`);

    const sameOccAsOrm =
      pbr.metallicRoughnessTexture &&
      mat?.occlusionTexture &&
      pbr.metallicRoughnessTexture.index === mat.occlusionTexture.index;

    const baseColorFactor = Array.isArray(pbr.baseColorFactor) ? pbr.baseColorFactor : [1, 1, 1, 1];
    const roughnessFactor = typeof pbr.roughnessFactor === "number" ? pbr.roughnessFactor : 1.0;
    const metallicFactor = typeof pbr.metallicFactor === "number" ? pbr.metallicFactor : 1.0;
    const normalScale = typeof mat?.normalTexture?.scale === "number" ? mat.normalTexture.scale : 1.0;
    const occlusionStrength = typeof mat?.occlusionTexture?.strength === "number" ? mat.occlusionTexture.strength : 1.0;

    return {
      index,
      name,
      maps: {
        albedo: albedo ?? [1.0, 1.0, 1.0],
        normal,
        ao: sameOccAsOrm ? null : occTex,
        roughness: orm ? null : roughnessFactor,
        metallic: orm ? null : metallicFactor,
        orm,
      },
      factors: {
        baseColorFactor,
        roughnessFactor: orm ? roughnessFactor : 1.0,
        metallicFactor: orm ? metallicFactor : 1.0,
        normalScale,
        occlusionStrength,
        ormHasAo: Boolean(sameOccAsOrm),
      },
    };
  });
}
