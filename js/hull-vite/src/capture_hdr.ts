// Linear HDR & sub-frame temporal accumulation and display-referred AgX / sRGB resolve.
// Ensures sub-frame motion blur and multi-SPP accumulation NEVER average gamma-encoded pixels.

import { agxTonemapSrgb, float16ToFloat32, linearToSrgb, srgbToLinear } from "@hull-lang/sdk";

export type HdrTonemapMode = "agx" | "srgb" | "none";

const SRGB_TO_LINEAR_LUT = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i += 1) {
    lut[i] = srgbToLinear(i / 255);
  }
  return lut;
})();

const FLOAT16_LUT = (() => {
  const lut = new Float32Array(65536);
  for (let i = 0; i < 65536; i += 1) {
    const v = float16ToFloat32(i);
    lut[i] = Number.isFinite(v) ? v : 0;
  }
  return lut;
})();

/**
 * Adds one WebGPU readback frame (256-byte row-aligned) into a linear Float32 RGBA accumulator.
 * For `rgba16float`, decodes IEEE-754 binary16 directly in linear light.
 * For `rgba8unorm`, converts sRGB bytes to linear via LUT before summing.
 */
export function accumulateAlignedSubframe(
  accum: Float32Array,
  mapped: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
  isHdr: boolean,
): void {
  if (isHdr) {
    const dv = new DataView(mapped.buffer, mapped.byteOffset, mapped.byteLength);
    for (let y = 0; y < height; y += 1) {
      const rowOff = y * bytesPerRow;
      let dst = y * width * 4;
      for (let x = 0; x < width; x += 1) {
        const src = rowOff + x * 8;
        accum[dst] = (accum[dst] ?? 0) + (FLOAT16_LUT[dv.getUint16(src, true)] ?? 0);
        accum[dst + 1] = (accum[dst + 1] ?? 0) + (FLOAT16_LUT[dv.getUint16(src + 2, true)] ?? 0);
        accum[dst + 2] = (accum[dst + 2] ?? 0) + (FLOAT16_LUT[dv.getUint16(src + 4, true)] ?? 0);
        accum[dst + 3] = (accum[dst + 3] ?? 0) + (FLOAT16_LUT[dv.getUint16(src + 6, true)] ?? 1);
        dst += 4;
      }
    }
    return;
  }

  for (let y = 0; y < height; y += 1) {
    const rowOff = y * bytesPerRow;
    let dst = y * width * 4;
    for (let x = 0; x < width; x += 1) {
      const src = rowOff + x * 4;
      accum[dst] = (accum[dst] ?? 0) + (SRGB_TO_LINEAR_LUT[mapped[src] ?? 0] ?? 0);
      accum[dst + 1] = (accum[dst + 1] ?? 0) + (SRGB_TO_LINEAR_LUT[mapped[src + 1] ?? 0] ?? 0);
      accum[dst + 2] = (accum[dst + 2] ?? 0) + (SRGB_TO_LINEAR_LUT[mapped[src + 2] ?? 0] ?? 0);
      accum[dst + 3] = (accum[dst + 3] ?? 0) + (mapped[src + 3] ?? 255) / 255;
      dst += 4;
    }
  }
}

function mapDisplayRgb(
  r: number,
  g: number,
  b: number,
  isHdr: boolean,
  tonemap: HdrTonemapMode,
  exposure: number,
): readonly [number, number, number] {
  if (!isHdr) {
    return [linearToSrgb(r), linearToSrgb(g), linearToSrgb(b)];
  }
  if (tonemap === "agx") {
    return agxTonemapSrgb(r, g, b, exposure);
  }
  if (tonemap === "srgb") {
    const e = Number.isFinite(exposure) ? Math.max(exposure, 0.0001) : 1.0;
    return [linearToSrgb(r * e), linearToSrgb(g * e), linearToSrgb(b * e)];
  }
  const c = (v: number): number => Math.max(0, Math.min(1, Number.isFinite(v) ? v : 0));
  return [c(r), c(g), c(b)];
}

/** Resolves linear Float32 accumulator into tightly packed RGBA8 bytes (`width * height * 4`). */
export function resolveAccumToRgba8(
  accum: Float32Array,
  dst: Uint8Array,
  subframes: number,
  isHdr: boolean,
  tonemap: HdrTonemapMode,
  exposure: number,
): void {
  const inv = 1 / Math.max(1, subframes);
  const pixelCount = dst.byteLength >>> 2;
  for (let i = 0; i < pixelCount; i += 1) {
    const off = i * 4;
    const [r, g, b] = mapDisplayRgb(
      (accum[off] ?? 0) * inv,
      (accum[off + 1] ?? 0) * inv,
      (accum[off + 2] ?? 0) * inv,
      isHdr,
      tonemap,
      exposure,
    );
    const a = Math.max(0, Math.min(1, (accum[off + 3] ?? 1) * inv));
    dst[off] = Math.round(r * 255);
    dst[off + 1] = Math.round(g * 255);
    dst[off + 2] = Math.round(b * 255);
    dst[off + 3] = Math.round(a * 255);
  }
}

/** Resolves linear Float32 accumulator into tightly packed 16-bit RGB48LE bytes (`width * height * 6`) for 10-bit encode. */
export function resolveAccumToRgb48Le(
  accum: Float32Array,
  dst: Uint8Array,
  subframes: number,
  isHdr: boolean,
  tonemap: HdrTonemapMode,
  exposure: number,
): void {
  const inv = 1 / Math.max(1, subframes);
  const pixelCount = Math.floor(dst.byteLength / 6);
  const dv = new DataView(dst.buffer, dst.byteOffset, dst.byteLength);
  for (let i = 0; i < pixelCount; i += 1) {
    const src = i * 4;
    const out = i * 6;
    const [r, g, b] = mapDisplayRgb(
      (accum[src] ?? 0) * inv,
      (accum[src + 1] ?? 0) * inv,
      (accum[src + 2] ?? 0) * inv,
      isHdr,
      tonemap,
      exposure,
    );
    dv.setUint16(out, Math.round(r * 65535), true);
    dv.setUint16(out + 2, Math.round(g * 65535), true);
    dv.setUint16(out + 4, Math.round(b * 65535), true);
  }
}
