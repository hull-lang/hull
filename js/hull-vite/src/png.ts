// Zero-dependency RGBA8 PNG encoder and WebGPU 256-byte readback row unpacker.

import * as zlib from "node:zlib";

const PNG_SIGNATURE = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

const NATIVE_CRC32: ((data: Uint8Array) => number) | null =
  typeof zlib.crc32 === "function" ? (data) => zlib.crc32(data) >>> 0 : null;

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

export function crc32(bytes: Uint8Array): number {
  if (NATIVE_CRC32) return NATIVE_CRC32(bytes);
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    const idx = (c ^ (bytes[i] ?? 0)) & 0xff;
    c = (CRC_TABLE[idx] ?? 0) ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length, false);
  for (let i = 0; i < 4; i += 1) {
    out[4 + i] = type.charCodeAt(i);
  }
  out.set(data, 8);
  const crcInput = out.subarray(4, 8 + data.length);
  view.setUint32(8 + data.length, crc32(crcInput), false);
  return out;
}

/** Computes WebGPU `copyTextureToBuffer` 256-byte-aligned row stride (`bytesPerPixel`: 4 for RGBA8, 8 for RGBA16F). */
export function alignBytesPerRow(width: number, bytesPerPixel = 4): number {
  if (!Number.isInteger(width) || width <= 0) {
    throw new Error(`Invalid capture width: ${width}`);
  }
  if (!Number.isInteger(bytesPerPixel) || bytesPerPixel <= 0) {
    throw new Error(`Invalid bytesPerPixel: ${bytesPerPixel}`);
  }
  const unaligned = width * bytesPerPixel;
  return Math.ceil(unaligned / 256) * 256;
}

/** Strips 256-byte WebGPU readback padding into tightly packed RGBA8 pixels. */
export function unpackAlignedRgbaRows(
  src: Uint8Array,
  width: number,
  height: number,
  bytesPerRow: number,
): Uint8Array {
  const rowBytes = width * 4;
  if (bytesPerRow < rowBytes) {
    throw new Error(`bytesPerRow (${bytesPerRow}) is smaller than width * 4 (${rowBytes})`);
  }
  if (src.byteLength < bytesPerRow * height) {
    throw new Error(
      `Readback buffer too small: got ${src.byteLength} B, need ${bytesPerRow * height} B`,
    );
  }
  if (bytesPerRow === rowBytes) {
    return src.slice(0, rowBytes * height);
  }
  const packed = new Uint8Array(rowBytes * height);
  for (let y = 0; y < height; y += 1) {
    const srcOff = y * bytesPerRow;
    packed.set(src.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
  }
  return packed;
}

/** Encodes tightly packed RGBA8 pixels (`width * height * 4` bytes) to a standard PNG. */
export function encodeRgbaPng(rgba: Uint8Array, width: number, height: number): Uint8Array {
  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid PNG dimensions: ${width}x${height}`);
  }
  const expected = width * height * 4;
  if (rgba.byteLength !== expected) {
    throw new Error(`RGBA byte length mismatch: expected ${expected}, got ${rgba.byteLength}`);
  }

  const rowBytes = width * 4;
  const raw = new Uint8Array((rowBytes + 1) * height);
  for (let y = 0; y < height; y += 1) {
    const dstOff = y * (rowBytes + 1);
    raw[dstOff] = 0; // Filter type 0 (None)
    const srcOff = y * rowBytes;
    raw.set(rgba.subarray(srcOff, srcOff + rowBytes), dstOff + 1);
  }

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, width, false);
  ihdrView.setUint32(4, height, false);
  ihdr[8] = 8; // Bit depth
  ihdr[9] = 6; // Color type: RGBA
  ihdr[10] = 0; // Compression: deflate
  ihdr[11] = 0; // Filter: adaptive
  ihdr[12] = 0; // Interlace: none

  const compressed = zlib.deflateSync(raw, { level: 6 });
  const ihdrChunk = makeChunk("IHDR", ihdr);
  const idatChunk = makeChunk("IDAT", new Uint8Array(compressed.buffer, compressed.byteOffset, compressed.byteLength));
  const iendChunk = makeChunk("IEND", new Uint8Array(0));

  const out = new Uint8Array(
    PNG_SIGNATURE.length + ihdrChunk.length + idatChunk.length + iendChunk.length,
  );
  let off = 0;
  out.set(PNG_SIGNATURE, off);
  off += PNG_SIGNATURE.length;
  out.set(ihdrChunk, off);
  off += ihdrChunk.length;
  out.set(idatChunk, off);
  off += idatChunk.length;
  out.set(iendChunk, off);
  return out;
}
