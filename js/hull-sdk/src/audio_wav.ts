// Zero-dependency deterministic RIFF/WAVE PCM & IEEE-float32 encoder and decoder.
// Works identically in browsers, Node, and Bun with fail-fast validation.

export type WavEncodingFormat = "pcm16" | "pcm24" | "float32";

export interface WavEncodeOptions {
  readonly sampleRate: number;
  readonly channels: number;
}

export interface DecodedWav {
  readonly sampleRate: number;
  readonly channels: number;
  readonly bitDepth: 16 | 24 | 32;
  readonly format: WavEncodingFormat;
  readonly frames: number;
  readonly durationSec: number;
  /** Optional WAVE_FORMAT_EXTENSIBLE speaker channel mask when present. */
  readonly channelMask?: number;
  /** Interleaved float32 samples normalized to [-1, 1] (or unclipped float values for float32). */
  readonly samples: Float32Array;
}

const WAV_FMT_PCM = 1;
const WAV_FMT_IEEE_FLOAT = 3;
const WAV_FMT_EXTENSIBLE = 0xfffe;

function validateEncodeInputs(
  samples: Float32Array | readonly number[],
  opts: WavEncodeOptions,
): { readonly sampleRate: number; readonly channels: number; readonly frames: number } {
  const { sampleRate, channels } = opts;
  if (!Number.isInteger(sampleRate) || sampleRate <= 0) {
    throw new RangeError(`Invalid WAV sampleRate: ${sampleRate}`);
  }
  if (!Number.isInteger(channels) || channels <= 0 || channels > 8) {
    throw new RangeError(`Invalid WAV channels: ${channels} (expected integer 1..8)`);
  }
  if (samples.length % channels !== 0) {
    throw new RangeError(
      `Interleaved sample count (${samples.length}) must be a multiple of channels (${channels})`,
    );
  }
  return { sampleRate, channels, frames: samples.length / channels };
}

function writeAscii(dst: Uint8Array, offset: number, text: string): void {
  for (let i = 0; i < text.length; i += 1) {
    dst[offset + i] = text.charCodeAt(i) & 0x7f;
  }
}

function writeWavHeader(
  out: Uint8Array,
  audioFormat: number,
  channels: number,
  sampleRate: number,
  bitsPerSample: number,
  dataBytes: number,
  padByte: number,
): void {
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  const blockAlign = channels * (bitsPerSample >>> 3);
  const byteRate = sampleRate * blockAlign;
  writeAscii(out, 0, "RIFF");
  dv.setUint32(4, 36 + dataBytes + padByte, true);
  writeAscii(out, 8, "WAVE");
  writeAscii(out, 12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, audioFormat, true);
  dv.setUint16(22, channels, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, byteRate, true);
  dv.setUint16(32, blockAlign, true);
  dv.setUint16(34, bitsPerSample, true);
  writeAscii(out, 36, "data");
  dv.setUint32(40, dataBytes, true);
}

function clampUnit(x: number): number {
  if (!Number.isFinite(x)) return 0;
  if (x <= -1) return -1;
  if (x >= 1) return 1;
  return x;
}

/** Encodes interleaved float samples in [-1, 1] into a 16-bit signed PCM RIFF/WAVE buffer. */
export function encodeWavPcm16(
  samples: Float32Array | readonly number[],
  opts: WavEncodeOptions,
): Uint8Array {
  const { sampleRate, channels } = validateEncodeInputs(samples, opts);
  const dataBytes = samples.length * 2;
  const out = new Uint8Array(44 + dataBytes);
  writeWavHeader(out, WAV_FMT_PCM, channels, sampleRate, 16, dataBytes, 0);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < samples.length; i += 1) {
    const s = clampUnit(samples[i] ?? 0);
    const q = s < 0 ? Math.round(s * 32768) : Math.round(s * 32767);
    dv.setInt16(44 + i * 2, Math.max(-32768, Math.min(32767, q)), true);
  }
  return out;
}

/** Encodes interleaved float samples in [-1, 1] into a 24-bit signed PCM RIFF/WAVE buffer (RIFF word-aligned). */
export function encodeWavPcm24(
  samples: Float32Array | readonly number[],
  opts: WavEncodeOptions,
): Uint8Array {
  const { sampleRate, channels } = validateEncodeInputs(samples, opts);
  const dataBytes = samples.length * 3;
  const padByte = dataBytes & 1;
  const out = new Uint8Array(44 + dataBytes + padByte);
  writeWavHeader(out, WAV_FMT_PCM, channels, sampleRate, 24, dataBytes, padByte);
  for (let i = 0; i < samples.length; i += 1) {
    const s = clampUnit(samples[i] ?? 0);
    const q = Math.max(-8388608, Math.min(8388607, s < 0 ? Math.round(s * 8388608) : Math.round(s * 8388607)));
    const off = 44 + i * 3;
    out[off] = q & 0xff;
    out[off + 1] = (q >> 8) & 0xff;
    out[off + 2] = (q >> 16) & 0xff;
  }
  return out;
}

/** Encodes interleaved float32 samples into a lossless 32-bit IEEE float RIFF/WAVE buffer. */
export function encodeWavFloat32(
  samples: Float32Array | readonly number[],
  opts: WavEncodeOptions,
): Uint8Array {
  const { sampleRate, channels } = validateEncodeInputs(samples, opts);
  const dataBytes = samples.length * 4;
  const out = new Uint8Array(44 + dataBytes);
  writeWavHeader(out, WAV_FMT_IEEE_FLOAT, channels, sampleRate, 32, dataBytes, 0);
  const dv = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < samples.length; i += 1) {
    const v = samples[i] ?? 0;
    dv.setFloat32(44 + i * 4, Number.isFinite(v) ? v : 0, true);
  }
  return out;
}

function readTag(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(
    bytes[offset] ?? 0,
    bytes[offset + 1] ?? 0,
    bytes[offset + 2] ?? 0,
    bytes[offset + 3] ?? 0,
  );
}

/** Decodes a standard PCM16, PCM24, or IEEE float32 RIFF/WAVE buffer into interleaved Float32Array. */
export function decodeWav(bytes: Uint8Array): DecodedWav {
  if (bytes.byteLength < 44) {
    throw new Error(`Invalid WAV: buffer too small (${bytes.byteLength} bytes)`);
  }
  if (readTag(bytes, 0) !== "RIFF" || readTag(bytes, 8) !== "WAVE") {
    throw new Error("Invalid WAV: missing RIFF/WAVE signature");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const riffSize = dv.getUint32(4, true);
  if (riffSize < 36 || riffSize + 8 > bytes.byteLength) {
    throw new Error(`Invalid WAV: declared RIFF size (${riffSize}) inconsistent with buffer length (${bytes.byteLength})`);
  }
  const riffEnd = riffSize + 8;

  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let byteRate = 0;
  let blockAlign = 0;
  let bitsPerSample = 0;
  let channelMask: number | undefined;
  let hasFmt = false;
  let dataOffset = -1;
  let dataSize = 0;

  let pos = 12;
  while (pos + 8 <= riffEnd) {
    const id = readTag(bytes, pos);
    const size = dv.getUint32(pos + 4, true);
    const payload = pos + 8;
    if (payload + size > riffEnd) {
      throw new Error(`Invalid WAV: chunk "${id}" exceeds declared RIFF length`);
    }
    if (id === "fmt ") {
      if (size < 16) throw new Error(`Invalid WAV: fmt chunk too small (${size} bytes)`);
      audioFormat = dv.getUint16(payload, true);
      channels = dv.getUint16(payload + 2, true);
      sampleRate = dv.getUint32(payload + 4, true);
      byteRate = dv.getUint32(payload + 8, true);
      blockAlign = dv.getUint16(payload + 12, true);
      bitsPerSample = dv.getUint16(payload + 14, true);
      if (audioFormat === WAV_FMT_EXTENSIBLE && size >= 40) {
        channelMask = dv.getUint32(payload + 20, true);
        audioFormat = dv.getUint16(payload + 24, true);
      }
      hasFmt = true;
    } else if (id === "data") {
      dataOffset = payload;
      dataSize = size;
    }
    if (hasFmt && dataOffset >= 0) break;
    pos = payload + size + (size & 1);
  }

  if (!hasFmt || dataOffset < 0) {
    throw new Error("Invalid WAV: missing fmt or data chunk");
  }
  if (channels <= 0 || sampleRate <= 0) {
    throw new Error(`Invalid WAV fmt parameters: channels=${channels}, sampleRate=${sampleRate}`);
  }

  const bytesPerSample = bitsPerSample >>> 3;
  const expectedBlockAlign = channels * bytesPerSample;
  if (bytesPerSample <= 0 || blockAlign !== expectedBlockAlign) {
    throw new Error(
      `Invalid WAV blockAlign: got ${blockAlign}, expected ${expectedBlockAlign} (channels=${channels}, bitDepth=${bitsPerSample})`,
    );
  }
  if (byteRate !== sampleRate * expectedBlockAlign) {
    throw new Error(
      `Invalid WAV byteRate: got ${byteRate}, expected ${sampleRate * expectedBlockAlign}`,
    );
  }
  if (dataSize % expectedBlockAlign !== 0) {
    throw new Error(
      `Invalid WAV data alignment: dataSize=${dataSize}, channels=${channels}, bitDepth=${bitsPerSample}`,
    );
  }

  const totalSamples = dataSize / bytesPerSample;
  const frames = totalSamples / channels;
  const samples = new Float32Array(totalSamples);
  let format: WavEncodingFormat;
  let bitDepth: 16 | 24 | 32;

  if (audioFormat === WAV_FMT_PCM && bitsPerSample === 16) {
    format = "pcm16";
    bitDepth = 16;
    for (let i = 0; i < totalSamples; i += 1) {
      samples[i] = dv.getInt16(dataOffset + i * 2, true) / 32768;
    }
  } else if (audioFormat === WAV_FMT_PCM && bitsPerSample === 24) {
    format = "pcm24";
    bitDepth = 24;
    for (let i = 0; i < totalSamples; i += 1) {
      const off = dataOffset + i * 3;
      const b0 = bytes[off] ?? 0;
      const b1 = bytes[off + 1] ?? 0;
      const b2 = bytes[off + 2] ?? 0;
      let val = b0 | (b1 << 8) | (b2 << 16);
      if ((val & 0x800000) !== 0) val |= ~0xffffff;
      samples[i] = val / 8388608;
    }
  } else if (audioFormat === WAV_FMT_IEEE_FLOAT && bitsPerSample === 32) {
    format = "float32";
    bitDepth = 32;
    for (let i = 0; i < totalSamples; i += 1) {
      samples[i] = dv.getFloat32(dataOffset + i * 4, true);
    }
  } else {
    throw new Error(
      `Unsupported WAV format: audioFormat=${audioFormat}, bitDepth=${bitsPerSample} (expected PCM 16/24 or IEEE float32)`,
    );
  }

  return {
    sampleRate,
    channels,
    bitDepth,
    format,
    frames,
    durationSec: frames / sampleRate,
    ...(channelMask !== undefined ? { channelMask } : {}),
    samples,
  };
}
