// GPU-side scene-linear HDR/SDR sub-frame accumulation and display-referred AgX / sRGB / RGB48LE resolve.
// Eliminates per-subframe GPU->CPU readbacks and CPU float16/AgX loops on real WebGPU (Dawn/Metal/Vulkan)
// devices while preserving <= 1 LSB color parity and exact RGB48LE binary packing with `capture_hdr.ts`.

import type {
  HeadlessCommandEncoderLike,
  HeadlessDeviceLike,
  HeadlessReadbackBufferLike,
} from "./capture";
import type { HdrTonemapMode } from "./capture_hdr";

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

const DEFAULT_MAX_STORAGE_BINDING = 134_217_728; // Core WebGPU 128 MiB
const DEFAULT_MAX_BUFFER_SIZE = 268_435_456; // Core WebGPU 256 MiB
const DEFAULT_MAX_WORKGROUPS_PER_DIM = 65_535; // Core WebGPU limit

export const GPU_TEXTURE_USAGE_TEXTURE_BINDING = 0x04;

export type GpuResolveFormat = "rgba8" | "rgb48le";

/** Exported for offline `hull check --wgsl --json` verification in tests. */
export const GPU_FRAME_ACCUM_WGSL = /* wgsl */ `
struct AccumParams {
  width: u32,
  height: u32,
  subframe_index: u32,
  subframe_count: u32,
  is_hdr: u32,
  tonemap_mode: u32,
  exposure: f32,
  pad0: u32,
}

@group(0) @binding(0) var<uniform> params: AccumParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> accum_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_u32: array<u32>;

fn sanitize_f32(v: f32, fallback: f32) -> f32 {
  let bits = bitcast<u32>(v);
  let non_finite = (bits & 0x7f800000u) == 0x7f800000u;
  return select(v, fallback, non_finite);
}

fn srgb_to_linear_ch(c_in: f32) -> f32 {
  let c = clamp(sanitize_f32(c_in, 0.0), 0.0, 1.0);
  if (c <= 0.04045) {
    return c / 12.92;
  }
  return pow((c + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb_ch(c_in: f32) -> f32 {
  let c = clamp(sanitize_f32(c_in, 0.0), 0.0, 1.0);
  if (c <= 0.0031308) {
    return c * 12.92;
  }
  return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn agx_sigmoid(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return x4 * x2 * 15.5 - x4 * x * 40.14 + x4 * 31.96 - x2 * x * 6.868 + x2 * 0.4298 + x * 0.1191 - vec3<f32>(0.00232);
}

fn agx_tonemap_linear(rgb: vec3<f32>, exposure: f32) -> vec3<f32> {
  let e = max(sanitize_f32(exposure, 1.0), 0.0001);
  let v = max(vec3<f32>(sanitize_f32(rgb.x, 0.0), sanitize_f32(rgb.y, 0.0), sanitize_f32(rgb.z, 0.0)), vec3<f32>(0.0)) * e;
  let ir = 0.84247906 * v.x + 0.07843360 * v.y + 0.07922375 * v.z;
  let ig = 0.04232824 * v.x + 0.87846864 * v.y + 0.07916613 * v.z;
  let ib = 0.04237565 * v.x + 0.07843360 * v.y + 0.87914297 * v.z;
  let inv_span: f32 = 1.0 / 16.5;
  let min_ev: f32 = -12.47393;
  let lr = clamp((log2(max(ir, 1e-10)) - min_ev) * inv_span, 0.0, 1.0);
  let lg = clamp((log2(max(ig, 1e-10)) - min_ev) * inv_span, 0.0, 1.0);
  let lb = clamp((log2(max(ib, 1e-10)) - min_ev) * inv_span, 0.0, 1.0);
  let s = agx_sigmoid(vec3<f32>(lr, lg, lb));
  let or_c = clamp(1.19687901 * s.x - 0.09802088 * s.y - 0.09902974 * s.z, 0.0, 1.0);
  let og_c = clamp(-0.05289685 * s.x + 1.15190313 * s.y - 0.09896118 * s.z, 0.0, 1.0);
  let ob_c = clamp(-0.05297164 * s.x - 0.09804345 * s.y + 1.15107367 * s.z, 0.0, 1.0);
  return vec3<f32>(pow(or_c, 2.2), pow(og_c, 2.2), pow(ob_c, 2.2));
}

fn map_display_rgb(rgb: vec3<f32>) -> vec3<f32> {
  if (params.is_hdr == 0u) {
    return vec3<f32>(linear_to_srgb_ch(rgb.x), linear_to_srgb_ch(rgb.y), linear_to_srgb_ch(rgb.z));
  }
  if (params.tonemap_mode == 0u) {
    let lin = agx_tonemap_linear(rgb, params.exposure);
    return vec3<f32>(linear_to_srgb_ch(lin.x), linear_to_srgb_ch(lin.y), linear_to_srgb_ch(lin.z));
  }
  if (params.tonemap_mode == 1u) {
    let e = max(sanitize_f32(params.exposure, 1.0), 0.0001);
    return vec3<f32>(linear_to_srgb_ch(rgb.x * e), linear_to_srgb_ch(rgb.y * e), linear_to_srgb_ch(rgb.z * e));
  }
  return vec3<f32>(
    clamp(sanitize_f32(rgb.x, 0.0), 0.0, 1.0),
    clamp(sanitize_f32(rgb.y, 0.0), 0.0, 1.0),
    clamp(sanitize_f32(rgb.z, 0.0), 0.0, 1.0),
  );
}

@compute @workgroup_size(8, 8, 1)
fn accumulate_subframe(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let raw = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
  var val = vec4<f32>(
    sanitize_f32(raw.x, 0.0),
    sanitize_f32(raw.y, 0.0),
    sanitize_f32(raw.z, 0.0),
    sanitize_f32(raw.w, 0.0),
  );
  if (params.is_hdr == 0u) {
    val = vec4<f32>(srgb_to_linear_ch(val.x), srgb_to_linear_ch(val.y), srgb_to_linear_ch(val.z), clamp(val.w, 0.0, 1.0));
  }
  let idx = gid.y * params.width + gid.x;
  if (params.subframe_index == 0u) {
    accum_buf[idx] = val;
  } else {
    accum_buf[idx] = accum_buf[idx] + val;
  }
}

@compute @workgroup_size(8, 8, 1)
fn resolve_rgba8(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  let i = gid.y * params.width + gid.x;
  let inv = 1.0 / f32(max(params.subframe_count, 1u));
  let avg = accum_buf[i] * inv;
  let rgb = map_display_rgb(avg.xyz);
  let a = clamp(sanitize_f32(avg.w, 0.0), 0.0, 1.0);
  let r8 = u32(clamp(floor(rgb.x * 255.0 + 0.5), 0.0, 255.0));
  let g8 = u32(clamp(floor(rgb.y * 255.0 + 0.5), 0.0, 255.0));
  let b8 = u32(clamp(floor(rgb.z * 255.0 + 0.5), 0.0, 255.0));
  let a8 = u32(clamp(floor(a * 255.0 + 0.5), 0.0, 255.0));
  out_u32[i] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}

@compute @workgroup_size(64, 1, 1)
fn resolve_rgb48le(
  @builtin(workgroup_id) wgid: vec3<u32>,
  @builtin(num_workgroups) num_wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let pair_count = (params.width * params.height) / 2u;
  let pair = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;
  if (pair >= pair_count) {
    return;
  }
  let inv = 1.0 / f32(max(params.subframe_count, 1u));
  let i0 = pair * 2u;
  let i1 = i0 + 1u;
  let rgb0 = map_display_rgb((accum_buf[i0] * inv).xyz);
  let rgb1 = map_display_rgb((accum_buf[i1] * inv).xyz);
  let r0 = u32(clamp(floor(rgb0.x * 65535.0 + 0.5), 0.0, 65535.0));
  let g0 = u32(clamp(floor(rgb0.y * 65535.0 + 0.5), 0.0, 65535.0));
  let b0 = u32(clamp(floor(rgb0.z * 65535.0 + 0.5), 0.0, 65535.0));
  let r1 = u32(clamp(floor(rgb1.x * 65535.0 + 0.5), 0.0, 65535.0));
  let g1 = u32(clamp(floor(rgb1.y * 65535.0 + 0.5), 0.0, 65535.0));
  let b1 = u32(clamp(floor(rgb1.z * 65535.0 + 0.5), 0.0, 65535.0));
  let base = pair * 3u;
  out_u32[base] = r0 | (g0 << 16u);
  out_u32[base + 1u] = b0 | (r1 << 16u);
  out_u32[base + 2u] = g1 | (b1 << 16u);
}
`;

export interface GpuFrameAccumulator {
  readonly outByteLength: number;
  readonly resolveDispatch: readonly [number, number];
  writeSubframeParams(subframeIndex: number): void;
  encodeAccumulate(encoder: HeadlessCommandEncoderLike): void;
  encodeResolveTo(encoder: HeadlessCommandEncoderLike, dstReadback: HeadlessReadbackBufferLike): void;
  dispose(): void;
}

/** Computes a 2D dispatch grid strictly within WebGPU's `maxWorkgroupsPerDim` limit. */
export function computeResolveDispatch2D(
  width: number,
  height: number,
  outputFormat: GpuResolveFormat,
  maxWorkgroupsPerDim = DEFAULT_MAX_WORKGROUPS_PER_DIM,
): readonly [number, number] {
  const cap = Math.max(1, Math.floor(maxWorkgroupsPerDim));
  if (outputFormat === "rgba8") {
    return [Math.ceil(width / 8), Math.ceil(height / 8)];
  }
  const totalPairs = Math.floor((width * height) / 2);
  const totalWg = Math.max(1, Math.ceil(totalPairs / 64));
  const wgX = Math.min(totalWg, cap);
  const wgY = Math.ceil(totalWg / wgX);
  return [wgX, wgY];
}

export function supportsGpuFrameAccumulator(
  device: HeadlessDeviceLike,
  width: number,
  height: number,
  outputFormat: GpuResolveFormat,
): boolean {
  if (
    typeof device.createComputePipeline !== "function" ||
    typeof device.createShaderModule !== "function" ||
    typeof device.createBindGroup !== "function"
  ) {
    return false;
  }
  const pixelCount = width * height;
  if (pixelCount <= 0 || (outputFormat === "rgb48le" && pixelCount % 2 !== 0)) {
    return false;
  }
  const accumBytes = Math.max(16, pixelCount * 16);
  const outBytes = outputFormat === "rgb48le" ? pixelCount * 6 : pixelCount * 4;
  const maxStorageBinding = device.limits?.maxStorageBufferBindingSize ?? DEFAULT_MAX_STORAGE_BINDING;
  const maxBufferSize = device.limits?.maxBufferSize ?? DEFAULT_MAX_BUFFER_SIZE;
  const maxWgPerDim = device.limits?.maxComputeWorkgroupsPerDimension ?? DEFAULT_MAX_WORKGROUPS_PER_DIM;
  if (
    accumBytes > maxStorageBinding ||
    accumBytes > maxBufferSize ||
    outBytes > maxStorageBinding ||
    outBytes > maxBufferSize
  ) {
    return false;
  }
  const [rwgX, rwgY] = computeResolveDispatch2D(width, height, outputFormat, maxWgPerDim);
  if (
    Math.ceil(width / 8) > maxWgPerDim ||
    Math.ceil(height / 8) > maxWgPerDim ||
    rwgX > maxWgPerDim ||
    rwgY > maxWgPerDim
  ) {
    return false;
  }
  // Probe command encoder capability before enabling GPU path so partial mock devices fall back cleanly.
  const probeEnc = device.createCommandEncoder();
  const hasEncoderOps =
    typeof probeEnc.beginComputePass === "function" && typeof probeEnc.copyBufferToBuffer === "function";
  probeEnc.finish();
  return hasEncoderOps;
}

function tonemapToU32(tonemap: HdrTonemapMode): number {
  if (tonemap === "agx") return 0;
  if (tonemap === "srgb") return 1;
  return 2;
}

export function createGpuFrameAccumulator(opts: {
  readonly device: HeadlessDeviceLike;
  readonly colorView: GPUTextureView;
  readonly width: number;
  readonly height: number;
  readonly subframes: number;
  readonly isHdr: boolean;
  readonly tonemap: HdrTonemapMode;
  readonly exposure: number;
  readonly outputFormat: GpuResolveFormat;
}): GpuFrameAccumulator {
  const { device, colorView, width, height, subframes, isHdr, tonemap, exposure, outputFormat } = opts;
  if (typeof device.createComputePipeline !== "function") {
    throw new Error("GpuFrameAccumulator requires device.createComputePipeline");
  }
  const pixelCount = width * height;
  if (outputFormat === "rgb48le" && pixelCount % 2 !== 0) {
    throw new RangeError(`GpuFrameAccumulator rgb48le requires even pixel count (got ${width}x${height})`);
  }
  const outByteLength = outputFormat === "rgb48le" ? pixelCount * 6 : pixelCount * 4;
  const maxWgPerDim = device.limits?.maxComputeWorkgroupsPerDimension ?? DEFAULT_MAX_WORKGROUPS_PER_DIM;
  const resolveDispatch = computeResolveDispatch2D(width, height, outputFormat, maxWgPerDim);
  const owned: HeadlessReadbackBufferLike[] = [];

  let paramsBuf: HeadlessReadbackBufferLike;
  let accumBuf: HeadlessReadbackBufferLike;
  let outBuf: HeadlessReadbackBufferLike;
  let accumPipeline: GPUComputePipeline;
  let resolvePipeline: GPUComputePipeline;
  let accumBg: GPUBindGroup;
  let resolveBg: GPUBindGroup;

  try {
    paramsBuf = device.createBuffer({ label: "hull-accum-params", size: 32, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(paramsBuf);
    accumBuf = device.createBuffer({
      label: "hull-accum-linear",
      size: Math.max(16, pixelCount * 16),
      usage: BUF_STORAGE,
    });
    owned.push(accumBuf);
    outBuf = device.createBuffer({
      label: "hull-accum-out",
      size: Math.max(4, outByteLength),
      usage: BUF_STORAGE | BUF_COPY_SRC,
    });
    owned.push(outBuf);

    const module = device.createShaderModule({ label: "hull-gpu-accum", code: GPU_FRAME_ACCUM_WGSL });
    accumPipeline = device.createComputePipeline({
      label: "hull-accum-subframe",
      layout: "auto",
      compute: { module, entryPoint: "accumulate_subframe" },
    });
    resolvePipeline = device.createComputePipeline({
      label: `hull-resolve-${outputFormat}`,
      layout: "auto",
      compute: { module, entryPoint: outputFormat === "rgb48le" ? "resolve_rgb48le" : "resolve_rgba8" },
    });

    accumBg = device.createBindGroup({
      label: "hull-accum-bg",
      layout: accumPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 1, resource: colorView },
        { binding: 2, resource: { buffer: accumBuf } },
      ],
    });
    resolveBg = device.createBindGroup({
      label: "hull-resolve-bg",
      layout: resolvePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuf } },
        { binding: 2, resource: { buffer: accumBuf } },
        { binding: 3, resource: { buffer: outBuf } },
      ],
    });
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i -= 1) {
      try {
        owned[i]?.destroy();
      } catch {
        // transactional rollback
      }
    }
    throw err;
  }

  const paramsBytes = new ArrayBuffer(32);
  const paramsU32 = new Uint32Array(paramsBytes);
  const paramsF32 = new Float32Array(paramsBytes);
  paramsU32[0] = width >>> 0;
  paramsU32[1] = height >>> 0;
  paramsU32[3] = Math.max(1, subframes) >>> 0;
  paramsU32[4] = isHdr ? 1 : 0;
  paramsU32[5] = tonemapToU32(tonemap);
  paramsF32[6] = Number.isFinite(exposure) ? exposure : 1.0;
  paramsU32[7] = 0;

  let disposed = false;
  const wgX = Math.ceil(width / 8);
  const wgY = Math.ceil(height / 8);

  return {
    outByteLength,
    resolveDispatch,
    writeSubframeParams(subframeIndex: number): void {
      if (disposed) return;
      paramsU32[2] = subframeIndex >>> 0;
      device.queue.writeBuffer(paramsBuf, 0, paramsBytes);
    },
    encodeAccumulate(encoder: HeadlessCommandEncoderLike): void {
      if (disposed || typeof encoder.beginComputePass !== "function") {
        throw new Error("GpuFrameAccumulator requires encoder.beginComputePass");
      }
      const pass = encoder.beginComputePass({ label: "hull-accum-subframe" });
      pass.setPipeline(accumPipeline);
      pass.setBindGroup(0, accumBg);
      pass.dispatchWorkgroups(wgX, wgY, 1);
      pass.end();
    },
    encodeResolveTo(encoder: HeadlessCommandEncoderLike, dstReadback: HeadlessReadbackBufferLike): void {
      if (
        disposed ||
        typeof encoder.beginComputePass !== "function" ||
        typeof encoder.copyBufferToBuffer !== "function"
      ) {
        throw new Error("GpuFrameAccumulator requires encoder.beginComputePass and encoder.copyBufferToBuffer");
      }
      const pass = encoder.beginComputePass({ label: `hull-resolve-${outputFormat}` });
      pass.setPipeline(resolvePipeline);
      pass.setBindGroup(0, resolveBg);
      pass.dispatchWorkgroups(resolveDispatch[0], resolveDispatch[1], 1);
      pass.end();
      encoder.copyBufferToBuffer(outBuf, 0, dstReadback, 0, outByteLength);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      for (let i = owned.length - 1; i >= 0; i -= 1) {
        owned[i]?.destroy();
      }
    },
  };
}
