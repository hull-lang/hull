// Typed `drawIndexedIndirect` buffer and batch encoder helpers.
// WebGPU indirect indexed draw record layout (20 bytes = 5 words):
//   [0] indexCount: u32
//   [1] instanceCount: u32
//   [2] firstIndex: u32
//   [3] baseVertex: i32
//   [4] firstInstance: u32

import { BUFFER_COPY_DST, BUFFER_STORAGE, type TableBufferLike } from "./graph";

/** WebGPU `GPUBufferUsage.INDIRECT` bitmask without requiring browser globals. */
export const BUFFER_INDIRECT = 0x0100;

/** Byte stride of one WebGPU `drawIndexedIndirect` command record (5 x 4-byte words). */
export const INDIRECT_DRAW_STRIDE_BYTES = 20;

const WORDS_PER_DRAW = 5;

export interface IndirectDrawArgs {
  readonly indexCount: number;
  readonly instanceCount?: number;
  readonly firstIndex?: number;
  readonly baseVertex?: number;
  readonly firstInstance?: number;
}

export interface IndirectDrawBufferOptions {
  readonly label?: string;
  /** Buffer usage bitmask (default: `INDIRECT | STORAGE | COPY_DST`). */
  readonly usage?: number;
}

export interface IndirectDrawQueueLike<TBuffer extends TableBufferLike = GPUBuffer> {
  writeBuffer(
    buffer: TBuffer,
    bufferOffset: number,
    data: ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
}

export interface IndirectDrawDeviceLike<TBuffer extends TableBufferLike = GPUBuffer> {
  createBuffer(descriptor: {
    readonly label?: string;
    readonly size: number;
    readonly usage: number;
  }): TBuffer;
}

export interface IndirectRenderPassLike<TBuffer = GPUBuffer> {
  drawIndexedIndirect(indirectBuffer: TBuffer, indirectOffset: number): void;
}

export interface IndirectDrawBufferHandle<TBuffer extends TableBufferLike = GPUBuffer> {
  readonly buffer: TBuffer;
  readonly maxDraws: number;
  readonly byteLength: number;
  /** Writes a single indexed indirect draw command at `drawIndex`. */
  writeDraw(
    queue: IndirectDrawQueueLike<TBuffer>,
    drawIndex: number,
    args: IndirectDrawArgs,
  ): void;
  /** Writes a contiguous batch of indexed indirect draw commands starting at `firstDraw` (default: 0). */
  writeDraws(
    queue: IndirectDrawQueueLike<TBuffer>,
    draws: readonly IndirectDrawArgs[],
    firstDraw?: number,
  ): void;
  /**
   * Resets `instanceCount` to 0 for the first `count` draws (default: `maxDraws`) in one upload,
   * preserving any CPU-written mesh descriptors (`indexCount`, `firstIndex`, `baseVertex`, `firstInstance`).
   */
  resetCounts(queue: IndirectDrawQueueLike<TBuffer>, count?: number): void;
  /** Idempotently destroys the underlying GPU buffer. */
  dispose(): void;
}

function packDrawRecord(
  u32: Uint32Array,
  i32: Int32Array,
  drawIndex: number,
  args: IndirectDrawArgs,
): void {
  const base = drawIndex * WORDS_PER_DRAW;
  u32[base] = args.indexCount >>> 0;
  u32[base + 1] = (args.instanceCount ?? 1) >>> 0;
  u32[base + 2] = (args.firstIndex ?? 0) >>> 0;
  i32[base + 3] = (args.baseVertex ?? 0) | 0;
  u32[base + 4] = (args.firstInstance ?? 0) >>> 0;
}

/**
 * Allocates a GPU buffer sized for `maxDraws` indexed indirect draw records (`maxDraws * 20` bytes)
 * with `INDIRECT | STORAGE | COPY_DST` usage and zero-allocation staging uploads.
 */
export function createIndirectDrawBuffer<TBuffer extends TableBufferLike = GPUBuffer>(
  device: IndirectDrawDeviceLike<TBuffer>,
  maxDraws: number,
  opts: IndirectDrawBufferOptions = {},
): IndirectDrawBufferHandle<TBuffer> {
  if (!Number.isInteger(maxDraws) || maxDraws <= 0) {
    throw new RangeError(`createIndirectDrawBuffer requires a positive integer maxDraws (got ${maxDraws})`);
  }

  const byteLength = maxDraws * INDIRECT_DRAW_STRIDE_BYTES;
  const usage = opts.usage ?? (BUFFER_INDIRECT | BUFFER_STORAGE | BUFFER_COPY_DST);
  const buffer = device.createBuffer({
    label: opts.label ?? "hull-indirect-draws",
    size: byteLength,
    usage,
  });

  // Reusable CPU shadow staging buffer (zero per-frame heap allocations).
  const stagingBuffer = new ArrayBuffer(byteLength);
  const stagingU32 = new Uint32Array(stagingBuffer);
  const stagingI32 = new Int32Array(stagingBuffer);
  let disposed = false;

  const writeDraw = (
    queue: IndirectDrawQueueLike<TBuffer>,
    drawIndex: number,
    args: IndirectDrawArgs,
  ): void => {
    if (!Number.isInteger(drawIndex) || drawIndex < 0 || drawIndex >= maxDraws) {
      throw new RangeError(`drawIndex ${drawIndex} out of bounds for maxDraws=${maxDraws}`);
    }
    if (disposed) return;
    packDrawRecord(stagingU32, stagingI32, drawIndex, args);
    const byteOffset = drawIndex * INDIRECT_DRAW_STRIDE_BYTES;
    queue.writeBuffer(buffer, byteOffset, stagingBuffer, byteOffset, INDIRECT_DRAW_STRIDE_BYTES);
  };

  const writeDraws = (
    queue: IndirectDrawQueueLike<TBuffer>,
    draws: readonly IndirectDrawArgs[],
    firstDraw = 0,
  ): void => {
    if (!Number.isInteger(firstDraw) || firstDraw < 0) {
      throw new RangeError(`firstDraw must be a non-negative integer (got ${firstDraw})`);
    }
    if (firstDraw + draws.length > maxDraws) {
      throw new RangeError(
        `writeDraws range [${firstDraw}, ${firstDraw + draws.length}) exceeds maxDraws=${maxDraws}`,
      );
    }
    if (disposed || draws.length === 0) return;
    for (let i = 0; i < draws.length; i++) {
      const draw = draws[i];
      if (!draw) continue;
      packDrawRecord(stagingU32, stagingI32, firstDraw + i, draw);
    }
    const byteOffset = firstDraw * INDIRECT_DRAW_STRIDE_BYTES;
    const uploadBytes = draws.length * INDIRECT_DRAW_STRIDE_BYTES;
    queue.writeBuffer(buffer, byteOffset, stagingBuffer, byteOffset, uploadBytes);
  };

  const resetCounts = (queue: IndirectDrawQueueLike<TBuffer>, count = maxDraws): void => {
    if (!Number.isInteger(count) || count < 0 || count > maxDraws) {
      throw new RangeError(`resetCounts count ${count} out of bounds for maxDraws=${maxDraws}`);
    }
    if (disposed || count === 0) return;
    for (let i = 0; i < count; i++) {
      stagingU32[i * WORDS_PER_DRAW + 1] = 0;
    }
    queue.writeBuffer(buffer, 0, stagingBuffer, 0, count * INDIRECT_DRAW_STRIDE_BYTES);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    buffer.destroy();
  };

  return {
    buffer,
    maxDraws,
    byteLength,
    writeDraw,
    writeDraws,
    resetCounts,
    dispose,
  };
}

/**
 * Encodes `drawCount` consecutive `pass.drawIndexedIndirect` commands starting at `firstDraw`
 * (default: 0) with bounds validation against `indirectBuffer.maxDraws`.
 */
export function drawIndexedIndirectBatch<TBuffer extends TableBufferLike = GPUBuffer>(
  pass: IndirectRenderPassLike<TBuffer>,
  indirectBuffer: Pick<IndirectDrawBufferHandle<TBuffer>, "buffer" | "maxDraws">,
  drawCount: number,
  firstDraw = 0,
): void {
  if (!Number.isInteger(firstDraw) || firstDraw < 0) {
    throw new RangeError(`firstDraw must be a non-negative integer (got ${firstDraw})`);
  }
  if (!Number.isInteger(drawCount) || drawCount < 0) {
    throw new RangeError(`drawCount must be a non-negative integer (got ${drawCount})`);
  }
  if (firstDraw + drawCount > indirectBuffer.maxDraws) {
    throw new RangeError(
      `drawIndexedIndirectBatch range [${firstDraw}, ${firstDraw + drawCount}) exceeds maxDraws=${indirectBuffer.maxDraws}`,
    );
  }
  for (let i = 0; i < drawCount; i++) {
    pass.drawIndexedIndirect(
      indirectBuffer.buffer,
      (firstDraw + i) * INDIRECT_DRAW_STRIDE_BYTES,
    );
  }
}
