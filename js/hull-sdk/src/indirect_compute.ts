// Typed `dispatchWorkgroupsIndirect` buffer helpers for GPU-driven compute.
// WebGPU indirect compute dispatch record layout (12 bytes = 3 words):
//   [0] workgroupCountX: u32
//   [1] workgroupCountY: u32
//   [2] workgroupCountZ: u32

import { BUFFER_COPY_DST, BUFFER_STORAGE, type TableBufferLike } from "./graph";
import { BUFFER_INDIRECT } from "./indirect";

/** Byte stride of one WebGPU `dispatchWorkgroupsIndirect` record (3 x 4-byte `u32` words). */
export const INDIRECT_DISPATCH_STRIDE_BYTES = 12;

const WORDS_PER_DISPATCH = 3;
const MAX_U32 = 0xffffffff;

/**
 * Workgroup counts for a WebGPU `dispatchWorkgroupsIndirect` record.
 * Each dimension must be an integer `u32` in `[0, 0xffffffff]`.
 * Note: WebGPU silently skips any indirect dispatch whose `x`, `y`, or `z` count
 * exceeds `device.limits.maxComputeWorkgroupsPerDimension` (default `65535`).
 */
export interface IndirectDispatchArgs {
  readonly x: number;
  readonly y?: number;
  readonly z?: number;
}

export interface IndirectDispatchBufferOptions {
  readonly label?: string;
  /** Buffer usage bitmask (default: `INDIRECT | STORAGE | COPY_DST`). */
  readonly usage?: number;
}

export interface IndirectDispatchQueueLike<TBuffer extends TableBufferLike = GPUBuffer> {
  writeBuffer(
    buffer: TBuffer,
    bufferOffset: number,
    data: ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
}

export interface IndirectDispatchDeviceLike<TBuffer extends TableBufferLike = GPUBuffer> {
  createBuffer(descriptor: {
    readonly label?: string;
    readonly size: number;
    readonly usage: number;
  }): TBuffer;
}

export interface IndirectDispatchBufferHandle<TBuffer extends TableBufferLike = GPUBuffer> {
  readonly buffer: TBuffer;
  readonly maxDispatches: number;
  readonly byteLength: number;
  /** Writes a single indirect compute dispatch record at `index`. */
  writeDispatch(
    queue: IndirectDispatchQueueLike<TBuffer>,
    index: number,
    args: IndirectDispatchArgs,
  ): void;
  /** Writes a contiguous batch of indirect compute dispatch records starting at `firstIndex` (default: 0). */
  writeDispatches(
    queue: IndirectDispatchQueueLike<TBuffer>,
    dispatches: readonly IndirectDispatchArgs[],
    firstIndex?: number,
  ): void;
  /**
   * Zeroes all 3 words (`[0, 0, 0]`) for the first `count` dispatch records (default: `maxDispatches`)
   * in one upload so GPU-written termination or skip logic starts from a clean slate.
   */
  resetDispatches(queue: IndirectDispatchQueueLike<TBuffer>, count?: number): void;
  /** Returns the validated byte offset (`index * 12`) for dispatch slot `index`. */
  byteOffsetOf(index: number): number;
  /** Idempotently destroys the underlying GPU buffer. */
  dispose(): void;
}

function validateDispatchCount(axis: "x" | "y" | "z", value: number): void {
  if (!Number.isInteger(value) || value < 0 || value > MAX_U32) {
    throw new RangeError(
      `indirect dispatch ${axis} must be a u32 integer in [0, ${MAX_U32}] (got ${value})`,
    );
  }
}

function validateDispatchArgs(args: IndirectDispatchArgs): void {
  validateDispatchCount("x", args.x);
  if (args.y !== undefined) validateDispatchCount("y", args.y);
  if (args.z !== undefined) validateDispatchCount("z", args.z);
}

function packDispatchRecord(
  u32: Uint32Array,
  index: number,
  args: IndirectDispatchArgs,
): void {
  const base = index * WORDS_PER_DISPATCH;
  u32[base] = args.x;
  u32[base + 1] = args.y ?? 1;
  u32[base + 2] = args.z ?? 1;
}

/**
 * Allocates a GPU buffer sized for `maxDispatches` indirect compute dispatch records
 * (`maxDispatches * 12` bytes) with `INDIRECT | STORAGE | COPY_DST` usage and
 * zero-allocation CPU shadow staging uploads.
 */
export function createIndirectDispatchBuffer<TBuffer extends TableBufferLike = GPUBuffer>(
  device: IndirectDispatchDeviceLike<TBuffer>,
  maxDispatches: number,
  opts: IndirectDispatchBufferOptions = {},
): IndirectDispatchBufferHandle<TBuffer> {
  if (!Number.isInteger(maxDispatches) || maxDispatches <= 0) {
    throw new RangeError(
      `createIndirectDispatchBuffer requires a positive integer maxDispatches (got ${maxDispatches})`,
    );
  }

  const byteLength = maxDispatches * INDIRECT_DISPATCH_STRIDE_BYTES;
  const usage = opts.usage ?? (BUFFER_INDIRECT | BUFFER_STORAGE | BUFFER_COPY_DST);

  // Allocate reusable CPU shadow staging buffer BEFORE GPU buffer so host OOM
  // or out-of-range ArrayBuffer allocation never leaks an allocated GPU buffer.
  const stagingBuffer = new ArrayBuffer(byteLength);
  const stagingU32 = new Uint32Array(stagingBuffer);

  const buffer = device.createBuffer({
    label: opts.label ?? "hull-indirect-dispatches",
    size: byteLength,
    usage,
  });

  let disposed = false;

  const byteOffsetOf = (index: number): number => {
    if (!Number.isInteger(index) || index < 0 || index >= maxDispatches) {
      throw new RangeError(
        `dispatch index ${index} out of bounds for maxDispatches=${maxDispatches}`,
      );
    }
    return index * INDIRECT_DISPATCH_STRIDE_BYTES;
  };

  const writeDispatch = (
    queue: IndirectDispatchQueueLike<TBuffer>,
    index: number,
    args: IndirectDispatchArgs,
  ): void => {
    const byteOffset = byteOffsetOf(index);
    validateDispatchArgs(args);
    if (disposed) return;
    packDispatchRecord(stagingU32, index, args);
    queue.writeBuffer(buffer, byteOffset, stagingBuffer, byteOffset, INDIRECT_DISPATCH_STRIDE_BYTES);
  };

  const writeDispatches = (
    queue: IndirectDispatchQueueLike<TBuffer>,
    dispatches: readonly IndirectDispatchArgs[],
    firstIndex = 0,
  ): void => {
    if (!Number.isInteger(firstIndex) || firstIndex < 0) {
      throw new RangeError(`firstIndex must be a non-negative integer (got ${firstIndex})`);
    }
    if (firstIndex + dispatches.length > maxDispatches) {
      throw new RangeError(
        `writeDispatches range [${firstIndex}, ${firstIndex + dispatches.length}) exceeds maxDispatches=${maxDispatches}`,
      );
    }
    for (let i = 0; i < dispatches.length; i++) {
      const dispatch = dispatches[i];
      if (dispatch !== undefined) validateDispatchArgs(dispatch);
    }
    if (disposed || dispatches.length === 0) return;
    for (let i = 0; i < dispatches.length; i++) {
      const dispatch = dispatches[i];
      if (!dispatch) continue;
      packDispatchRecord(stagingU32, firstIndex + i, dispatch);
    }
    const byteOffset = firstIndex * INDIRECT_DISPATCH_STRIDE_BYTES;
    const uploadBytes = dispatches.length * INDIRECT_DISPATCH_STRIDE_BYTES;
    queue.writeBuffer(buffer, byteOffset, stagingBuffer, byteOffset, uploadBytes);
  };

  const resetDispatches = (
    queue: IndirectDispatchQueueLike<TBuffer>,
    count = maxDispatches,
  ): void => {
    if (!Number.isInteger(count) || count < 0 || count > maxDispatches) {
      throw new RangeError(
        `resetDispatches count ${count} out of bounds for maxDispatches=${maxDispatches}`,
      );
    }
    if (disposed || count === 0) return;
    stagingU32.fill(0, 0, count * WORDS_PER_DISPATCH);
    queue.writeBuffer(buffer, 0, stagingBuffer, 0, count * INDIRECT_DISPATCH_STRIDE_BYTES);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    buffer.destroy();
  };

  return {
    buffer,
    maxDispatches,
    byteLength,
    writeDispatch,
    writeDispatches,
    resetDispatches,
    byteOffsetOf,
    dispose,
  };
}
