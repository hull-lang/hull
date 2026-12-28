// Zero-allocation GPU-resident multi-step compute batch runner with optional
// periodic scalar/metrics readback through a single pre-allocated staging buffer.

import {
  dispatchResidentLoop,
  type CommandEncoderLike,
  type ResidentLoopStage,
} from "./compute";

const MAP_READ_FLAG = 0x0001;
const COPY_DST_FLAG = 0x0008;

export interface BatchReadbackBufferLike {
  readonly size: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface BatchCommandEncoderLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
> extends CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer> {
  copyBufferToBuffer(
    source: TBuffer,
    sourceOffset: number,
    destination: BatchReadbackBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): unknown;
}

export interface BatchQueueLike {
  submit(commandBuffers: readonly unknown[]): void;
  onSubmittedWorkDone?(): Promise<void>;
}

export interface BatchDeviceLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
> {
  readonly queue: BatchQueueLike;
  createCommandEncoder(descriptor?: { readonly label?: string }): BatchCommandEncoderLike<
    TPipeline,
    TBindGroup,
    TTimestampWrites,
    TBuffer
  >;
  createBuffer(descriptor: {
    readonly label?: string;
    readonly size: number;
    readonly usage: number;
  }): BatchReadbackBufferLike;
}

export interface ComputeBatchReadoutSpec<TBuffer = GPUBuffer> {
  /** GPU buffer (with `COPY_SRC` usage) containing `f32` metrics to copy once per batch. */
  readonly buffer: TBuffer;
  /** Byte offset into `buffer` (default: `0`; must be a non-negative multiple of 4). */
  readonly byteOffset?: number;
  /** Number of `f32` scalars to copy into the reusable staging buffer (must be >= 1). */
  readonly floatCount: number;
}

export interface ComputeBatchRunnerOptions<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
> {
  readonly device: BatchDeviceLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer>;
  readonly stages: readonly ResidentLoopStage<TPipeline, TBindGroup, TBuffer>[];
  readonly label?: string;
  readonly initialParity?: 0 | 1;
  readonly timestampWrites?: TTimestampWrites | undefined;
  readonly readout?: ComputeBatchReadoutSpec<TBuffer> | undefined;
}

export interface ComputeBatchRunSummary {
  readonly totalSteps: number;
  readonly submits: number;
  readonly endParity: 0 | 1;
  readonly elapsedMs: number;
  readonly stoppedEarly: boolean;
}

export interface ComputeBatchRunnerHandle {
  readonly parity: 0 | 1;
  readonly totalSteps: number;
  readonly disposed: boolean;
  /**
   * Encodes `steps` GPU-resident iterations into ONE single command buffer and
   * submits once. When `readout` is configured, copies the metrics slice into
   * the pre-allocated staging buffer and returns a reusable `Float32Array` view.
   */
  runBatch(steps: number): Promise<Float32Array | null>;
  /**
   * Runs `totalSteps` in chunks of `stepsPerSubmit` (1 GPU submit per chunk).
   * Return `false` from `onBatch` to stop early (e.g., on loss convergence).
   */
  runBatches(
    totalSteps: number,
    stepsPerSubmit: number,
    onBatch?: (metrics: Float32Array | null, completedSteps: number) => boolean | void,
  ): Promise<ComputeBatchRunSummary>;
  dispose(): void;
}

export function createComputeBatchRunner<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
>(
  options: ComputeBatchRunnerOptions<TPipeline, TBindGroup, TTimestampWrites, TBuffer>,
): ComputeBatchRunnerHandle {
  const { device, stages, label, timestampWrites, readout } = options;
  let parity: 0 | 1 = options.initialParity ?? 0;
  if (parity !== 0 && parity !== 1) {
    throw new RangeError(`createComputeBatchRunner requires initialParity 0 or 1 (got ${String(parity)})`);
  }

  let staging: BatchReadbackBufferLike | null = null;
  let readoutCopy: Float32Array | null = null;
  let readoutByteOffset = 0;
  let readoutByteLength = 0;

  if (readout !== undefined) {
    const byteOffset = readout.byteOffset ?? 0;
    if (!Number.isInteger(byteOffset) || byteOffset < 0 || byteOffset % 4 !== 0) {
      throw new RangeError(`readout.byteOffset must be a non-negative multiple of 4 (got ${byteOffset})`);
    }
    if (!Number.isInteger(readout.floatCount) || readout.floatCount < 1) {
      throw new RangeError(`readout.floatCount must be a positive integer (got ${readout.floatCount})`);
    }
    readoutByteOffset = byteOffset;
    readoutByteLength = readout.floatCount * 4;
    staging = device.createBuffer({
      label: label !== undefined ? `${label}:readout` : "hull:compute-batch:readout",
      size: readoutByteLength,
      usage: MAP_READ_FLAG | COPY_DST_FLAG,
    });
    readoutCopy = new Float32Array(readout.floatCount);
  }

  let totalSteps = 0;
  let disposed = false;

  const encoderDesc = label !== undefined ? { label } : undefined;
  // Reusable 1-element submit tuple & loop spec to avoid per-batch heap allocations.
  const submitList: [unknown] = [undefined];
  const loopSpec: {
    steps: number;
    initialParity: 0 | 1;
    label?: string;
    timestampWrites?: TTimestampWrites | undefined;
    stages: readonly ResidentLoopStage<TPipeline, TBindGroup, TBuffer>[];
  } = label !== undefined
    ? { steps: 0, initialParity: parity, label, timestampWrites, stages }
    : { steps: 0, initialParity: parity, timestampWrites, stages };

  async function runBatch(steps: number): Promise<Float32Array | null> {
    if (disposed) {
      throw new Error("createComputeBatchRunner: cannot call runBatch after dispose()");
    }
    if (!Number.isInteger(steps) || steps < 0) {
      throw new RangeError(`runBatch requires a non-negative integer steps (got ${steps})`);
    }
    if (steps === 0) return readoutCopy;

    const encoder = encoderDesc !== undefined ? device.createCommandEncoder(encoderDesc) : device.createCommandEncoder();
    loopSpec.steps = steps;
    loopSpec.initialParity = parity;
    parity = dispatchResidentLoop(encoder, loopSpec);

    if (readout !== undefined && staging !== null) {
      encoder.copyBufferToBuffer(readout.buffer, readoutByteOffset, staging, 0, readoutByteLength);
    }

    submitList[0] = encoder.finish();
    try {
      device.queue.submit(submitList);
    } finally {
      submitList[0] = undefined;
    }

    totalSteps += steps;

    if (staging !== null && readoutCopy !== null) {
      await staging.mapAsync(MAP_READ_FLAG, 0, readoutByteLength);
      try {
        const mapped = new Float32Array(staging.getMappedRange(0, readoutByteLength));
        readoutCopy.set(mapped);
      } finally {
        staging.unmap();
      }
      return readoutCopy;
    }

    if (typeof device.queue.onSubmittedWorkDone === "function") {
      await device.queue.onSubmittedWorkDone();
    }
    return null;
  }

  async function runBatches(
    targetSteps: number,
    stepsPerSubmit: number,
    onBatch?: (metrics: Float32Array | null, completedSteps: number) => boolean | void,
  ): Promise<ComputeBatchRunSummary> {
    if (disposed) {
      throw new Error("createComputeBatchRunner: cannot call runBatches after dispose()");
    }
    if (!Number.isInteger(targetSteps) || targetSteps < 0) {
      throw new RangeError(`runBatches requires a non-negative integer totalSteps (got ${targetSteps})`);
    }
    if (!Number.isInteger(stepsPerSubmit) || stepsPerSubmit < 1) {
      throw new RangeError(`runBatches requires a positive integer stepsPerSubmit (got ${stepsPerSubmit})`);
    }
    const t0 = performance.now();
    let remaining = targetSteps;
    let done = 0;
    let submits = 0;
    let stoppedEarly = false;

    while (remaining > 0) {
      const chunk = remaining < stepsPerSubmit ? remaining : stepsPerSubmit;
      const metrics = await runBatch(chunk);
      remaining -= chunk;
      done += chunk;
      submits += 1;
      if (onBatch !== undefined && onBatch(metrics, done) === false) {
        stoppedEarly = remaining > 0;
        break;
      }
    }

    return {
      totalSteps: done,
      submits,
      endParity: parity,
      elapsedMs: performance.now() - t0,
      stoppedEarly,
    };
  }

  function dispose(): void {
    if (disposed) return;
    disposed = true;
    staging?.destroy();
    staging = null;
    readoutCopy = null;
  }

  return {
    get parity() {
      return parity;
    },
    get totalSteps() {
      return totalSteps;
    },
    get disposed() {
      return disposed;
    },
    runBatch,
    runBatches,
    dispose,
  };
}
