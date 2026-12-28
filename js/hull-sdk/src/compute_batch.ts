// GPU-resident multi-step compute batch runner with zero per-step allocations
// and a single reusable staging buffer for periodic scalar/metrics readback.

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
  TCommandBuffer = GPUCommandBuffer,
> extends CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer> {
  copyBufferToBuffer(
    source: TBuffer,
    sourceOffset: number,
    destination: BatchReadbackBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): TCommandBuffer;
}

export interface BatchQueueLike<TCommandBuffer = GPUCommandBuffer> {
  submit(commandBuffers: Iterable<TCommandBuffer>): void;
  onSubmittedWorkDone?(): Promise<void>;
}

export interface BatchDeviceLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
  TCommandBuffer = GPUCommandBuffer,
> {
  readonly queue: BatchQueueLike<TCommandBuffer>;
  createCommandEncoder(descriptor?: { readonly label?: string }): BatchCommandEncoderLike<
    TPipeline,
    TBindGroup,
    TTimestampWrites,
    TBuffer,
    TCommandBuffer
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
  TCommandBuffer = GPUCommandBuffer,
> {
  readonly device: BatchDeviceLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer, TCommandBuffer>;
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
   * the pre-allocated staging buffer and returns a reusable `Float32Array` copy.
   * Rejects overlapping calls while a batch is already in flight.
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
  TCommandBuffer = GPUCommandBuffer,
>(
  options: ComputeBatchRunnerOptions<TPipeline, TBindGroup, TTimestampWrites, TBuffer, TCommandBuffer>,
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
  let inFlight = false;
  let stagingDestroyed = false;

  const encoderDesc = label !== undefined ? { label } : undefined;
  // Reused submit array & loop spec avoid per-step / per-batch spec allocations.
  const submitList: TCommandBuffer[] = [];
  const loopSpec: {
    steps: number;
    initialParity: 0 | 1;
    label?: string;
    timestampWrites?: TTimestampWrites | undefined;
    stages: readonly ResidentLoopStage<TPipeline, TBindGroup, TBuffer>[];
  } = label !== undefined
    ? { steps: 0, initialParity: parity, label, timestampWrites, stages }
    : { steps: 0, initialParity: parity, timestampWrites, stages };

  function destroyStagingNow(buf: BatchReadbackBufferLike | null): void {
    if (buf !== null && !stagingDestroyed) {
      stagingDestroyed = true;
      buf.destroy();
    }
  }

  async function executeBatchInternal(steps: number): Promise<Float32Array | null> {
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
    const nextParity = dispatchResidentLoop(encoder, loopSpec);

    const activeStaging = staging;
    const activeCopy = readoutCopy;
    if (readout !== undefined && activeStaging !== null) {
      encoder.copyBufferToBuffer(readout.buffer, readoutByteOffset, activeStaging, 0, readoutByteLength);
    }

    const cmd = encoder.finish();
    submitList.length = 0;
    submitList.push(cmd);
    try {
      device.queue.submit(submitList);
    } finally {
      submitList.length = 0;
    }

    // Commit parity & step count only after GPU submission succeeds.
    parity = nextParity;
    totalSteps += steps;

    if (activeStaging !== null && activeCopy !== null) {
      let mappedOk = false;
      try {
        await activeStaging.mapAsync(MAP_READ_FLAG, 0, readoutByteLength);
        mappedOk = true;
        if (disposed) {
          throw new Error("createComputeBatchRunner: disposed while batch readback was in flight");
        }
        const mapped = new Float32Array(activeStaging.getMappedRange(0, readoutByteLength));
        activeCopy.set(mapped);
      } finally {
        if (mappedOk) {
          activeStaging.unmap();
        }
        if (disposed) {
          destroyStagingNow(activeStaging);
        }
      }
      return activeCopy;
    }

    if (typeof device.queue.onSubmittedWorkDone === "function") {
      await device.queue.onSubmittedWorkDone();
    }
    return null;
  }

  async function runBatch(steps: number): Promise<Float32Array | null> {
    if (disposed) {
      throw new Error("createComputeBatchRunner: cannot call runBatch after dispose()");
    }
    if (inFlight) {
      throw new Error("createComputeBatchRunner: overlapping runBatch/runBatches calls are not permitted");
    }
    inFlight = true;
    try {
      return await executeBatchInternal(steps);
    } finally {
      inFlight = false;
      if (disposed) {
        destroyStagingNow(staging);
        staging = null;
        readoutCopy = null;
      }
    }
  }

  async function runBatches(
    targetSteps: number,
    stepsPerSubmit: number,
    onBatch?: (metrics: Float32Array | null, completedSteps: number) => boolean | void,
  ): Promise<ComputeBatchRunSummary> {
    if (disposed) {
      throw new Error("createComputeBatchRunner: cannot call runBatches after dispose()");
    }
    if (inFlight) {
      throw new Error("createComputeBatchRunner: overlapping runBatch/runBatches calls are not permitted");
    }
    if (!Number.isInteger(targetSteps) || targetSteps < 0) {
      throw new RangeError(`runBatches requires a non-negative integer totalSteps (got ${targetSteps})`);
    }
    if (!Number.isInteger(stepsPerSubmit) || stepsPerSubmit < 1) {
      throw new RangeError(`runBatches requires a positive integer stepsPerSubmit (got ${stepsPerSubmit})`);
    }
    inFlight = true;
    try {
      const t0 = performance.now();
      let remaining = targetSteps;
      let done = 0;
      let submits = 0;
      let stoppedEarly = false;

      while (remaining > 0) {
        if (disposed) {
          throw new Error("createComputeBatchRunner: disposed during runBatches");
        }
        const chunk = remaining < stepsPerSubmit ? remaining : stepsPerSubmit;
        const metrics = await executeBatchInternal(chunk);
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
    } finally {
      inFlight = false;
      if (disposed) {
        destroyStagingNow(staging);
        staging = null;
        readoutCopy = null;
      }
    }
  }

  function dispose(): void {
    if (disposed) return;
    disposed = true;
    if (!inFlight) {
      destroyStagingNow(staging);
      staging = null;
      readoutCopy = null;
    }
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
