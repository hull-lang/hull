// Per-pass, single-pass coalesced, and GPU-resident multi-step compute dispatch
// with native `timestampWrites`, indirect dispatch, and dynamic uniform offset support.

import { BUFFER_INDIRECT } from "./indirect";
import { INDIRECT_DISPATCH_STRIDE_BYTES } from "./indirect_compute";

export interface ComputePassDescriptorLike<
  TTimestampWrites = GPUComputePassTimestampWrites,
> {
  readonly label?: string;
  readonly timestampWrites?: TTimestampWrites | undefined;
}

export interface ComputeIndirectDispatch<TBuffer = GPUBuffer> {
  readonly buffer: TBuffer;
  /** Byte offset into `buffer` (default: 0; must be a non-negative multiple of 4). */
  readonly offset?: number;
}

export type ComputeDispatchTarget<TBuffer = GPUBuffer> =
  | {
      readonly workgroups: readonly [number, number?, number?];
      readonly indirect?: undefined;
    }
  | {
      readonly indirect: ComputeIndirectDispatch<TBuffer>;
      readonly workgroups?: undefined;
    };

export type ComputeDispatchSpec<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
> = {
  readonly label?: string;
  readonly pipeline: TPipeline;
  readonly bindGroups: readonly (TBindGroup | null)[];
  /**
   * Optional dynamic buffer offsets per bind group index, forwarded to
   * `pass.setBindGroup(index, bindGroup, dynamicOffsets)`.
   */
  readonly dynamicOffsets?: readonly (readonly number[] | undefined)[] | undefined;
  /**
   * Optional timestamp writes attached directly to this compute pass.
   * Mutable so callers can toggle profiling in place with zero per-frame allocations.
   */
  timestampWrites?: TTimestampWrites | undefined;
} & ComputeDispatchTarget<TBuffer>;

export type ResidentLoopBindGroups<TBindGroup = GPUBindGroup> =
  | {
      /** Constant bind groups used on every step. */
      readonly bindGroups: readonly (TBindGroup | null)[];
      readonly bindGroupsByParity?: undefined;
    }
  | {
      /** Pre-built `[even, odd]` bind group arrays selected by `(initialParity + step) & 1`. */
      readonly bindGroupsByParity: readonly [
        readonly (TBindGroup | null)[],
        readonly (TBindGroup | null)[],
      ];
      readonly bindGroups?: undefined;
    };

export type ResidentLoopStage<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TBuffer = GPUBuffer,
> = {
  readonly label?: string;
  readonly pipeline: TPipeline;
  /**
   * Optional dynamic buffer offsets per bind group index, forwarded to
   * `pass.setBindGroup(index, bindGroup, dynamicOffsets)`.
   */
  readonly dynamicOffsets?: readonly (readonly number[] | undefined)[] | undefined;
} & ResidentLoopBindGroups<TBindGroup> &
  ComputeDispatchTarget<TBuffer>;

export interface ResidentLoopSpec<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
> {
  /** Number of simulation steps to encode inside a single compute pass (0 is a no-op). */
  readonly steps: number;
  /** Starting ping-pong parity (default: `0`). Matches `pair.index` from ping-pong helpers. */
  readonly initialParity?: 0 | 1;
  readonly label?: string;
  readonly timestampWrites?: TTimestampWrites | undefined;
  /** Ordered compute stages executed on every step. */
  readonly stages: readonly ResidentLoopStage<TPipeline, TBindGroup, TBuffer>[];
}

export interface ComputePassEncoderLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TBuffer = GPUBuffer,
> {
  setPipeline(pipeline: TPipeline): void;
  setBindGroup(
    index: number,
    bindGroup: TBindGroup | null,
    dynamicOffsets?: readonly number[],
  ): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  dispatchWorkgroupsIndirect?(indirectBuffer: TBuffer, indirectOffset: number): void;
  end(): void;
}

export interface CommandEncoderLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
> {
  beginComputePass(
    descriptor?: ComputePassDescriptorLike<TTimestampWrites>,
  ): ComputePassEncoderLike<TPipeline, TBindGroup, TBuffer>;
}

// Sentinel marking a bind-group slot that is currently occupied via dynamic
// offsets: it must be unbound if a later spec omits/nulls the slot, and it must
// never match a subsequent static bind group during deduplication.
const DYNAMIC_BOUND = Symbol("dynamic-bind-group");

// Reusable scratch array for bind-group deduplication inside `dispatchCoalescedCompute`
// and `dispatchResidentLoop`. Pre-sized to 8 slots (covering standard WebGPU maxBindGroups
// with zero allocation) and cleared via `.fill(undefined)` in `finally` so GPU handles
// are never retained past the call even if `setBindGroup` throws mid-loop.
const cachedBindGroups: unknown[] = [
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
  undefined,
];

function validateIndirectDispatch(indirect: ComputeIndirectDispatch<unknown>): number {
  const byteOffset = indirect.offset ?? 0;
  if (!Number.isInteger(byteOffset) || byteOffset < 0 || byteOffset % 4 !== 0) {
    throw new RangeError(
      `indirect dispatch offset must be a non-negative multiple of 4 (got ${byteOffset})`,
    );
  }
  const buf = indirect.buffer;
  if (typeof buf === "object" && buf !== null) {
    if ("size" in buf && typeof buf.size === "number") {
      if (byteOffset + INDIRECT_DISPATCH_STRIDE_BYTES > buf.size) {
        throw new RangeError(
          `indirect dispatch range [${byteOffset}, ${byteOffset + INDIRECT_DISPATCH_STRIDE_BYTES}) exceeds buffer size ${buf.size}`,
        );
      }
    }
    if ("usage" in buf && typeof buf.usage === "number") {
      if ((buf.usage & BUFFER_INDIRECT) === 0) {
        throw new RangeError(
          `indirect dispatch buffer missing BUFFER_INDIRECT (0x${BUFFER_INDIRECT.toString(16)}) usage (got 0x${buf.usage.toString(16)})`,
        );
      }
    }
  }
  return byteOffset;
}

function emitDispatch<TPipeline, TBindGroup, TBuffer>(
  pass: ComputePassEncoderLike<TPipeline, TBindGroup, TBuffer>,
  target: ComputeDispatchTarget<TBuffer>,
): void {
  if (target.indirect !== undefined) {
    const offset = validateIndirectDispatch(target.indirect);
    if (typeof pass.dispatchWorkgroupsIndirect !== "function") {
      throw new Error("Compute pass encoder does not support dispatchWorkgroupsIndirect");
    }
    pass.dispatchWorkgroupsIndirect(target.indirect.buffer, offset);
  } else {
    pass.dispatchWorkgroups(
      target.workgroups[0],
      target.workgroups[1] ?? 1,
      target.workgroups[2] ?? 1,
    );
  }
}

function applyBindGroups<TPipeline, TBindGroup, TBuffer>(
  pass: ComputePassEncoderLike<TPipeline, TBindGroup, TBuffer>,
  bindGroups: readonly (TBindGroup | null)[],
  dynamicOffsets: readonly (readonly number[] | undefined)[] | undefined,
  boundSlotCount: number,
): number {
  for (let group = 0; group < bindGroups.length; group++) {
    const bg = bindGroups[group] ?? null;
    if (bg === null) {
      if (group < boundSlotCount && cachedBindGroups[group] !== undefined) {
        pass.setBindGroup(group, null);
        cachedBindGroups[group] = undefined;
      }
      continue;
    }
    const offsets = dynamicOffsets?.[group];
    if (offsets !== undefined) {
      pass.setBindGroup(group, bg, offsets);
      cachedBindGroups[group] = DYNAMIC_BOUND;
      if (group + 1 > boundSlotCount) boundSlotCount = group + 1;
    } else if (group >= boundSlotCount || cachedBindGroups[group] !== bg) {
      pass.setBindGroup(group, bg);
      cachedBindGroups[group] = bg;
      if (group + 1 > boundSlotCount) boundSlotCount = group + 1;
    }
  }

  if (bindGroups.length < boundSlotCount) {
    for (let group = bindGroups.length; group < boundSlotCount; group++) {
      if (cachedBindGroups[group] !== undefined) {
        pass.setBindGroup(group, null);
        cachedBindGroups[group] = undefined;
      }
    }
    boundSlotCount = bindGroups.length;
  }

  return boundSlotCount;
}

/**
 * Dispatches each compute spec in its own `beginComputePass(spec) -> end()` pass.
 *
 * WebGPU already makes storage-buffer writes from a dispatch visible to subsequent
 * dispatches in the same compute pass (each dispatch is its own usage scope); use
 * `dispatchChainedCompute` when per-pass labels or per-pass `timestampWrites` are
 * desired, and `dispatchCoalescedCompute` to batch dependent dispatches into one pass.
 * Passes `label`, `timestampWrites`, `dynamicOffsets`, and direct or indirect dispatch
 * targets with zero per-frame allocations.
 */
export function dispatchChainedCompute<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
>(
  encoder: CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer>,
  passes: readonly ComputeDispatchSpec<TPipeline, TBindGroup, TTimestampWrites, TBuffer>[],
): void {
  for (let i = 0; i < passes.length; i++) {
    const spec = passes[i];
    if (spec?.indirect !== undefined) {
      validateIndirectDispatch(spec.indirect);
    }
  }
  for (let i = 0; i < passes.length; i++) {
    const spec = passes[i];
    if (!spec) continue;
    // The spec is itself a valid pass descriptor, so no per-pass object is allocated.
    const pass = encoder.beginComputePass(spec);
    try {
      pass.setPipeline(spec.pipeline);
      const bindGroups = spec.bindGroups;
      const dynamicOffsets = spec.dynamicOffsets;
      for (let group = 0; group < bindGroups.length; group++) {
        const bg = bindGroups[group] ?? null;
        if (bg === null) continue;
        const offsets = dynamicOffsets?.[group];
        if (offsets !== undefined) {
          pass.setBindGroup(group, bg, offsets);
        } else {
          pass.setBindGroup(group, bg);
        }
      }
      emitDispatch(pass, spec);
    } finally {
      pass.end();
    }
  }
}

/**
 * Batches dependent compute dispatches into a single `beginComputePass(passDescriptor)`
 * to minimize Metal/Vulkan pass-transition overhead, deduplicating redundant `setPipeline`
 * and static `setBindGroup` calls with zero per-frame heap allocations.
 *
 * WebGPU makes storage-buffer writes from a dispatch visible to subsequent dispatches
 * in the same compute pass (each dispatch is its own usage scope).
 *
 * When `passDescriptor` does not carry `timestampWrites` and an individual spec does,
 * the active coalesced pass is closed and the timed spec runs in its own pass so
 * per-spec timestamps are never silently dropped. Combining `passDescriptor.timestampWrites`
 * with per-spec `timestampWrites` throws fail-fast because WebGPU compute passes cannot
 * nest and splitting would corrupt or drop one of the timestamp queries.
 */
export function dispatchCoalescedCompute<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
>(
  encoder: CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer>,
  passes: readonly ComputeDispatchSpec<TPipeline, TBindGroup, TTimestampWrites, TBuffer>[],
  passDescriptor?: ComputePassDescriptorLike<TTimestampWrites>,
): void {
  const passHasTimestamps = passDescriptor?.timestampWrites !== undefined;
  for (let i = 0; i < passes.length; i++) {
    const spec = passes[i];
    if (!spec) continue;
    if (passHasTimestamps && spec.timestampWrites !== undefined) {
      throw new Error(
        `dispatchCoalescedCompute: cannot combine passDescriptor.timestampWrites with per-spec timestampWrites (pass index ${i})`,
      );
    }
    if (spec.indirect !== undefined) {
      validateIndirectDispatch(spec.indirect);
    }
  }

  let activePass: ComputePassEncoderLike<TPipeline, TBindGroup, TBuffer> | undefined;
  let hasLastPipeline = false;
  let lastPipeline: TPipeline | undefined;
  let boundSlotCount = 0;

  try {
    for (let i = 0; i < passes.length; i++) {
      const spec = passes[i];
      if (!spec) continue;

      if (spec.timestampWrites !== undefined) {
        if (activePass !== undefined) {
          const passToEnd = activePass;
          activePass = undefined;
          hasLastPipeline = false;
          lastPipeline = undefined;
          cachedBindGroups.fill(undefined);
          boundSlotCount = 0;
          passToEnd.end();
        }

        const timedPass = encoder.beginComputePass(spec);
        try {
          timedPass.setPipeline(spec.pipeline);
          const bindGroups = spec.bindGroups;
          const dynamicOffsets = spec.dynamicOffsets;
          for (let group = 0; group < bindGroups.length; group++) {
            const bg = bindGroups[group] ?? null;
            if (bg === null) continue;
            const offsets = dynamicOffsets?.[group];
            if (offsets !== undefined) {
              timedPass.setBindGroup(group, bg, offsets);
            } else {
              timedPass.setBindGroup(group, bg);
            }
          }
          emitDispatch(timedPass, spec);
        } finally {
          timedPass.end();
        }
        continue;
      }

      if (activePass === undefined) {
        activePass =
          passDescriptor !== undefined
            ? encoder.beginComputePass(passDescriptor)
            : encoder.beginComputePass();
      }

      if (!hasLastPipeline || lastPipeline !== spec.pipeline) {
        activePass.setPipeline(spec.pipeline);
        lastPipeline = spec.pipeline;
        hasLastPipeline = true;
      }

      boundSlotCount = applyBindGroups(activePass, spec.bindGroups, spec.dynamicOffsets, boundSlotCount);
      emitDispatch(activePass, spec);
    }
  } finally {
    cachedBindGroups.fill(undefined);
    if (activePass !== undefined) {
      const passToEnd = activePass;
      activePass = undefined;
      passToEnd.end();
    }
  }
}

/**
 * Encodes a GPU-resident multi-step compute loop (`steps * stages.length` dispatches)
 * inside ONE single `beginComputePass` with zero per-step CPU readback and zero per-frame
 * heap allocations.
 *
 * Alternates ping-pong parity `(initialParity + step) & 1` on each step, deduplicating
 * `setPipeline` and static `setBindGroup` calls across all steps and stages. Returns the
 * ending parity `((initialParity + steps) & 1)` so callers using `createPingPongBuffers`,
 * `createTexturePair`, or `createVolumePair` can synchronize host-side parity in O(1):
 *
 * ```ts
 * const endParity = dispatchResidentLoop(encoder, {
 *   steps,
 *   initialParity: pair.index,
 *   stages,
 * });
 * if (endParity !== pair.index) pair.swap();
 * ```
 *
 * **WebGPU usage-scope rule:** Each dispatch is its own usage scope, so a stage cannot bind
 * its own indirect dispatch buffer as writable `storage` (`read_write`) in the same dispatch
 * that consumes it via `dispatchWorkgroupsIndirect`. Write the indirect arguments in an
 * earlier stage (or earlier step) and read them via `indirect` in a subsequent dispatch.
 */
export function dispatchResidentLoop<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
  TBuffer = GPUBuffer,
>(
  encoder: CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites, TBuffer>,
  spec: ResidentLoopSpec<TPipeline, TBindGroup, TTimestampWrites, TBuffer>,
): 0 | 1 {
  const { steps, stages } = spec;
  const initialParity: 0 | 1 = spec.initialParity ?? 0;

  if (!Number.isInteger(steps) || steps < 0) {
    throw new RangeError(`dispatchResidentLoop requires a non-negative integer steps (got ${steps})`);
  }
  if (initialParity !== 0 && initialParity !== 1) {
    throw new RangeError(`dispatchResidentLoop requires initialParity 0 or 1 (got ${String(initialParity)})`);
  }

  const endParity: 0 | 1 = ((initialParity + steps) & 1) === 0 ? 0 : 1;
  if (steps === 0 || stages.length === 0) {
    return endParity;
  }

  for (let j = 0; j < stages.length; j++) {
    const stage = stages[j];
    if (stage?.indirect !== undefined) {
      validateIndirectDispatch(stage.indirect);
    }
  }

  const pass =
    spec.label !== undefined || spec.timestampWrites !== undefined
      ? encoder.beginComputePass(spec)
      : encoder.beginComputePass();

  let hasLastPipeline = false;
  let lastPipeline: TPipeline | undefined;
  let boundSlotCount = 0;
  let parity: 0 | 1 = initialParity;

  try {
    for (let step = 0; step < steps; step++) {
      for (let j = 0; j < stages.length; j++) {
        const stage = stages[j];
        if (!stage) continue;

        if (!hasLastPipeline || lastPipeline !== stage.pipeline) {
          pass.setPipeline(stage.pipeline);
          lastPipeline = stage.pipeline;
          hasLastPipeline = true;
        }

        const bindGroups =
          stage.bindGroupsByParity !== undefined
            ? stage.bindGroupsByParity[parity]
            : stage.bindGroups;
        boundSlotCount = applyBindGroups(pass, bindGroups, stage.dynamicOffsets, boundSlotCount);
        emitDispatch(pass, stage);
      }
      parity = parity === 0 ? 1 : 0;
    }
  } finally {
    cachedBindGroups.fill(undefined);
    pass.end();
  }

  return endParity;
}
