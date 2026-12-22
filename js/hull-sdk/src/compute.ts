// Per-pass and single-pass coalesced compute dispatch with native
// `timestampWrites` and dynamic uniform offset support.

export interface ComputePassDescriptorLike<
  TTimestampWrites = GPUComputePassTimestampWrites,
> {
  readonly label?: string;
  readonly timestampWrites?: TTimestampWrites | undefined;
}

export interface ComputeDispatchSpec<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
> {
  readonly label?: string;
  readonly pipeline: TPipeline;
  readonly bindGroups: readonly (TBindGroup | null)[];
  /**
   * Optional dynamic buffer offsets per bind group index, forwarded to
   * `pass.setBindGroup(index, bindGroup, dynamicOffsets)`.
   */
  readonly dynamicOffsets?: readonly (readonly number[] | undefined)[] | undefined;
  readonly workgroups: readonly [number, number?, number?];
  /**
   * Optional timestamp writes attached directly to this compute pass.
   * Mutable so callers can toggle profiling in place with zero per-frame allocations.
   */
  timestampWrites?: TTimestampWrites | undefined;
}

export interface ComputePassEncoderLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
> {
  setPipeline(pipeline: TPipeline): void;
  setBindGroup(
    index: number,
    bindGroup: TBindGroup | null,
    dynamicOffsets?: readonly number[],
  ): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

export interface CommandEncoderLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
> {
  beginComputePass(
    descriptor?: ComputePassDescriptorLike<TTimestampWrites>,
  ): ComputePassEncoderLike<TPipeline, TBindGroup>;
}

// Sentinel marking a bind-group slot that is currently occupied via dynamic
// offsets: it must be unbound if a later spec omits/nulls the slot, and it must
// never match a subsequent static bind group during deduplication.
const DYNAMIC_BOUND = Symbol("dynamic-bind-group");

// Reusable scratch array for bind-group deduplication inside `dispatchCoalescedCompute`.
// Pre-sized to 8 slots (covering standard WebGPU maxBindGroups with zero allocation)
// and cleared in `finally` so GPU handles are never retained past the call.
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

/**
 * Dispatches each compute spec in its own `beginComputePass(spec) -> end()` pass.
 *
 * WebGPU already makes storage-buffer writes from a dispatch visible to subsequent
 * dispatches in the same compute pass (each dispatch is its own usage scope); use
 * `dispatchChainedCompute` when per-pass labels or per-pass `timestampWrites` are
 * desired, and `dispatchCoalescedCompute` to batch dependent dispatches into one pass.
 * Passes `label`, `timestampWrites`, and `dynamicOffsets` directly with zero per-frame allocations.
 */
export function dispatchChainedCompute<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
>(
  encoder: CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites>,
  passes: readonly ComputeDispatchSpec<TPipeline, TBindGroup, TTimestampWrites>[],
): void {
  for (let i = 0; i < passes.length; i++) {
    const spec = passes[i];
    if (!spec) continue;
    // The spec is itself a valid pass descriptor, so no per-pass object is allocated.
    const pass = encoder.beginComputePass(spec);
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
    pass.dispatchWorkgroups(spec.workgroups[0], spec.workgroups[1] ?? 1, spec.workgroups[2] ?? 1);
    pass.end();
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
>(
  encoder: CommandEncoderLike<TPipeline, TBindGroup, TTimestampWrites>,
  passes: readonly ComputeDispatchSpec<TPipeline, TBindGroup, TTimestampWrites>[],
  passDescriptor?: ComputePassDescriptorLike<TTimestampWrites>,
): void {
  const passHasTimestamps = passDescriptor?.timestampWrites !== undefined;
  if (passHasTimestamps) {
    for (let i = 0; i < passes.length; i++) {
      if (passes[i]?.timestampWrites !== undefined) {
        throw new Error(
          `dispatchCoalescedCompute: cannot combine passDescriptor.timestampWrites with per-spec timestampWrites (pass index ${i})`,
        );
      }
    }
  }

  let activePass: ComputePassEncoderLike<TPipeline, TBindGroup> | undefined;
  let hasLastPipeline = false;
  let lastPipeline: TPipeline | undefined;
  let boundSlotCount = 0;

  try {
    for (let i = 0; i < passes.length; i++) {
      const spec = passes[i];
      if (!spec) continue;

      if (spec.timestampWrites !== undefined) {
        if (activePass !== undefined) {
          activePass.end();
          activePass = undefined;
          hasLastPipeline = false;
          lastPipeline = undefined;
          for (let k = 0; k < boundSlotCount; k++) cachedBindGroups[k] = undefined;
          boundSlotCount = 0;
        }

        const timedPass = encoder.beginComputePass(spec);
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
        timedPass.dispatchWorkgroups(
          spec.workgroups[0],
          spec.workgroups[1] ?? 1,
          spec.workgroups[2] ?? 1,
        );
        timedPass.end();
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

      const bindGroups = spec.bindGroups;
      const dynamicOffsets = spec.dynamicOffsets;
      for (let group = 0; group < bindGroups.length; group++) {
        const bg = bindGroups[group] ?? null;
        if (bg === null) {
          if (group < boundSlotCount && cachedBindGroups[group] !== undefined) {
            activePass.setBindGroup(group, null);
            cachedBindGroups[group] = undefined;
          }
          continue;
        }
        const offsets = dynamicOffsets?.[group];
        if (offsets !== undefined) {
          activePass.setBindGroup(group, bg, offsets);
          cachedBindGroups[group] = DYNAMIC_BOUND;
          if (group + 1 > boundSlotCount) boundSlotCount = group + 1;
        } else if (group >= boundSlotCount || cachedBindGroups[group] !== bg) {
          activePass.setBindGroup(group, bg);
          cachedBindGroups[group] = bg;
          if (group + 1 > boundSlotCount) boundSlotCount = group + 1;
        }
      }

      if (bindGroups.length < boundSlotCount) {
        for (let group = bindGroups.length; group < boundSlotCount; group++) {
          if (cachedBindGroups[group] !== undefined) {
            activePass.setBindGroup(group, null);
            cachedBindGroups[group] = undefined;
          }
        }
        boundSlotCount = bindGroups.length;
      }

      activePass.dispatchWorkgroups(
        spec.workgroups[0],
        spec.workgroups[1] ?? 1,
        spec.workgroups[2] ?? 1,
      );
    }

    if (activePass !== undefined) {
      activePass.end();
    }
  } finally {
    for (let k = 0; k < boundSlotCount; k++) cachedBindGroups[k] = undefined;
  }
}
