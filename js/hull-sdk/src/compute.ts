// Explicit compute-pass chaining with native `timestampWrites` support
// to enforce Metal/WebGPU storage-buffer memory barriers between dependent passes.

export interface ComputePassDescriptorLike<
  TTimestampWrites = GPUComputePassTimestampWrites,
> {
  readonly label?: string;
  readonly timestampWrites?: TTimestampWrites;
}

export interface ComputeDispatchSpec<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TTimestampWrites = GPUComputePassTimestampWrites,
> {
  readonly label?: string;
  readonly pipeline: TPipeline;
  readonly bindGroups: readonly (TBindGroup | null)[];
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
  setBindGroup(index: number, bindGroup: TBindGroup | null): void;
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

/**
 * Dispatches dependent compute passes across explicit `beginComputePass() -> end()`
 * boundaries so Metal/WebGPU inserts full storage-buffer memory barriers between passes.
 * Passes `label` and `timestampWrites` directly with zero per-frame allocations.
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
    const desc: ComputePassDescriptorLike<TTimestampWrites> | undefined =
      spec.timestampWrites !== undefined
        ? spec.label !== undefined
          ? { label: spec.label, timestampWrites: spec.timestampWrites }
          : { timestampWrites: spec.timestampWrites }
        : spec.label !== undefined
          ? { label: spec.label }
          : undefined;
    const pass = encoder.beginComputePass(desc);
    pass.setPipeline(spec.pipeline);
    const bindGroups = spec.bindGroups;
    for (let group = 0; group < bindGroups.length; group++) {
      const bg = bindGroups[group] ?? null;
      if (bg !== null) pass.setBindGroup(group, bg);
    }
    pass.dispatchWorkgroups(spec.workgroups[0], spec.workgroups[1] ?? 1, spec.workgroups[2] ?? 1);
    pass.end();
  }
}
