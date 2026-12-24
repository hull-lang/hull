// Structural WebGPU interfaces for @hull-lang/sdk compute autotuning.

import type { GpuAdapterInfoLike, TuneCacheHandle } from "./autotune_cache";

export interface HullGpuTuneSpace {
  readonly entryPoint: string;
  readonly itemsEntryPoint?: string | undefined;
  readonly vec4EntryPoint?: string | undefined;
  readonly workgroups: readonly number[];
  readonly items: readonly number[];
  readonly vecs: readonly (1 | 4)[];
  readonly defaultWorkgroup: number;
  readonly defaultItems: number;
  readonly defaultVec: 1 | 4;
  readonly wgMarker: string;
  readonly itemsMarker: string;
  readonly bitExact: true;
}

export interface GpuTuneConfig {
  readonly workgroup: number;
  readonly items: number;
  readonly vec: 1 | 4;
}

export interface SpecializedComputeWgsl {
  readonly code: string;
  readonly entryPoint: string;
  readonly workgroupSize: number;
  readonly elementsPerInvocation: number;
}

export interface AutotuneComputePassLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
> {
  setPipeline(pipeline: TPipeline): void;
  setBindGroup(index: number, bindGroup: TBindGroup | null): void;
  dispatchWorkgroups(workgroupCountX: number, workgroupCountY?: number, workgroupCountZ?: number): void;
  end(): void;
}

export interface AutotuneCommandEncoderLike<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TQuerySet = GPUQuerySet,
  TBuffer = GPUBuffer,
  TCommandBuffer = GPUCommandBuffer,
> {
  beginComputePass(descriptor?: {
    readonly label?: string;
    readonly timestampWrites?: {
      readonly querySet: TQuerySet;
      readonly beginningOfPassWriteIndex: number;
      readonly endOfPassWriteIndex: number;
    };
  }): AutotuneComputePassLike<TPipeline, TBindGroup>;
  resolveQuerySet?(
    querySet: TQuerySet,
    firstQuery: number,
    queryCount: number,
    destination: TBuffer,
    destinationOffset: number,
  ): void;
  copyBufferToBuffer?(
    source: TBuffer,
    sourceOffset: number,
    destination: TBuffer,
    destinationOffset: number,
    size?: number,
  ): void;
  finish(): TCommandBuffer;
}

export interface AutotuneQueueLike<TCommandBuffer = GPUCommandBuffer> {
  submit(commandBuffers: Iterable<TCommandBuffer>): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface AutotuneQuerySetLike {
  destroy(): void;
}

export interface AutotuneReadBufferLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface AutotuneGpuDeviceLike<
  TShaderModule = GPUShaderModule,
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TQuerySet extends AutotuneQuerySetLike = GPUQuerySet,
  TBuffer extends AutotuneReadBufferLike = GPUBuffer,
  TCommandBuffer = GPUCommandBuffer,
  TPipelineLayout = GPUPipelineLayout,
> {
  readonly features?: ReadonlySet<string>;
  readonly limits?: {
    readonly maxComputeInvocationsPerWorkgroup?: number;
    readonly maxComputeWorkgroupSizeX?: number;
    readonly maxComputeWorkgroupsPerDimension?: number;
  };
  readonly adapterInfo?: GpuAdapterInfoLike;
  readonly queue: AutotuneQueueLike<TCommandBuffer>;
  createShaderModule(descriptor: { readonly code: string; readonly label?: string }): TShaderModule;
  createComputePipelineAsync(descriptor: {
    readonly label?: string;
    readonly layout: "auto" | TPipelineLayout;
    readonly compute: { readonly module: TShaderModule; readonly entryPoint: string };
  }): Promise<TPipeline>;
  createCommandEncoder(descriptor?: { readonly label?: string }): AutotuneCommandEncoderLike<
    TPipeline,
    TBindGroup,
    TQuerySet,
    TBuffer,
    TCommandBuffer
  >;
  createQuerySet?(descriptor: {
    readonly type: "timestamp";
    readonly count: number;
    readonly label?: string;
  }): TQuerySet;
  createBuffer?(descriptor: {
    readonly size: number;
    readonly usage: number;
    readonly label?: string;
  }): TBuffer;
  pushErrorScope?(filter: "validation" | "out-of-memory" | "internal"): void;
  popErrorScope?(): Promise<{ readonly message: string } | null>;
}

export interface TuneComputeKernelOptions<
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TPipelineLayout = GPUPipelineLayout,
> {
  readonly budgetMs?: number;
  readonly minSampleMs?: number;
  readonly seedCount?: number;
  readonly playoffCount?: number;
  readonly seed?: number;
  readonly shouldAbort?: () => boolean;
  readonly useTimestampQuery?: boolean;
  readonly pipelineLayout?: "auto" | TPipelineLayout;
  readonly cache?: TuneCacheHandle;
  readonly hullVersion?: string;
  readonly layoutHash?: string | number;
  readonly envSignature?: string;
  readonly adapterInfo?: GpuAdapterInfoLike;
  readonly warmStart?: readonly GpuTuneConfig[];
  readonly useBuiltinPriors?: boolean;
  readonly dispatch?: (
    pass: AutotuneComputePassLike<TPipeline, TBindGroup>,
    specialized: SpecializedComputeWgsl,
    elementCount: number,
  ) => void;
  readonly now?: () => number;
}

export interface TuneComputeStats {
  readonly baselineMs: number;
  readonly bestMs: number;
  readonly speedup: number;
  readonly evaluations: number;
  readonly elapsedMs: number;
  readonly compileMs: number;
  readonly aborted: boolean;
  readonly completed: boolean;
  readonly timingMode: "cached" | "timestamp-query" | "work-done";
}

export interface TuneComputeKernelResult<TPipeline = GPUComputePipeline> {
  readonly config: GpuTuneConfig;
  readonly pipeline: TPipeline;
  readonly entryPoint: string;
  readonly workgroupSize: number;
  readonly elementsPerInvocation: number;
  readonly cached: boolean;
  readonly stats: TuneComputeStats;
}
