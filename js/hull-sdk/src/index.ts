export {
  createGpuContext,
  type GpuAdapterLike,
  type GpuCanvasContextLike,
  type GpuCanvasLike,
  type GpuCanvasSize,
  type GpuContext,
  type GpuContextDeviceLike,
  type GpuContextOptions,
  type GpuDeviceLostInfoLike,
  type GpuErrorLike,
  type GpuHdrFormat,
  type GpuProviderLike,
  type GpuResizeOptions,
  type GpuSrgbFormat,
  type GpuSwapchainTextureLike,
  type GpuUncapturedErrorEventLike,
} from "./context";

export {
  dispatchChainedCompute,
  dispatchCoalescedCompute,
  dispatchResidentLoop,
  type CommandEncoderLike,
  type ComputeDispatchSpec,
  type ComputeDispatchTarget,
  type ComputeIndirectDispatch,
  type ComputePassDescriptorLike,
  type ComputePassEncoderLike,
  type ResidentLoopBindGroups,
  type ResidentLoopSpec,
  type ResidentLoopStage,
} from "./compute";

export {
  createComputeBatchRunner,
  type BatchCommandEncoderLike,
  type BatchDeviceLike,
  type BatchQueueLike,
  type BatchReadbackBufferLike,
  type ComputeBatchReadoutSpec,
  type ComputeBatchRunnerHandle,
  type ComputeBatchRunnerOptions,
  type ComputeBatchRunSummary,
} from "./compute_batch";

export {
  createGpuPassTimer,
  type GpuPassTimerDeviceLike,
  type GpuPassTimerEncoderLike,
  type GpuPassTimerHandle,
  type GpuPassTimerQueueLike,
  type GpuPassTimestampWrites,
  type GpuQuerySetLike,
  type GpuReadbackBufferLike,
} from "./timer";

export {
  installGpuLeakGuard,
  type GpuDestroyableLike,
  type GpuLeakGuardCommandEncoderLike,
  type GpuLeakGuardDeviceLike,
  type GpuLeakGuardHandle,
  type GpuLeakGuardOptions,
  type GpuRenderPassColorAttachmentLike,
  type GpuRenderPassDescriptorLike,
  type GpuResourceDelta,
  type GpuResourceStats,
  type HullGpuLeakGuardGlobal,
} from "./leak_guard";

export {
  createFixedStepLoop,
  type FixedStepLoopHandle,
  type FixedStepLoopOptions,
  type FixedStepPerfStats,
  type FixedStepRenderFrame,
} from "./loop";

export {
  compileShaders,
  createGpuGraph,
  createMipPyramid,
  createMsaaTarget,
  createTableBuffers,
  type CompiledShaderMap,
  type CompiledShadersResult,
  type CompileShadersOptions,
  type DestroyableTarget,
  type GpuGraphContextLike,
  type GpuGraphHandle,
  type GpuGraphSpec,
  type GpuGraphTargetContext,
  type HullCpuTableColumnLayoutLike,
  type HullCpuTableLayoutLike,
  type HullGpuTableLayoutLike,
  type HullLayoutLike,
  type HullMemoryProgramLike,
  type HullTableLayoutLike,
  type MipLevelSize,
  type MipPyramidHandle,
  type MipPyramidOptions,
  type MipTextureLike,
  type MsaaColorAttachment,
  type MsaaTargetHandle,
  type MsaaTargetOptions,
  type ShaderCompilationInfoLike,
  type ShaderCompilationMessageLike,
  type ShaderCompilerDeviceLike,
  type ShaderDiagnostic,
  type ShaderModuleLike,
  type TableBufferDeviceLike,
  type TableBufferLike,
  type TableBufferQueueLike,
  type TableBuffersHandle,
  type TableBuffersOptions,
  type TextureFactoryDeviceLike,
  type UploadTableOptions,
} from "./graph";

export {
  createPingPongBuffers,
  createTexturePair,
  createVolumePair,
  type PingPongBuffersHandle,
  type PingPongBuffersOptions,
  type TextureDeviceLike,
  type TexturePairHandle,
  type TexturePairOptions,
  type VolumeDeviceLike,
  type VolumeFormat,
  type VolumePairHandle,
  type VolumePairOptions,
  type VolumeTextureLike,
} from "./pingpong";

export {
  createRenderBindGroup,
  createShaderBindGroup,
  type BindGroupDescriptorLike,
  type BindGroupDeviceLike,
  type BindGroupEntryLike,
  type BindGroupPipelineLike,
  type BufferResourceLike,
  type ExternalTextureResourceLike,
  type GPUBufferBindingLike,
  type MergedShaderGroupResources,
  type SamplerResourceLike,
  type ShaderBindGroupOptions,
  type ShaderBindingKind,
  type ShaderBindingMap,
  type ShaderBindingMeta,
  type ShaderGroupKeys,
  type ShaderGroupResources,
  type ShaderResourceForKind,
  type TextureViewResourceLike,
} from "./bindings";

export {
  applyPanelViewport,
  createViewportHost,
  type ViewportDocumentLike,
  type ViewportElementLike,
  type ViewportEventTargetLike,
  type ViewportHostContextLike,
  type ViewportHostHandle,
  type ViewportHostOptions,
  type ViewportMediaQueryListLike,
  type ViewportPanelSpec,
  type ViewportPanelState,
  type ViewportRectLike,
  type ViewportRenderPassLike,
  type ViewportResizeObserverCtor,
  type ViewportResizeObserverLike,
  type ViewportUpdateSnapshot,
  type ViewportWindowLike,
} from "./viewport_host";

export {
  BUFFER_INDIRECT,
  INDIRECT_DRAW_STRIDE_BYTES,
  createIndirectDrawBuffer,
  drawIndexedIndirectBatch,
  type IndirectDrawArgs,
  type IndirectDrawBufferHandle,
  type IndirectDrawBufferOptions,
  type IndirectDrawDeviceLike,
  type IndirectDrawQueueLike,
  type IndirectRenderPassLike,
} from "./indirect";

export {
  INDIRECT_DISPATCH_STRIDE_BYTES,
  createIndirectDispatchBuffer,
  type IndirectDispatchArgs,
  type IndirectDispatchBufferHandle,
  type IndirectDispatchBufferOptions,
  type IndirectDispatchDeviceLike,
  type IndirectDispatchQueueLike,
} from "./indirect_compute";

export {
  createStatefulHmrBridge,
  migrateHullSlab,
  type HullHmrModuleLike,
  type HullHmrProgramLike,
  type HullSlabBlockColumnLayoutLike,
  type HullSlabColumnLayoutLike,
  type HullSlabLayoutLike,
  type HullSlabMigrationResult,
  type HullSlabTableLayoutLike,
  type StatefulHmrBridgeHandle,
  type StatefulHmrBridgeOptions,
  type StatefulHmrSwapResult,
} from "./slab_hmr";

export {
  detectTimerResolutionUs,
  fitRidge,
  measureAdaptiveMs,
} from "./autotune_math";

export {
  searchOnlineFactored,
  type FactoredBatchEvaluator,
  type FactoredEvaluator,
  type FactoredSearchOptions,
  type FactoredSearchResult,
  type TuneAxis,
} from "./autotune_ridge";

export {
  buildTuneCacheKey,
  createTuneCache,
  detectEnvSignature,
  type GpuAdapterInfoLike,
  type TuneCacheBackend,
  type TuneCacheHandle,
  type TuneCacheKeyParts,
  type TuneCacheOptions,
  type TuneCacheRecord,
} from "./autotune_cache";

export {
  getBuiltinCpuPriors,
  getBuiltinGpuPriors,
  selectPortableSeeds,
  type PortableDeviceObservation,
  type PortableSeedSelection,
  type PortableSeedTiming,
  type SelectPortableSeedsOptions,
} from "./autotune_priors";

export {
  tuneWasmProgram,
  type CpuTuneConfig,
  type HullCpuTuneSpace,
  type HullTunableWasmProgramLike,
  type HullWasmLayoutHintLike,
  type TuneWasmKernelResult,
  type TuneWasmProgramOptions,
  type TuneWasmResult,
} from "./autotune";

export { specializeComputeWgsl } from "./autotune_wgsl";

export { tuneComputeKernel } from "./autotune_gpu";

export type {
  AutotuneCommandEncoderLike,
  AutotuneComputePassLike,
  AutotuneGpuDeviceLike,
  AutotuneQuerySetLike,
  AutotuneQueueLike,
  AutotuneReadBufferLike,
  GpuTuneConfig,
  HullGpuTuneSpace,
  SpecializedComputeWgsl,
  TuneComputeKernelOptions,
  TuneComputeKernelResult,
  TuneComputeStats,
} from "./autotune_gpu_types";

export {
  classifyMemoryTier,
  createMemoryBudgetSentinel,
  type GuardAllocationOptions,
  type LockInfoLike,
  type LockManagerLike,
  type LockManagerSnapshotLike,
  type MemoryBudgetSentinelHandle,
  type MemoryBudgetSentinelOptions,
  type MemoryTier,
  type SentinelWindowLike,
} from "./memory_sentinel";

export {
  recommendedWasmThreads,
  selectComputeBackend,
  type BackendProbeResult,
  type ComputeBackendDecision,
  type SelectComputeBackendOptions,
  type WasmThreadRecommendationOptions,
} from "./capability_router";

export {
  createAudioWorkletHost,
  type AudioWorkletContextLike,
  type AudioWorkletHostBaseOptions,
  type AudioWorkletHostHandle,
  type AudioWorkletHostOptions,
  type AudioWorkletIoColumns,
  type AudioWorkletLoaderLike,
  type AudioWorkletNodeCreateOptions,
  type AudioWorkletNodeLike,
  type AudioWorkletPortLike,
  type AudioWorkletWasmSource,
  type ResolvedAudioWorkletLayout,
} from "./audio_worklet";

export {
  decodeWav,
  encodeWavFloat32,
  encodeWavPcm16,
  encodeWavPcm24,
  type DecodedWav,
  type WavEncodeOptions,
  type WavEncodingFormat,
} from "./audio_wav";

export {
  measureLoudnessBs1770,
  normalizeAudioLoudness,
  type LoudnessMetrics,
  type LoudnessNormalizeOptions,
  type LoudnessNormalizeResult,
} from "./audio_loudness";

export {
  concentricDiskSample,
  halton,
  hashSeed32,
  r2Sequence,
  stratifiedShutterOffset,
} from "./sample_seq";

export {
  agxTonemapLinear,
  agxTonemapSrgb,
  float16ToFloat32,
  linearToSrgb,
  srgbToLinear,
} from "./color_hdr";
