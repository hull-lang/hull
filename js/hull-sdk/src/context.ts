// WebGPU adapter/device/canvas bootstrap with DPR-clamped resize, sRGB/HDR format
// negotiation, abort/lost/error wiring, and optional leak guard instrumentation.

import {
  installGpuLeakGuard,
  type GpuLeakGuardDeviceLike,
  type GpuLeakGuardHandle,
  type GpuLeakGuardOptions,
} from "./leak_guard";

export type GpuHdrFormat = "rg11b10ufloat" | "rgba16float";
export type GpuSrgbFormat = "bgra8unorm-srgb" | "rgba8unorm-srgb";

export interface GpuCanvasSize {
  readonly width: number;
  readonly height: number;
  readonly dpr: number;
}

export interface GpuResizeOptions {
  /** Override devicePixelRatio (defaults to `window.devicePixelRatio || 1`). */
  readonly dpr?: number;
  /** Maximum allowed devicePixelRatio before clamping against `maxTextureDimension2D`. */
  readonly maxDpr?: number;
  /** Minimum pixel dimension for both width and height (default: 1). */
  readonly minSize?: number;
}

export interface GpuSwapchainTextureLike<TView = unknown> {
  createView(descriptor?: GPUTextureViewDescriptor): TView;
}

export interface GpuCanvasContextLike<
  TDevice = never,
  TView = unknown,
> {
  configure(configuration: {
    readonly device: TDevice;
    readonly format: GPUTextureFormat;
    readonly alphaMode?: GPUCanvasAlphaMode;
    readonly viewFormats?: readonly GPUTextureFormat[];
  }): void;
  unconfigure(): void;
  getCurrentTexture(): GpuSwapchainTextureLike<TView>;
}

export interface GpuCanvasLike<TContext = unknown> {
  width: number;
  height: number;
  readonly clientWidth: number;
  readonly clientHeight: number;
  getContext(contextId: "webgpu"): TContext | null;
}

export interface GpuDeviceLostInfoLike {
  readonly reason: GPUDeviceLostReason;
  readonly message: string;
}

export interface GpuErrorLike {
  readonly message: string;
}

export interface GpuUncapturedErrorEventLike<TError extends GpuErrorLike = GpuErrorLike> {
  readonly error: TError;
}

export interface GpuContextDeviceLike<
  TLostInfo extends GpuDeviceLostInfoLike = GpuDeviceLostInfoLike,
  TError extends GpuErrorLike = GpuErrorLike,
> extends GpuLeakGuardDeviceLike<
    never,
    { destroy(): void },
    never,
    { destroy(): void },
    never,
    unknown,
    never,
    never,
    unknown
  > {
  readonly features: ReadonlySet<string>;
  readonly limits: { readonly maxTextureDimension2D: number };
  readonly lost: Promise<TLostInfo>;
  addEventListener(
    type: "uncapturederror",
    listener: (event: GpuUncapturedErrorEventLike<TError>) => void,
  ): void;
  removeEventListener(
    type: "uncapturederror",
    listener: (event: GpuUncapturedErrorEventLike<TError>) => void,
  ): void;
  destroy(): void;
}

export interface GpuAdapterLike<TDevice = unknown> {
  readonly features: ReadonlySet<string>;
  requestDevice(descriptor?: GPUDeviceDescriptor): Promise<TDevice>;
}

export interface GpuProviderLike<
  TDevice = unknown,
  TAdapter extends GpuAdapterLike<TDevice> = GpuAdapterLike<TDevice>,
> {
  requestAdapter(options?: GPURequestAdapterOptions): Promise<TAdapter | null>;
  getPreferredCanvasFormat(): GPUTextureFormat;
}

export interface GpuContextOptions<
  TDevice extends GpuContextDeviceLike = GPUDevice,
  TAdapter extends GpuAdapterLike<TDevice> = GpuAdapterLike<TDevice>,
> {
  readonly powerPreference?: GPUPowerPreference;
  /** Additional optional features to request when supported by the adapter. */
  readonly optionalFeatures?: readonly GPUFeatureName[];
  /** Features that must be present on the adapter; throws if unavailable. */
  readonly requiredFeatures?: readonly GPUFeatureName[];
  readonly requiredLimits?: Record<string, GPUSize64 | undefined>;
  readonly alphaMode?: GPUCanvasAlphaMode;
  /**
   * Configure an sRGB view format (`bgra8unorm-srgb` / `rgba8unorm-srgb`) on the swapchain
   * and return sRGB views from `getCurrentView()` (default: true).
   */
  readonly srgb?: boolean;
  /** Maximum DPR cap applied by `resize()` (optional). */
  readonly maxDpr?: number;
  /** Minimum width/height in physical pixels applied by `resize()` (default: 1). */
  readonly minSize?: number;
  /** Install `installGpuLeakGuard` on the created device (default: true). Pass `false` to disable. */
  readonly leakGuard?: boolean | GpuLeakGuardOptions;
  /** AbortSignal for async setup cancellation and automatic disposal. */
  readonly signal?: AbortSignal;
  /** Invoked if the GPU device is lost while not disposed/aborted. */
  readonly onLost?: (info: Awaited<TDevice["lost"]>) => void;
  /** Invoked on `uncapturederror` events from the GPU device. */
  readonly onError?: (error: GpuErrorLike) => void;
  /** Optional WebGPU entry point override (defaults to `navigator.gpu`). */
  readonly gpu?: GpuProviderLike<TDevice, TAdapter>;
}

export interface GpuContext<
  TCanvas = HTMLCanvasElement,
  TAdapter = GPUAdapter,
  TDevice = GPUDevice,
  TContext = GPUCanvasContext,
  TView = GPUTextureView,
> {
  readonly canvas: TCanvas;
  readonly adapter: TAdapter;
  readonly device: TDevice;
  readonly context: TContext;
  readonly canvasFormat: GPUTextureFormat;
  readonly outputFormat: GPUTextureFormat;
  readonly hdrFormat: GpuHdrFormat;
  readonly guard: GpuLeakGuardHandle | undefined;
  readonly disposed: boolean;
  getCurrentView(): TView;
  resize(opts?: GpuResizeOptions): GpuCanvasSize;
  dispose(): void;
}

const AUTO_OPTIONAL_FEATURES: readonly GPUFeatureName[] = [
  "rg11b10ufloat-renderable",
  "timestamp-query",
];

function throwIfAborted(signal: AbortSignal | undefined): void {
  if (!signal?.aborted) return;
  if (signal.reason !== undefined) throw signal.reason;
  throw new Error("WebGPU context initialization aborted");
}

function resolveSrgbFormat(format: GPUTextureFormat): GpuSrgbFormat {
  return format === "bgra8unorm" ? "bgra8unorm-srgb" : "rgba8unorm-srgb";
}

/**
 * Bootstraps a high-performance WebGPU adapter, device, and configured `GPUCanvasContext`.
 * Auto-opts into `"rg11b10ufloat-renderable"` and `"timestamp-query"` when available,
 * wires `device.lost` and `uncapturederror`, respects `AbortSignal`, and provides
 * DPR-clamped `resize()` plus idempotent `dispose()`.
 */
export function createGpuContext<TCanvas extends HTMLCanvasElement>(
  canvas: TCanvas,
  opts?: GpuContextOptions<GPUDevice, GPUAdapter>,
): Promise<GpuContext<TCanvas>>;
export function createGpuContext<
  TDevice extends GpuContextDeviceLike = GPUDevice,
  TAdapter extends GpuAdapterLike<TDevice> = GpuAdapterLike<TDevice>,
  TView = GPUTextureView,
  TContext extends GpuCanvasContextLike<TDevice, TView> = GpuCanvasContextLike<TDevice, TView>,
  TCanvas extends GpuCanvasLike<TContext> = GpuCanvasLike<TContext>,
>(
  canvas: TCanvas & GpuCanvasLike<GpuCanvasContextLike<TDevice, TView>>,
  opts?: GpuContextOptions<TDevice, TAdapter>,
): Promise<GpuContext<TCanvas, TAdapter, TDevice, TContext, TView>>;
export async function createGpuContext<
  TDevice extends GpuContextDeviceLike,
  TAdapter extends GpuAdapterLike<TDevice>,
  TView,
  TContext extends GpuCanvasContextLike<TDevice, TView>,
  TCanvas extends GpuCanvasLike<TContext>,
>(
  canvas: TCanvas & GpuCanvasLike<GpuCanvasContextLike<TDevice, TView>>,
  opts: GpuContextOptions<TDevice, TAdapter> = {},
): Promise<GpuContext<TCanvas, TAdapter, TDevice, TContext, TView>> {
  const signal = opts.signal;
  throwIfAborted(signal);

  const gpu =
    opts.gpu ??
    (typeof navigator !== "undefined"
      ? (navigator.gpu as GpuProviderLike<TDevice, TAdapter> | undefined)
      : undefined);
  if (!gpu) {
    throw new Error("WebGPU is unavailable in this environment");
  }

  const adapter = await gpu.requestAdapter({
    powerPreference: opts.powerPreference ?? "high-performance",
  });
  throwIfAborted(signal);
  if (!adapter) {
    throw new Error("No WebGPU adapter available");
  }

  const featureSet = new Set<GPUFeatureName>();
  if (opts.requiredFeatures) {
    for (const feature of opts.requiredFeatures) {
      if (!adapter.features.has(feature)) {
        throw new Error(`Required WebGPU feature unavailable: ${feature}`);
      }
      featureSet.add(feature);
    }
  }
  for (const feature of AUTO_OPTIONAL_FEATURES) {
    if (adapter.features.has(feature)) featureSet.add(feature);
  }
  if (opts.optionalFeatures) {
    for (const feature of opts.optionalFeatures) {
      if (adapter.features.has(feature)) featureSet.add(feature);
    }
  }

  const device = await adapter.requestDevice({
    requiredFeatures: Array.from(featureSet),
    ...(opts.requiredLimits !== undefined ? { requiredLimits: opts.requiredLimits } : {}),
  });

  let disposed = false;
  let guard: GpuLeakGuardHandle | undefined;
  let configured: { unconfigure(): void } | undefined;

  const handleUncaptured = (event: GpuUncapturedErrorEventLike): void => {
    if (disposed || signal?.aborted) return;
    opts.onError?.(event.error);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    signal?.removeEventListener("abort", dispose);
    device.removeEventListener("uncapturederror", handleUncaptured);
    guard?.dispose();
    try {
      configured?.unconfigure();
    } catch {
      // Context may already be torn down
    }
    device.destroy();
  };

  // The device is live from here on: any failure must release it.
  try {
    throwIfAborted(signal);

    const context = canvas.getContext("webgpu");
    if (!context) {
      throw new Error("WebGPU canvas context unavailable");
    }

    const canvasFormat = gpu.getPreferredCanvasFormat();
    const useSrgb = opts.srgb !== false;
    const outputFormat: GPUTextureFormat = useSrgb ? resolveSrgbFormat(canvasFormat) : canvasFormat;
    const hdrFormat: GpuHdrFormat = device.features.has("rg11b10ufloat-renderable")
      ? "rg11b10ufloat"
      : "rgba16float";

    if (useSrgb) {
      context.configure({
        device,
        format: canvasFormat,
        alphaMode: opts.alphaMode ?? "opaque",
        viewFormats: [outputFormat],
      });
    } else {
      context.configure({
        device,
        format: canvasFormat,
        alphaMode: opts.alphaMode ?? "opaque",
      });
    }
    configured = context;

    guard =
      opts.leakGuard === false
        ? undefined
        : installGpuLeakGuard(
            device,
            typeof opts.leakGuard === "object" ? opts.leakGuard : undefined,
          );

    device.addEventListener("uncapturederror", handleUncaptured);

    void device.lost.then((info) => {
      if (!disposed && !signal?.aborted) {
        opts.onLost?.(info as Awaited<TDevice["lost"]>);
      }
    });

    const viewDesc: GPUTextureViewDescriptor | undefined = useSrgb
      ? Object.freeze({ format: outputFormat })
      : undefined;

    const getCurrentView = (): TView => {
      const tex = context.getCurrentTexture();
      return viewDesc ? tex.createView(viewDesc) : tex.createView();
    };

    const defaultMaxDpr = opts.maxDpr;
    const defaultMinSize = Math.max(1, opts.minSize ?? 1);

    const resize = (resizeOpts?: GpuResizeOptions): GpuCanvasSize => {
      const cssWidth = Math.max(1, canvas.clientWidth || canvas.width || 1);
      const cssHeight = Math.max(1, canvas.clientHeight || canvas.height || 1);
      const baseDpr =
        resizeOpts?.dpr ?? (typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1);
      const capDpr = resizeOpts?.maxDpr ?? defaultMaxDpr;
      const requestedDpr = capDpr !== undefined ? Math.min(baseDpr, capDpr) : baseDpr;
      const maxDim = device.limits.maxTextureDimension2D;
      const maxAllowedDpr = maxDim / Math.max(cssWidth, cssHeight);
      const dpr = Math.max(0.1, Math.min(requestedDpr, maxAllowedDpr));
      const minSize = Math.max(1, resizeOpts?.minSize ?? defaultMinSize);
      const width = Math.min(maxDim, Math.max(minSize, Math.round(cssWidth * dpr)));
      const height = Math.min(maxDim, Math.max(minSize, Math.round(cssHeight * dpr)));
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      return { width, height, dpr };
    };

    signal?.addEventListener("abort", dispose, { once: true });

    return {
      canvas,
      adapter,
      device,
      context,
      canvasFormat,
      outputFormat,
      hdrFormat,
      guard,
      get disposed() {
        return disposed;
      },
      getCurrentView,
      resize,
      dispose,
    };
  } catch (error) {
    dispose();
    throw error;
  }
}
