import { createSignal, onSettled, type Accessor } from "solid-js";

export type HullStageStatus = "loading" | "live" | "fallback";

export interface HullStageMountContext {
  readonly signal: AbortSignal;
  readonly fallback: (reason?: unknown) => void;
}

export type HullStageMount = (
  canvas: HTMLCanvasElement,
  ctx: HullStageMountContext,
) => void | (() => void) | Promise<void | (() => void)>;

export interface CreateHullStageOptions {
  readonly onError?: (error: unknown) => void;
  readonly onStatusChange?: (status: HullStageStatus) => void;
}

export interface HullStageHandle {
  readonly status: Accessor<HullStageStatus>;
  readonly retry: () => void;
}

/**
 * Solid 2 `onSettled` lifecycle hook for mounting a Hull WebGPU stage with automatic
 * `AbortController` teardown on route change / unmount and WebGPU fallback handling.
 */
export function createHullStage(
  getCanvas: () => HTMLCanvasElement | null | undefined,
  mount: HullStageMount,
  opts?: CreateHullStageOptions,
): HullStageHandle {
  const [status, setStatus] = createSignal<HullStageStatus>("loading");
  let controller: AbortController | undefined;
  let disposed = false;

  const updateStatus = (next: HullStageStatus): void => {
    setStatus(next);
    opts?.onStatusChange?.(next);
  };

  const start = (): void => {
    controller?.abort();
    controller = undefined;
    if (disposed) return;

    const canvas = getCanvas();
    if (!canvas) return;

    const next = new AbortController();
    controller = next;
    const { signal } = next;
    updateStatus("loading");

    const fallback = (reason?: unknown): void => {
      if (signal.aborted) return;
      if (reason !== undefined) opts?.onError?.(reason);
      next.abort();
      if (controller === next) controller = undefined;
      updateStatus("fallback");
    };

    // An unmount or retry can abort before this microtask runs. Mounting then
    // would leak: an "abort" listener added to an aborted signal never fires.
    void Promise.resolve()
      .then(() => (signal.aborted ? undefined : mount(canvas, { signal, fallback })))
      .then((cleanup) => {
        if (typeof cleanup === "function") {
          if (signal.aborted) {
            cleanup();
          } else {
            signal.addEventListener("abort", cleanup, { once: true });
          }
        }
        if (!signal.aborted) updateStatus("live");
      })
      .catch((error: unknown) => {
        if (signal.aborted) return;
        if (opts?.onError) {
          opts.onError(error);
        } else {
          console.error(error);
        }
        next.abort();
        if (controller === next) controller = undefined;
        updateStatus("fallback");
      });
  };

  onSettled(() => {
    start();
    return () => {
      disposed = true;
      controller?.abort();
      controller = undefined;
    };
  });

  return {
    status,
    retry: start,
  };
}
