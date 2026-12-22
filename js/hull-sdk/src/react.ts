import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type DependencyList,
  type RefObject,
} from "react";

export type HullStageStatus = "loading" | "live" | "fallback";

export interface HullStageMountContext {
  readonly signal: AbortSignal;
  readonly fallback: (reason?: unknown) => void;
}

export type HullStageMount = (
  canvas: HTMLCanvasElement,
  ctx: HullStageMountContext,
) => void | (() => void) | Promise<void | (() => void)>;

export interface UseHullStageOptions {
  readonly onError?: (error: unknown) => void;
  readonly onStatusChange?: (status: HullStageStatus) => void;
}

export interface UseHullStageResult {
  readonly status: HullStageStatus;
  readonly retry: () => void;
}

/**
 * React `useEffect` lifecycle hook for mounting a Hull WebGPU stage with automatic
 * `AbortController` teardown on unmount / dependency changes and WebGPU fallback handling.
 */
export function useHullStage(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  mount: HullStageMount,
  deps: DependencyList = [],
  opts?: UseHullStageOptions,
): UseHullStageResult {
  const [status, setStatus] = useState<HullStageStatus>("loading");
  const [attempt, setAttempt] = useState(0);
  const mountRef = useRef(mount);
  const optsRef = useRef(opts);
  mountRef.current = mount;
  optsRef.current = opts;

  const retry = useCallback(() => {
    setAttempt((n) => n + 1);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const controller = new AbortController();
    const { signal } = controller;

    const updateStatus = (next: HullStageStatus): void => {
      setStatus(next);
      optsRef.current?.onStatusChange?.(next);
    };

    const fallback = (reason?: unknown): void => {
      if (signal.aborted) return;
      if (reason !== undefined) optsRef.current?.onError?.(reason);
      controller.abort();
      updateStatus("fallback");
    };

    updateStatus("loading");

    // StrictMode and fast unmounts abort before this microtask runs. Mounting then
    // would leak: an "abort" listener added to an aborted signal never fires.
    void Promise.resolve()
      .then(() => (signal.aborted ? undefined : mountRef.current(canvas, { signal, fallback })))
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
        const onError = optsRef.current?.onError;
        if (onError) {
          onError(error);
        } else {
          console.error(error);
        }
        controller.abort();
        updateStatus("fallback");
      });

    return () => {
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canvasRef, attempt, ...deps]);

  return { status, retry };
}
