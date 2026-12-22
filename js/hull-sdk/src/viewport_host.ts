// Multi-panel scissor-viewport host for 1-GPUDevice + 1-fixed-canvas pages.
// Tracks DOM panel bounds via ResizeObserver + scroll offset, re-projects stationary
// pointers during scroll, computes clipped scissor rects + 1-panel lookahead culling,
// and respects `prefers-reduced-motion`.

import type { GpuCanvasSize } from "./context";

export interface ViewportRectLike {
  readonly left: number;
  readonly top: number;
  readonly width: number;
  readonly height: number;
}

export interface ViewportEventTargetLike {
  addEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject,
    options?: boolean | AddEventListenerOptions,
  ): void;
  removeEventListener(
    type: string,
    listener: EventListenerOrEventListenerObject,
    options?: boolean | AddEventListenerOptions,
  ): void;
}

export interface ViewportElementLike extends ViewportEventTargetLike {
  getBoundingClientRect(): ViewportRectLike;
}

export interface ViewportMediaQueryListLike extends ViewportEventTargetLike {
  readonly matches: boolean;
}

export interface ViewportWindowLike extends ViewportEventTargetLike {
  readonly scrollX: number;
  readonly scrollY: number;
  matchMedia?(query: string): ViewportMediaQueryListLike;
}

export interface ViewportDocumentLike {
  readonly body: ViewportElementLike | null;
}

export interface ViewportResizeObserverLike {
  observe(target: ViewportElementLike): void;
  disconnect(): void;
}

export type ViewportResizeObserverCtor = new (callback: () => void) => ViewportResizeObserverLike;

export interface ViewportHostContextLike {
  readonly canvas: { readonly width: number; readonly height: number };
  resize(): GpuCanvasSize;
}

export interface ViewportRenderPassLike {
  setViewport(
    x: number,
    y: number,
    width: number,
    height: number,
    minDepth: number,
    maxDepth: number,
  ): void;
  setScissorRect(x: number, y: number, width: number, height: number): void;
}

export interface ViewportPanelSpec<TId extends string = string> {
  readonly id: TId;
  readonly element: ViewportElementLike;
}

export interface ViewportPanelState<TId extends string = string> {
  readonly id: TId;
  readonly index: number;
  readonly element: ViewportElementLike;
  /** Document-space physical pixel left coordinate. */
  readonly left: number;
  /** Document-space physical pixel top coordinate. */
  readonly top: number;
  /** Physical pixel width (at least 1). */
  readonly width: number;
  /** Physical pixel height (at least 1). */
  readonly height: number;
  /** Canvas-space unclipped viewport left (`left - offsetX`). */
  readonly viewportLeft: number;
  /** Canvas-space unclipped viewport top (`top - offsetY`). */
  readonly viewportTop: number;
  /** Clipped scissor X in physical canvas pixels (`[0, canvas.width]`). */
  readonly scissorX: number;
  /** Clipped scissor Y in physical canvas pixels (`[0, canvas.height]`). */
  readonly scissorY: number;
  /** Clipped scissor width in physical canvas pixels (`>= 0`). */
  readonly scissorWidth: number;
  /** Clipped scissor height in physical canvas pixels (`>= 0`). */
  readonly scissorHeight: number;
  /** True when the panel intersects the canvas with non-zero clipped area. */
  readonly visible: boolean;
  /** True when the panel is visible or within `lookaheadPanels` heights of the viewport. */
  readonly near: boolean;
  /** True on the first update after entering the lookahead band (or after resize) to reset trails. */
  readonly entering: boolean;
  /** Normalized pointer X in `[-0.5, 0.5]` when hovered, otherwise `0`. */
  readonly aimX: number;
  /** Normalized pointer Y in `[-0.5, 0.5]` when hovered, otherwise `0`. */
  readonly aimY: number;
  /** True while a primary pointer is active over this panel and motion is not paused. */
  readonly over: boolean;
}

export interface ViewportUpdateSnapshot<TId extends string = string> {
  /** Reused array of currently visible panels (zero per-frame allocations). */
  readonly visible: readonly ViewportPanelState<TId>[];
  /** True if any panel has `entering === true` on this update. */
  readonly anyEntering: boolean;
  readonly offsetX: number;
  readonly offsetY: number;
  readonly dpr: number;
  readonly canvasWidth: number;
  readonly canvasHeight: number;
}

export interface ViewportHostOptions<TId extends string = string> {
  /** Lookahead margin in panel heights for zero-smear offscreen preparation (default: 1). */
  readonly lookaheadPanels?: number;
  /** Observe `document.body` layout changes in ResizeObserver (default: true). */
  readonly observeBody?: boolean;
  /** Optional AbortSignal for automatic disposal. */
  readonly signal?: AbortSignal;
  /** Invoked when `prefers-reduced-motion` changes or `setPaused()` is called. */
  readonly onMotionChange?: (paused: boolean) => void;
  /** Invoked on scroll events after re-projecting stationary pointers. */
  readonly onScroll?: () => void;
  /** Draw the first frame or a resize, even when paused. Calling update() again
   * here would consume the one-shot entering flags from this measurement. */
  readonly onMeasure?: (snapshot: ViewportUpdateSnapshot<TId>, host: ViewportHostHandle<TId>) => void;
  /** Optional host globals overrides (useful for deterministic testing). */
  readonly window?: ViewportWindowLike;
  readonly document?: ViewportDocumentLike;
  readonly ResizeObserver?: ViewportResizeObserverCtor;
}

export interface ViewportHostHandle<TId extends string = string> {
  readonly panels: readonly ViewportPanelState<TId>[];
  readonly reducedMotion: boolean;
  readonly paused: boolean;
  readonly dpr: number;
  readonly disposed: boolean;
  getPanel(id: TId): ViewportPanelState<TId> | undefined;
  /** Re-measures canvas size and panel `getBoundingClientRect()` rects, then refreshes visibility. */
  measure(): ViewportUpdateSnapshot<TId>;
  /** Zero-allocation per-frame visibility, scissor clipping, and lookahead update. */
  update(): ViewportUpdateSnapshot<TId>;
  /** Sets viewport (at 1:1 scale) and safely clipped scissor rect on a render pass. */
  applyToPass(
    pass: ViewportRenderPassLike,
    panel: ViewportPanelState<TId>,
    scaleX?: number,
    scaleY?: number,
  ): boolean;
  setPaused(paused: boolean): void;
  dispose(): void;
}

interface MutablePanelState<TId extends string> {
  readonly id: TId;
  readonly index: number;
  readonly element: ViewportElementLike;
  left: number;
  top: number;
  width: number;
  height: number;
  viewportLeft: number;
  viewportTop: number;
  scissorX: number;
  scissorY: number;
  scissorWidth: number;
  scissorHeight: number;
  visible: boolean;
  near: boolean;
  entering: boolean;
  prepared: boolean;
  aimX: number;
  aimY: number;
  over: boolean;
  clientX: number;
  clientY: number;
}

interface PointerEventLike {
  readonly isPrimary?: boolean;
  readonly clientX: number;
  readonly clientY: number;
  readonly pointerType?: string;
}

function isPointerEventLike(event: Event): event is Event & PointerEventLike {
  return "clientX" in event && "clientY" in event;
}

/**
 * Sets a render pass's viewport (when `scaleX === 1 && scaleY === 1`) and safely clipped
 * scissor rect for a panel. Keeps unclipped viewport projection for partially visible cards
 * so geometry never stretches as a panel scrolls across the screen edge.
 */
export function applyPanelViewport<TId extends string>(
  pass: ViewportRenderPassLike,
  panel: ViewportPanelState<TId>,
  canvasWidth: number,
  canvasHeight: number,
  scaleX = 1,
  scaleY = 1,
): boolean {
  const maxW = scaleX === 1 ? canvasWidth : Math.max(1, Math.round(canvasWidth * scaleX));
  const maxH = scaleY === 1 ? canvasHeight : Math.max(1, Math.round(canvasHeight * scaleY));

  const x = Math.max(0, Math.min(maxW, Math.floor(Math.max(0, panel.viewportLeft) * scaleX)));
  const y = Math.max(0, Math.min(maxH, Math.floor(Math.max(0, panel.viewportTop) * scaleY)));
  const right = Math.max(
    x,
    Math.min(maxW, Math.ceil(Math.min(canvasWidth, panel.viewportLeft + panel.width) * scaleX)),
  );
  const bottom = Math.max(
    y,
    Math.min(maxH, Math.ceil(Math.min(canvasHeight, panel.viewportTop + panel.height) * scaleY)),
  );
  const w = right - x;
  const h = bottom - y;
  if (w <= 0 || h <= 0) return false;

  if (scaleX === 1 && scaleY === 1) {
    pass.setViewport(panel.viewportLeft, panel.viewportTop, panel.width, panel.height, 0, 1);
  }
  pass.setScissorRect(x, y, w, h);
  return true;
}

/**
 * Coordinates multiple DOM preview panels rendered onto a single fixed WebGPU canvas.
 * Handles ResizeObserver + scroll tracking, stationary pointer re-projection on scroll,
 * safely clipped scissor rects, 1-panel lookahead culling (`near` / `entering`), and
 * `prefers-reduced-motion` without per-frame heap allocations.
 */
export function createViewportHost<const TId extends string = string>(
  ctx: ViewportHostContextLike,
  panelSpecs: readonly ViewportPanelSpec<TId>[],
  opts: ViewportHostOptions<TId> = {},
): ViewportHostHandle<TId> {
  opts.signal?.throwIfAborted();
  const win: ViewportWindowLike | undefined =
    opts.window ?? (typeof window !== "undefined" ? window : undefined);
  const doc: ViewportDocumentLike | undefined =
    opts.document ?? (typeof document !== "undefined" ? document : undefined);
  const ResizeObserverImpl: ViewportResizeObserverCtor | undefined =
    opts.ResizeObserver ?? (typeof ResizeObserver !== "undefined" ? ResizeObserver : undefined);

  const lookahead = Math.max(0, opts.lookaheadPanels ?? 1);
  const media = win?.matchMedia?.("(prefers-reduced-motion: reduce)");

  let reducedMotion = media?.matches ?? false;
  let paused = reducedMotion;
  let dpr = 1;
  let disposed = false;

  const panels: MutablePanelState<TId>[] = [];
  const byId = new Map<TId, MutablePanelState<TId>>();
  const visible: MutablePanelState<TId>[] = [];

  const snapshot = {
    visible,
    anyEntering: false,
    offsetX: 0,
    offsetY: 0,
    dpr: 1,
    canvasWidth: ctx.canvas.width,
    canvasHeight: ctx.canvas.height,
  };

  const getScrollX = (): number => win?.scrollX ?? 0;
  const getScrollY = (): number => win?.scrollY ?? 0;

  const projectPanel = (panel: MutablePanelState<TId>): void => {
    if (!panel.over || panel.width <= 0 || panel.height <= 0) return;
    const x = ((panel.clientX + getScrollX()) * dpr - panel.left) / panel.width;
    const y = ((panel.clientY + getScrollY()) * dpr - panel.top) / panel.height;
    panel.aimX = Math.min(1, Math.max(0, x)) - 0.5;
    panel.aimY = Math.min(1, Math.max(0, y)) - 0.5;
  };

  const leavePanel = (panel: MutablePanelState<TId>): void => {
    panel.over = false;
    panel.aimX = 0;
    panel.aimY = 0;
  };

  const cleanups: (() => void)[] = [];

  const listen = (
    target: ViewportEventTargetLike,
    type: string,
    listener: EventListener,
    passive = true,
  ): void => {
    target.addEventListener(type, listener, { passive });
    cleanups.push(() => target.removeEventListener(type, listener));
  };

  const update = (): ViewportUpdateSnapshot<TId> => {
    const offsetX = Math.round(getScrollX() * dpr);
    const offsetY = Math.round(getScrollY() * dpr);
    const canvasW = ctx.canvas.width;
    const canvasH = ctx.canvas.height;

    let visibleCount = 0;
    let anyEntering = false;

    for (let i = 0; i < panels.length; i++) {
      const panel = panels[i];
      if (!panel) continue;

      const vLeft = panel.left - offsetX;
      const vTop = panel.top - offsetY;
      panel.viewportLeft = vLeft;
      panel.viewportTop = vTop;

      const sx = Math.max(0, Math.min(canvasW, Math.floor(Math.max(0, vLeft))));
      const sy = Math.max(0, Math.min(canvasH, Math.floor(Math.max(0, vTop))));
      const sRight = Math.max(sx, Math.min(canvasW, Math.ceil(Math.min(canvasW, vLeft + panel.width))));
      const sBottom = Math.max(sy, Math.min(canvasH, Math.ceil(Math.min(canvasH, vTop + panel.height))));
      const sw = sRight - sx;
      const sh = sBottom - sy;

      panel.scissorX = sx;
      panel.scissorY = sy;
      panel.scissorWidth = sw;
      panel.scissorHeight = sh;

      const isVisible = sw > 0 && sh > 0;
      panel.visible = isVisible;
      if (isVisible) {
        visible[visibleCount] = panel;
        visibleCount += 1;
      }

      const marginY = lookahead * panel.height;
      const marginX = lookahead * panel.width;
      const isNear =
        vTop + panel.height + marginY > 0 &&
        vTop < canvasH + marginY &&
        vLeft + panel.width + marginX > 0 &&
        vLeft < canvasW + marginX;

      const isEntering = isNear && !panel.prepared;
      panel.near = isNear;
      panel.entering = isEntering;
      panel.prepared = isNear;
      if (isEntering) anyEntering = true;
    }

    visible.length = visibleCount;
    snapshot.anyEntering = anyEntering;
    snapshot.offsetX = offsetX;
    snapshot.offsetY = offsetY;
    snapshot.dpr = dpr;
    snapshot.canvasWidth = canvasW;
    snapshot.canvasHeight = canvasH;
    return snapshot;
  };

  const measure = (): ViewportUpdateSnapshot<TId> => {
    if (disposed) return snapshot;
    const resized = ctx.resize();
    dpr = resized.dpr;
    const scrollX = getScrollX();
    const scrollY = getScrollY();

    for (let i = 0; i < panels.length; i++) {
      const panel = panels[i];
      if (!panel) continue;
      const rect = panel.element.getBoundingClientRect();
      panel.left = Math.round((rect.left + scrollX) * dpr);
      panel.top = Math.round((rect.top + scrollY) * dpr);
      const nextW = Math.max(1, Math.round(rect.width * dpr));
      const nextH = Math.max(1, Math.round(rect.height * dpr));
      if (panel.width !== nextW || panel.height !== nextH) {
        panel.prepared = false;
      }
      panel.width = nextW;
      panel.height = nextH;
      projectPanel(panel);
    }

    const result = update();
    opts.onMeasure?.(result, host);
    return result;
  };

  const setPaused = (next: boolean): void => {
    if (paused === next) return;
    paused = next;
    if (paused) {
      for (let i = 0; i < panels.length; i++) {
        const panel = panels[i];
        if (panel) leavePanel(panel);
      }
    }
    opts.onMotionChange?.(paused);
  };

  let observer: ViewportResizeObserverLike | undefined;

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    opts.signal?.removeEventListener("abort", dispose);
    observer?.disconnect();
    for (let i = 0; i < cleanups.length; i++) {
      cleanups[i]?.();
    }
    cleanups.length = 0;
  };

  const host: ViewportHostHandle<TId> = {
    panels,
    get reducedMotion() {
      return reducedMotion;
    },
    get paused() {
      return paused;
    },
    get dpr() {
      return dpr;
    },
    get disposed() {
      return disposed;
    },
    getPanel: (id: TId) => byId.get(id),
    measure,
    update,
    applyToPass: (pass, panel, scaleX = 1, scaleY = 1) =>
      applyPanelViewport(pass, panel, ctx.canvas.width, ctx.canvas.height, scaleX, scaleY),
    setPaused,
    dispose,
  };

  // Any throw while attaching must detach what is already attached.
  try {
    for (let i = 0; i < panelSpecs.length; i++) {
      const spec = panelSpecs[i];
      if (!spec) continue;
      const state: MutablePanelState<TId> = {
        id: spec.id,
        index: i,
        element: spec.element,
        left: 0,
        top: 0,
        width: 1,
        height: 1,
        viewportLeft: 0,
        viewportTop: 0,
        scissorX: 0,
        scissorY: 0,
        scissorWidth: 0,
        scissorHeight: 0,
        visible: false,
        near: false,
        entering: false,
        prepared: false,
        aimX: 0,
        aimY: 0,
        over: false,
        clientX: 0,
        clientY: 0,
      };
      panels.push(state);
      byId.set(spec.id, state);

      const onPointer: EventListener = (event) => {
        if (paused || !isPointerEventLike(event)) return;
        if (event.isPrimary === false) return;
        state.clientX = event.clientX;
        state.clientY = event.clientY;
        state.over = true;
        projectPanel(state);
      };

      const onLeave: EventListener = () => {
        leavePanel(state);
      };

      const onPointerUp: EventListener = (event) => {
        if (isPointerEventLike(event) && event.pointerType !== "mouse") {
          leavePanel(state);
        }
      };

      listen(spec.element, "pointerenter", onPointer);
      listen(spec.element, "pointermove", onPointer);
      listen(spec.element, "pointerdown", onPointer);
      listen(spec.element, "pointerleave", onLeave);
      listen(spec.element, "pointercancel", onLeave);
      listen(spec.element, "pointerup", onPointerUp);
    }

    if (ResizeObserverImpl) {
      observer = new ResizeObserverImpl(() => {
        measure();
      });
      if (opts.observeBody !== false && doc?.body) {
        observer.observe(doc.body);
      }
      for (let i = 0; i < panels.length; i++) {
        const panel = panels[i];
        if (panel) observer.observe(panel.element);
      }
    }

    if (win) {
      listen(win, "resize", () => {
        measure();
      });
      listen(win, "scroll", () => {
        for (let i = 0; i < panels.length; i++) {
          const panel = panels[i];
          if (panel) projectPanel(panel);
        }
        opts.onScroll?.();
      });
      listen(win, "blur", () => {
        for (let i = 0; i < panels.length; i++) {
          const panel = panels[i];
          if (panel) leavePanel(panel);
        }
      });
    }

    if (media) {
      listen(media, "change", () => {
        reducedMotion = media.matches;
        setPaused(reducedMotion);
      });
    }

    opts.signal?.addEventListener("abort", dispose, { once: true });

    measure();
    return host;
  } catch (error) {
    dispose();
    throw error;
  }
}
