# AGENTS.md — `@hull-lang/sdk`

Zero-dependency browser ESM runtime primitives for Hull + WebGPU applications.

## Design Invariants

- **Zero runtime npm dependencies:** `dist/index.js` must contain zero external imports. `dist/solid.js` and `dist/react.js` may import only their respective optional peer dependencies (`solid-js`, `react`).
- **No scene graph or shader hiding:** Never wrap WGSL, render pipelines, or draw calls behind OOP `Mesh` / `Material` / `Camera` abstractions. Only remove mechanical WebGPU resource, pass-barrier, timer, resize, and viewport-host boilerplate.
- **Strict TypeScript:** Zero `as any`, `as unknown`, `as never`, `!` non-null assertions, or `@ts-ignore` directives. Prefer structural `*Like` interfaces with WebGPU defaults so both real browser WebGPU objects and unit-test mocks typecheck cleanly.
- **Zero per-frame allocations:** Hot paths (`dispatchChainedCompute`, `dispatchCoalescedCompute`, `createGpuPassTimer.resolve/poll/passWrites`, `createFixedStepLoop.advance`, `createTableBuffers.uploadTable/uploadAll`, `createViewportHost.update/applyToPass`) must reuse preallocated typed arrays, descriptors, and buffers.
- **TBDR MSAA safety:** `createMsaaTarget().colorAttachment()` must unconditionally emit `storeOp: "discard"` so Apple Silicon TBDR tile spills cannot occur. `installGpuLeakGuard()` tracks violations whenever `resolveTarget != null && storeOp === "store"`.
- **Idempotent teardown:** Every `dispose()` / `destroy()` handle must be safe to call multiple times and clean up listeners, observers, and GPU resources on `AbortSignal`.

## Module Map

- `src/context.ts` — `createGpuContext`: adapter/device/swapchain bootstrap, auto optional features (`rg11b10ufloat-renderable`, `timestamp-query`), sRGB/HDR negotiation, DPR-clamped `resize()`, `lost` / `uncapturederror` / `AbortSignal` wiring, optional leak guard.
- `src/compute.ts` — `dispatchChainedCompute` (one compute pass per spec for per-pass labels / `timestampWrites`) and `dispatchCoalescedCompute` (single-pass batching with pipeline/bind-group deduplication and dynamic offsets).
- `src/timer.ts` — `createGpuPassTimer`: double-buffered `timestamp-query` profiler with zero-cost fallback when unsupported.
- `src/leak_guard.ts` — `installGpuLeakGuard`: texture/buffer/bindGroup accounting, MSAA store-op violation detection, `globalThis.__hullGpuLeakGuard`, method restoration on `dispose()`.
- `src/loop.ts` — `createFixedStepLoop`: 120 Hz invariant fixed-timestep loop, `Float32Array(120)` rolling telemetry (`p50Ms`, `p95Ms`, `p99Ms`, `maxMs`, `wasmP50Ms`, `droppedFrames`, `substepClamps`, `earlyP50Ms`, `driftRatio`, `targetMs`), `onBudgetViolation`.
- `src/graph.ts` — `compileShaders`, `createTableBuffers`, `createMipPyramid`, `createMsaaTarget`, `createGpuGraph`.
- `src/bindings.ts` — `createShaderBindGroup`, `createRenderBindGroup`: typed zero-drift `GPUBindGroup` builders driven by static WGSL binding maps, auto-wrapping raw buffers for `"uniform"` / `"storage"` slots, merging/deduplicating vertex + fragment slots, and failing fast on missing resources or slot conflicts.
- `src/viewport_host.ts` — `createViewportHost`, `applyPanelViewport`: 1-canvas multi-panel DOM rect tracking, stationary pointer re-projection on scroll, clipped scissor rects + unclipped viewports, 1-panel lookahead (`near` / `entering`), `prefers-reduced-motion`.
- `src/solid.ts` — `@hull-lang/sdk/solid`: Solid 2 `onSettled` stage lifecycle (`createHullStage`).
- `src/react.ts` — `@hull-lang/sdk/react`: React `useEffect` stage lifecycle (`useHullStage`).

## Verification Commands

```bash
bun run typecheck
bun run build
bun test
```
