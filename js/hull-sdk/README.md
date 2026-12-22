![@hull-lang/sdk](https://raw.githubusercontent.com/hull-lang/hull/main/js/hull-sdk/docs/assets/banner.png)

# `@hull-lang/sdk`

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Runtime primitives and APIs will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

Zero-dependency browser ESM runtime primitives for Hull + WebGPU applications.

`@hull-lang/sdk` eliminates mechanical WebGPU device, buffer, pass, timer, resize, and multi-panel viewport plumbing while keeping WGSL shaders and render/compute passes 100% explicit. No scene graph, no OOP `Mesh`/`Material`/`Camera` wrappers, and zero per-frame allocations in hot loops.

## Install

```bash
bun add @hull-lang/sdk
```

Optional framework lifecycle hooks (`@hull-lang/sdk/solid` for Solid 2, `@hull-lang/sdk/react` for React 18+) use optional peer dependencies and never add runtime weight to the core bundle.

## Entrypoints

| Entrypoint | Exports |
| --- | --- |
| `@hull-lang/sdk` | `createGpuContext`, `dispatchChainedCompute`, `dispatchCoalescedCompute`, `createIndirectDrawBuffer`, `drawIndexedIndirectBatch`, `createGpuPassTimer`, `installGpuLeakGuard`, `createFixedStepLoop`, `compileShaders`, `createTableBuffers`, `createPingPongBuffers`, `createVolumePair`, `createMipPyramid`, `createMsaaTarget`, `createGpuGraph`, `createShaderBindGroup`, `createRenderBindGroup`, `createViewportHost`, `applyPanelViewport`, `migrateHullSlab`, `createStatefulHmrBridge` |
| `@hull-lang/sdk/solid` | `createHullStage` |
| `@hull-lang/sdk/react` | `useHullStage` |

## Quick Start

### 1. Single-Stage WebGPU Graph + Fixed-Timestep Loop

`createGpuContext` infers the native `GpuContext` for an HTML canvas. With GPU timestamps enabled, `getPassUs().totalUs` measures the union of the pass intervals before smoothing. Overlapping Metal passes count once and gaps between passes are excluded. Each named pass keeps its own duration.

```ts
import {
  createFixedStepLoop,
  createGpuContext,
  createGpuGraph,
  createMipPyramid,
  createTableBuffers,
  dispatchChainedCompute,
  type ComputeDispatchSpec,
} from "@hull-lang/sdk";
import { HULL_LAYOUT } from "./sim.hull?wasm";
import simWgsl from "./shaders/sim.wgsl";
import postWgsl from "./shaders/post.wgsl";

export async function mountStage(canvas: HTMLCanvasElement, prog: HullProgram, signal: AbortSignal) {
  const ctx = await createGpuContext(canvas, { signal });
  const tables = createTableBuffers(ctx.device, HULL_LAYOUT, ["Scene", "Bodies"] as const);

  const graph = await createGpuGraph(ctx, {
    shaders: { sim: simWgsl, post: postWgsl },
    passes: ["sim", "draw", "post"],
    signal,
    createPipelines: async (modules) => {
      const simPipeline = await ctx.device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: modules.sim, entryPoint: "main" },
      });
      // Build your render pipelines and static bind groups here...
      return { simPipeline, destroy: () => tables.destroy() };
    },
    createTargets: (width, height) => {
      const bloom = createMipPyramid(ctx.device, {
        width,
        height,
        format: ctx.hdrFormat,
        levels: 6,
      });
      return { bloom, destroy: () => bloom.destroy() };
    },
  });

  const simDispatch: ComputeDispatchSpec = {
    label: "sim",
    pipeline: graph.pipelines.simPipeline,
    bindGroups: [],
    workgroups: [64],
  };
  const dispatches: readonly ComputeDispatchSpec[] = [simDispatch];

  const loop = createFixedStepLoop({
    hz: 60,
    targetMs: 1000 / 120,
    step: (dt) => {
      prog.actions.step(dt);
      tables.uploadAll(prog);
    },
    render: ({ stepsRan }) => {
      const encoder = ctx.device.createCommandEncoder();
      if (stepsRan > 0) {
        simDispatch.timestampWrites = graph.timer.passWrites(0);
        dispatchChainedCompute(encoder, dispatches);
      }
      graph.timer.resolve(encoder);
      ctx.device.queue.submit([encoder.finish()]);
      graph.timer.poll();
    },
  });

  loop.start();
  return () => {
    loop.dispose();
    graph.dispose();
    ctx.dispose();
  };
}
```

### 2. Apple Silicon TBDR-Safe MSAA

`createMsaaTarget` creates a matched MSAA + resolve texture pair and enforces `storeOp: "discard"` on `colorAttachment()` by construction, making TBDR MSAA tile spills impossible:

```ts
const msaa = createMsaaTarget(ctx.device, {
  width,
  height,
  format: ctx.hdrFormat,
  samples: 4,
});

const pass = encoder.beginRenderPass({
  colorAttachments: [msaa.colorAttachment({ r: 0, g: 0, b: 0, a: 0 })],
});
```

### 3. Typed Zero-Drift Shader Bind Groups

Build `GPUBindGroup` instances directly from static WGSL binding maps with `createShaderBindGroup` (single stage) and `createRenderBindGroup` (merged vertex + fragment stages). Missing keys, wrong-group keys, and resource kind mismatches fail at compile time, raw `GPUBuffer` values auto-wrap into `{ buffer }` entries, and conflicting vertex/fragment slots fail fast:

```ts
import { createRenderBindGroup, createShaderBindGroup } from "@hull-lang/sdk";

const computeBg = createShaderBindGroup(ctx.device, simPipeline, SIM_BINDINGS, 0, {
  scene: tables.buffers.Scene,
  bodies: { buffer: tables.buffers.Bodies, offset: 0, size: 4096 },
});

const renderBg = createRenderBindGroup(
  ctx.device,
  drawPipeline,
  DRAW_VERT_BINDINGS,
  DRAW_FRAG_BINDINGS,
  0,
  {
    scene: tables.buffers.Scene,
    albedo: bloom.fullView,
    linear: linearSampler,
  },
  { label: "draw-g0" },
);
```

### 4. Multi-Panel Fixed-Canvas Viewport Host

Render many live previews with one `GPUDevice` and one fixed canvas using `createViewportHost`:

For a paused stage, use `onMeasure(snapshot, host)` to draw on initial layout and resize. The callback receives the current viewport and its one-shot `entering` flags, so it can draw without calling `update()` a second time.

```ts
const knot = document.querySelector<HTMLElement>("[data-fx='knot']");
const waves = document.querySelector<HTMLElement>("[data-fx='waves']");
if (!knot || !waves) throw new Error("Missing preview elements");

const host = createViewportHost(ctx, [
  { id: "knot", element: knot },
  { id: "waves", element: waves },
], { signal });

const snap = host.update();
for (const panel of snap.visible) {
  if (host.applyToPass(pass, panel)) {
    pass.draw(4, instanceCount);
  }
}
```

### 5. Solid 2 & React Lifecycle Hooks

```ts
// Solid 2
import { createHullStage } from "@hull-lang/sdk/solid";
const { status, retry } = createHullStage(() => canvas, async (el, { signal, fallback }) => {
  // mount stage; return cleanup or attach to signal
});

// React 18+
import { useHullStage } from "@hull-lang/sdk/react";
const { status, retry } = useHullStage(canvasRef, async (el, { signal, fallback }) => {
  // mount stage; return cleanup or attach to signal
});
```

## Scripts

```bash
bun run build
bun run typecheck
bun test
```

## Ecosystem

Part of **[Hull](https://hull-lang.org)** ([docs](https://hull-lang.org/docs) · `npx skills add hull-lang/skills`). See [`hull-lang/hull`](https://github.com/hull-lang/hull) and [`@hull-lang/vite`](https://github.com/hull-lang/hull/tree/main/js/hull-vite).

## License

MIT — see [LICENSE](LICENSE).
