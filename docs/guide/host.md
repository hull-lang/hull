# Vite, SDK & Opt-In Engine (`hull guide host`)

## `@hull-lang/vite` (Vite 8 Plugin + CLI)
Wire into `vite.config.ts` with `hull({ check: true })` (plus optional standalone `pruneWasm({ modules })` for arbitrary `.wasm?url` assets):

| Import Query | Output | Key Exports |
| :--- | :--- | :--- |
| `./sim.hull?wasm` | `--target=wasm` | `createProgram`, `createProgramStreaming`, `HULL_LAYOUT`, `HULL_TUNE_SPACES`, `WASM_BYTES`, `WASM_MODULE`, `SIMD_WASM_BYTES`, `wasmUrl` (import `./sim.hull?structs` for WGSL source) |
| `./chart.hull?canvas` | `--target=canvas` | `createHullHost`, `mountHullGpu`, `wgsl` |
| `./net.hull?sim` | `--target=sim` | Binary delta codec, spatial hash, 64-tick rollback, `stateHash` |
| `./sim.hull?structs` | `structs.wgsl` | Raw WGSL struct source string |
| `./sim.hull?compute` | `compute.wgsl` | `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES`, `TUNE_SPACES` |
| `./scene.hull?render` | `render.wgsl` | `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES`, `FRAG_COSTS` |
| `./shader.wgsl` | `hull check --wgsl` | `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `FRAG_COSTS`, `TUNE_SPACES` (when `@hull-tune-meta` is present; `?raw` exports only `default`) |

- **`hull-vite` CLI:**
  - `hull-vite init <dir>` — scaffold new app.
  - `hull-vite types [--src-dir=...] [--out=...] [--check]` — generate `.hull-types/hull-modules.d.ts`.
  - `hull-vite perf` — headless Retina 120 Hz benchmark + GPU leak gate.
  - `hull-vite capture` / `hull-vite smoke` — headless WebGPU frame capture & dev-server HTTP smoke gate.
- Auto-fetches a SHA-256-verified `hull` binary into `~/.cache/hull/bin/<version>/hull` when no local `hull` is installed (`HULL_BIN` / `HULL_NO_DOWNLOAD=1` override).

## `@hull-lang/sdk` (Zero-Dep WebGPU & Host Runtime)
- `createGpuContext(canvas, { signal })` — adapter/device, swapchain, `ctx.hdrFormat`, DPR resize, device loss, idempotent `dispose()`.
- `createGpuGraph(ctx, spec)` — compiles shaders, pipelines, resize-managed targets (`createMsaaTarget`, `createMipPyramid`), pairs with `createTableBuffers(device, HULL_LAYOUT, tables)` and `graph.timer`.
- `createPingPongBuffers` / `createTexturePair` / `createVolumePair` — double-buffered storage buffers, 2D stencil textures, and 3D volumes (`read`/`write`, `swap()`, `reset()`, `dispose()`).
- `createShaderBindGroup` / `createRenderBindGroup` — driven by `ENTRY_BINDINGS` for compile-time binding validation.
- `dispatchCoalescedCompute` / `dispatchResidentLoop` / `dispatchChainedCompute` — single-pass dependent compute & GPU-resident multi-step ping-pong/indirect loops (`createIndirectDispatchBuffer`), plus per-pass timed dispatch.
- `createIndirectDrawBuffer`, `drawIndexedIndirectBatch`, `createFixedStepLoop`, `createGpuPassTimer`, `installGpuLeakGuard`, `migrateHullSlab`, `createStatefulHmrBridge`.
- Client autotuning: `tuneWasmProgram`, `tuneComputeKernel` (`warmStart`, `useBuiltinPriors`, `compileMs`), `selectPortableSeeds`, `getBuiltinGpuPriors`, `getBuiltinCpuPriors`, `specializeComputeWgsl`, `createTuneCache`.
- Resilience & routing: `createMemoryBudgetSentinel` (`classifyMemoryTier`, Web Locks OOM crash-ratchet), `selectComputeBackend` (live WebGPU vs Wasm probe + compile timeout), `recommendedWasmThreads`.
- Framework bindings: `@hull-lang/sdk/solid` (`createHullStage` backed by Solid 2 `onSettled`) and `@hull-lang/sdk/react` (`useHullStage`). Always throttle HUD signal updates to `<= 10 Hz` outside the 120 Hz render critical path.

## Opt-In Game Engine (`@hull-lang/engine`)
For 2D, isometric, 3D, RL-bot, or multiplayer games, install `@hull-lang/engine` (opt-in layer; not needed for pure shader, CAD, or simulation apps): canonical `core/slab.hull`, 3D raycast/capsule/OBB `core/physics.hull`, 5-mode `CameraRig`, 3-pass GPU frustum culler, drop-in sky/water/particle presets, Wasm SIMD128 micro-NN inference, `SnapshotRing` rollback, and `inspect.ts`.
