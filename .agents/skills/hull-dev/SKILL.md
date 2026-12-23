---
name: hull-dev
description: Author, build, and integrate Hull (https://hull-lang.org) deterministic SoA Wasm 2.0/SIMD128, WebGPU/Metal, and --target=sim modules (.hull) with Solid 2 + Vite 8 (@hull-lang/vite, @hull-lang/sdk) or React/native hosts. Use when writing Hull (.hull) kernels, WGSL shaders with @hull-structs, or WebGPU/Wasm apps.
---

# Hull Development

Authoring and integration guide for **[Hull](https://hull-lang.org)** — deterministic Struct-of-Arrays (SoA) engines (`.hull`), `@hull-lang/vite` (Vite 8 plugin + CLI), and `@hull-lang/sdk` (zero-dep WebGPU & host runtime) inside Solid 2, React, Workers, or native hosts.

Install the `hull` CLI and portable skills into any agent environment:

```sh
curl -fsSL https://hull-lang.org/install.sh | sh   # Optional: @hull-lang/vite also auto-fetches a SHA-256-verified `hull` binary
npx skills add hull-lang/skills
```

**Live offline CLI reference (version-exact source of truth):** Run `hull guide` (`<= 2.4 KB` cold-start card), `hull guide list`, or `hull guide <topic>` (`language`, `compute`, `render`, `config`, `wasm`, `cli`, `host`, `verify`; add `--json` for structured output). Cards are embedded in the `hull` binary and compile-checked against the compiler in CI, so always check `hull guide` for the exact flags, syntax, and exports of the installed `hull` version.

**Ecosystem:** `hull-lang/hull` (monorepo: `packages/` compiler, `js/hull-sdk`, `js/hull-vite`, `libs/hull-3d`, `libs/hull-physics`, `libs/hull-charts`), `hull-lang/hull-engine` (opt-in game engine layer `@hull-lang/engine`), `hull-lang/skills`, and `hull-lang/hull-site`.

**Two-Layer Model (+ Opt-In Game Engine):**
- **Pure GPU shader / visual apps** can adopt `@hull-lang/sdk` + `@hull-lang/vite` + offline `<5 ms` `hull check --wgsl` + `hull vqa` + `hull-vite perf` (120 Hz Retina leak gate) directly without writing `.hull` kernels.
- **Simulations, 3D/CAD, physics, charts, and multiplayer games** author `.hull` kernels for flat SoA Wasm 2.0/SIMD128 (`0 B/frame` GC, built-in zero-copy `prog.simd`), one layout shared across Wasm SIMD + WGSL (`// @hull-structs`) + zero-`any` TypeScript (`.d.ts`) + deterministic binary rollback (`--target=sim`), and `<5 ms` static proofs (`preventer`, `hull-prover`, `@budget`, `@unit`).
- **Opt-in game engine (`@hull-lang/engine`):** When building a 2D, isometric, 3D, RL-bot, or multiplayer game, load [hull-engine](../hull-engine/SKILL.md) for a canonical SoA world slab, 3D physics, 5-mode camera, GPU frustum culling, preset sky/water/particle passes, Wasm SIMD128 MLP inference, rollback netcode, and the `inspect.ts` CLI (never required for pure shader, CAD, or simulation apps).
- Keep domain packages (`hull-3d`, `hull-physics`, `hull-charts`) in 100% pure `.hull` user-space — never push domain logic into the compiler or bolt on sidecar JS/CSS.

---

## 1. Locked `.hull` Syntax & SoA Memory Laws

Follow the locked LL(1) grammar — do not borrow syntax from Rust, Zig, or TypeScript:

- **No `<...>` generics:** Use `Handle(T)`, `[N]T`, `?T`.
- **Boolean operators:** `and`, `or`, `not` (never `&&`, `||`, `!`).
- **Blocks & punctuation:** Explicit `{ ... }` braces, zero semicolons `;`, zero ternaries, zero exceptions, zero barrel files.
- **Canonical formatting:** Run `hull fmt --write <files>` (zero style knobs; alphabetizes unordered sets, 80-column breathing room).
- **Multi-file modules:** `use "./math"` (relative) or `use "pkg-name/module"` (resolved via nearest `.config.hull`).
- **Flat SoA tables:**
  ```hull
  @budget(hull_kb: 64, tables: 2)

  hull Particles[1024] {
    pos: [1024]Vec3
    vel: [1024]Vec3
    mass: [1024]f32
  }

  hull Events[256, ring] {
    tick: [256]u32
  }
  ```
  Supported eviction policies: `reject` (default), `ring` (power-of-2), `lru`, `drop_newest`.
  - Prefix scratch/non-authoritative tables with `@ephemeral hull ...` so compiler-generated `hull_slab_hash()` and `hull_reset_authoritative()` cover only authoritative state.
  - Use checked generational `Handle(T)` for entity references and `enum` + exhaustive `match` for state phases (avoid boolean flag soup; `hull check` warns with `W_BOOL_STATE_SOUP`).
  - Enforce module architecture in `.config.hull` via `layers { layer <name> { dir: "...", allow: [...], deny_libs: [...], data_only: true } }` (supports `"self"` subtree isolation, unscoped/scoped external packages, and WGSL `// @hull-structs`) and per-module size guardrails via `lint { max_file_lines: 500 }` (default `500`, non-blocking `W_FILE_TOO_LARGE`; set `0` or `strict_lint: false` to disable).
  - Override static `hull` / `gpu hull` / `@ephemeral hull` table capacities per workspace in `.config.hull` via `capacities { TableName: 8192, ... }` to scale up or shrink down tables without forking shared packages or adding generic syntax:
    - Write shared library loops and bounds checks against `Table.cap` rather than hardcoded capacity literals.
    - Tables absent from a compilation unit are ignored cleanly; overriding `uniform hull != 1` or a `ring` table to a non-power-of-2 capacity fails closed with `E_CONFIG_CAPACITY` (and `--fix` is disabled while overrides are active).
    - **Precedence:** each compilation loads the nearest ancestor `.config.hull` (including `hull test --headless`). Passing `--capacities-from=<.config.hull>` on `hull check`, `hull build`, or `hull run` merges only `capacities` on top of the nearest config (higher precedence) while preserving its `layers` and `packages`.
    - `@hull-lang/vite` automatically forwards the nearest workspace `.config.hull` via `--capacities-from` for package-owned `.hull` entries (`node_modules/`, configured `packages` including symlinked workspace packages, or outside the Vite root), while app-owned nested `.config.hull` files keep exact CLI parity.
- **Exports, `@shared fn`, dimensional units & proofs:**
  - Export Wasm entry points with `pub action step(dt: f32) effects pure { ... }` (or `pub fn`).
  - Write pure CPU + GPU math once with `@shared fn` — compiles into `program.wasm` (Wasm32, including deterministic trap-free `pow(x, y)`, `exp`, `sin`, `cos`, `sqrt`, `atan2` with zero JS `Math` imports), `structs.wgsl` (WGSL) for zero-drift `// @hull-structs` shader injection, and `hull_layout.rs` (`--target=rust`, zero-dep `#[repr(C, align(16))]` structs with compile-time `size_of`/`offset_of!` proofs + `hull check --wgsl --rust-out=bindings.rs` for native Rust GPU hosts):
    ```hull
    @shared
    fn wave_mode(x: f32, z: f32, t: f32) -> f32 {
      let mut acc: f32 = 0.0
      for i in 0..4 { acc += sin(x * f32(i + 1) + t) / f32(i + 1) }
      return clamp(acc, -1.0, 1.0)
    }
    ```
  - Use the bit-exact builtins `hash_u32(x)`, `rand_f32(seed)` (`[0, 1)`), and `wrapping_add` / `wrapping_mul` / `wrapping_sub` (`u32`/`i32`) for RNG and ring-buffer math. Do not write `& u32(4294967295)` masks or your own `hash_u32`; the names are reserved.
  - Write a data-parallel kernel once with `@compute(x)`, `@compute(x, y)`, or `@compute(x, y, z)` — compiles into a Wasm action and a `compute.wgsl` entry point:
    ```hull
    @compute(64)
    fn integrate(i: u32, b: mut Bodies, p: Params) {
      b.x[i] += wave_mode(b.x[i], 0.0, p.time) * p.dt
    }
    ```
    Use one to three `u32`/`i32` ids (`gx`, `gy`, `gz`) plus `hull` table parameters, no return value, and calls to scalar `@shared fn`s or math builtins only. Columns must be `f32`, `i32`, `u32`, `Handle`, or single components of `Vec2`/`Vec3`/`Vec4`/`Quat`. `u8`/`u16`/`bool`/enum, 64-bit, `Mat4`, `Aabb`, `Utf8`, and `Arena` columns fail with `E_COMPUTE_FN_COLUMN_TYPE`. Loop variables are `i32`: write `u32(j) != i`. Do not read rows that other invocations write; the GPU order is undefined. Kernels with one id have a `len` guard; kernels with two or three ids do not, so check the row index.
  - Accumulate from many invocations with `atomic_add(Table.col[i], v)` (`u32`/`i32` column, returns the old value, `@compute` only). In render shaders, bind that table as `var<storage, read> t: <Name>SlabRead`.
  - Declare GPU-only state with `gpu hull Volume[262144] { ... }` — zero Wasm bytes, not counted in `hull_kb`, usable only in `@compute` / `@vertex` / `@fragment` shaders (`E_GPU_ONLY_TABLE` in CPU code). Allocate with `createTableBuffers(device, { tables: GPU_TABLES }, ["Volume"])` and read column byte offsets from `GPU_TABLES.Volume.columns.<col>.relOffset` (never hardcode offsets in host TS).
  - Author GPU-only read-only WGSL table helpers with `@gpu_fn` (reads `hull`, `gpu hull`, `uniform hull`; callable from `@compute`/`@vertex`/`@fragment`/`@gpu_fn`, never CPU actions; stage-checked for fragment-only `dpdx`/`dpdy`/`fwidth`/`discard`; no recursion).
  - Author thin typed render shaders in `.hull` with `uniform hull`, `@varying struct`, `@vertex fn`, and `@fragment fn` (`fwidth`, `dpdx`, `dpdy`, `discard` → `render.wgsl`, imported via `.hull?render`). Unused CPU tables are stripped from emitted WGSL, and shader-referenced columns named after WGSL §15.2/§15.3 reserved words fail closed at `hull check` (`E_WGSL_RESERVED_COLUMN`). Keep complex texture/sampler/MRT shaders in `.wgsl` with `// @hull-structs`.
  - Tag physical quantities with zero-cost `@unit(Meters)`, `@unit(Seconds)`, `@unit(Rad)`, `@unit(Ratio)`.
  - State invariants with `requires(...)` / `ensures(...)` (checked in `<5 ms` by `preventer` + `hull-prover`) and `@budget(hull_kb: ..., hull_bytes: ..., tables: ..., machines: ...)`.
- **Static verification:** Run `hull check --budget <entry.hull>` and `hull test <file.hull>` before compiling.

---

## 2. Scaffolding & Vite 8 Integration (`@hull-lang/vite` & `@hull-lang/sdk`)

### Scaffold a New App

```sh
npx --package @hull-lang/vite hull-vite init my-hull-app
cd my-hull-app && bun install && bun run dev
```

Wire Solid 2 + Hull compilation in `vite.config.ts`:

```ts
import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite";
import { hull } from "@hull-lang/vite";

export default defineConfig({
  plugins: [solid(), hull({ check: true })],
  build: { outDir: "dist/public", emptyOutDir: true, target: "es2022" },
});
```

### Direct Query Imports & Generated Types

| Import Query | Compiles To | Key Exports |
| :--- | :--- | :--- |
| `./sim.hull?wasm` | `--target=wasm --format=esm` | `createProgram`, `createProgramFromBytes`, `createProgramStreaming`, `HULL_LAYOUT`, `WASM_BYTES`, `WASM_MODULE`, `SIMD_WASM_BYTES`, `wasmUrl` (import `./sim.hull?structs` for WGSL source) |
| `./chart.hull?canvas` | `--target=canvas --format=esm` | `createHullHost`, `mountHullGpu`, `wgsl` |
| `./net.hull?sim` | `--target=sim` | Binary delta codec, spatial hash, 64-tick rollback, `stateHash` |
| `./sim.hull?structs` | `--target=wasm` (`structs.wgsl`) | Raw WGSL struct source string |
| `./sim.hull?compute` | `--target=wasm` (`compute.wgsl`) | `default` (code), `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES` (with per-column `columns.<col>.relOffset` when `gpu hull` tables exist); bindings are named `_tbl_<Table>` |
| `./scene.hull?render` | `--target=wasm` (`render.wgsl`) | `default` (code), `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES` (with per-column `columns.<col>.relOffset`), `FRAG_COSTS` |
| `./shader.wgsl` | Offline `hull check --wgsl --json` | `default` (code), `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `FRAG_COSTS` (when `@fragment` entry points exist); `./shader.wgsl?raw` exports only `default` |

- **Built-in zero-copy `prog.simd`:** Every `HullProgram` returned by `createProgram` / `createProgramFromBytes` / `createProgramStreaming` exposes `prog.simd` (`HullSimdKernels`), lazily instantiated over the exact same `prog.memory` `WebAssembly.Memory` (zero-alloc on the hot path, nulled on `prog.dispose()`). Never alias `soa_simd.js` in `vite.config.ts` — call `prog.simd.simd_integrate_pos_f32(...)`, `prog.simd.simd_radius_mask_f32(...)`, `prog.simd.simd_count_zero_u8(...)`, `prog.simd.simd_minmax_f32(...)`, `prog.simd.simd_filter_u16_le(...)`, `prog.simd.simd_filter_u8_eq(...)`, or `prog.simd.simd_sum_minmax_f32(...)` directly with offsets from `HULL_LAYOUT`.
- **Zero-drift CPU ↔ GPU struct layout & bind groups:** Place `// @hull-structs "./sim.hull"` (or a configured package path `// @hull-structs "pkg/sim.hull"`) inside `.wgsl` files. `@hull-lang/vite` injects the compiler-emitted `structs.wgsl`, validates the combined WGSL with `hull check --wgsl --json` (auto-fetching a SHA-256-verified `hull` binary if none is installed locally), and emits per-entry `ENTRY_BINDINGS` + `GPU_TABLES` column offsets so `createShaderBindGroup` and `createRenderBindGroup` enforce exact binding names and resource kinds at compile time.
- **Wasm export pruning & standalone binary tree-shaking:**
  - **Compile-time `.hull` pruning:** `hull build --target=wasm` supports `--keep=<fn1,fn2,...>`, `--no-simd`, and `--strip-columns` to prune unreachable exports, embedded SIMD kernels, and unreferenced column metadata while preserving bit-exact `SlabLayout`, `layoutHash`, and WGSL outputs (fails closed with `E_CLI_ARGS` on non-wasm targets, repeated `--keep=` flags, or unknown/empty export names). In `vite build`, `@hull-lang/vite` enables fail-open `.hull?wasm` tree-shaking by default (`shakeWasm: true`; always off in `vite dev`, SSR, and library builds; configure with `shakeWasm: false` or `shakeWasm: { keep, stripSimd, stripColumns }`).
  - **Standalone `.wasm` binary tree-shaker (zero `.hull` source required):** `hull shake <in.wasm> --keep=<fn1,fn2,...> --out=<out.wasm> [--dts=<out.d.ts>] [--trace-call=<fn(args)>...] [--strip-custom] [--json]` shakes arbitrary Wasm 2.0/SIMD128 binaries (static reachability + optional VM trace-guided `call_indirect` slot stubbing with return/memory/global parity verification and strict `.d.ts` output). In Vite builds, use `pruneWasm({ modules: { "lib.wasm": { keep: [...], traceCalls: [...], dts: "..." } } })` or `shakeWasmFile(...)` from `@hull-lang/vite` to prune and content-hash standalone `.wasm?url` assets.
- **External `.hull` packages & bare imports:** `@hull-lang/vite` automatically discovers direct and transitive `.hull`-bearing dependencies (`.config.hull`, `.hull` exports, or root/`src/` `.hull` files), adds them to `optimizeDeps.exclude` and SSR/environment `noExternal` (disable with `hull({ autoExcludeHullPackages: false })`), resolves bare package `.hull?*` imports in both Vite and `hull-vite types`, and forwards workspace `.config.hull` `capacities` to package-owned entries via `--capacities-from`.
- **Strict TypeScript:** Run `hull-vite types [--src-dir=...] [--out=...] [--check]` (also automatic on `vite dev` / `vite build`) to generate `.hull-types/hull-modules.d.ts`, include `"types": ["@webgpu/types"]` in `tsconfig.json`, and avoid `as any`, `as unknown`, `as never`, `!`, or `@ts-ignore`.

---

## 3. `@hull-lang/sdk` Primitives & Host Lifecycle

`@hull-lang/sdk` provides zero-dependency WebGPU and host runtime primitives while keeping shaders and render/compute passes explicit:

| Entrypoint | Primitive | Role |
| :--- | :--- | :--- |
| `@hull-lang/sdk` | `createGpuContext(canvas, { signal })` | Requests adapter/device, configures canvas swapchain, picks `ctx.hdrFormat` (`rg11b10ufloat` when renderable), handles DPR-safe resize & device loss, exposes idempotent `ctx.dispose()`. |
| `@hull-lang/sdk` | `createGpuGraph(ctx, spec)` | Compiles WGSL `shaders`, builds pipelines and resize-managed targets (`createMsaaTarget`, `createMipPyramid`), pairs with `createTableBuffers(device, HULL_LAYOUT, tables)`, wires `graph.timer`. |
| `@hull-lang/sdk` | `createPingPongBuffers(device, opts)`, `createVolumePair(device, opts)` | Double-buffered storage buffers and 3D textures: `read` / `write` (plus `readView` / `writeView`), `swap()`, idempotent `dispose()`. Create the bind groups for both directions once at init. |
| `@hull-lang/sdk` | `createViewportHost(ctx, panels, { signal })` | Renders multiple DOM-anchored live viewports onto one fixed canvas and single `GPUDevice` via `host.update()` + `host.applyToPass(pass, panel)` (`applyPanelViewport`). |
| `@hull-lang/sdk` | `createShaderBindGroup`, `createRenderBindGroup` | Zero-drift bind-group builders driven by WGSL `ENTRY_BINDINGS` (compile-time binding key + resource kind checks, automatic buffer wrapping, shared vertex/fragment deduplication). |
| `@hull-lang/sdk` | `dispatchChainedCompute`, `dispatchCoalescedCompute`, `createIndirectDrawBuffer`, `drawIndexedIndirectBatch`, `createFixedStepLoop`, `createGpuPassTimer`, `installGpuLeakGuard`, `migrateHullSlab`, `createStatefulHmrBridge` | Metal-safe compute pass barriers, single-pass coalesced dispatches, indirect draw batching, fixed-timestep 60/120 Hz pacing, submit-order-safe `timestamp-query` profiling, GPU resource leak assertions, and `layoutHash`-validated HMR slab migration. |
| `@hull-lang/sdk/solid` | `createHullStage(() => canvas, mount, opts)` | Solid 2 `onSettled` lifecycle hook with automatic `AbortController` teardown on unmount/route change, reactive `status()` (`"loading" \| "live" \| "fallback"`), and `retry()`. |
| `@hull-lang/sdk/react` | `useHullStage(canvasRef, mount, deps, opts)` | React 18+ `useEffect` equivalent returning `{ status, retry }` with automatic `AbortController` teardown and fallback handling. |

### Solid 2 Host Idioms (`@hull-lang/sdk/solid`)

- **Mount with `createHullStage` (backed by `onSettled`, not `onMount` in Solid 2):** Always pass the provided `AbortSignal` into `createGpuContext` / `createGpuGraph` / `createViewportHost` and return a cleanup function calling idempotent `loop.dispose()`, `graph.dispose()`, `ctx.dispose()`, and `prog.dispose()`.
- **Use `flush()` sparingly:** Only when coordinating synchronous imperative DOM reads immediately after signal updates.
- **Throttle HUD signal updates to ~10 Hz:** Never call reactive signal setters at 60–120 Hz inside the WebGPU/Wasm `render` callback; sample telemetry every `>= 100 ms` so DOM updates stay off the frame critical path.
- **Mount `@canvas` chart canvases directly:** Use `createHullHost(canvas, { dark: true })` rather than imperative sidecar wrappers.

```tsx
import { createSignal } from "solid-js";
import {
  createGpuContext,
  createGpuGraph,
  createMsaaTarget,
  createTableBuffers,
} from "@hull-lang/sdk";
import { createHullStage } from "@hull-lang/sdk/solid";
import { createProgramStreaming, HULL_LAYOUT } from "./sim.hull?wasm";
import renderWgsl from "./shaders/render.wgsl";

export function Stage() {
  let canvasEl: HTMLCanvasElement | undefined;
  const [tick, setTick] = createSignal(0);

  const { status } = createHullStage(
    () => canvasEl,
    async (canvas, { signal }) => {
      const [ctx, prog] = await Promise.all([
        createGpuContext(canvas, { signal }),
        createProgramStreaming(),
      ]);
      if (signal.aborted) {
        prog.dispose();
        ctx.dispose();
        return;
      }

      const tables = createTableBuffers(ctx.device, HULL_LAYOUT, ["SimState", "Particles"] as const);
      const graph = await createGpuGraph(ctx, {
        shaders: { render: renderWgsl },
        passes: ["render"],
        signal,
        createPipelines: async (modules) => ({
          module: modules.render,
          destroy: () => tables.destroy(),
        }),
        createTargets: (width, height) => {
          const msaa = createMsaaTarget(ctx.device, {
            width,
            height,
            format: ctx.hdrFormat,
            samples: 4,
          });
          return { msaa, destroy: () => msaa.destroy() };
        },
      });

      let lastHud = 0;
      const loop = prog.createFixedLoop({
        hz: 60,
        maxSubsteps: 4,
        targetMs: 1000 / 120,
        step: (dt) => {
          prog.actions.step(dt);
          tables.uploadAll(prog);
        },
        render: ({ stepsRan }) => {
          if (signal.aborted || stepsRan === 0) return;
          const now = performance.now();
          if (now - lastHud >= 100) {
            lastHud = now;
            setTick(prog.tables.SimState.tick[0] ?? 0);
          }
        },
      });
      loop.start();

      return () => {
        loop.dispose();
        graph.dispose();
        ctx.dispose();
        prog.dispose();
      };
    },
  );

  return <canvas ref={canvasEl} data-status={status()} aria-label="Hull WebGPU Stage" />;
}
```

---

## 4. WebGPU + Wasm Engine Laws

1. **Drive simulations with `prog.createFixedLoop` (or `createFixedStepLoop` from `@hull-lang/sdk`):**
   - Guarantees 1.00× wall-clock simulation speed on 30 / 60 / 120 Hz displays (prevents 2× speed bugs on high-refresh monitors) and caps `maxSubsteps` (default `4`).
   - `idleFps` defaults to `0` (visible unfocused windows stay at full rate; hidden tabs pause automatically via `document.hidden`).
   - Zero-alloc ring buffer: `loop.getPerfStats()` returns `p50Ms`, `p95Ms`, `p99Ms`, `maxMs`, `wasmP50Ms`, `droppedFrames`, `substepClamps`, `earlyP50Ms`, `driftRatio`, and `targetMs`, with optional `onBudgetViolation` hook.
2. **Gate GPU uploads on `stepsRan > 0` and upload zero-copy straight from `prog.memory.buffer`:**
   ```ts
   const col = HULL_LAYOUT.tables.Waves.columns.data;
   device.queue.writeBuffer(waveBuf, 0, prog.memory.buffer, col.offset, col.bytes);
   ```
   Or upload entire SoA tables via `createTableBuffers(ctx.device, HULL_LAYOUT, ["Waves"] as const)`. Never allocate `new Float32Array(...)` or copy through JS arrays inside the frame loop. Use `prog.simd` for bulk SIMD128 passes straight over `prog.memory`.
3. **Separate dependent compute dispatches with `dispatchChainedCompute`:**
   ```ts
   import { dispatchChainedCompute } from "@hull-lang/sdk";
   dispatchChainedCompute(encoder, [
     { label: "sim-pass", pipeline: simPipe, bindGroups: [simBg], workgroups: [gx, gy] },
     { label: "reduce-pass", pipeline: redPipe, bindGroups: [redBg], workgroups: [rgx] },
   ]);
   ```
   WebGPU on Metal does not insert storage-buffer barriers between dispatches inside a single compute pass; `dispatchChainedCompute` enforces explicit `beginComputePass() -> end()` boundaries with zero per-frame allocations.
4. **HDR MSAA & Tile-Based GPU (TBDR) Hygiene:**
   - Prefer `ctx.hdrFormat` (`rg11b10ufloat` when `adapter.features.has("rg11b10ufloat-renderable")` and HDR alpha is unused — halves MSAA tile SRAM & bandwidth).
   - Every MSAA color attachment with a `resolveTarget` MUST use `storeOp: "discard"` so TBDR GPUs never flush 4× MSAA samples to DRAM. `createMsaaTarget(...).colorAttachment(...)` enforces `storeOp: "discard"` by construction.
   - Pre-create textures, buffers, and bind groups once at init/resize (`liveTexturesDelta === 0`, `liveBuffersDelta === 0`, `bindGroupsPerFrame <= 2`).
5. **Single-device multi-panel rendering:** Use `createViewportHost(ctx, panels, { signal })` instead of spinning up multiple `GPUDevice` instances or per-card WebGPU contexts.
6. **Distance-culled instancing:** Compact visible/in-range instance indices into a small `stepMode: "instance"` vertex buffer (`uint32`) rather than blindly slicing `0..N` or drawing off-frustum meshes into shadow/refraction passes.
7. **Runtime GPU instrumentation (`@hull-lang/sdk`):**
   - `createGpuPassTimer(device, passLabels)` (also exposed on `createGpuGraph` as `graph.timer`) — zero-alloc double-buffered `timestamp-query` profiler (`passWrites(i)`, `resolve(enc)`, `poll()`, `getPassUs()`, `dispose()`); no-ops cleanly when `timestamp-query` is unavailable.
   - `installGpuLeakGuard(device)` — tracks live textures/buffers, bind group churn, and MSAA `storeOp: "store"` violations.

---

## 5. Build, Verification & Deployment

```sh
bun run build                # hull-vite types && tsc --noEmit && vite build
hull-vite perf dist/public   # Fail-closed Retina 120 Hz + GPU leak soak gate
```

- Production output in `dist/public` is standard static HTML/JS/Wasm deployable to any CDN or edge host (or optional `hullCf()` + `hull-vite deploy` for Cloudflare Workers).
- Before shipping any WebGPU or simulation change, run the full 3-tier verification protocol in [hull-verify-gpu](../hull-verify-gpu/SKILL.md).
