![Hull](docs/assets/banner.png)

# Hull

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Syntax, memory layouts, CLI flags, and APIs will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

**[Hull](https://hull-lang.org)** is a deterministic Struct-of-Arrays (SoA) engine language, single-binary Zig 0.16 compiler, and verified WebGPU toolchain built for humans and coding agents to ship 120 Hz simulations, 3D/CAD tools, physics, charts, and games. It eliminates GC frame spikes, CPU/GPU struct drift, and silent WebGPU resource leaks by compiling one flat memory layout across Wasm 2.0/SIMD128, WGSL, TypeScript, native ARM64/x86-64/Metal, and deterministic rollback—backed by `<5 ms` fail-closed static proofs.

- Website & Visual Docs: **[hull-lang.org](https://hull-lang.org)** · **[hull-lang.org/docs](https://hull-lang.org/docs)**

```sh
curl -fsSL https://hull-lang.org/install.sh | sh     # Install the single-binary `hull` CLI (or let @hull-lang/vite auto-fetch it)
npx skills add hull-lang/skills                      # Install portable agent skills (hull-dev, hull-verify-gpu, hull-engine)
npx --package @hull-lang/vite hull-vite init my-app --template=minimal   # Starters: minimal | compute-vfx | 3d-scene
```

## Why Hull?

Building a fast 3D, physics, or VFX app normally forces you to keep four separate layers in sync by hand: CPU simulation state, GPU WGSL struct alignment, WebGPU bind-group/buffer lifecycles, and duplicated CPU/GPU math. Change one field and you get a black screen, scrambled particles, or a slow GPU memory leak.

Hull collapses that failure surface into four tight layers:

1. **One `.hull` file, one byte layout everywhere.** Declare flat Struct-of-Arrays tables (`hull`, `gpu hull`, `uniform hull`, `@ephemeral hull`), checked generational `Handle(T)`, exhaustive `match`, shared math (`@shared fn`, plus compile-time reverse-mode AD `@shared @diff fn`), compute kernels (`@compute`), and thin render shaders (`@vertex fn` / `@fragment fn`). One `<5 ms` compiler emits byte-identical `program.wasm` (`0 B/frame` GC), `structs.wgsl` + `compute.wgsl` + `render.wgsl`, zero-`any` `program.d.ts`, `hull_layout.rs`, and `sim.mjs`.
2. **`<5 ms` offline guardrails before touching a GPU.** `hull check --budget` proves fixed RAM ceilings (`@budget`), dimensional units (`@unit`), `.config.hull` `[layers]` architectural DAGs, bounds/overflow/div-zero safety (`hull-prover`), and state hygiene (`W_BOOL_STATE_SOUP`). `hull check --wgsl` enforces WebGPU Core limits, `enable f16;` / `enable subgroups;`, `var<workgroup>` SRAM byte budgets (`<= 16 KiB`), reserved words, uniformity, and fragment tap budgets while reflecting `ENTRY_BINDINGS` and `GPU_TABLES` directly into TypeScript. `hull run` executes `.hull`/`.wasm` headlessly in milliseconds with built-in `--rollback-check` and `--reset-leak-check`.
3. **Zero-leak GPU host primitives (`@hull-lang/sdk`).** `createTableBuffers`, `createPingPongBuffers`, `createTexturePair`, `createVolumePair`, `createShaderBindGroup`, `dispatchCoalescedCompute` / `dispatchResidentLoop` / `createComputeBatchRunner` (GPU-resident multi-step compute batching with zero per-step allocations and one reusable scalar staging buffer), and `createFixedStepLoop` (`hz: 120`, `idleFps` throttling) replace ~1,000 lines of fragile WebGPU plumbing with deterministic `dispose()`.
4. **Closed-loop visual and 120 Hz performance oracles.** Render headlessly on real Dawn/Metal (`hull-vite capture` / `record`), check keyframe strips for NaNs, freezes, flicker, aliasing, and seams (`hull vqa`), and gate `0` live GPU leaks + `p95 <= 8.33 ms` Retina frames (`hull-vite perf`).

## Two Ways to Use Hull

Adopt only the layer your workload needs:

1. **Verified WebGPU Toolchain (zero `.hull` code required):** Pure shader and visual WebGPU apps get immediate value from **`@hull-lang/sdk`** (zero-dep WebGPU graph, multi-panel viewport host, zero-drift bind groups, timestamp profiler, leak guard, Solid 2 / React hooks), **`@hull-lang/vite`** (Vite 8 plugin, `ENTRY_BINDINGS` reflection, SHA-256-verified `hull` binary auto-fetch, `hull-vite perf`), offline **`<5 ms` `hull check --wgsl`**, and **`hull vqa`**.
2. **The `.hull` SoA Engine Language:** Simulations, 3D/CAD, physics, charts, and multiplayer apps use `.hull` directly for flat SoA (or opt-in `@layout(aosoa4)`) Wasm 2.0 + auto-SIMD128 (`0 B/frame` GC), `@tune` CPU/GPU autotuning (`tuneWasmProgram` / `tuneComputeKernel`), single-source CPU/GPU structs and `@shared fn` math, and deterministic rollback (`--target=sim`).
3. **Opt-in Game Engine (`@hull-lang/engine`):** Building a 2D, isometric, 3D, or self-play bot game? Add [`hull-lang/hull-engine`](https://github.com/hull-lang/hull-engine) on top of Hull for a canonical simulation slab, 3D OBB/capsule physics, 5-mode `CameraRig`, 3-pass GPU frustum culling, drop-in sky/ocean/particle presets, rollback netcode, and Wasm SIMD128 micro-NN inference.

## Start Building With an Agent

Install `hull` and the portable skills once, then copy-paste any prompt below into your coding agent:

> **GPU Compute Particle & Fluid VFX (`compute-vfx`)**
> *"Scaffold a WebGPU compute VFX app with `hull-vite init fluid-vfx --template=compute-vfx`. Store 65,536 particles in a `gpu hull`, simulate curl-noise advection in a `@compute(64) fn` using `@shared fn` math, render via `.hull?render` with `@hull-lang/sdk` (`createTableBuffers`, `createShaderBindGroup`, `dispatchChainedCompute`), and verify with `hull check --wgsl`, `hull vqa`, and `hull-vite perf`."*

> **Deterministic 3D Physics / CAD Simulator (`.hull?wasm`)**
> *"Build a deterministic 3D physics sandbox in Hull. Define flat SoA tables with `@budget` and `@unit` annotations, keep hot loops auto-vectorizable for Wasm SIMD128, verify zero state drift with `hull run --rollback-check` and `--reset-leak-check`, and render the shared `structs.wgsl` layout in WebGPU with zero hardcoded byte offsets."*

> **Verified Pure-WGSL WebGPU App (No `.hull` Required)**
> *"Create a Solid 2 + Vite 8 WebGPU shader app using `@hull-lang/sdk` and `@hull-lang/vite`. Use `ENTRY_BINDINGS` reflection with `createRenderBindGroup`, run `hull check --wgsl --json` on every shader, and gate visual quality and `0` GPU resource leaks with `hull-vite capture`, `hull vqa`, and `hull-vite perf`."*

> **3D or Isometric Game with Opt-In `@hull-lang/engine`**
> *"Build a 3D island exploration game on Hull + `@hull-lang/engine`. Use `core/slab.hull` + `core/physics.hull` for rotated OBB terrain and collisions, `createSkyPass({ preset: "clear_day" })`, `createOceanPass({ preset: "calm" })` + `buoyancy.hull`, `createGpuParticlePool`, and a `third_person` `CameraRig`. Keep all shaders in `.hull?render` and verify via `hull check --budget` and headless Dawn tests."*

## Starter Templates & Host Mounting

| Template | Stack | Command |
| :--- | :--- | :--- |
| **`minimal`** *(default)* | Solid 2 + Vite 8 + `.hull?wasm` + `.hull?canvas` chart | `npx --package @hull-lang/vite hull-vite init my-app --template=minimal` |
| **`compute-vfx`** | `gpu hull` + `@compute(64)` + `rand_f32` + `@shared fn` + 8,192 GPU particles | `npx --package @hull-lang/vite hull-vite init my-vfx --template=compute-vfx` |
| **`3d-scene`** | 256 instanced 3D cubes, `depth24plus`, Wasm orbit camera, ACES tone map | `npx --package @hull-lang/vite hull-vite init my-scene --template=3d-scene` |

Mount a compiled `.hull` simulation and canvas in five lines (Solid 2, React, or vanilla TypeScript):

```ts
import { onSettled } from "solid-js";
import { createProgram, HULL_LAYOUT } from "./sim.hull?wasm";   // typed via program.d.ts
import { createHullHost } from "./chart.hull?canvas";           // typed via canvas.d.ts

onSettled(() => {
  const prog = createProgram();
  const host = createHullHost(canvasEl, { tables: prog.tables, watchTables: true });
  const c = HULL_LAYOUT.tables.Bodies.columns;
  prog.simd.simd_integrate_pos_f32(c.x.offset, c.y.offset, c.vx.offset, c.vy.offset, prog.tables.Bodies.len, 1 / 60);
  return () => { host.dispose(); prog.dispose(); };
});
```

## Ecosystem

| Repository | Surface | Role |
| :--- | :--- | :--- |
| **[`hull-lang/hull`](https://github.com/hull-lang/hull)** | `packages/` (`hull` CLI, Zig 0.16)<br>`js/hull-sdk` (`@hull-lang/sdk`)<br>`js/hull-vite` (`@hull-lang/vite` & `hull-vite`)<br>`libs/hull-3d`, `libs/hull-physics`, `libs/hull-charts`, `libs/hull-nn` | Single-binary compiler (`preventer`, `hull-prover`, `@shared @diff` reverse-mode AD, offline WGSL checker, `hull vqa`, `hull run` Wasm SIMD VM, LSP, 9 build targets), zero-dep WebGPU SDK, Vite 8 plugin & CLI, and pure `.hull` user-space 3D/CAD, XPBD physics, chart, and neural libraries |
| **[`hull-lang/hull-engine`](https://github.com/hull-lang/hull-engine)** | `@hull-lang/engine` (`core/`, `parts/`) | Opt-in deterministic game engine layer: canonical SoA slab, 3D OBB/capsule physics, 5-mode camera, 3-pass GPU frustum culler, drop-in sky/ocean/particles, Wasm SIMD micro-NN, rollback netcode, and `inspect.ts` glass-box CLI |
| **[`hull-lang/skills`](https://github.com/hull-lang/skills)** | `npx skills add hull-lang/skills` | Portable agent skills (`hull-dev`, `hull-verify-gpu`, `hull-engine`) |
| **[`hull-lang/hull-site`](https://github.com/hull-lang/hull-site)** | [`hull-lang.org`](https://hull-lang.org) | Live WebGPU landing page, interactive demos, `install.sh`, and visual `/docs` |

## 3-Tier Fail-Closed Verification

| Tier | Command | Budget / Gate | Catches |
| :--- | :--- | :--- | :--- |
| **Tier 0** | `hull check --budget` + `hull check --wgsl --json` + `hull-vite types && tsc --noEmit` | `<5 ms` offline | Memory budget overflows, layer violations, unit mismatches, WGSL reserved words, Core binding limits, uniformity errors, expensive fragment loops, TypeScript drift |
| **Tier 1** | `hull vqa --json --contact-sheet=... --heatmap=...` | Pixel + visual inspection | NaN/black stalls, frozen frames (SSIM), flicker, aliasing, cascade seams, tiling periodicity, missing SoA entity projection |
| **Tier 2** | `hull-vite perf dist/public` | `1728×1117 @ DPR=2`, `p95 <= 8.33 ms` (120 Hz) | Frame drift (`> 1.15×`), live GPU texture/buffer leaks (`!== 0`), bind-group churn (`> 2/frame`), MSAA `storeOp: "store"` violations, console/WebGPU errors |

## Measured Hull Performance

Measured locally on Apple M4 Max (`macOS 26.6.2`, Node `v26.15.1`, Zig `0.16.0`, `hull` built `-Doptimize=ReleaseFast`):

| Area | Workload / Artifact | Measured Hull Result |
| :--- | :--- | :--- |
| **Offline WGSL check** | `hull check --wgsl --json` across 16 real shaders (`1,748` lines) | **`2.66 ms`** CLI wall (`0.89 ms` internal), zero browser/GPU needed |
| **Compiler speed** | `hull-3d` (`52.5 KB` Wasm, `106` funcs + JS/DTS/WGSL) · direct `arm64`/`x64` | **`5.74 ms`** Wasm CLI wall · **`1.86 ms` / `1.84 ms`** native (zero LLVM) |
| **Artifact footprint** | `@hull-lang/sdk` · `hull-physics` · `hull-charts` · `hull-3d` · `sim.mjs` | **`7.2 KB`** · **`8.7 KB`** · **`10.4 KB`** · **`16.0 KB`** · **`3.1 KB`** Brotli |
| **Wasm auto-SIMD128** | `250,000` particles (`p.px[i] += p.vx[i] * dt`, `p.py[i] += p.vy[i] * dt`) | **`0.0427 ms`** p50 Node V8 (`0.49 ms` `hull run` VM); `~3.95×` speedup on horizontal-sum MLP dot products |
| **Built-in `prog.simd`** | `250,000` entities (`simd_count_zero_u8` / `simd_minmax_f32` / `simd_integrate_pos_f32`) | **`0.0101 ms`** / **`0.0312 ms`** / **`0.0590 ms`** p50 Node V8 (`1,001 B` Brotli Wasm) |
| **Deterministic physics** | `hull-physics` (128 6-DOF rigid bodies + 128-particle aero cloth, `67,372` contacts) | **`0.148 ms`** p50 (`0.163 ms` p95) per 60 Hz tick, **`0 B/frame` GC**, bit-exact 16-tick rollback |
| **Headless 3D/CAD** | `hull-3d` (`enclosure_clean`, 1,188 tris + 3 geometric proofs) | **`0.186 ms`** warm V8 (`0.531 ms` w/ GLB) · **`3.72 ms`** cold `hull run` (`4.23 MB` RSS), bit-exact V8 parity |
| **Rollback netcode** | `--target=sim` (`sim.mjs`, `11.2 KB` raw / `3.1 KB` Brotli) | **`16 B`** dirty delta packet, `10,000` ticks in **`1.00 ms`** (`0.10 µs/tick`), bit-exact 16-tick rollback |
| **3-way GPU parity** | `@compute` + `@shared fn` (`orbit_field.hull`, Wasm32 / Native Rust `wgpu` / Browser WebGPU) | **`max_abs_err <= 4.77e-7`**, `512×512` `hull vqa` **`global_ssim = 1.0000`** (`92.46 dB` PSNR) |
| **Apple Metal compute** | `@canvas ComputePass` (`65,536` particles × `1,000` frames, `990 B` MSL) | **`15.75 µs/frame`** (`133.17 GB/s`), **`max_abs_err = 0.0`** (`262,144 / 262,144` exact bits) |
| **Fused WebGPU micro-MLP** | `libs/hull-nn/bench.mjs` (`4->32->32->1`, 1,249 params, atomic-free `f16`/`f32` SRAM, `createComputeBatchRunner`, 2,000 steps × 256 batch on Dawn/Metal) | **`219.7 ms`** (`1` model, `loss = 0.00014`) · **`281.0 ms`** (`80` parallel models = **`1.76 µs/model-step`**, 0 gradient atomics, 0 WGSL warnings) |
| **Direct ARM64 NEON** | Raw `16,400 B` Mach-O (`250k × 1,000` `integrate_pos_f32`, zero LLVM/linker) | **`12.21 µs`** compile latency, **`144.80 GB/s`** effective bandwidth |

> **Auto-SIMD128 rule:** `--target=wasm` automatically vectorizes straight-line `f32`/`i32`/`u32` column loops at `[i]` and `f32` horizontal sum reductions (`acc += a[i] * b[i]`) with a scalar tail. Loops with branches, calls, `atomic_add`, non-sum reductions, or 8/16/64-bit columns fall back cleanly to scalar Wasm with identical results and traps.

## What the Compiler Enforces

1. **LL(1) cache-dense syntax.** Explicit `{ ... }` blocks, zero `<...>` generics (`Handle(T)`, `[N]T`, `?T`), zero `;` clutter, zero exceptions/ternaries/barrels, 80-column breathing room, and canonical alphabetization via `hull fmt`.
2. **Static verification (`hull-verify` Passes 1–17f) + `hull-prover` + `hull-vqa`.** Deterministic C-ABI alignment-descending SoA layout, static budgets/taint firewall (`preventer`), temporal/effect verification (`telltale`), zero-byte `spec` capability contracts, typed `theme`/`style` exhaustiveness, WCAG 2.1 AA/AAA contrast, `machine` reachability/deadlock proofs, linear `borrow`/`consume` resource proofs, `@unit(...)` dimensional checks, Interval × Tnum BCE/overflow/div-zero proofs (`hull-prover`), Pass 15 `@budget(...)` proofs, and 32 compile-time guardrails with safe auto-fixes across `hull audit --fix`, `hull check --fix`, and `hull lsp`.
3. **Single-source CPU ↔ Wasm ↔ GPU shaders & layouts.** Flat SoA `hull` tables compile across Wasm 2.0 + SIMD128 (`program.wasm`, `program.js`, `program.d.ts`, `structs.wgsl`, `compute.wgsl`, `render.wgsl`, compiler-generated `hull_slab_hash()` / `hull_reset_authoritative()`), WebGPU/Metal (`--target=canvas`, `--target=native`), native Rust (`--target=rust`, `#[repr(C, align(16))]` with compile-time `size_of`/`offset_of!` assertions), direct ARM64/x86-64 machine code (zero LLVM), and transport-agnostic rollback (`--target=sim`).
4. **Headless geometry proofs & capability lockfiles.** `hull check --layout` proves zero horizontal overflow, undersized tap targets, collapsed leaves, or focus-ring clipping across `375px` / `768px` / `1280px` without a browser. `hull lock --seal=pure|ui|charts|full` pins BLAKE3 hashes and capability bits in `hull.lock`.

## All 9 Build Targets (`hull build --target=...`)

| Target | Emitted Artifacts | Description |
| :--- | :--- | :--- |
| `web` *(default)* | `index.html`, `app.css`, `app.js`, `manifest.json`, route chunks (+ `canvas.*`) | Zero-hydration SSR + deduplicated atomic CSS + flat SoA DOM runtime (`--format=app\|esm`) |
| `canvas` | `index.html` (`app`), `canvas.wgsl`, `canvas.js`, `canvas.d.ts` | Single-pass WebGPU (`ComputePass`, `ShaderPass`, `Camera2D`, SDF marks, WebGL2/Canvas2D fallback) + leak-free `mountHullGpu` / `createHullHost` |
| `canvas-media` | `index.html` (`app`), `media.wgsl`, `media.js`, `media.d.ts` | Multi-feed hardware video wall (`importExternalTexture`, 0 layout reflows, 1:1 `VideoFrame.close()`) |
| `native` | `shaders.metal`, `native_app.m`, `native-manifest.json` | Native Apple Metal render & `@canvas ComputePass` (`kernel void`) shaders + Objective-C host bundle |
| `wasm` | `soa_simd.wasm`, `soa_simd.js`, `program.wasm`, `program.js`, `program.d.ts`, `structs.wgsl` (+ `compute.wgsl` / `render.wgsl`) | Direct WebAssembly 2.0 + SIMD128 emitter, built-in zero-copy `prog.simd`, zero-`any` `.d.ts`, streaming loader, idempotent `dispose()`, 1-for-1 WGSL structs & shaders |
| `rust` | `hull_layout.rs`, `structs.wgsl` (+ `compute.wgsl`) | Zero-dep `#[repr(C, align(16))]` Rust SoA structs with compile-time `size_of`/`offset_of!` proofs, `as_bytes()` slices, `@shared fn` Rust math, and byte-identical `structs.wgsl` |
| `arm64` | `hull_native` (`16,400 B` raw Mach-O) | Direct Apple Silicon ARM64 & 128-bit NEON SIMD Mach-O machine-code emitter (zero LLVM, zero C, zero linker) |
| `x64` | `hull_linux_x64` (`992–1,208 B` ELF64) | Direct Linux x86-64 ELF64 machine-code emitter (SSE2/POPCNT SIMD + System V AMD64 Core, zero LLVM/GCC/linker) |
| `sim` | `sim.mjs` | Zero-DOM deterministic simulation, 16–26 B/entity binary delta codec, spatial hash grid, FNV-1a `stateHash`, 64-tick rollback |

## Unified CLI (`hull`)

```text
hull --version
hull fmt [--check|--write] [--debug] [--trace=f.json] <file.hull...>
hull check [--budget] [--layout] [--wgsl] [--rust-out=<file.rs>] [--json] [--fix] [--debug] [--trace=f.json] <file.hull...|path.wgsl|dir>
hull audit [--json] [--fix] [--seal=pure|ui|charts|full] [--debug] [--trace=f.json] <file.hull...>
hull test [--headless] [--parallel] [--json] [--debug] <file.hull...>
hull render <file.hull> [--svg[=<out.svg>]] [--a11y-json] [--dark] [--width=1280] [--height=800]
hull build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|canvas|canvas-media|native|wasm|rust|arm64|x64|sim] [--debug] [--trace=f.json]
hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--tune] [--no-reset] [--memory-pages=<N>] [--dump=<offset:len> --out=<file>] [--hash[=<offset:len>]] [--rollback-check=<reset:step:ticks:depth>] [--reset-leak-check=<reset:step>] [--json]
hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>
hull dev <file.hull> [--port=4173] [--host=127.0.0.1]
hull verify [--debug] <file.hull...>
hull vqa [--json] [--expect-motion] [--keyframes] [--min-ssim=<f>] [--max-frozen-ssim=<f>] [--max-flicker=<f>] [--max-aliasing=<f>] [--max-seam-step=<r>] [--max-tiling=<c>] [--min-region-variance=<x,y,w,h:v>] [--soa=<rects.json>] [--contact-sheet=<out.png>] [--heatmap=<out.png>] <frame0.png> [frame1.png ...]
hull lsp
hull trace diff <baseline.json> <current.json>
```

Every command supports `--debug` (pass waterfall, `TracingAllocator` stats, `perf_tips`) and `--trace=<file.json>` (Chrome Trace / Perfetto export). `hull audit` runs all 5 release gates (`fmt`, Passes 1–17f `check --budget`, headless `--layout`, and capability `--seal`) in one command; `--fix` applies 17 synthesized safe auto-fixes mirrored in `hull lsp`.

## Architecture & Package DAG

`build.zig` enforces an acyclic Zig 0.16 package DAG where all 17 pure Layer 1 compiler packages cannot import OS I/O (`hull-sys`):

```text
  .hull source files
         │
         ▼
  Layer 0 (OS & Observability)
   ├── hull-sys           (OS I/O, monotonic clock, atomic file writes)
   ├── hull-trace         (TracingAllocator, pass waterfall, Chrome Trace JSON)
   └── hull-cas           (lock-free mmap content-addressed proof cache)
         │
         ▼
  Layer 1 (17 Pure Compiler & Runtime Packages — ZERO OS I/O imports enforced by Zig)
   ├── hull-syntax        (SIMD-friendly SoA lexer, 8B flat postorder AST, InternPool)
   ├── hull-ir            (canonical SoA memory offsets, WGSL math types, views, themes, machines, routes, wires)
   ├── hull-fmt           (zero-config canonical alphabetizing formatter)
   ├── hull-verify        (Passes 1–17f + Tree-Inherited Contrast Prover)
   ├── hull-prover        (zero-Z3 Interval x Tnum BCE/overflow/div-zero prover)
   ├── hull-vqa           (Tier-0 framebuffer/SSIM/SoA-projection + dirty-rect contact-sheet PNG verifier)
   ├── hull-sim           (deterministic SoA simulator, differential ref oracle, machine fuzzing)
   ├── hull-emit-web      (resumable SSR HTML, atomic CSS, SoA dirty-bitmask JS, route chunks)
   ├── hull-emit-gpu      (tree-shaken WGSL, static WGSL/perf verifier, WebGPU/WebGL2 render & compute, mountHullGpu/createHullHost, canvas.d.ts)
   ├── hull-emit-native   (Metal render + ComputePass MSL shaders & Objective-C native host emitter)
   ├── hull-emit-wasm     (direct Wasm 2.0 + SIMD128 emitter, built-in prog.simd, program.js/program.d.ts, structs.wgsl)
   ├── hull-emit-rust     (zero-dep #[repr(C)] Rust SoA layout, @shared fn, and WGSL binding constants emitter)
   ├── hull-emit-arm64    (direct Apple Silicon ARM64 & 128-bit NEON Mach-O machine-code emitter)
   ├── hull-emit-x64      (direct Linux x86-64 ELF64 SSE2/POPCNT & System V AMD64 Core emitter)
   ├── hull-emit-sim      (headless deterministic sim.mjs + quantized binary delta codec + spatial grid)
   ├── hull-lock          (capability bitflag auditor + deterministic BLAKE3 hull.lock)
   └── hull-wasm-vm       (zero-dep register-based Wasm 2.0 + native-vector SIMD128 VM powering `hull run`)
         │
         ▼
  Layer 2 (Shells & Tooling)
   ├── hull-dev           (stateful ArrayBuffer-preserving 4-tier HMR dev server)
   ├── hull-lsp           (long-lived language server: diagnostics, 5-gate audit JSON-RPC, WCAG & @budget hover, quick-fixes, fmt)
   ├── hull-headless      (headless DOM/Flexbox/SVG/A11y + 375px mobile overflow, open-overlay & focus-clip provers)
   └── hull-cli           (unified `hull` CLI binary wiring all workspace packages + `@embed` loader)
```

## Vocabulary

| Term | Meaning in Hull |
| :--- | :--- |
| `hull` | Flat, fixed-bound Struct-of-Arrays (SoA) state table keyword in linear memory (and the unified CLI binary name). |
| `machine` | Statically verified finite state machine compiling to 1 byte in a `Uint8Array` + branchless `Int8Array` jump table. |
| `hitch` | Typed, runtime-erased platform host capability binding (OS IME, clipboard, hardware media frame, GPU device). |
| `spec` | Declarative platform contract specifying capabilities, linear lifetimes, and HTTP headers — 0 runtime bytes. |
| `telltale` | Static temporal and effect analyzer catching render cascades, update cycles, async races, and frame-budget violations. |
| `preventer` | In-process refinement prover (`requires`/`ensures`, linear-interval bounds) and untrusted-data taint firewall. |
| `.hull/cas/` | Lock-free, zero-copy `mmap` content-addressed store for proof certificates and compiled artifacts. |

## Documentation & Development

- **[hull-lang.org](https://hull-lang.org)** — Live 196,608-particle WebGPU lander and visual `/docs`.
- **[docs/README.md](docs/README.md)** — Repository documentation index (`@compute`, `@vertex`/`@fragment`, language guides).
- **[docs/RELEASING.md](docs/RELEASING.md)** — PR workflow, lockstep versioning, supply-chain security gates, and automated release runbook.
- **[docs/zig-0.16-guide.md](docs/zig-0.16-guide.md)** — Verified Zig 0.16 stdlib idioms used across this repo.
- **[packages/](packages/)** — Acyclic Zig 0.16 compiler & toolchain workspace (24 packages, `< 450` lines/file).
- **[tests/fixtures/](tests/fixtures/)** — Minimal verified `.hull` compiler fixtures.
- **[.agents/skills/](.agents/skills/)** — Portable agent skills (`hull-dev`, `hull-verify-gpu`, `hull-engine`, `hull-release`), installable via `npx skills add hull-lang/skills`.

```sh
# Build the optimized `hull` CLI binary (Zig 0.16)
zig build -Doptimize=ReleaseFast

# Run the full monorepo suite (Zig compiler tests, JS SDK/Vite build, typecheck, tests, pure .hull libs)
bun run test:all

# Run the single-command 5-gate release audit on a module
hull audit tests/fixtures/counter.hull --seal=ui --json

# Check budgets, headless 3-breakpoint geometry, and offline WGSL shaders
hull fmt --check tests/fixtures/counter.hull
hull check --budget --layout --json tests/fixtures/task_board.hull
hull check --wgsl --json shader.wgsl
```

## License

MIT — see [LICENSE](LICENSE).
