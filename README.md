![Hull](docs/assets/banner.png)

# Hull

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Syntax, memory layouts, CLI flags, and APIs will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

**[Hull](https://hull-lang.org)** is a deterministic Struct-of-Arrays (SoA) engine language, single-binary Zig 0.16 compiler, and verified WebGPU toolchain built for agents to ship 120 Hz simulations, 3D/CAD, physics, charts, and games. It eliminates GC frame spikes, CPU/GPU struct drift, and silent WebGPU resource leaks by compiling one flat memory layout across Wasm 2.0/SIMD128, WGSL (`// @hull-structs` + `@shared fn`), TypeScript (`.d.ts`), native ARM64/x86-64/Metal, and deterministic binary rollback (`--target=sim`) behind `<5 ms` fail-closed static proofs.

- Website & Docs: **[hull-lang.org](https://hull-lang.org)** · **[hull-lang.org/docs](https://hull-lang.org/docs)**

```sh
curl -fsSL https://hull-lang.org/install.sh | sh     # Install the single-binary `hull` CLI (or let @hull-lang/vite auto-fetch it)
npx skills add hull-lang/skills                      # Install portable agent skills (hull-dev, hull-verify-gpu)
npx --package @hull-lang/vite hull-vite init my-app --template=minimal   # Starters: minimal | compute-vfx | 3d-scene
zig build -Doptimize=ReleaseFast                     # Or build `hull` from source (Zig 0.16)
```

### Starter Templates ([`templates/`](templates/README.md))

| Template | Stack | Command |
| :--- | :--- | :--- |
| **`minimal`** *(default)* | Solid 2 + Vite 8 + `.hull?wasm` + `.hull?canvas` chart | `npx --package @hull-lang/vite hull-vite init my-app --template=minimal` |
| **`compute-vfx`** | `gpu hull` + `@compute(64)` + `rand_f32` + `@shared fn` + 8,192 GPU particles | `npx --package @hull-lang/vite hull-vite init my-vfx --template=compute-vfx` |
| **`3d-scene`** | 256 instanced 3D cubes, `depth24plus`, Wasm orbit camera, ACES tone map | `npx --package @hull-lang/vite hull-vite init my-scene --template=3d-scene` |

## Why Hull? (4 Tight Layers)

Building a fast 3D, physics, or VFX app normally forces an agent to keep **four separate things in sync by hand**: CPU simulation state, GPU WGSL struct byte-alignment, WebGPU bind-group/buffer lifecycles, and duplicated CPU/GPU math. Change one field and you get a silent black screen, scrambled particles, or a creeping GPU memory leak.

Hull shrinks that failure surface across four layers:

1. **One `.hull` file = one byte layout everywhere.** Declare flat Struct-of-Arrays tables (`hull Params[1]`, `gpu hull Particles[200000]`, `@ephemeral hull Scratch[64]`, `uniform hull Frame[1]`), checked generational `Handle(T)`, exhaustive `match`, shared math (`@shared fn`, `hash_u32`/`rand_f32`, `wrapping_*`), GPU compute kernels (`@compute(x[, y[, z]])` + `atomic_add`), and thin render shaders (`@vertex fn` / `@fragment fn` + `@varying struct`). One `<5 ms` compiler emits byte-identical `program.wasm` (`2–50 KB`, `0 B/frame` GC), `structs.wgsl` + `compute.wgsl` + `render.wgsl`, zero-`any` `program.d.ts`, `hull_layout.rs` (`#[repr(C)]` Rust), and `sim.mjs` (16 B rollback netcode). Struct alignment bugs and CPU↔GPU math drift disappear.
2. **`<5 ms` offline guardrails before launching a GPU.** `hull check --budget` enforces fixed RAM ceilings (`@budget`), dimensional units (`@unit`), `.config.hull` `[layers]` architectural DAGs (`allow`, `self`, external/scoped packages, `deny_libs`, `data_only`), `W_BOOL_STATE_SOUP`, and bounds/overflow/div-zero proofs (`hull-prover`). `hull check --wgsl` catches WebGPU Core limits (`<= 8` storage buffers), reserved words, uniformity bugs, invalid storage textures, and expensive fragment loops in `<3 ms`, and reflects `ENTRY_BINDINGS` + `GPU_TABLES` column offsets into TypeScript so bind-group typos and byte-offset drift fail `tsc`, not at runtime. `hull run` executes `.hull`/`.wasm` headlessly in `~3.7 ms` (`~4 MB` RSS) with built-in `--rollback-check` and `--reset-leak-check`.
3. **Zero-leak GPU host primitives (`@hull-lang/sdk`).** `createTableBuffers`, `createPingPongBuffers`, `createVolumePair`, `createShaderBindGroup`, `dispatchChainedCompute` (explicit Metal pass barriers), and `createFixedStepLoop` (`hz: 120`, `idleFps` throttling) cut ~1,000 lines of fragile WebGPU plumbing down to ~200 lines with deterministic `dispose()`.
4. **Closed-loop visual & performance oracles (`hull-vite capture` / `record` + `hull vqa` + `hull-vite perf`).** Render headlessly on real Dawn/Metal (no Chrome focus hijack), feed keyframe strips into `hull vqa --keyframes` (catching black/NaN frames, frozen motion, flicker, aliasing, seams), and enforce `0` live GPU texture/buffer leaks + `p95 <= 8.33 ms` Retina 120 Hz.

## Two Ways to Use Hull

Hull is split into two honest layers so you adopt only what your workload needs:

1. **Verified WebGPU Toolchain (no `.hull` code required):** Pure shader and visual WebGPU apps get immediate value from **`@hull-lang/sdk`** (zero-dep WebGPU graph, single-device multi-panel viewport host, `createShaderBindGroup` / `createRenderBindGroup` zero-drift bind-group builders, Metal compute pass barriers, timestamp profiler, leak guard, Solid 2 / React hooks), **`@hull-lang/vite`** (Vite 8 plugin + `ENTRY_BINDINGS` reflection + SHA-256-verified auto-fetch of `hull` + `hull-vite perf` 120 Hz Retina leak soak gate), offline **`<5 ms` `hull check --wgsl`** (WebGPU Core limits, uniformity, per-entry-point bindings, fragment tap budgets), and **`hull vqa`** (framebuffer SSIM, flicker, aliasing, seam, and tiling oracles).
2. **The `.hull` SoA Engine Language:** Simulations, 3D/CAD, physics, charts, and multiplayer games use `.hull` directly for flat SoA Wasm 2.0/SIMD128 (`0 B/frame` GC), one compiler-owned layout shared across Wasm SIMD (`prog.simd`) + WGSL (`// @hull-structs`) + strict zero-`any` TypeScript (`.d.ts`) + deterministic binary rollback (`--target=sim`), verified in `<5 ms` by `preventer`, `hull-prover`, `@budget`, and `@unit`.

## 5-Line Host Mounting (Solid 2 / React / Native)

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

## Hull Ecosystem (3 Repositories)

Hull is organized as one core monorepo plus portable agent skills and the documentation site:

| Repository | Paths / Surface | Role |
| :--- | :--- | :--- |
| **[`hull-lang/hull`](https://github.com/hull-lang/hull)** | `packages/` (`hull` CLI, Zig 0.16)<br>`js/hull-sdk` (`@hull-lang/sdk`)<br>`js/hull-vite` (`@hull-lang/vite` & `hull-vite` CLI)<br>`libs/hull-3d`, `libs/hull-physics`, `libs/hull-charts` | Single-binary compiler (`preventer` + `hull-prover`, `<5 ms` offline WGSL checker, `hull vqa`, LSP, dev server, 9 build targets incl. `--target=rust`), zero-dep WebGPU & host SDK (`createShaderBindGroup` / `createRenderBindGroup`, Solid 2 & React hooks), Vite 8 plugin & CLI (with automatic SHA-256-verified `hull` binary fetch and `ENTRY_BINDINGS`), and 100% pure `.hull` user-space 3D/CAD (with dimensioned SVG blueprints & stdio MCP), XPBD physics, and WebGPU chart libraries |
| **[`hull-lang/skills`](https://github.com/hull-lang/skills)** | `npx skills add hull-lang/skills` | Portable agent skills (`hull-dev`, `hull-verify-gpu`) for authoring and 3-tier verification |
| **[`hull-lang/hull-site`](https://github.com/hull-lang/hull-site)** | [`hull-lang.org`](https://hull-lang.org) | Live WebGPU landing page, interactive demos, installer (`install.sh`), and visual `/docs` |

## What the Compiler Enforces

1. **LL(1) cache-dense syntax.** Explicit `{ ... }` blocks, zero `<...>` generics (`Handle(T)`, `[N]T`, `?T`), zero `;` clutter, zero exceptions/ternaries/barrels, 80-column breathing room, and canonical alphabetization via `hull fmt`. Source parses into 5-byte SoA tokens and 8-byte flat postorder AST nodes.
2. **Static verification (`hull-verify` Passes 1–17f) + `hull-prover` + `hull-vqa`.** Deterministic C-ABI alignment-descending SoA memory layout, static budgets/taint firewall (`preventer`), temporal/effect verification (`telltale`), zero-byte `spec` capability contracts, typed `theme`/`style` exhaustiveness, GPU-only `motion:` proofs, WCAG 2.1 AA/AAA contrast, first-class `machine` reachability/deadlock proofs, linear `borrow`/`consume` resource proofs, zero-cost dimensional units (`@unit(...)`), Interval × Tnum BCE/overflow/div-zero proofs (`hull-prover`), Pass 15 `@budget(...)` proofs, and 32 compile-time guardrails with safe auto-fixes shared across `hull audit --fix`, `hull check --fix`, and `hull lsp`.
3. **1-for-1 CPU ↔ Wasm ↔ GPU Memory & Typed Host Interop.** Flat SoA `hull` tables compile to:
   - **Wasm 2.0 + SIMD128 (`--target=wasm`):** `program.wasm`, `program.js` (`createProgram`, `createProgramFromBytes`, `createProgramStreaming`, zero-copy `prog.simd` bound to `prog.memory`, zero-alloc `prog.createFixedLoop`, compiler-generated `hull_slab_hash()` / `hull_reset_authoritative()`, `layoutHash` vs `buildHash`, idempotent `dispose()`), strict zero-`any` `program.d.ts`, and byte-exact `structs.wgsl` (`// @hull-structs`) including pure `@shared fn` math (with deterministic, trap-free `pow`, `exp`, `sin`, `cos`, `sqrt`, `atan2`, and zero JS `Math` imports) compiled identically to both Wasm32 and WGSL. Files with `@compute fn` also emit `compute.wgsl`; files with `@vertex fn` / `@fragment fn` also emit `render.wgsl` (imported via `.hull?render`).
   - **Kernels & thin render shaders from one source (`@compute(x[, y[, z]]) fn`, `@vertex`/`@fragment fn`, `atomic_add`, `gpu hull`, `uniform hull`):** 1D/2D/3D compute kernels over `hull` and `gpu hull` (0 B Wasm RAM) emit verified `compute.wgsl` + matching Wasm32 actions; `@vertex`/`@fragment` render functions over `uniform hull` / `@varying struct` / `gpu hull` emit verified `render.wgsl` (`fwidth`, `dpdx`, `dpdy`, `discard`). Both expose `GPU_TABLES[T].columns[C].relOffset` in `@hull-lang/vite` so host code needs zero hardcoded offsets. See [Compute kernels](docs/README.md#compute-kernels) and [Render shaders](docs/README.md#render-shaders).
   - **WebGPU Canvas & Compute (`--target=canvas`):** tree-shaken WGSL (`@canvas ComputePass`, `ShaderPass`, `Camera2D`, workspace-jailed `@embed("relative/path.wgsl")`, SDF marks, `MediaQuad`), offline `<5 ms` WGSL verifier + fragment-cost analyzer (`hull check --wgsl --json`), leak-free `mountHullGpu` / `createHullHost`, and strict zero-`any` `canvas.d.ts`.
   - **Native Rust GPU Hosts Layout (`--target=rust`):** `hull_layout.rs` (`#[repr(C, align(16))]` structs with compile-time `size_of` / `offset_of!` assertions, zero-dep `as_bytes(&self)` views, and Rust-lowered `@shared fn` math) + byte-identical `structs.wgsl`, plus `hull check --wgsl --rust-out=bindings.rs` for zero-drift Rust bind-group constants.
   - **Apple Silicon Metal (`--target=native`):** native `kernel void` shaders (`MTLStorageModeShared`) with bit-exact IEEE-754 parity.
4. **Deterministic Multiplayer Simulation (`--target=sim`).** Zero-DOM `sim.mjs`, quantized fixed-byte delta codecs (`16–26 B/entity`), fixed-timestep `stepFrame`, FNV-1a `stateHash`, spatial hash grid (`queryRadius`/`queryCone`/`packAoiDelta`), and 64-tick client-prediction rollback.
5. **Headless geometry proofs + BLAKE3 capability lockfile.** `hull check --layout` proves absence of horizontal overflow, undersized tap targets, collapsed leaves, open-overlay mobile overflow, and focus-ring clipping across `375px` / `768px` / `1280px` without a browser. `hull lock --seal=pure|ui|charts|full` pins module BLAKE3 hashes and capability bits in `hull.lock`.
6. **Zero-LLVM Native Backends.** One Zig 0.16 compiler with zero external dependencies, strict `< 450`-line files, and compile-time Layer-1 purity, emitting direct Apple Silicon ARM64 Mach-O (`hull-emit-arm64`), Linux x86-64 ELF64 (`hull-emit-x64`), Wasm 2.0 SIMD128 (`hull-emit-wasm`), and Apple Metal (`hull-emit-native`).

## 3-Tier Fail-Closed Verification

| Tier | Command | Budget / Gate | Catches |
| :--- | :--- | :--- | :--- |
| **Tier 0** | `hull check --budget` + `hull check --wgsl --json` + `hull-vite types && tsc --noEmit` | `<5 ms` offline | Memory budget overflows, unit mismatches, WGSL §15.3 reserved words, Core binding limits, uniformity errors, hot-loop texture taps, TypeScript drift |
| **Tier 1** | `hull vqa --json --contact-sheet=... --heatmap=...` | Pixel + visual inspection | NaN/black stalls, frozen frames (SSIM), flicker, aliasing, cascade seams, tiling periodicity, missing SoA entity projection |
| **Tier 2** | `hull-vite perf dist/public` | `1728×1117 @ DPR=2`, `p95 <= 8.33 ms` (120 Hz) | Frame drift (`> 1.15×`), live GPU texture/buffer leaks (`!== 0`), bind-group churn (`> 2/frame`), MSAA `storeOp: "store"` violations, console/WebGPU errors |

## Unified CLI (`hull`)

```text
hull --version
hull fmt [--check|--write] [--debug] [--trace=f.json] <file.hull...>
hull check [--budget] [--layout] [--wgsl] [--rust-out=<file.rs>] [--json] [--fix] [--debug] [--trace=f.json] <file.hull...|path.wgsl|dir>
hull audit [--json] [--fix] [--seal=pure|ui|charts|full] [--debug] [--trace=f.json] <file.hull...>
hull test [--headless] [--parallel] [--json] [--debug] <file.hull...>
hull render <file.hull> [--svg[=<out.svg>]] [--a11y-json] [--dark] [--width=1280] [--height=800]
hull build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|canvas|canvas-media|native|wasm|rust|arm64|x64|sim] [--debug] [--trace=f.json]
hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--no-reset] [--memory-pages=<N>] [--dump=<offset:len> --out=<file>] [--hash[=<offset:len>]] [--rollback-check=<reset:step:ticks:depth>] [--reset-leak-check=<reset:step>] [--json]
hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>
hull dev <file.hull> [--port=4173] [--host=127.0.0.1]
hull verify [--debug] <file.hull...>
hull vqa [--json] [--expect-motion] [--keyframes] [--min-ssim=<f>] [--max-frozen-ssim=<f>] [--max-flicker=<f>] [--max-aliasing=<f>] [--max-seam-step=<r>] [--max-tiling=<c>] [--min-region-variance=<x,y,w,h:v>] [--soa=<rects.json>] [--contact-sheet=<out.png>] [--heatmap=<out.png>] <frame0.png> [frame1.png ...]
hull lsp
hull trace diff <baseline.json> <current.json>
```

Every command supports `--debug` (pass waterfall, `TracingAllocator` stats, `perf_tips`) and `--trace=<file.json>` (Chrome Trace / Perfetto export). `hull audit` runs all 5 release gates (`fmt`, Passes 1–17f `check --budget`, headless `--layout`, and capability `--seal`) in one command; `--fix` applies 17 synthesized safe auto-fixes mirrored in `hull lsp`.

## All 9 Build Targets (`hull build --target=...`)

| Target | Emitted Artifacts | Description |
| :--- | :--- | :--- |
| `web` (default) | `index.html`, `app.css`, `app.js`, `manifest.json`, route chunks (+ `canvas.*` if `@canvas` used) | Zero-hydration SSR + deduplicated atomic CSS + flat SoA DOM runtime (`--format=app\|esm`) |
| `canvas` | `index.html` (`app`), `canvas.wgsl`, `canvas.js`, `canvas.d.ts` | Single-pass WebGPU (`ComputePass`, `ShaderPass`, `Camera2D`, SDF marks, WebGL2/Canvas2D fallback) + leak-free `mountHullGpu` / `createHullHost` |
| `canvas-media` | `index.html` (`app`), `media.wgsl`, `media.js`, `media.d.ts` | Multi-feed hardware video wall (`importExternalTexture`, 0 layout reflows, 1:1 `VideoFrame.close()`) |
| `native` | `shaders.metal`, `native_app.m`, `native-manifest.json` | Native Apple Metal render & `@canvas ComputePass` (`kernel void`) shaders + Objective-C host bundle |
| `wasm` | `soa_simd.wasm`, `soa_simd.js`, `program.wasm`, `program.js`, `program.d.ts`, `structs.wgsl` (+ `compute.wgsl` / `render.wgsl`) | Direct WebAssembly 2.0 + SIMD128 emitter, built-in zero-copy `prog.simd`, zero-`any` `.d.ts`, streaming loader, idempotent `dispose()`, 1-for-1 WGSL structs & shaders |
| `rust` | `hull_layout.rs`, `structs.wgsl` (+ `compute.wgsl` if `@compute` used) | Zero-dep `#[repr(C, align(16))]` Rust SoA structs with compile-time `size_of`/`offset_of!` proofs, `as_bytes()` slices, `@shared fn` Rust math, and byte-identical `structs.wgsl` for native Rust GPU hosts |
| `arm64` | `hull_native` (`16,400 B` raw Mach-O) | Direct Apple Silicon ARM64 & 128-bit NEON SIMD Mach-O machine-code emitter (zero LLVM, zero C, zero linker) |
| `x64` | `hull_linux_x64` (`992–1,208 B` ELF64) | Direct Linux x86-64 ELF64 machine-code emitter (SSE2/POPCNT SIMD + System V AMD64 Core, zero LLVM/GCC/linker) |
| `sim` | `sim.mjs` | Zero-DOM deterministic simulation, 16–26 B/entity binary delta codec, spatial hash grid, FNV-1a `stateHash`, 64-tick rollback |

## Architecture & Package DAG

`build.zig` enforces an acyclic package DAG where pure Layer 1 compiler packages cannot import OS I/O (`hull-sys`):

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

## Verified Benchmarks & Industry Comparison

- **Local machine:** Apple M4 Max (macOS 26.6.2, Node `v26.15.1`, Bun `1.4.5`, Zig `0.16.0`, Rust `1.97.1`, `hull` built `-Doptimize=ReleaseFast`).
- **Transparency:** All Hull measurements and same-machine JS, Three.js, and `zig cc -O2` baselines were measured locally on Apple M4 Max; external project figures below are author-published baselines from their public repos/reports with exact scope and hardware noted.

### 1. Headless 3D/CAD & Agent Engine Comparison (`libs/hull-3d` + `hull run` vs. Headless Blender & CAD Kernels)

| Engine / Runtime | Binary / Bundle | Eval Latency | Memory / RSS | Source & Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Hull `hull-3d` (`hull run` built-in VM)** | `52.5 KB` raw / **`16.0 KB` Brotli** Wasm (`1.77 MiB` SoA) | `enclosure_clean` (1,188 tris + 3 gates): **`3.72 ms`** cold (`p95 4.38 ms`) / **`1.55 ms`** warm (`.hull` compile+run cold: `7.74 ms`, `7.58 MB` RSS)<br>`vessel_clean` (4,028 tris): **`9.34 ms`** cold / **`6.60 ms`** warm<br>`bracket_clean` (9,976 tris): **`18.36 ms`** cold / **`16.49 ms`** warm | **`4.23 MB`** peak RSS (`.wasm`) | Local M4 Max · 7/7 gates (`100%`), bit-exact V8 parity |
| **Hull `hull-3d` (Node V8 warm Wasm32)** | `52.5 KB` raw / **`16.0 KB` Brotli** Wasm (`1.77 MiB` SoA) | `enclosure_clean`: **`0.186 ms`** eval + 3 gates (`0.531 ms` w/ GLB, `2.60 ms` 1600×1100 SVG blueprint, `9.01 ms` 4-view PNG)<br>`vessel_clean`: **`0.824 ms`** (`1.89 ms` w/ GLB)<br>`bracket_clean`: **`2.06 ms`** (`4.79 ms` w/ GLB) | `1.77 MiB` SoA (in-process) | Local M4 Max · Node `v26.15.1` warm p50 (50 iters) |
| **[Sculta](https://github.com/wrong-nebula/sculta)** *(Rust headless Blender rewrite)* | `~1.7 MB` native / `~800 KB` Wasm | `15.3 ms` cold eval+GLB (8-model suite; `3.9 ms` batch flange); `2.8 ms` zero-GPU PNG | `6.1 MB` macOS RSS / `13.5 MB` Linux RSS | Author-published baseline |
| **[vcad](https://github.com/muni-works/vcad)** *(Rust half-edge B-rep)* | `450 KB` Brotli Wasm | Timing benchmarks not yet published | — | Author-published baseline |
| **[Baku](https://github.com/anomalyco/baku)** *(Rust daemon around headless Blender)* | Host Blender binary | Persistent daemon amortizes cold start (timings not published) | — | Author-published baseline |
| **[Manifold 3.5](https://github.com/elalish/manifold) & [trueform](https://polydera.com/algorithms/browser-mesh-boolean-libraries-2026)** | Native C++ / Wasm | Manifold `118.0 ms` native / `303.4 ms` Chrome Wasm (`100%` watertight); `trueform` `15.7–21.9 ms` | — | Author-published baseline (Thingi10K 1,000-pair 200K–1.5M poly booleans on M4 Max) |
| **[opencascade.js](https://replicad.xyz) / replicad** *(C++ OCCT B-rep Wasm)* | `15–25+ MB` raw Wasm | — | — | Author-published baseline |
| **Stock Blender 5.3 (`bpy --background`)** | `~953 MB` install | `~1,306.8 ms` cold eval+GLB | `~223 MB` RSS | Author-published baseline via [Sculta](https://github.com/wrong-nebula/sculta) 8-model suite |

> *Scope:* `hull-3d` evaluates parametric watertight solid assemblies + 3 fail-closed geometric proofs (manifold, mate/bore/SDF interpenetration, connectivity); Sculta adds arbitrary polyhedral CSG; Manifold and trueform target arbitrary dense triangle-mesh booleans; vcad and OpenCascade are full B-rep kernels.

### 2. Deterministic 6-DOF XPBD Physics + Cloth (`libs/hull-physics` vs. Web/Wasm Physics Engines)

| Engine / Runtime | Wasm Bundle | Tick Latency & Determinism | Memory / GC | Source & Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Hull `hull-physics` (Node V8 Wasm32)** | `32.2 KB` raw (`10.4 KB` gz / **`8.7 KB` Brotli**) | **`0.148 ms`** p50 / `0.163 ms` p95 per 60 Hz tick (128 6-DOF rigid bodies + 128-particle aero cloth, `67,372` contacts); bit-exact 16-tick SHA-256 rollback | `411.7 KB` SoA (`16.6 KB` rollback state), **`0 B/frame` GC** | Local M4 Max |
| **Hull `hull-physics` (`hull run` zero-JS VM)** | `32.2 KB` raw (**`8.7 KB` Brotli**) | **`2.59 ms`** cold / **`0.82 ms`** warm per tick; bit-exact V8 parity | **`2.75 MB`** peak RSS | Local M4 Max |
| **Rapier WASM** | `2,145 KB` raw (`~744 KB` total gz) | — | — | Author-published bundle baseline ([`isaac-mason/js-physics-benchmarks`](https://github.com/isaac-mason/js-physics-benchmarks)) |
| **Jolt WASM** | `2,378 KB` raw (`~830 KB` total gz) | — | — | Author-published bundle baseline ([`isaac-mason/js-physics-benchmarks`](https://github.com/isaac-mason/js-physics-benchmarks)) |
| **Ammo.js WASM** | `899 KB–1.8 MB+` raw | — | — | Author-published bundle baseline ([`isaac-mason/js-physics-benchmarks`](https://github.com/isaac-mason/js-physics-benchmarks)) |

> *Scope:* `hull-physics` is sized for 128-body + cloth deterministic Web/rollback simulations; Rapier and Jolt target multi-thousand-body general engines (e.g., [Godot Rapier/Jolt](https://godot.rapier.rs/docs/performance) M1 native `5.7–25.1 ms` on 3k–10k bodies).

### 3. WebGPU App Bundles & Clean-Room Retina (`1728×1117 @2x`) vs. Three.js / Babylon.js / Bevy

Core `@hull-lang/sdk`: `21.3 KB` raw / **`7.2 KB` Brotli**; `--target=canvas` (`gpu_chart.hull`): `19.3 KB` raw / **`8.9 KB` Brotli**. Clean-room Vite 8 apps built from identical prompts and measured locally in Chromium Retina (`3456×2234`):

| Workload (Chromium Retina `3456×2234`) | Hull Bundle (Brotli) | Three.js Bundle (Brotli) | Hull Sim (300 ticks) & FPS | Three.js Sim (300 ticks) & FPS | Delta / Notes |
| :--- | ---: | ---: | :--- | :--- | :--- |
| **48×48 XPBD Cloth + 32 Spheres + Caustic Shader** | **`37.2 KB`** (`4.5 KB` Wasm) | `113.5 KB` | `251.0 ms` · **`1,158.7 FPS`** (`p95 1.3 ms`, `0` bindGroups/frame, `-381 KB` heap) | `261.5 ms` · `83.6 FPS` (`p95 4.6 ms`) | **`3.05×` smaller, `13.9×` higher FPS** |
| **Parametric CAD + SVG Blueprint** | **`35.4 KB`** | `114.7 KB` | **`0.1 ms`** · `48.1 FPS` (idle-throttled via `idleFps`) | `9.7 ms` · `636.3 FPS` | **`3.24×` smaller, `97×` faster sim** |
| **Multi-Biome World (16,384 particles)** | **`37.9 KB`** | `113.5 KB` | **`122.3 ms`** · `126.7 FPS` (multi-pass post/bloom) | `166.1 ms` · `317.0 FPS` (single-pass `PointsMaterial`) | **`2.99×` smaller, `1.36×` faster sim** |

> *Published engine Brotli baselines ([`endel/webgpu-webgl-benchmarks`](https://github.com/endel/webgpu-webgl-benchmarks)):* Three.js r186+ `172–194 KB`, Babylon.js v9.x `422–864 KB`, Bevy `wasm32` `3.5–6.5 MB`.

### 4. High-Volume GPU Charting (`libs/hull-charts` vs. Web Chart Libraries)

| Library | Bundle / Memory | Throughput & Verification | Source & Scope |
| :--- | :--- | :--- | :--- |
| **Hull `libs/hull-charts`** (`line_chart.hull` `--target=canvas`) | **`10.4 KB` Brotli** (`canvas.js` `8.9 KB` + `canvas.wgsl` `1.5 KB`); `861 KB` total SoA across all 16 chart modules | 250k-point 512-bucket Wasm SIMD128 `simd_minmax_f32` decimation in **`0.020 ms`** (**`12.6B` pts/s**); all 16 modules audited in **`6.70 ms`**; BLAKE3 lock verified in **`2.07 ms`** | Local M4 Max |
| **[uPlot](https://github.com/leeoniya/uPlot)** | `~50 KB` bundle; `12.3 MB` RAM streaming (vs. Chart.js `77 MB` / ECharts `85 MB`) | `25 ms` cold render (`166,650` pts) | Author-published baseline |
| **Plotly.js** | `~1.4 MB` gzip | Full-featured interactive SVG/WebGL plotting suite | Author-published baseline |
| **[ChartGPU](https://github.com/ChartGPU/ChartGPU)** | WebGPU charting library | `1M+` pts @ `60 FPS` WebGPU | Author-published baseline |

### 5. Direct Wasm 2.0 + SIMD128 SoA Kernels (250,000 Entities)

Measured locally in Node `v26.15.1` and `hull run` over **250,000 entities** (`2,319 B` raw / `1,001 B` Brotli `.wasm`, 200 iterations, 100% IEEE-754 exact parity):

| Kernel | Node V8 Wasm SIMD (p50) | JS TypedArray (p50) | JS Objects (p50) | Speedup vs TypedArray / Objects | `hull run` VM (warm / cold) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `simd_count_zero_u8` | **`0.0101 ms`** | `0.299 ms` | `0.525 ms` | **`29.6×` / `52.0×`** | `0.064 ms` / `1.97 ms` |
| `simd_minmax_f32` | **`0.0312 ms`** | `0.142 ms` | `0.333 ms` | **`4.55×` / `10.66×`** | `0.181 ms` / `2.09 ms` |
| `simd_integrate_pos_f32` | **`0.0590 ms`** | `0.220 ms` | `0.469 ms` | **`3.72×` / `7.94×`** | `0.559 ms` / `2.58 ms` |
| `simd_radius_mask_f32` | **`0.1717 ms`** | `0.597 ms` | `0.661 ms` | **`3.48×` / `3.85×`** | — |
| `simd_filter_u16_le` | **`0.1169 ms`** | `0.138 ms` | `0.426 ms` | **`1.18×` (`2.19×` p95) / `3.64×`** | — |

> *Note:* Table 5 measures Hull's built-in `prog.simd` SIMD128 kernels; Table 5b measures a user-written loop. [V8 Wasm SIMD128](https://v8.dev/features/simd) typically reports `1.7×–4.5×` over scalar Wasm.

### 5b. Auto-Vectorized User Loops (250,000 Particles)

`--target=wasm` compiles eligible `for` loops to SIMD128 with a scalar tail. The loop below is plain `.hull`: `p.px[i] += p.vx[i] * dt` and `p.py[i] += p.vy[i] * dt`. Node `v26.15.1`, 3,000 rounds; `hull run`, 500 iterations; same column bits in each row except plain JS, which adds in `f64`:

| Implementation | Node V8 (p50) | `hull run` VM (p50) |
| :--- | ---: | ---: |
| **Hull user loop (auto-SIMD)** | **`0.0427 ms`** | **`0.49 ms`** |
| Rust + LLVM `simd128` | `0.0428 ms` | — |
| `prog.simd` kernel | `0.0578 ms` | `0.59 ms` |
| Hull user loop (scalar, before) | `0.132 ms` | `2.96 ms` |
| JS TypedArray | `0.224 ms` | — |

A loop vectorizes if its body is straight-line `f32`/`i32`/`u32` column math at `[i]` or an `f32` horizontal sum reduction (`acc += a[i] * b[i]`, delivering `~3.95×` Node V8 / `~3.08×` `hull run` speedups on MLP dot products). Branches, user calls, `atomic_add`, non-sum reductions, other indices on a written column, integer division, 8/16/64-bit columns, and `i` used as a value keep the loop scalar, with the same results and traps.

### 6. Offline Compiler, WGSL Static Checker, Cross-Target `@compute` Parity & `--target=sim`

| Command / Target | Artifact / Workload | Local M4 Max Result |
| :--- | :--- | :--- |
| `hull check --wgsl --json` | 16 real shaders (`1,748` lines) | **`2.66 ms`** CLI wall (`0.89 ms` internal) — 0 browser/GPU needed |
| `hull build libs/hull-3d/src/kernel.hull --target=wasm` | `52.5 KB` Wasm (`106` funcs) + JS/DTS/WGSL | **`5.74 ms`** CLI wall (`4.05 ms` internal) |
| `hull build --target=arm64` / `--target=x64` | `16,400 B` Mach-O / `968 B` ELF64 (zero LLVM) | **`1.86 ms`** / **`1.84 ms`** CLI wall (`230 µs` / `225 µs` internal) |
| `hull vqa --json` | `512×512` PNG pair | **`14.67 ms`** CLI wall (`12.81 ms` internal) |
| 3-way `@compute` + `@shared fn` parity (`orbit_field.hull`) | 256 particles × 60 nonlinear steps (Wasm32 CPU, Native Rust Metal `wgpu`, Browser WebGPU) | **`max_abs_err <= 4.77e-7`**, `512×512` `hull vqa` **`global_ssim = 1.0000`**, `psnr_db = 92.46 dB` |
| `--target=sim` (`sim.mjs`) | `11.2 KB` raw / `3.1 KB` Brotli | **`16 B`** dirty delta packet, `10,000` ticks in **`1.00 ms`** (`0.10 µs/tick`), bit-exact 16-tick rollback |

### 7. Direct Apple Silicon ARM64 Mach-O & NEON 128-Bit SIMD vs `zig cc -O2`

Apple M4 Max macOS ARM64 (`CNTVCT_EL0 / CNTFRQ_EL0` hardware counter, zero LLVM/C/linker, bit-exact parity):

| Metric / Workload | Hull Direct NEON | `zig cc -O2` (LLVM C11) | Hull Direct Scalar | NEON vs LLVM `-O2` |
| :--- | ---: | ---: | ---: | :--- |
| Compile latency (p50) | **12.21 µs** | 92.56 ms | 10.46 µs | **7,582× faster** |
| Mach-O binary size (raw / signed) | **16,400 B** / 34,736 B | 50,544 B | 16,400 B | **3.08× smaller raw** (1.46× signed) |
| `count_zero_u8` (250k × 1,000 = 250 MB) | **2.120 ms (117.91 GB/s)** | 28.872 ms (8.66 GB/s) | 112.523 ms (2.22 GB/s) | **13.62× faster** (53.07× vs scalar) |
| `integrate_pos_f32` (250k × 1,000 = 6 GB) | **41.437 ms (144.80 GB/s)** | 41.842 ms (143.40 GB/s) | 109.446 ms (54.82 GB/s) | **1.01× — beats `-O2`** (2.64× vs scalar) |

### 8. Direct Apple M4 Max Metal Compute

Direct `@canvas ComputePass` (`cs_cp_0`, `990 B` MSL, `0` errors / `0` warnings, `MTLStorageModeShared`) over **65,536 particles × 1,000 frames** (`2.10 GB` total traffic):

| Metric | Metal GPU Kernel | Metal End-to-End Wall | CPU Reference | Parity Proof |
| :--- | ---: | ---: | ---: | :--- |
| Per-frame latency (`1,000` frames) | **15.75 µs/frame** | **16.32 µs/frame** | 17.90 µs/frame | **1.14×** GPU vs CPU ref |
| Effective memory bandwidth | **133.17 GB/s** | **128.50 GB/s** | 117.18 GB/s | `1,024 × 64` threads |
| Numerical accuracy | **`max_abs_err = 0.0`** | `262,144 / 262,144` exact bits | hash `76f117709d657eca` | **100% bit-exact** (`gpu_hash === cpu_hash`) |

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

## Documentation & Quick Start

- **[hull-lang.org](https://hull-lang.org)** — Live 196,608-particle WebGPU lander and visual `/docs`.
- **[docs/README.md](docs/README.md)** — Repository documentation index.
- **[docs/zig-0.16-guide.md](docs/zig-0.16-guide.md)** — Verified Zig 0.16 stdlib idioms used across this repo.
- **[packages/](packages/)** — Acyclic Zig 0.16 compiler & toolchain workspace (24 packages, strictly `< 450` lines/file).
- **[tests/fixtures/](tests/fixtures/)** — Minimal verified `.hull` compiler fixtures (`counter`, `task_board`, `styled_controls`, `telemetry_ring`, `platform_dom`, `gpu_chart`, `gpu_compute_flow`, `gpu_media_wall`).
- **[.agents/skills/](.agents/skills/)** — Portable agent skills (`hull-dev`, `hull-verify-gpu`), installable via `npx skills add hull-lang/skills`.

```sh
# Build the optimized `hull` CLI binary
zig build -Doptimize=ReleaseFast

# Run all Zig package unit & fuzz tests (zero leaks under std.testing.allocator)
zig build test

# Run the single-command 5-gate release audit (fmt, Passes 1-17f check --budget, --layout, --seal)
hull audit tests/fixtures/counter.hull --seal=ui --json
hull audit --fix --json tests/fixtures/counter.hull

# Check budgets, headless 3-breakpoint geometry, and offline WGSL shaders
hull fmt --check tests/fixtures/counter.hull
hull check --budget --layout --json tests/fixtures/task_board.hull
hull check --wgsl --json shader.wgsl

# Build targets (web, canvas, canvas-media, native, wasm, arm64, x64, sim)
hull build tests/fixtures/styled_controls.hull --out=dist/web
hull build tests/fixtures/gpu_compute_flow.hull --target=canvas --format=esm --out=dist/canvas
hull build tests/fixtures/counter.hull --target=wasm --out=dist/wasm
hull build tests/fixtures/counter.hull --target=x64 --out=dist/x64
hull build tests/fixtures/counter.hull --target=sim --out=dist/sim

# Seal and verify capability lockfile
hull lock --seal=ui --pkg=fixtures --out=hull.lock tests/fixtures/counter.hull
hull lock --check --seal=ui --pkg=fixtures --out=hull.lock tests/fixtures/counter.hull

# Publish JS workspace packages (use `bun publish`, NOT `npm publish`, so `workspace:*` is rewritten)
(cd js/hull-sdk && bun publish)
(cd js/hull-vite && bun publish)
```

## License

MIT — see [LICENSE](LICENSE).
