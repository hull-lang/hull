![Hull](docs/assets/banner.png)

# Hull

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Syntax, memory layouts, CLI flags, and APIs will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

**[Hull](https://hull-lang.org)** is a deterministic Struct-of-Arrays (SoA) engine language, single-binary Zig 0.16 compiler, and verified WebGPU toolchain built for agents to ship 120 Hz simulations, 3D/CAD, physics, charts, and games. It eliminates GC frame spikes, CPU/GPU struct drift, and silent WebGPU resource leaks by compiling one flat memory layout across Wasm 2.0/SIMD128, WGSL (`// @hull-structs` + `@shared fn`), TypeScript (`.d.ts`), native ARM64/x86-64/Metal, and deterministic binary rollback (`--target=sim`) behind `<5 ms` fail-closed static proofs.

- Website & Docs: **[hull-lang.org](https://hull-lang.org)** · **[hull-lang.org/docs](https://hull-lang.org/docs)**

```sh
curl -fsSL https://hull-lang.org/install.sh | sh     # Install the single-binary `hull` CLI (or let @hull-lang/vite auto-fetch it)
npx skills add hull-lang/skills                      # Install portable agent skills (hull-dev, hull-verify-gpu)
npx --package @hull-lang/vite hull-vite init my-app  # Scaffold a Solid 2 + Vite 8 + WebGPU/Hull app on a clean machine
zig build -Doptimize=ReleaseFast                     # Or build `hull` from source (Zig 0.16)
```

## Two Ways to Use Hull

Hull is split into two honest layers so you adopt only what your workload needs:

1. **Verified WebGPU Toolchain (no `.hull` code required):** Pure shader and visual WebGPU apps get immediate value from **`@hull-lang/sdk`** (zero-dep WebGPU graph, single-device multi-panel viewport host, `createShaderBindGroup` / `createRenderBindGroup` zero-drift bind-group builders, Metal compute pass barriers, timestamp profiler, leak guard, Solid 2 / React hooks), **`@hull-lang/vite`** (Vite 8 plugin + `ENTRY_BINDINGS` reflection + SHA-256-verified auto-fetch of `hull` + `hull-vite perf` 120 Hz Retina leak soak gate), offline **`<5 ms` `hull check --wgsl`** (WebGPU Core limits, uniformity, per-entry-point bindings, fragment tap budgets), and **`hull vqa`** (framebuffer SSIM, flicker, aliasing, seam, and tiling oracles).
2. **The `.hull` SoA Engine Language:** Simulations, 3D/CAD, physics, charts, and multiplayer games use `.hull` directly for flat SoA Wasm 2.0/SIMD128 (`0 B/frame` GC), one compiler-owned layout shared across Wasm SIMD (`prog.simd`) + WGSL (`// @hull-structs`) + strict zero-`any` TypeScript (`.d.ts`) + deterministic binary rollback (`--target=sim`), verified in `<5 ms` by `preventer`, `hull-prover`, `@budget`, and `@unit`.

## 5-Line Host Mounting (Solid 2 / React / Native)

```ts
import { onSettled } from "solid-js";
import { createProgram, HULL_LAYOUT } from "./sim.hull?wasm";   // typed via program.d.ts
import { createHullHost } from "./chart.hull?gpu";              // typed via gpu.d.ts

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
   - **Wasm 2.0 + SIMD128 (`--target=wasm`):** `program.wasm`, `program.js` (`createProgram`, `createProgramFromBytes`, `createProgramStreaming`, zero-copy `prog.simd` bound to `prog.memory`, zero-alloc `prog.createFixedLoop`, idempotent `dispose()`), strict zero-`any` `program.d.ts`, and byte-exact `structs.wgsl` (`// @hull-structs`) including pure `@shared fn` math (with deterministic, trap-free `pow`, `exp`, `sin`, `cos`, `sqrt`, `atan2`, and zero JS `Math` imports) compiled identically to both Wasm32 and WGSL. Files with `@compute fn` kernels also get `compute.wgsl`.
   - **Kernels from one source (`@compute(N) fn`):** one function over `hull` tables becomes an exported Wasm action in `program.wasm` and a WGSL entry point in `compute.wgsl`, with the same `len` guard on both sides. Kernels use 32-bit columns only; see [Compute kernels](docs/README.md#compute-kernels) for the exact limits.
   - **WebGPU Compute & Render (`--target=gpu`):** tree-shaken WGSL (`@gpu ComputePass`, `ShaderPass`, `Camera2D`, workspace-jailed `@embed("relative/path.wgsl")`, SDF marks, `MediaQuad`), offline `<5 ms` WGSL verifier + fragment-cost analyzer (`hull check --wgsl --json`), leak-free `mountHullGpu` / `createHullHost`, and strict zero-`any` `gpu.d.ts`.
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
hull build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|gpu|gpu-media|native|wasm|rust|arm64|x64|sim] [--debug] [--trace=f.json]
hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>
hull dev <file.hull> [--port=4173] [--host=127.0.0.1]
hull verify [--debug] <file.hull...>
hull vqa [--json] [--expect-motion] [--min-ssim=<f>] [--max-frozen-ssim=<f>] [--max-flicker=<f>] [--max-aliasing=<f>] [--max-seam-step=<r>] [--max-tiling=<c>] [--min-region-variance=<x,y,w,h:v>] [--soa=<rects.json>] [--contact-sheet=<out.png>] [--heatmap=<out.png>] <frame0.png> [frame1.png ...]
hull lsp
hull trace diff <baseline.json> <current.json>
```

Every command supports `--debug` (pass waterfall, `TracingAllocator` stats, `perf_tips`) and `--trace=<file.json>` (Chrome Trace / Perfetto export). `hull audit` runs all 5 release gates (`fmt`, Passes 1–17f `check --budget`, headless `--layout`, and capability `--seal`) in one command; `--fix` applies 17 synthesized safe auto-fixes mirrored in `hull lsp`.

## All 9 Build Targets (`hull build --target=...`)

| Target | Emitted Artifacts | Description |
| :--- | :--- | :--- |
| `web` (default) | `index.html`, `app.css`, `app.js`, `manifest.json`, route chunks (+ `gpu.*` if `@gpu` used) | Zero-hydration SSR + deduplicated atomic CSS + flat SoA DOM runtime (`--format=app\|esm`) |
| `gpu` | `index.html` (`app`), `chart.wgsl`, `gpu.js`, `gpu.d.ts` | Single-pass WebGPU (`ComputePass`, `ShaderPass`, `Camera2D`, SDF marks, WebGL2/Canvas2D fallback) + leak-free `mountHullGpu` / `createHullHost` |
| `gpu-media` | `index.html` (`app`), `media.wgsl`, `media.js`, `media.d.ts` | Multi-feed hardware video wall (`importExternalTexture`, 0 layout reflows, 1:1 `VideoFrame.close()`) |
| `native` | `shaders.metal`, `native_app.m`, `native-manifest.json` | Native Apple Metal render & `@gpu ComputePass` (`kernel void`) shaders + Objective-C host bundle |
| `wasm` | `soa_simd.wasm`, `soa_simd.js`, `program.wasm`, `program.js`, `program.d.ts`, `structs.wgsl` (+ `compute.wgsl` if `@compute` used) | Direct WebAssembly 2.0 + SIMD128 emitter, built-in zero-copy `prog.simd`, zero-`any` `.d.ts`, streaming loader, idempotent `dispose()`, 1-for-1 WGSL structs |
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
  Layer 1 (16 Pure Compiler Packages — ZERO OS I/O imports enforced by Zig)
   ├── hull-syntax        (SIMD-friendly SoA lexer, 8B flat postorder AST, InternPool)
   ├── hull-ir            (canonical SoA memory offsets, WGSL math types, views, themes, machines, routes, wires)
   ├── hull-fmt           (zero-config canonical alphabetizing formatter)
   ├── hull-verify        (Passes 1–17f + Tree-Inherited Contrast Prover)
   ├── hull-prover        (zero-Z3 Interval x Tnum BCE/overflow/div-zero prover)
   ├── hull-vqa           (Tier-0 framebuffer/SSIM/SoA-projection + dirty-rect contact-sheet PNG verifier)
   ├── hull-sim           (deterministic SoA simulator, differential ref oracle, machine fuzzing)
   ├── hull-emit-web      (resumable SSR HTML, atomic CSS, SoA dirty-bitmask JS, route chunks)
   ├── hull-emit-gpu      (tree-shaken WGSL, static WGSL/perf verifier, WebGPU/WebGL2 render & compute, mountHullGpu/createHullHost, gpu.d.ts)
   ├── hull-emit-native   (Metal render + ComputePass MSL shaders & Objective-C native host emitter)
   ├── hull-emit-wasm     (direct Wasm 2.0 + SIMD128 emitter, built-in prog.simd, program.js/program.d.ts, structs.wgsl)
   ├── hull-emit-rust     (zero-dep #[repr(C)] Rust SoA layout, @shared fn, and WGSL binding constants emitter)
   ├── hull-emit-arm64    (direct Apple Silicon ARM64 & 128-bit NEON Mach-O machine-code emitter)
   ├── hull-emit-x64      (direct Linux x86-64 ELF64 SSE2/POPCNT & System V AMD64 Core emitter)
   ├── hull-emit-sim      (headless deterministic sim.mjs + quantized binary delta codec + spatial grid)
   └── hull-lock          (capability bitflag auditor + deterministic BLAKE3 hull.lock)
         │
         ▼
  Layer 2 (Shells & Tooling)
   ├── hull-dev           (stateful ArrayBuffer-preserving 4-tier HMR dev server)
   ├── hull-lsp           (long-lived language server: diagnostics, 5-gate audit JSON-RPC, WCAG & @budget hover, quick-fixes, fmt)
   ├── hull-headless      (headless DOM/Flexbox/SVG/A11y + 375px mobile overflow, open-overlay & focus-clip provers)
   └── hull-cli           (unified `hull` CLI binary wiring all workspace packages + `@embed` loader)
```

## Verified Benchmark Highlights

### 1. Direct Wasm 2.0 + SIMD128 — Zero-Copy SoA Kernels

Measured in `Node v26.15.1` over **250,000 entities** (`1,298 B` `.wasm`, `10 MB` zero-copy shared `WebAssembly.Memory`, 200 iterations, 100% IEEE-754 exact parity):

| Kernel | Hull Wasm SIMD128 (p50) | JS TypedArray Loop (p50) | Idiomatic Object Array (p50) | Speedup vs TypedArray / Objects |
| :--- | ---: | ---: | ---: | ---: |
| `simd_count_zero_u8` | **0.0091 ms** | 0.4032 ms | 2.1957 ms | **44.31× / 241.29×** |
| `simd_minmax_f32` | **0.0280 ms** | 0.1277 ms | 1.2368 ms | **4.56× / 44.17×** |
| `simd_filter_u16_le` | **0.0458 ms** | 0.1152 ms | 1.4160 ms | **2.52× / 30.92×** |
| `simd_integrate_pos_f32` | **0.0429 ms** | 0.2171 ms | 0.5334 ms | **5.06× / 12.43×** |
| `simd_radius_mask_f32` | **0.1263 ms** | 0.3925 ms | 1.6945 ms | **3.11× / 13.42×** |

### 2. Direct Apple Silicon ARM64 Mach-O & NEON 128-Bit SIMD vs `zig cc -O2`

Apple M4 Max macOS ARM64 (`CNTVCT_EL0 / CNTFRQ_EL0` hardware counter, zero LLVM/C/linker, bit-exact parity):

| Metric / Workload | Hull Direct NEON | `zig cc -O2` (LLVM C11) | Hull Direct Scalar | NEON vs LLVM `-O2` |
| :--- | ---: | ---: | ---: | :--- |
| Compile latency (p50) | **12.21 µs** | 92.56 ms | 10.46 µs | **7,582× faster** |
| Mach-O binary size (raw / signed) | **16,400 B** / 34,736 B | 50,544 B | 16,400 B | **3.08× smaller raw** (1.46× signed) |
| `count_zero_u8` (250k × 1,000 = 250 MB) | **2.120 ms (117.91 GB/s)** | 28.872 ms (8.66 GB/s) | 112.523 ms (2.22 GB/s) | **13.62× faster** (53.07× vs scalar) |
| `integrate_pos_f32` (250k × 1,000 = 6 GB) | **41.437 ms (144.80 GB/s)** | 41.842 ms (143.40 GB/s) | 109.446 ms (54.82 GB/s) | **1.01× — beats `-O2`** (2.64× vs scalar) |

### 3. Direct Apple M4 Max Metal Compute

Direct `@gpu ComputePass` (`cs_cp_0`, `990 B` MSL, `0` errors / `0` warnings, `MTLStorageModeShared`) over **65,536 particles × 1,000 frames** (`2.10 GB` total traffic):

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
- **[packages/](packages/)** — Acyclic Zig 0.16 compiler & toolchain workspace (23 packages, strictly `< 450` lines/file).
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

# Build targets (web, gpu, gpu-media, native, wasm, arm64, x64, sim)
hull build tests/fixtures/styled_controls.hull --out=dist/web
hull build tests/fixtures/gpu_compute_flow.hull --target=gpu --format=esm --out=dist/gpu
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
