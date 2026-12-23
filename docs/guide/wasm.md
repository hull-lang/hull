# Wasm, SIMD128 & Tree-Shaking (`hull guide wasm`)

## `--target=wasm` Artifacts
`hull build sim.hull --target=wasm --format=esm --out=dist` emits zero-dep artifacts:
- `program.wasm` — deterministic Wasm 2.0/SIMD128 module.
- `program.js` + strict zero-`any` `program.d.ts` — `createProgram`, `createProgramFromBytes`, `createProgramStreaming`, `HULL_LAYOUT`, `WASM_BYTES`, `WASM_MODULE`, `SIMD_WASM_BYTES` (plus `wasmUrl` when imported via `@hull-lang/vite` `?wasm`).
- `structs.wgsl` (`// @hull-structs`), plus `compute.wgsl` (`@compute`) and `render.wgsl` (`@vertex`/`@fragment`) when present.

## Built-In Zero-Copy `prog.simd` & Fixed Loop
- Every `HullProgram` exposes `prog.simd` (`HullSimdKernels`), lazily instantiated over the exact same `prog.memory` (`WebAssembly.Memory`) and nulled on idempotent `prog.dispose()`:
  - `simd_integrate_pos_f32`, `simd_radius_mask_f32`, `simd_count_zero_u8`, `simd_minmax_f32`, `simd_filter_u16_le`, `simd_filter_u8_eq`, `simd_sum_minmax_f32`.
- `prog.createFixedLoop({ hz, maxSubsteps, idleFps, targetMs, step, render, onBudgetViolation })` guarantees 1.00× wall-clock pacing across 30/60/120 Hz monitors with zero-alloc 120-frame rolling stats (`getPerfStats()`).
- `HULL_LAYOUT` separates `layoutHash` (storage ABI) from `buildHash` (code) for safe `migrateHullSlab` HMR.
- CPU `@tune` / `@tune(tile: [...], unroll: [1, 2, 4])` on `action`/`fn` with row-independent SIMD store loops (or temporal `for s in 0..steps { for i in 0..n { ... } }`) emits bit-exact runtime-tiled/unrolled Wasm, `HULL_TUNE_SPACES`, and atomic `prog.setTuneConfig` / `prog.getTuneConfig` (compatible with `@hull-lang/sdk` `tuneWasmProgram`).

## Opt-In `@layout(aosoa4)` CPU Tables
- `@layout(aosoa4)` (default `@layout(soa)`) interleaves 4 lanes/col in 16B SIMD128 blocks (`blockStride = cols * 16` at 16B-aligned `dataOffset`).
- `E_LAYOUT_INVALID`: requires `Cap >= 4`, `Cap % 4 == 0` (incl. `.config.hull` `capacities`), >=1 `f32`/`i32`/`u32` col; forbids `gpu`/`uniform`/`persist`, `index`/`derived`, GPU stages, and non-Wasm targets (`--target=wasm`/`hull run` only).
- `HULL_LAYOUT` exposes `layout: "aosoa4"`, `blockStride`, `dataOffset`, `columns: {}`, `blockColumns`; `prog.tables[T]` exposes `get_<col>`/`set_<col>` + `bytes: Uint8Array` (no flat arrays); omitted from `structs.wgsl`. Works with SIMD128 & `@tune` (unaligned-start `f32` reductions peel first, so grouping can differ from SoA).

## Layer 1: Compile-Time `.hull` Export Pruning
Prune unreachable exports, SIMD bytes, and column metadata at compile time while preserving bit-exact `SlabLayout`, `layoutHash`, and WGSL outputs:
- **CLI:** `hull build sim.hull --target=wasm --keep=init,step [--no-simd] [--strip-columns]`
  - Fails closed (`E_CLI_ARGS`) on non-wasm targets, repeated `--keep=` flags, or unknown/empty export names.
- **Vite (`@hull-lang/vite`):** `shakeWasm: true` is enabled by default in `vite build` (fail-open AST analysis over static `.hull?wasm` imports; always off in `vite dev`, SSR, and library builds). Override with `hull({ shakeWasm: false })` or `hull({ shakeWasm: { keep, stripSimd, stripColumns } })`.

## Layer 2: Standalone Binary Tree-Shaker (Any `.wasm`)
Shake arbitrary precompiled Wasm 2.0 + SIMD128 binaries (zero `.hull` source required):
- **CLI:**
  ```sh
  hull shake lib.wasm --keep=encode,decode --out=lib.min.wasm \
    [--dts=lib.min.d.ts] [--trace-call="encode(1,2)"] [--strip-custom] [--json]
  ```
  - Static mode removes unreachable exports, functions, globals, and types; preserves all imports and memory; drops stale index/offset custom sections (`.debug_*`, `name`, `linking`, `reloc.*`, `sourceMappingURL`); emits trailing declarative elem segments when `ref.func` loses its declaring export.
  - Trace-guided mode (`--trace-call`) executes calls in the built-in Wasm VM, stubs uncalled `call_indirect` table slots with typed `unreachable` traps while preserving slot indices, pins imported and kept exported tables, fails closed (`E_SHAKE_TRACE`) if any untraced kept export or table reaches an unpinned `call_indirect`, and verifies return/memory/global parity before writing output.
- **Vite (`@hull-lang/vite`):** `pruneWasm({ modules: { "lib.wasm": { keep: ["encode"], traceCalls: [...], dts: "..." } } })` and `shakeWasmFile(...)` cache content-addressed pruned binaries and emit hashed `.wasm?url` assets during `vite build`.
