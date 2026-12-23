# Verification, Determinism & Perf Gates (`hull guide verify`)

Fail-closed 3-tier verification keeps Wasm sims, WGSL shaders, and WebGPU renderers fast, deterministic, and leak-free before shipping.

## Tier 1: `<5 ms` Static Proofs (Zero Browser/GPU)
- `hull fmt --check <files.hull>` — canonical formatting check.
- `hull check --budget <entry.hull>` — parser, IR, `preventer`, `hull-prover`, dimensional `@unit` checks, `@budget` caps, `.config.hull` `[layers]` & `capacities`, `W_BOOL_STATE_SOUP`, and per-module `W_FILE_TOO_LARGE` (default `lint.max_file_lines: 500`, `0` or `strict_lint: false` disables).
- `hull check --wgsl --json <file.wgsl|dir>` — WGSL syntax, Core resource limits, `derivative_uniformity`, `var<uniform>` alignment, fragment tap/loop perf budgets.
- `hull test <file.hull>` — inline `test` suites (`fuzz`/`bench` blocks are parsed, not executed).
- `hull audit --seal=pure|ui|charts|full <file.hull>` — capability and determinism seal check.
- `hull-vite types --check` + `tsc --noEmit` — zero-`any` host TypeScript contract.

## Tier 2: Headless Wasm VM & Determinism Gates (`<10 ms`)
Execute compiled `.hull` or `.wasm` directly in Hull's built-in Wasm 2.0 + SIMD128 register VM:
- **Rollback bit-exactness:**
  ```sh
  hull run sim.hull --rollback-check="reset:step(0.016):120:16" --json
  ```
  Proves saving linear memory, stepping forward, restoring, and replaying produces bit-identical memory hashes. On `.hull` inputs, mismatches report the exact `Table.column[row]` (`diff_table`, `diff_column`, `diff_row` in `--json`).
- **Reset leak check:**
  ```sh
  hull run sim.hull --reset-leak-check="reset:step(0.016)" --json
  ```
  Proves calling `reset` after stepping leaves linear memory bit-identical to a fresh reset instance, attributing any leaked byte to its exact `Table.column[row]`.
- **Deterministic state hashing & micro-benchmarking:**
  ```sh
  hull run sim.hull --call="reset(42)" --call="step(0.016)*600" --hash --bench=10 --json
  ```
- **Standalone tree-shaking parity:** `hull shake ... --trace-call=...` automatically verifies return, linear memory, and exported-global parity between original and shaken Wasm before writing output.

## Tier 3: Visual QA & 120 Hz Retina Leak Gate
- **Offline Visual QA (`hull vqa`):**
  ```sh
  hull vqa --json --expect-motion --max-frozen-ssim=0.999 --contact-sheet=sheet.png frame0.png frame1.png frame2.png
  ```
  Measures SSIM, motion, flicker, aliasing, seam steps, tiling, and region variance without browser guesswork.
- **Headless WebGPU capture & perf gate (`@hull-lang/vite`):**
  - `hull-vite capture` captures multi-frame RGBA8 PNGs / video and runs `installGpuLeakGuard` (`0` leaked buffers, textures, or bind groups on dispose).
  - `hull-vite perf` enforces Retina 120 Hz frame-time budgets (`targetMs = 8.33 ms`) and zero GPU resource leaks.
  - `hull-vite smoke` boots Vite on an ephemeral port and asserts HTTP 200 on entry routes with zero transform errors.
