# hull-nn

Pure user-space neural primitives and 100% `.hull`-compiled fused WebGPU micro-MLP trainers (zero hand-written `.wgsl`, zero Zig compiler ML extensions, zero runtime dependencies).

## Contents

- `src/nn.hull`:
  - `@shared @diff` scalar activations (`nn_gelu`, `nn_sigmoid`, `nn_silu`, `nn_softplus`) and losses (`nn_mse_loss`, `nn_huber_loss`, `nn_rosenbrock`) whose exact reverse-mode gradients (`grad_*` / `grad_vec_*`) are synthesized at compile time for both Wasm and WGSL.
  - `nn_qat_f16`: deterministic IEEE-754 half-precision round-trip (`f32_to_f16` / `f16_to_f32`).
  - `adamw_step` (CPU action) and `@compute(64) fn cs_adamw_step` (GPU compute + Wasm fallback) over flat SoA `OptState`.
- `src/fused_mlp_train.hull`, `src/fused_mlp_train_subgroups.hull`, & `src/fused_mlp_train_wg256.hull`:
  - 100% pure `.hull` SRAM-resident micro-MLP trainers (`4 -> 32 -> 32 -> 1`, 1,249 params/model) compiled via `hull build --target=wasm` using `@workgroup hull`, `@builtin(local_invocation_index)` / `@builtin(workgroup_id)`, `f16` / `Vec4h` dot products with a cached `2 KiB` transposed `W2` tile, `workgroup_barrier()` / `storage_barrier()`, and `subgroup_add()` / `subgroup_elect()` (in the subgroups variant).
  - Exact register-resident `f32` gradient accumulation (zero gradient atomics and zero `wg_g` SRAM; `fused_mlp_train_subgroups.hull` uses one `@workgroup` atomic slot counter for subgroup loss reduction only) + in-place AdamW with persistent multi-step fusion (`cfg.steps_per_dispatch`).
  - **Regime selection:** `fused_mlp_train_wg256.hull` (`WG=256`, `TILE_S=64`, `15,312 B` SRAM, `peak_live_scalars = 50`, 0 atomics) targets low-M latency; `fused_mlp_train.hull` (`10,960 B` SRAM, `peak_live_scalars = 55`, 0 atomics) and `fused_mlp_train_subgroups.hull` (`10,976 B` SRAM, `peak_live_scalars = 55`, `enable subgroups;`) target high-concurrency sweeps. `bench.mjs --wg=auto` uses an empirical `numModels <= 40` heuristic (tuned on Apple M4 Max 40-core GPU); pass `--wg=128` or `--wg=256` to select explicitly on other adapters.
  - All three `.hull` modules pass `hull fmt --check`, `hull check` (every SRAM and VRAM array access statically proven in-bounds by `hull-prover`), and `hull check --wgsl --json` on the emitted `compute.wgsl` with **0 diagnostics**, strictly `<= 16 KiB` Core WebGPU workgroup storage, `<= 64` live scalar registers, and auto-emitted `enable f16;` (+ `enable subgroups;` where used).
- `bench.mjs`:
  - Reproducible headless Dawn WebGPU benchmark (`--models=1|40|80|160`, `--steps=2000`, `--wg=auto|128|256`, `--steps-per-dispatch=1|16|2000`, `--no-subgroups`, `--no-f16`) consuming `HULL_LAYOUT` from the compiled `program.js` and `createComputeBatchRunner`.

## Test & Benchmark

```bash
HULL_BIN=./zig-out/bin/hull node libs/hull-nn/test.mjs
# Optional Dawn WebGPU tests + benchmark (requires Node `webgpu` or HULL_DAWN_WEBGPU_PATH):
HULL_BIN=./zig-out/bin/hull HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/test.mjs
HULL_BIN=./zig-out/bin/hull HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs --models=1 --steps-per-dispatch=2000
HULL_BIN=./zig-out/bin/hull HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs --models=160 --steps-per-dispatch=2000
```
