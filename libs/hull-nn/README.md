# hull-nn

Pure user-space neural primitives and fused WebGPU micro-MLP training references for Hull (zero Zig compiler extensions, zero runtime dependencies).

## Contents

- `src/nn.hull`:
  - `@shared @diff` scalar activations (`nn_gelu`, `nn_sigmoid`, `nn_silu`, `nn_softplus`) and losses (`nn_mse_loss`, `nn_huber_loss`, `nn_rosenbrock`) whose exact reverse-mode gradients (`grad_*` / `grad_vec_*`) are synthesized at compile time for both Wasm and WGSL.
  - `nn_qat_f16`: deterministic IEEE-754 half-precision round-trip (`f32_to_f16` / `f16_to_f32`).
  - `adamw_step` (CPU action) and `@compute(64) fn cs_adamw_step` (GPU compute + Wasm fallback) over flat SoA `OptState`.
- `src/fused_mlp_train.wgsl`, `src/fused_mlp_train_subgroups.wgsl`, & `src/fused_mlp_train_wg256.wgsl`:
  - SRAM-resident micro-MLP (`4 -> 32 -> 32 -> 1`, 1,249 params/model) fusing forward, single-`tanh` `gelu_and_deriv` backward, vectorized `dot(vec4<f16>, vec4<f16>)` with a cached `2 KiB` transposed `W2` tile (`wg_w2t`), exact register-resident `f32` gradient accumulation (zero gradient atomics and zero `wg_g` SRAM; `fused_mlp_train_subgroups.wgsl` uses one workgroup atomic slot counter for subgroup loss reduction only), and in-place AdamW with optional persistent multi-step fusion (`cfg.steps_per_dispatch`).
  - **Regime selection:** `fused_mlp_train_wg256.wgsl` (`WG=256`, `TILE_S=64`, `15,312 B` SRAM, `peak_live_scalars = 53`, 0 atomics) targets low-M latency; `fused_mlp_train.wgsl` (`10,960 B` SRAM, `peak_live_scalars = 58`, 0 atomics) and `fused_mlp_train_subgroups.wgsl` (`10,976 B` SRAM, `enable subgroups;`) target high-concurrency sweeps. `bench.mjs --wg=auto` uses an empirical `numModels <= 40` heuristic (tuned on Apple M4 Max 40-core GPU); pass `--wg=128` or `--wg=256` to select explicitly on other adapters.
  - All three shaders fit strictly within the `16 KiB` Core WebGPU workgroup storage limit with `enable f16;` and pass `hull check --wgsl --json` with **0 diagnostics** (`bench.mjs` also supports an `--no-f16` `f32` fallback when the adapter exposes sufficient workgroup storage).
- `bench.mjs`:
  - Reproducible headless Dawn WebGPU benchmark (`--models=1|40|80|160`, `--steps=2000`, `--wg=auto|128|256`, `--steps-per-dispatch=1|16|2000`, `--no-subgroups`, `--no-f16`) using `createComputeBatchRunner`.

## Test & Benchmark

```bash
HULL_BIN=./zig-out/bin/hull node libs/hull-nn/test.mjs
# Optional Dawn WebGPU tests + benchmark (requires Node `webgpu` or HULL_DAWN_WEBGPU_PATH):
HULL_BIN=./zig-out/bin/hull HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/test.mjs
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs --models=1
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs --models=160
```
