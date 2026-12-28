# hull-nn

Pure user-space neural primitives and fused WebGPU micro-MLP training reference for Hull (zero Zig compiler extensions, zero runtime dependencies).

## Contents

- `src/nn.hull`:
  - `@shared @diff` scalar activations (`nn_gelu`, `nn_sigmoid`, `nn_silu`, `nn_softplus`) and losses (`nn_mse_loss`, `nn_huber_loss`, `nn_rosenbrock`) whose exact reverse-mode gradients (`grad_*` / `grad_vec_*`) are synthesized at compile time for both Wasm and WGSL.
  - `nn_qat_f16`: deterministic IEEE-754 half-precision round-trip (`f32_to_f16` / `f16_to_f32`).
  - `adamw_step` (CPU action) and `@compute(64) fn cs_adamw_step` (GPU compute + Wasm fallback) over flat SoA `OptState`.
- `src/fused_mlp_train.wgsl`:
  - Reference `enable f16;` SRAM-resident micro-MLP (`4 -> 32 -> 32 -> 1`, 1,249 params) fusing forward, analytical backward, workgroup reduction, and AdamW into a single `@compute` dispatch (`8,032 B` 16B-aligned workgroup SRAM, verified by `hull check --wgsl`). Pair with `createComputeBatchRunner` from `@hull-lang/sdk` to batch hundreds of steps per GPU submit.
- `bench.mjs`:
  - Reproducible headless Dawn WebGPU benchmark (`2,000` steps × `256` batch) using `createComputeBatchRunner` and `src/fused_mlp_train.wgsl`.

## Test & Benchmark

```bash
HULL_BIN=./zig-out/bin/hull node libs/hull-nn/test.mjs
# Optional Dawn WebGPU benchmark (requires Node `webgpu` package or HULL_DAWN_WEBGPU_PATH):
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs
```
