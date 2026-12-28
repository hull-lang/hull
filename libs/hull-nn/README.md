# hull-nn

Pure user-space neural primitives and fused WebGPU micro-MLP training references for Hull (zero Zig compiler extensions, zero runtime dependencies).

## Contents

- `src/nn.hull`:
  - `@shared @diff` scalar activations (`nn_gelu`, `nn_sigmoid`, `nn_silu`, `nn_softplus`) and losses (`nn_mse_loss`, `nn_huber_loss`, `nn_rosenbrock`) whose exact reverse-mode gradients (`grad_*` / `grad_vec_*`) are synthesized at compile time for both Wasm and WGSL.
  - `nn_qat_f16`: deterministic IEEE-754 half-precision round-trip (`f32_to_f16` / `f16_to_f32`).
  - `adamw_step` (CPU action) and `@compute(64) fn cs_adamw_step` (GPU compute + Wasm fallback) over flat SoA `OptState`.
- `src/fused_mlp_train.wgsl` & `src/fused_mlp_train_subgroups.wgsl`:
  - Atomic-free, SRAM-resident micro-MLP (`4 -> 32 -> 32 -> 1`, 1,249 params/model) fusing forward, analytical backward, disjoint exact `f32` workgroup gradient reduction (zero fixed-point quantization or pre-scaling underflow), and AdamW into a single `@compute @workgroup_size(128)` dispatch with multi-workgroup scaling (`workgroups: [numModels]` trains independent models in parallel across GPU cores/SMs).
  - Both shaders pass `hull check --wgsl --json` with **0 diagnostics** (`peak_live_scalars <= 52 <= 64`, SRAM `14,560 B` portable / `14,176 B` with `enable subgroups;` `subgroupShuffleXor`+`subgroupAdd`, strictly `<= 16 KiB` WebGPU Core limit).
- `bench.mjs`:
  - Reproducible headless Dawn WebGPU benchmark (`--models=1|40|80`, `--steps=2000`, `--no-subgroups`) using `createComputeBatchRunner`.

## Test & Benchmark

```bash
HULL_BIN=./zig-out/bin/hull node libs/hull-nn/test.mjs
# Optional Dawn WebGPU benchmark (requires Node `webgpu` package or HULL_DAWN_WEBGPU_PATH):
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs --models=1
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-nn/bench.mjs --models=80
```
