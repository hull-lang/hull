# hull-ntc

Zero-Python, zero-dependency, 100% pure-`.hull` PBR-to-`HNTC` v1 neural texture compressor CLI and library (zero hand-written `.wgsl`, zero Zig compiler extensions, zero npm runtime dependencies).

Compresses 512×512×8 PBR material stacks (linear albedo RGB, tangent-space normal XY, ambient occlusion, roughness, metallic — `2.0 MiB` raw) into byte-exact `@hull-lang/engine` `HNTC` v1 blobs:

- **INT4 (`52,688 B`, ~39.8× smaller):** `64 B` header + `3,472 B` FP16 MLP (`12 -> 32 (ReLU) -> 32 (ReLU) -> 8 (sigmoid)`) + `49,152 B` packed 4-bit latents (`64×64×8` coarse + `128×128×4` fine).
- **INT8 (`101,840 B`, ~20.6× smaller):** `64 B` header + `3,472 B` FP16 MLP + `98,304 B` 8-bit latents.

## Contents

- `src/ntc_train_math.hull` & `src/ntc_train.hull`:
  - 100% pure `.hull` `v0.14.1` SRAM-resident fused neural texture trainer (`15,760 B <= 16 KiB` Core WebGPU workgroup storage, `enable f16;`, `0` `_pad0`).
  - Trains up to 5 materials in parallel per GPU batch with seamless wrapping bilinear latent grids, unsigned QAT (`q * scale + min_v`), exact analytical GGX relighting gradients via `@shared @diff fn ggx_relight_loss`, and fused AdamW with warmup-cosine LR schedule.
- `src/ntc_eval.hull`:
  - 100% pure `.hull` `v0.14.1` `HNTC` v1 GPU compute decoder (`3,472 B` SRAM, `45 <= 64` peak live scalars, `0` warnings, `0` `_pad0`), matching `@hull-lang/engine` `parts/pbr/ntc.hull` and `parts/pbr/ntc_codec.ts` wire format and decoder math.
- `codec.mjs`:
  - Byte-exact `HNTC` v1 binary encoder/decoder, IEEE-754 `f16` helpers, deterministic CPU reference evaluator, pure-JS PNG encoder/decoder (`node:zlib` only, RGB/RGBA/Grayscale/Indexed, 8/16-bit, all 5 scanline filters), bilinear/area resampler, PBR slab packer, and GLB 2.0 embedded PNG PBR extractor.
- `baker.mjs`:
  - Programmatic API (`bakePbrToHntc`, `bakeBatchToHntc`, `bakeDirectoryToHntc`, `bakeGlbToHntc`, `decodeHntcGpu`) using `@hull-lang/sdk` `createComputeBatchRunner` + `installGpuLeakGuard` (`0` GPU leaks).
  - Auto-detects standard PBR map filenames (AmbientCG, Poly Haven, Substance, Blender) with sensible fallbacks for absent maps.
- `cli.mjs`:
  - Zero-dependency CLI (`bake` and `inspect` subcommands).

## CLI Usage

```bash
# Bake a folder of PBR PNG maps (auto-detects albedo/color, normal, roughness, metallic, ao, orm)
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js \
  node libs/hull-ntc/cli.mjs bake ./textures/brick --out ./brick.hntc --mode int4 --steps 1500 --preview ./brick_preview.png

# Bake all embedded PNG PBR materials from a GLB 2.0 model into an output directory
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js \
  node libs/hull-ntc/cli.mjs bake ./model.glb --out ./materials_hntc --mode int4

# Bake with explicit map overrides
HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js \
  node libs/hull-ntc/cli.mjs bake --albedo ./color.png --normal ./normal.png --orm ./orm.png --out ./mat.hntc --mode int8

# Inspect header metadata and decode an HNTC blob back into albedo.png, normal.png, orm.png
node libs/hull-ntc/cli.mjs inspect ./brick.hntc --decode-dir ./decoded_pngs
```

## Test

```bash
HULL_BIN=./zig-out/bin/hull node libs/hull-ntc/test.mjs
# With Dawn WebGPU (runs full GPU bake, INT4/INT8 PSNR assertions, @hull-lang/engine CPU parity, 0-leak check & CLI E2E):
HULL_BIN=./zig-out/bin/hull HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js node libs/hull-ntc/test.mjs
```
