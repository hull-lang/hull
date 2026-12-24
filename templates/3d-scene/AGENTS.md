# hull-3d-scene — Agent Instructions

Solid 2 + Vite 8 + Hull instanced 3D WebGPU starter with pure `.hull` Wasm camera & kinematics (`src/scene.hull`) and `// @hull-structs` rendering (`src/scene.wgsl`).

## First Steps

1. Install portable Hull agent skills once per environment:
   ```sh
   npx skills add hull-lang/skills
   ```
2. Read the version-locked offline compiler docs before editing `.hull` or `.wgsl` files:
   ```sh
   hull guide
   hull guide list
   hull guide <topic>
   ```

## Modularity & Guardrails

- Keep `.hull` modules focused and modular: split shared tables and enums into `src/core/schema.hull` and import them via `use "./core/schema.hull"`.
- Respect `.config.hull` `layers` (`core` under `src/core`, `app` under `src`) and `lint.max_file_lines` (`500` by default; `W_FILE_TOO_LARGE` warns per module).
- For hot CPU SIMD loops (`hull >= 0.9.1`), opt in with `@tune` (verified via `hull run --tune`, runtime-tuned with `tuneWasmProgram` + `HULL_TUNE_SPACES`). Keep GPU-uploaded tables (`Camera`, `Instances`) in standard SoA — `@layout(aosoa4)` is CPU-only and rejected by `createTableBuffers`.
- Never use `as any`, `as unknown`, `as never`, `!`, or `@ts-ignore` in TypeScript.

## Verification

Run these checks before finishing:

```sh
hull fmt --check src/scene.hull
hull check --budget src/scene.hull
hull check --wgsl --json src/scene.wgsl
bunx hull-vite types --check
bunx tsc --noEmit
```
