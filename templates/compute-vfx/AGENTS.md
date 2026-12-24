# hull-compute-vfx — Agent Instructions

Solid 2 + Vite 8 + Hull GPU compute VFX starter with `gpu hull` + `@tune` `@compute(64)` (`src/field.hull`, emitting `TUNE_SPACES`) and `// @hull-structs` instanced rendering (`src/render.wgsl`).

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
- `step_particles` exports GPU `@tune` metadata (`TUNE_SPACES.step_particles`, `step_particles_vec4`); keep `.config.hull` `tune.enabled` true (default) since `src/App.tsx` reads `TUNE_SPACES.step_particles`. When calling `tuneComputeKernel` from `@hull-lang/sdk`, always bind isolated scratch GPU buffers (never live `Particles`) and destroy them in `finally`.
- Never use `as any`, `as unknown`, `as never`, `!`, or `@ts-ignore` in TypeScript.

## Verification

Run these checks before finishing:

```sh
hull fmt --check src/field.hull
hull check --budget src/field.hull
hull check --wgsl --json src/render.wgsl
bunx hull-vite types --check
bunx tsc --noEmit
```
