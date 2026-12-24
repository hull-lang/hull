# hull-minimal — Agent Instructions

Solid 2 + Vite 8 + Hull starter with `.hull?wasm` SoA simulation (`src/sim.hull`) and `.hull?canvas` WebGPU chart (`src/chart.hull`).

## First Steps

1. Install portable Hull agent skills once per environment:
   ```sh
   npx skills add hull-lang/skills
   ```
2. Read the version-locked offline compiler docs before editing `.hull` files:
   ```sh
   hull guide
   hull guide list
   hull guide <topic>
   ```

## Modularity & Guardrails

- Keep `.hull` modules focused and modular: split shared tables and enums into `src/core/schema.hull` and import them via `use "./core/schema.hull"`.
- Respect `.config.hull` `layers` (`core` under `src/core`, `app` under `src`) and `lint.max_file_lines` (`500` by default; `W_FILE_TOO_LARGE` warns per module).
- For hot CPU SIMD loops (`hull >= 0.9.1`), opt in with `@tune` (verified via `hull run --tune`, whose budget is set by `.config.hull` `tune { enabled, budget_ms }`; runtime `tuneWasmProgram` + `HULL_TUNE_SPACES` takes its own `budgetMs`) or CPU-only `@layout(aosoa4)` on gather-heavy 4-byte scalar tables.
- Never use `as any`, `as unknown`, `as never`, `!`, or `@ts-ignore` in TypeScript.

## Verification

Run these checks before finishing:

```sh
hull fmt --check src/sim.hull src/chart.hull
hull check --budget src/sim.hull src/chart.hull
bunx hull-vite types --check
bunx tsc --noEmit
```
