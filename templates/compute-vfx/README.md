# hull-compute-vfx

GPU Compute VFX starter built on Hull's single-source CPU ↔ GPU workflow: `@compute(64)` kernel + `@shared fn` curl/vortex math + `// @hull-structs` zero-drift WGSL structs + typed `ENTRY_BINDINGS` bind groups.

## Quickstart

```sh
bun install
bun run dev
bun run build
bun run perf
```

## Controls

- **Vortex / Damping / Palette sliders** — update `prog.tables.Params` zero-copy in linear memory
- **`Space`** — pause or resume simulation
- **`R`** — re-seed all 8,192 particles from deterministic Wasm `init_particles()`

## Files

- `.config.hull` — workspace layer DAG and `lint.max_file_lines` guardrails
- `AGENTS.md` — coding-agent instructions and verification commands
- `src/field.hull` — `Params[1]`, `Particles[8192]`, `@shared fn` curl field, `init_particles()`, and `@compute(64) fn step_particles(...)`
- `src/render.wgsl` — `// @hull-structs "./field.hull"` instanced glowing particle quads with linear → sRGB output
- `src/App.tsx` — Solid 2 + `@hull-lang/sdk` (`createGpuContext`, `compileShaders`, `createTableBuffers`, `createShaderBindGroup`, `createRenderBindGroup`, `dispatchChainedCompute`, `createFixedStepLoop`)
- `worker/index.ts` — Optional Cloudflare Worker with `/api/health` and static asset fallback

## Docs & Agent Skills

- Run `hull guide` (or `hull guide list` / `hull guide <topic>`) for version-locked offline compiler docs.
- Install portable agent skills with `npx skills add hull-lang/skills`.
