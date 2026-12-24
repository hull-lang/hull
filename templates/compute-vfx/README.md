# hull-compute-vfx

GPU Compute VFX starter built on Hull's single-source CPU ↔ GPU workflow: `gpu hull` + `@compute(64)` kernels + GPU `@tune` (`TUNE_SPACES`) + `@shared fn` curl/vortex math + `// @hull-structs` zero-drift WGSL structs + typed `ENTRY_BINDINGS` bind groups.

## Quickstart

`@hull-lang/vite` auto-fetches a verified `hull` binary during Vite runs; install `hull` on `PATH` for direct CLI checks (`curl -fsSL https://hull-lang.org/install.sh | sh`):

```sh
bun install
bun run dev
bun run build
bun run perf
```

## Controls

- **Vortex / Damping / Palette sliders** — update `prog.tables.Params` zero-copy in linear memory
- **`Space`** — pause or resume simulation
- **`R`** — re-seed all 8,192 particles on the GPU via `@compute(64) fn init_particles`

## Files

- `.config.hull` — workspace layer DAG and `lint.max_file_lines` guardrails
- `AGENTS.md` — coding-agent instructions and verification commands
- `src/field.hull` — `Params[1]`, `gpu hull Particles[8192]`, `@shared fn` curl field, `@compute(64) fn init_particles(...)`, and `@tune(...) @compute(64) fn step_particles(...)` (emitting `TUNE_SPACES`)
- `src/render.wgsl` — `// @hull-structs "./field.hull"` instanced glowing particle quads with linear → sRGB output
- `src/App.tsx` — Solid 2 + `@hull-lang/sdk` (`createGpuContext`, `compileShaders`, `createTableBuffers`, `createShaderBindGroup`, `createRenderBindGroup`, `dispatchChainedCompute`, `createFixedStepLoop`)
- `worker/index.ts` — Optional Cloudflare Worker with `/api/health` and static asset fallback

## Docs & Agent Skills

- Run `hull guide` (or `hull guide list` / `hull guide <topic>`) for version-locked offline compiler docs.
- Install portable agent skills with `npx skills add hull-lang/skills`.
