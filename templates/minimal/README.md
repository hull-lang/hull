# hull-minimal

Minimal Solid 2 + Vite 8 + Hull starter with `.hull?wasm` SoA simulation, `.hull?canvas` WebGPU wave chart, strict generated TypeScript declarations, and optional Cloudflare Workers staging.

## Quickstart

`@hull-lang/vite` auto-fetches a verified `hull` binary during Vite runs; install `hull` on `PATH` for direct CLI checks (`curl -fsSL https://hull-lang.org/install.sh | sh`):

```sh
bun install
bun run dev
bun run build
bun run perf
```

## Files

- `.config.hull` — workspace layer DAG and `lint.max_file_lines` guardrails
- `AGENTS.md` — coding-agent instructions and verification commands
- `src/sim.hull` — `@budget`-verified Wasm simulation (`SimState`, `Samples`, `step_wave`)
- `src/chart.hull` — `@canvas Canvas` WebGPU/WebGL2/Canvas2D chart (`WaveChart`)
- `src/App.tsx` — Solid 2 host using `createHullStage` + `prog.createFixedLoop`
- `worker/index.ts` — Optional Cloudflare Worker with `/api/health` and static asset fallback

## Docs & Agent Skills

- Run `hull guide` (or `hull guide list` / `hull guide <topic>`) for version-locked offline compiler docs.
- Install portable agent skills with `npx skills add hull-lang/skills`.
