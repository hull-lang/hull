# hull-minimal

Minimal Solid 2 + Vite 8 + Hull starter with `.hull?wasm` SoA simulation, `.hull?canvas` WebGPU wave chart, strict generated TypeScript declarations, and optional Cloudflare Workers staging.

## Quickstart

```sh
bun install
bun run dev
bun run build
bun run perf
```

## Files

- `src/sim.hull` — `@budget`-verified Wasm simulation (`SimState`, `Samples`, `step_wave`)
- `src/chart.hull` — `@canvas Canvas` WebGPU/WebGL2/Canvas2D chart (`WaveChart`)
- `src/App.tsx` — Solid 2 host using `createHullStage` + `prog.createFixedLoop`
- `worker/index.ts` — Optional Cloudflare Worker with `/api/health` and static asset fallback
