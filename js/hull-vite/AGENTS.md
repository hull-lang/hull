# @hull-lang/vite — Agent Instructions

Vite 8 plugin, Solid 2 scaffolder, `hull-vite` CLI, offline WGSL reflection loader, Retina 120 Hz WebGPU perf gate, and Cloudflare prebuilt deployer (`hullCf`).

## Module Map

- `src/index.ts` — Public exports for `@hull-lang/vite`, `./cf`, and `./runtime`.
- `src/plugin.ts` & `src/compiler.ts` — Resolves `.hull?wasm`, `.hull?canvas`, `.hull?sim`, `.hull?structs`, `.hull?compute`, `.hull?render` via `hull build` with content-hashed `.hull-cache/`, stripping main inline Wasm base64 while preserving `SIMD_WASM_BYTES` and `prog.simd`.
- `src/wgsl.ts` — Expands `// @hull-structs "./sim.hull"`, runs `hull check --wgsl --json`, emits `ENTRY_POINTS`, `BINDINGS`, `STRUCT_SIZES`, and `FRAG_COSTS`.
- `src/dts.ts` — `hull-vite types` scanner writing strict zero-`any` `.hull-types/hull-modules.d.ts`.
- `src/runtime.ts` — Re-exports `@hull-lang/sdk` WebGPU and host runtime primitives (`createFixedStepLoop`, `dispatchChainedCompute`, `createGpuPassTimer`, `installGpuLeakGuard`, etc.).
- `src/perf.ts` — `hull-vite perf` headless Chrome CDP gate (`1728x1117` @ `DPR=2`, `8.33 ms` p95, `1.15x` drift, `0` GPU leaks, `0` MSAA `storeOp: "store"` violations, hooking `globalThis.__hullGpuLeakGuard` and `window.__hullPerf`).
- `src/cf.ts` — `hullCf` staging into `.cloudflare/output/v1/workers/default/` and `deployToCloudflare` invoking `cf deploy --prebuilt`.
- `src/init.ts` & `src/cli.ts` — `hull-vite init|types|deploy|perf`.

## Rules

- **Strict dependencies.** Only `@hull-lang/sdk` as a runtime dependency and `vite` as a peer dependency; keep everything else pure Node/Bun stdlib + TypeScript.
- **Strict TypeScript:** Zero `as any`, `as unknown`, `as never`, `!`, or `@ts-ignore`.
- **Cloudflare deploys ONLY via `cf deploy --prebuilt`** (`src/cf.ts`). Never shell out to `wrangler`.
- Rebuild `dist/` (`bun run build`) after any `src/` change because downstream repos import `dist/index.js`, `dist/cf.js`, and `dist/runtime.js`.

## Verification

```sh
bun run typecheck   # tsc --noEmit
bun test            # bun test
bun run build       # bundles dist/index.js, dist/cf.js, dist/runtime.js
bun run prove:gates # 25-case live fault-injection proof suite
```
