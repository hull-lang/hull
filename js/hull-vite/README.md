![@hull-lang/vite](https://raw.githubusercontent.com/hull-lang/hull/main/js/hull-vite/docs/assets/banner.png)

# `@hull-lang/vite`

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Plugin hooks, CLI flags, and APIs will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

Vite 8 plugin, Solid 2 scaffolder, 5 ms WGSL validator/reflection emitter, Retina 120 Hz WebGPU perf gate, and Cloudflare prebuilt deployer for Hull.

## Quickstart

```bash
curl -fsSL https://hull-lang.org/install.sh | sh                                   # Optional: @hull-lang/vite also auto-fetches a SHA-256-verified `hull` binary
npx --package @hull-lang/vite hull-vite init my-hull-app --template=minimal        # Templates: minimal | compute-vfx | 3d-scene
cd my-hull-app && bun install && bun run dev
bun run deploy
```

See [`templates/README.md`](../../templates/README.md) for all three starters (`minimal`, `compute-vfx`, `3d-scene`) and direct GitHub clone instructions.

When `hull` is not found via `HULL_BIN`, workspace `zig-out/bin/hull`, or `PATH`, `@hull-lang/vite` automatically downloads and SHA-256-verifies the matching release binary into `~/.cache/hull/bin/<version>/hull` (disable with `HULL_NO_DOWNLOAD=1`).

Install Hull agent skills:

```bash
npx skills add hull-lang/skills
```

## Direct `.hull` & `.wgsl` Imports in Solid 2 + Vite 8

```tsx
import { createHullStage } from "@hull-lang/sdk/solid";
import { createHullHost } from "./chart.hull?canvas";
import { createProgramStreaming, HULL_LAYOUT } from "./sim.hull?wasm";
import shaderCode, { ENTRY_POINTS, BINDINGS, ENTRY_BINDINGS, STRUCT_SIZES } from "./shaders/ocean.wgsl";
import {
  createFixedStepLoop,
  createRenderBindGroup,
  createShaderBindGroup,
  dispatchChainedCompute,
} from "@hull-lang/vite/runtime";
```

- **`.hull?wasm`** — compiles `--target=wasm --format=esm`, strips the duplicate main program inline base64 Wasm while emitting a content-hashed `.wasm` asset (`wasmUrl`), and defaults `createProgramStreaming()` to `wasmUrl`. In `vite build`, automatic Wasm tree-shaking (`shakeWasm`, default `true`; always off in `vite dev`) prunes unreachable exports via `hull build --target=wasm --keep=...`, re-emits the shaken `.wasm` under its own content-hashed filename, and strips the embedded `SIMD_WASM_BYTES` payload when neither `prog.simd` nor `SIMD_WASM_BYTES` is referenced — failing open whenever dynamic access, escape, `wasmUrl`/`WASM_BYTES`/`WASM_MODULE` imports, or public library exports are present. Configure explicitly with `shakeWasm: false` or `shakeWasm: { keep, stripSimd, stripColumns }` (note: `stripColumns: true` omits `HULL_LAYOUT.tables[T].columns`, which causes `@hull-lang/sdk`'s `activeRows` partial uploads to fall back to full-table uploads).
- **`.hull?canvas`** — compiles `--target=canvas --format=esm`, exports `wgsl`, and defaults `createHullHost()` / `mountHullGpu()` to the compiled shader.
- **`.hull?sim`** — compiles `--target=sim` binary delta / rollback codecs.
- **`.hull?structs`** — exports canonical WGSL storage struct declarations matching `HULL_LAYOUT` plus compiled `@shared fn` pure math functions.
- **`.hull?compute`** — exports the `compute.wgsl` module that `hull` generates from `@compute(N) fn` kernels, with `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, and deeply frozen `GPU_TABLES` (including exact per-column `columns.<col>.{ relOffset, bytes, elemSize, len }`). Binding names are `_tbl_<Table>`, so pass `{ _tbl_Bodies: bodiesBuffer }` to `createShaderBindGroup`.
- **`.hull?render`** — exports the `render.wgsl` module generated from `@vertex fn` / `@fragment fn` declarations (with `uniform hull` and `@varying struct`), exporting `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES` (with per-column `relOffset`), and `FRAG_COSTS`.
- **`.wgsl`** — supports `// @hull-structs "./sim.hull"` and configured `.config.hull` package paths (`// @hull-structs "pkg/sim.hull"`), runs Hull's 5 ms offline `hull check --wgsl --json` validator (including `.config.hull` `[layers]` checks), and exports `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES`, plus `FRAG_COSTS` when the shader declares `@fragment` entry points.
- **`.wgsl?raw`** — runs the same `// @hull-structs` expansion and offline `hull check --wgsl --json` validation, exporting only the expanded WGSL source string as `default`.
- **Auto `.hull` package handling** — `hull()` discovers direct and transitive `.hull`-bearing dependencies (`.config.hull`, `.hull` exports, or root/`src/` `.hull` files) and adds them to `optimizeDeps.exclude` and SSR/environment `noExternal` (disable via `hull({ autoExcludeHullPackages: false })`), and resolves bare package `.hull?*` imports in both Vite and `hull-vite types`.
- **`@hull-lang/vite/runtime`** — re-exports `@hull-lang/sdk` (`createShaderBindGroup`, `createRenderBindGroup`, `createFixedStepLoop`, `dispatchChainedCompute`, `dispatchCoalescedCompute`, `createIndirectDrawBuffer`, `drawIndexedIndirectBatch`, `createGpuPassTimer`, `installGpuLeakGuard`, `migrateHullSlab`, `createStatefulHmrBridge`, `createGpuContext`, `createGpuGraph`, `createViewportHost`, and more).
- **Strict TypeScript & Dev Smoke** — `hull-vite types [--src-dir=...] [--out=...] [--check]` writes/verifies strict zero-`any` declarations in `.hull-types/hull-modules.d.ts`; `hull-vite smoke [--json]` boots Vite on an ephemeral port and verifies HTTP 200 across `/` and entry modules.

## Cloudflare Prebuilt Staging (`hullCf`)

```ts
import { hull, hullCf } from "@hull-lang/vite";
import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [solid(), hull(), hullCf({ name: "my-hull-app", worker: "worker/index.ts" })],
});
```

## Headless GPU Capture & Video (`hull-vite capture` / `record`)

Capture deterministic PNG stills, temporal contact sheets wired directly into `hull vqa`, and 60 fps MP4 exports via headless WebGPU (Dawn/Metal/Vulkan — zero Chrome, zero window focus hijack):

```bash
bun add -d webgpu                                                                  # Optional Dawn headless WebGPU provider
hull-vite capture src/shader.wgsl --frames=6 --step-every=15 --vqa --json          # Temporal keyframes + hull vqa contact sheet + leak check
hull-vite record scene/stage.mjs --width=1920 --height=1080 --duration=5 --out=demo.mp4
```

## Retina 120 Hz WebGPU Perf Gate (`hull-vite perf`)

```bash
hull-vite perf dist/public
hull-vite perf dist/public --path /docs --min-drift-ms 0
```

Runs headless Chrome CDP at `1728x1117` @ `2x` DPR (`3456x2234` physical pixels), hooking `globalThis.__hullGpuLeakGuard` and `window.__hullPerf`, failing closed on `p95 > 8.33 ms`, soak drift `> 1.15x` with a p50 increase of at least `0.5 ms`, GPU texture/buffer leaks, bindGroup churn, MSAA `storeOp: "store"` violations, or console/page/WebGPU errors.

Use `--min-drift-ms 0` to enforce the ratio even for sub-millisecond changes. The JSON report records the applied minimum in `config.minDriftDeltaMs`.

Use `--path` to load a same-origin route directly, including query strings and hashes. Local directories serve `index.html` for extensionless SPA paths. The route loads before `--setup-js` and warmup.

## Publishing

Publish from the monorepo with `bun publish` (not `npm publish`) so `@hull-lang/sdk: "workspace:*"` is rewritten to a concrete semver range before upload (`prepack` runs `bun run build` automatically).

## Ecosystem

Part of **[Hull](https://hull-lang.org)** ([docs](https://hull-lang.org/docs) · `npx skills add hull-lang/skills`). Lives in the [`hull-lang/hull`](https://github.com/hull-lang/hull) monorepo alongside `@hull-lang/sdk`, the `hull` compiler, and pure `.hull` libraries (`hull-3d`, `hull-physics`, `hull-charts`), complemented by [`hull-lang/skills`](https://github.com/hull-lang/skills) and [`hull-lang/hull-site`](https://github.com/hull-lang/hull-site).

## License

MIT — see [LICENSE](LICENSE).
