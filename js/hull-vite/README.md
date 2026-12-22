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

- **`.hull?wasm`** — compiles `--target=wasm --format=esm`, strips the duplicate main program inline base64 Wasm while emitting a content-hashed `.wasm` asset (`wasmUrl`), defaults `createProgramStreaming()` to `wasmUrl`, and preserves `SIMD_WASM_BYTES` and `prog.simd` (`HullSimdKernels`) intact.
- **`.hull?canvas`** — compiles `--target=canvas --format=esm`, exports `wgsl`, and defaults `createHullHost()` / `mountHullGpu()` to the compiled shader.
- **`.hull?sim`** — compiles `--target=sim` binary delta / rollback codecs.
- **`.hull?structs`** — exports canonical WGSL storage struct declarations matching `HULL_LAYOUT` plus compiled `@shared fn` pure math functions.
- **`.hull?compute`** — exports the `compute.wgsl` module that `hull` generates from `@compute(N) fn` kernels, with the same `default`, `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, and `STRUCT_SIZES` exports as a `.wgsl` import. Binding names are `_tbl_<Table>`, so pass `{ _tbl_Bodies: bodiesBuffer }` to `createShaderBindGroup`. The import fails if the file has no `@compute fn`. Kernels can access `f32`, `i32`, `u32`, `Handle`, and vector-component columns only.
- **`.wgsl`** — supports `// @hull-structs "./sim.hull"` zero-drift struct injection, runs Hull's 5 ms offline `hull check --wgsl --json` validator (WGSL §15.3 reserved words, §13.3 per-entry-point bindings, Core `<= 8` storage buffers / `<= 4` storage textures / `<= 12` uniforms, `read_write` storage texture formats, `derivative_uniformity`, and `var<uniform>` alignment), and exports `default` (expanded WGSL string), `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, plus `FRAG_COSTS` when the shader declares `@fragment` entry points.
- **`.wgsl?raw`** — runs the same `// @hull-structs` expansion and offline `hull check --wgsl --json` validation, exporting only the expanded WGSL source string as `default`.
- **`@hull-lang/vite/runtime`** — re-exports `@hull-lang/sdk` (`createShaderBindGroup`, `createRenderBindGroup`, `createFixedStepLoop`, `dispatchChainedCompute`, `createGpuPassTimer`, `installGpuLeakGuard`, `createGpuContext`, `createGpuGraph`, `createViewportHost`, and more). Pair `ENTRY_BINDINGS.<entry>` with `createShaderBindGroup` / `createRenderBindGroup` for zero-drift compile-time bind-group construction.
- **Strict TypeScript** — `hull-vite types` (auto-run by `vite dev`/`vite build`) writes strict zero-`any` declarations to `.hull-types/hull-modules.d.ts`, paired with `@webgpu/types` in `hull-vite init`.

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
