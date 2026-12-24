# Hull Starter Templates

Production-ready Solid 2 + Vite 8 + Hull starter templates. Every template is checked against `hull fmt --check`, `hull check --budget`, `hull check --wgsl --json` (0 errors, 0 fragment perf warnings), `hull-vite types`, `tsc --noEmit`, and `vite build`.

| Template | Demonstrates | Entry Files |
| :--- | :--- | :--- |
| **`minimal`** *(default)* | Lean `.hull?wasm` SoA simulation + `.hull?canvas` WebGPU wave chart + `createHullStage` + `prog.createFixedLoop` | [`minimal/src/sim.hull`](minimal/src/sim.hull), [`minimal/src/chart.hull`](minimal/src/chart.hull) |
| **`compute-vfx`** | `gpu hull` (0 B Wasm RAM) + multi-kernel `@compute(64)` (`init_particles` + `@tune` `step_particles` emitting `TUNE_SPACES`) + `rand_f32`/`hash_u32` + `@shared fn` curl/vortex math + `// @hull-structs` + typed `ENTRY_BINDINGS` + `dispatchChainedCompute` | [`compute-vfx/src/field.hull`](compute-vfx/src/field.hull), [`compute-vfx/src/render.wgsl`](compute-vfx/src/render.wgsl) |
| **`3d-scene`** | Instanced 3D WebGPU scene (256 beveled cubes), `depth24plus` resize-managed depth buffer, pure `.hull` Wasm perspective orbit camera, hemisphere + key/rim lighting, ACES filmic tone mapping | [`3d-scene/src/scene.hull`](3d-scene/src/scene.hull), [`3d-scene/src/scene.wgsl`](3d-scene/src/scene.wgsl) |

## Scaffold with `hull-vite init`

```sh
npx --package @hull-lang/vite hull-vite init my-app --template=minimal
npx --package @hull-lang/vite hull-vite init my-vfx --template=compute-vfx
npx --package @hull-lang/vite hull-vite init my-scene --template=3d-scene
```

## Clone Directly from GitHub

Using [`giget`](https://github.com/unjs/giget):

```sh
npx giget@latest gh:hull-lang/hull/templates/minimal my-app
npx giget@latest gh:hull-lang/hull/templates/compute-vfx my-vfx
npx giget@latest gh:hull-lang/hull/templates/3d-scene my-scene
```

Or with plain `git` sparse checkout:

```sh
git clone --depth=1 --filter=blob:none --sparse https://github.com/hull-lang/hull.git my-app
cd my-app && git sparse-checkout set templates/compute-vfx
cd templates/compute-vfx
```

## Run, Build & Verify

From inside the cloned or scaffolded template directory:

```sh
bun install
bun run dev
bun run build
bun run perf
```

Every starter template ships `.config.hull` (`lint.max_file_lines` + `layers`) and `AGENTS.md`. Run `hull guide` for version-locked offline docs and install portable skills with `npx skills add hull-lang/skills`.
