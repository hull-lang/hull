# hull-3d-scene

Instanced 3D WebGPU starter with a pure `.hull` Wasm perspective orbit camera, 256 instanced cubes, `depth24plus` depth buffer, hemisphere + key/rim lighting, ACES filmic tone mapping, and zero-drift `// @hull-structs` + `ENTRY_BINDINGS`. Ready to extend with `libs/hull-3d` or `libs/hull-physics`.

## Quickstart

```sh
bun install
bun run dev
bun run build
bun run perf
```

## Controls

- **Pointer drag** — orbit camera around origin
- **Mouse wheel** — zoom in/out
- **`Space`** — pause or resume wave motion
- **`R`** — reset camera to default orbit

## Files

- `.config.hull` — workspace layer DAG and `lint.max_file_lines` guardrails
- `AGENTS.md` — coding-agent instructions and verification commands
- `src/scene.hull` — `Camera[1]`, `Instances[256]`, `@shared fn` wave kinematics, `init_scene()`, `step_scene(dt)`, `set_camera(yaw, pitch, dist, aspect)`
- `src/scene.wgsl` — `// @hull-structs "./scene.hull"` procedural beveled-cube vertex shader + hemisphere/key/rim lighting + ACES tone map + linear → sRGB
- `src/App.tsx` — Solid 2 + `@hull-lang/sdk` (`createGpuContext`, `compileShaders`, `createTableBuffers`, `createRenderBindGroup`, `createFixedStepLoop`) with leak-free `depth24plus` resize management
- `worker/index.ts` — Optional Cloudflare Worker with `/api/health` and static asset fallback

## Docs & Agent Skills

- Run `hull guide` (or `hull guide list` / `hull guide <topic>`) for version-locked offline compiler docs.
- Install portable agent skills with `npx skills add hull-lang/skills`.
