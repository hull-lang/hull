---
name: hull-engine
description: Build deterministic 2D, isometric, 3D, RL, and multiplayer games with @hull-lang/engine (https://github.com/hull-lang/hull-engine), an opt-in game engine layer on top of Hull. Use when building games with core/slab.hull, core/physics.hull, 5-mode CameraRig, GPU frustum culling, drop-in sky/water/particle parts, Wasm SIMD128 micro-NN bots, SnapshotRing rollback, or the inspect.ts glass-box CLI.
---

# `@hull-lang/engine` — Opt-In Game Engine Layer

Authoring guide for **[`@hull-lang/engine`](https://github.com/hull-lang/hull-engine)**, an **opt-in** deterministic Struct-of-Arrays (SoA) game engine layer built on top of **[Hull](https://hull-lang.org)**.

- **When NOT to use this skill:** Standalone shaders, CAD, physics demos, charts, and non-game simulations should use [hull-dev](../hull-dev/SKILL.md) directly without `@hull-lang/engine`.
- **When to opt in:** 2D, isometric, 3D, FPS/TPS, RL-bot, or multiplayer games that want a canonical SoA world slab, 3D spatial physics, a universal 5-mode camera, 3-pass GPU frustum culling, preset sky/water/particle passes, Wasm SIMD128 MLP policies, rollback netcode, and terminal slab inspection—with **zero hand-written `.wgsl` files** and **zero UI framework dependencies**.

---

## 1. Layer DAG & Project Wiring

`@hull-lang/engine` enforces a strict acyclic graph (`core -> parts -> game`) via `.config.hull` `[layers]` and TypeScript project references:

```hull
// .config.hull in your game repo
config {
  strict: true
  packages {
    "@hull-lang/engine": "./node_modules/@hull-lang/engine"
  }
  capacities {
    Transforms: 4096
    Colliders: 4096
    Contacts: 1024
    Input: 16
    CullItems: 4096
    CullVisible: 4096
    VfxParticles: 8192
    SurfaceMaterials: 64
  }
  layers {
    layer my_game {
      dir: "src"
      allow: ["self", "@hull-lang/engine"]
    }
  }
}
```

- **Workspace table sizing (`capacities`):** Scale engine tables up for dense scenes or shrink them down for tight Wasm/GPU budgets in your game's `.config.hull` without forking `@hull-lang/engine` (`Transforms`, `Colliders`, `Contacts`, `Input`, `CullItems`, `CullVisible`, `VfxParticles`, `SurfaceMaterials`; `Contacts` is a `ring` table and must remain a power of 2 or fail closed with `E_CONFIG_CAPACITY`). `@hull-lang/vite` forwards workspace capacities to package-owned `@hull-lang/engine` shaders (`?compute`/`?render`/`?wasm`) automatically via `--capacities-from`.
- **Never leak game logic into `core/` or `parts/`.** Keep genre rules, game HUD overlays, entity tables, and custom shaders inside your game layer.
- **Zero hand-written `.wgsl`:** Author shaders in `.hull` (`@compute`, `@vertex`, `@fragment`, `@shared fn`), import via `.hull?compute` / `.hull?render`, and bind using compiler-emitted `ENTRY_BINDINGS`, `STRUCT_SIZES`, and `GPU_TABLES` column offsets.
- **Imports work directly from `@hull-lang/engine`:**
  - `.hull` sources: `use "@hull-lang/engine/core/slab.hull"`, `use "@hull-lang/engine/core/physics.hull"`, `use "@hull-lang/engine/core/surface.hull"`, `use "@hull-lang/engine/parts/water/buoyancy.hull"`, `use "@hull-lang/engine/parts/nn/rl_slab.hull"`.
  - `.ts` hosts: `@hull-lang/engine/core/render/camera`, `@hull-lang/engine/core/render/cull`, `@hull-lang/engine/parts/atmosphere/sky`, `@hull-lang/engine/parts/water/ocean`, `@hull-lang/engine/parts/particles/pool`, `@hull-lang/engine/parts/particles/render`, `@hull-lang/engine/parts/nn/weights`, `@hull-lang/engine/parts/net/snapshot_ring`.

---

## 2. `core/` Primitives

### Canonical Slab (`core/slab.hull`)
- **Authoritative tables** (hashed by `hull_slab_hash()`):
  - `Clock[1]` (`tick`, `sim_dt`, `real_dt`, `sim_time`, `rng_state`)
  - `Input[32]` (`axis_x/y`, `look_x/y`, `aim_yaw/pitch`, `trigger_l/r`, `buttons`)
  - `Camera[1]` (`mode: 0..4`, `pos_*`, `target_*`, `up_*`, `yaw/pitch/roll`, `fov`, `ortho_height`, `zoom`, `near`, `far`, `shake`, `shake_decay`)
  - `Transforms[2048]` (`pos_*`, `yaw/pitch/roll`, `scale`, `prev_*` for render alpha interpolation, `flags`)
  - `Colliders[2048]` (`pos_*`, `half_*`, `yaw`, `radius`, `layer`, `mask`, `prop_flags`, `owner_idx`)
  - `Contacts[512, ring]` (`a_idx`, `b_idx`, `p{x,y,z}`, `n{x,y,z}`, `penetration`, `kind`)
- **`@ephemeral` rings & scratch** (excluded from determinism hashes): `SoundEvents[64, ring]`, `VfxSpawns[1024, ring]`, `DebugDraws[512, ring]`, `RayHit[1]`.
- Always call `core_reset_slab(seed, dt)` inside your reset action, `core_snapshot_transforms()` before integrating a tick, and `core_clear_frame_events()` at tick start.

### 3D Physics (`core/physics.hull`)
- `prop_flags & u32(1)` marks **SOLID** colliders; `layer` bit `1` = dynamic, bit `2` = static; all pairs enforce symmetric `(layer_i & mask_j) != 0 and (layer_j & mask_i) != 0`.
- `raycast_collider_hit(ox, oy, oz, dx, dy, dz, max_t, mask, ignore_collider)` — swept segment vs rotated OBB with true 3D `nx, ny, nz` top/bottom/side normals in `RayHit[0]`.
- `overlap_sphere(cx, cy, cz, r, mask, ignore_collider)` — 3D sphere overlap; writes nearest collider into `RayHit[0]` with zeroed normals.
- `resolve_solid_collisions() -> i32` — 3D vertical capsule (`half_y`) vs rotated OBB & static sphere (`kind=2`) plus Y-gated sphere/capsule dynamic-dynamic contacts (`kind=1`). Returns total detected contacts (detects `> Contacts.cap` saturation; default `512`).
- `clearance_at(x, y, z, r)` — vertical-gated horizontal clearance to SOLID static obstacles.
- Circular boundaries are opt-in: `emit_circle_bounds_contacts(cx, cz, arena_radius)` (`kind=3`) and `clearance_to_circle(x, z, r, cx, cz, arena_radius)`.

### Surface Materials (`core/surface.hull`)
- `SurfaceMaterials[256]` (scalable/shrinkable via `.config.hull` `capacities`) stores domain-neutral physics and PBR material properties (`friction`, `wall_grip`, `restitution`, `drag`, `yield_ticks`, `color_u32`, `roughness`, `metallic`) plus a game-defined `flags` bitmask so gameplay semantics stay in the game layer.
- Helpers are bounds-checked against `SurfaceMaterials.cap` rather than hardcoded slot limits.

### 5-Mode Universal Camera (`core/render/camera.ts`)
Zero-allocation right-handed Y-up WebGPU `[0, 1]` math supporting 5 `CameraRig` modes:
- `"perspective"` (`mode=0`), `"ortho2d"` (`mode=1`), `"isometric"` (`mode=2`), `"first_person"` (`mode=3`), `"third_person"` (`mode=4`).
- Use `cameraRigFromSlab(prog.tables.Camera, aspect)` -> `computeCameraViewProj(view, proj, viewProj, rig, basis)` -> `mat4InvertInto(invViewProj, viewProj)` -> `screenToWorldRayInto(origin, dir, ndcX, ndcY, invViewProj)`.
- `mat4LookAt` accepts arbitrary `up` vectors with collinear nadir/zenith fallback.

### GPU Frustum Culling, Targets, Debug & Meshes (`core/render/`, `core/mesh/`)
- **`createGpuFrustumCuller`** (`core/render/cull.ts`): Metal-safe 3-pass `dispatchChainedCompute` (`reset -> cull_transforms|cull_items -> clamp`) for up to `CullItems.cap` / `CullVisible.cap` items (default `2048`, overridable via `.config.hull` `capacities`) / `8` batches. Read `culler.batchIndirectOffset(b)` and `culler.batchBase(b)`. **Allocate one culler per view** (`encode()` throws if called twice on the same `GPUCommandEncoder`).
- **`createCoreRenderTargets`** (`core/render/targets.ts`): Transactional `depth24plus` + optional 4× MSAA color targets (`{ sampleableDepth: true }` when sampling depth).
- **`createDebugLinePass`** (`core/render/debug.ts`): Renders `DebugDraws` segments via `debug.hull?render`.
- **`createCorePassTimer` / `installCoreGpuLeakGuard`** (`core/render/graph.ts`) and **`projectAabb` / `exportGbufferFrame`** (`core/render/projection.ts`).
- **`parseGlb`** (`core/mesh/glb.ts`) + **`buildMegaBuf` / `validateMegaBuf`** (`core/mesh/codec.ts`) for validated vertex-pulling geometry.

---

## 3. Opt-In `parts/` Systems

| Part | Entry Points | Presets & Key Contract |
| :--- | :--- | :--- |
| **Atmosphere** | `parts/atmosphere/sky.{ts,hull}` | `createSkyPass({ device, format, preset, overrides })` with `"clear_day" \| "overcast" \| "storm" \| "night" \| "space"`. `rainStrength = 0` disables all rain math. Re-exportable `@shared fn`: `tonemap_output`, `atmos_fog`, `atmos_horizon`, `atmos_reflection`. |
| **Water** | `parts/water/{surface,buoyancy,ocean}.{hull,ts}` | `WaveParams[1]` (`init_wave_preset(0..3)` — zero amplitude floor), `BuoyancyParams[1]` (`init_buoyancy_defaults()`, `sample_buoyancy_4pt`, `step_floating_body` using `WaveParams[0]` directly for CPU/GPU parity), `createOceanPass` (`"calm" \| "swell" \| "storm"`, `readWaveParamsFromSlab`, custom `waves` + `wakes`). Compose game water shaders over `@shared fn ocean_surface_shade`. |
| **Particles** | `parts/particles/{pool,render}.{hull,ts}` | `createGpuParticlePool({ device, killY: null })` (`killY` disabled by default so negative `Y` caves/underwater survive; pass a number to enable kill plane) + `createParticleRenderPass` (defaults to `msaaCount: 4`, auto-sRGB, `"alpha" \| "additive"`). |
| **Micro-NN** | `parts/nn/{mlp_infer,rl_slab,weights}` | `64 -> 64 -> 6` Wasm SIMD128 MLP (`18,200 B` weights): `createWasmMlpRunner(prog, weights).inferVector(obs, off, outVec)`, `encodeWeightsBinary`/`decodeWeightsBinary`, `quantizeWeightsInt8`, `AgentObs[32]`, `Episode[1]`. |
| **Netcode** | `parts/net/{snapshot_ring,timing}.ts` | `SnapshotRing` (`saveFromMemory`, `restoreToMemory`, `pruneBefore`; rejects negative ticks) + `NetTimingController` (RFC 6298 RTT/jitter EWMA, `computeDesiredClientTick`, clock slew). |

---

## 4. Host Runtime, Glass-Box Inspector & Verification

- **Host utilities (`core/host/`):** `SlabRuntime` (`snapshotInto`, `restore`, `fork`, `safeStep` with pre-tick trap rollback, `readCell`/`writeCell`, `diffWith`), `createFixedStepAccumulator({ hz })`, `KeyboardState`/`PointerTracker` (auto-reset on blur/hidden/pointercancel), `createCoreAudioContext`, and `RollingCommandTape`/`saveCapture`.
- **Glass-box terminal CLI (`core/host/inspect.ts`):** Always pass `--reset="action(args)"` or `--snap=<file>` (fails closed otherwise):
  ```sh
  bun core/host/inspect.ts look --module=dist/game/program.js --reset="reset_world(42,0.0166667)" --ticks=10 --json
  bun core/host/inspect.ts fork --module=dist/game/program.js --reset="reset_world(42,0.0166667)" --ticks=30 --set Transforms.0.pos_x=12 --json
  ```
- **Required verification before shipping:**
  1. `hull check --budget <entry.hull>` and `hull check --wgsl --json` on every `.hull` shader.
  2. `hull run <entry.hull> --rollback-check="<reset>:<step>:60:16" --reset-leak-check="<reset>:<step>"`.
  3. `tsc -b --force` (verifies layer project references with zero `as any` / `!` / `@ts-ignore`).
  4. Headless Dawn GPU render test asserting non-black pixels and `0/0/0` leaks under `installCoreGpuLeakGuard`, plus full Tier 1–2 visual/perf checks in [hull-verify-gpu](../hull-verify-gpu/SKILL.md).
