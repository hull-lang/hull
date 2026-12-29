---
name: hull-engine
description: Build deterministic 2D, 2.5D/HD-2D, isometric, 3D, RL, and multiplayer games with @hull-lang/engine (https://github.com/hull-lang/hull-engine), an opt-in game engine layer on top of Hull. Use when building games with core/slab.hull, core/physics.hull, core/spatial.hull, 5-mode CameraRig, GPU frustum culling, First-Principles PBR + pluggable shader hooks + hull-ntc, dynamic lighting & shadows, GPU-instanced 2D/2.5D sprites, kinematic character controller, spatial WebAudio SFX, SDF 2D HUD, depth-aware post-process, sky/water/particle parts, Wasm SIMD128 micro-NN / online_adapt / ortho_cell, SnapshotRing rollback, or the inspect.ts glass-box CLI.
---

# `@hull-lang/engine` — Opt-In Game Engine Layer

Authoring guide for **[`@hull-lang/engine`](https://github.com/hull-lang/hull-engine)** (`@hull-lang/engine@0.8.0` on **Hull `0.15.0`**: `@hull-lang/sdk@^0.15.0`, `@hull-lang/vite@^0.15.0`), an **opt-in** deterministic Struct-of-Arrays (SoA) game engine layer built on top of **[Hull](https://hull-lang.org)**.

- **When NOT to use this skill:** Standalone shaders, CAD, physics demos, charts, and non-game simulations should use [hull-dev](../hull-dev/SKILL.md) directly without `@hull-lang/engine`.
- **When to opt in:** 2D, 2.5D/HD-2D, isometric, 3D, FPS/TPS, RL-bot, or multiplayer games that want a canonical SoA world slab, 3D spatial physics + $O(1)$ spatial hash, kinematic character controller, universal 5-mode camera, 3-pass GPU frustum culling, First-Principles PBR + `hull-ntc` neural materials + pluggable shader hooks, dynamic lights & directional shadows, GPU-instanced sprites + LDtk tilemaps, spatial WebAudio SFX, SDF 2D HUD, depth-aware post-process, preset sky/water/particle passes, deterministic neural primitives, rollback netcode, and terminal slab inspection—with **zero hand-written `.wgsl` files** and **zero UI framework dependencies**.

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
    BoneMats: 256
  }
  lint {
    max_file_lines: 500
  }
  layers {
    layer content { dir: "src/content", allow: ["@hull-lang/engine", "self"], data_only: true }
    layer sim { dir: "src/sim", allow: ["@hull-lang/engine", "content", "self"] }
    layer render { dir: "src/render", allow: ["@hull-lang/engine", "content", "sim", "self"] }
  }
}
```

- **5-layer game starter (`templates/game/`):** Start new games directly from the repo template (excluded from the npm library tarball) via `npx degit hull-lang/hull-engine/templates/game my-hull-game` — ships the 5-layer layout (`src/content/` `data_only: true`, `src/sim/schema.hull` `< 200` lines + `step.hull`, `src/assets/`, `src/render/*.hull` zero `.wgsl`, `src/host/`) and default-on `lint { max_file_lines: 500 }` (`0` disables).
- **Workspace table sizing (`capacities`):** Scale engine tables up for dense scenes or shrink them down for tight Wasm/GPU budgets in your game's `.config.hull` without forking `@hull-lang/engine` (`Transforms`, `Colliders`, `Contacts`, `Input`, `CullItems`, `CullVisible`, `VfxParticles`, `SurfaceMaterials`, `BoneMats`, `SpatialBuckets`, `SpatialEntries`, `SpatialHits`, `PbrMaterials`, `PbrTexLayers`, `PbrTexels`, `Lights`, `Sprites`, `HudQuads`, `PostColorBuf`, `PostDepthBuf`; `ring` tables such as `Contacts` and `SpatialHits` must remain powers of 2 or fail closed with `E_CONFIG_CAPACITY`). `@hull-lang/vite` forwards workspace capacities to package-owned `@hull-lang/engine` shaders (`?compute`/`?render`/`?wasm`) automatically via `--capacities-from`.
- **Never leak game logic into `core/` or `parts/`.** Keep genre rules, game HUD layout, entity tables, and custom shaders inside your game layer.
- **Zero hand-written `.wgsl`:** Author shaders in `.hull` (`@compute`, `@vertex`, `@fragment`, `@shared fn`, `@gpu_fn`), import via `.hull?compute` / `.hull?render`, and bind using compiler-emitted `ENTRY_BINDINGS`, `STRUCT_SIZES`, and `GPU_TABLES` column offsets.
- **Imports work directly from `@hull-lang/engine`:**
  - `.hull` sources: `core/{slab,physics,spatial,surface,fact_graph}.hull`, `core/mesh/skin.hull`, `core/scene/uniforms.hull`, `parts/character/controller.hull`, `parts/pbr/{surface,brdf,ntc,mesh_pbr}.hull`, `parts/lighting/{lights,shadow}.hull`, `parts/sprites/sprites.hull`, `parts/ui/hud.hull`, `parts/post/post.hull`, `parts/water/{surface,buoyancy,ocean}.hull`, `parts/nn/{rl_slab,mlp_infer,online_adapt,ortho_cell}.hull`.
  - `.ts` hosts: `core/render/{camera,cull,targets,debug,graph,projection}`, `core/mesh/{glb,codec,textures,anim,bone_upload}`, `core/assets/{catalog,turntable,cook,sheet,png}`, `core/level/{json_loader,ldtk,glb_level,hydrate}`, `core/scene/{palette,environment,manager,readability}`, `core/host/{runtime,fixed_step,input_devices,audio_context,capture,fact_graph,bench}`, `parts/pbr/{material_bank,pass,ntc,ntc_codec}`, `parts/lighting/{lights,shadow,lit_pbr}`, `parts/sprites/{sprites,anim}`, `parts/audio/bank`, `parts/ui/{hud,font}`, `parts/post/post`, `parts/atmosphere/sky`, `parts/water/ocean`, `parts/particles/{pool,render}`, `parts/nn/{weights,online_adapt,ortho_cell}`, `parts/net/{snapshot_ring,timing}`.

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

### 3D Physics & Spatial Hash (`core/physics.hull`, `core/spatial.hull`)
- `prop_flags & u32(1)` marks **SOLID** colliders; `layer` bit `1` = dynamic, bit `2` = static; all pairs enforce symmetric `(layer_i & mask_j) != 0 and (layer_j & mask_i) != 0`.
- `raycast_collider_hit(ox, oy, oz, dx, dy, dz, max_t, mask, ignore_collider)` — swept segment vs rotated OBB with true 3D `nx, ny, nz` top/bottom/side normals in `RayHit[0]`.
- `overlap_sphere(cx, cy, cz, r, mask, ignore_collider)` — 3D sphere overlap; writes nearest collider into `RayHit[0]` with zeroed normals.
- `resolve_solid_collisions() -> i32` — 3D vertical capsule (`half_y`) vs rotated OBB & static sphere (`kind=2`) plus Y-gated sphere/capsule dynamic-dynamic contacts (`kind=1`). Returns total detected contacts (detects `> Contacts.cap` saturation; default `512`).
- `clearance_at(x, y, z, r)` — vertical-gated horizontal clearance to SOLID static obstacles.
- Circular boundaries are opt-in: `emit_circle_bounds_contacts(cx, cz, arena_radius)` (`kind=3`) and `clearance_to_circle(x, z, r, cx, cz, arena_radius)`.
- **Uniform Spatial Hash Grid (`core/spatial.hull`):** Rollback-safe $O(1)$ SoA 2D/3D grid (`SpatialGridCfg[1]`, `SpatialBuckets[1024]`, `SpatialEntries[2048]`, `@ephemeral SpatialHits[256, ring]`): `spatial_init(cell_size, is_3d)` (`0` = XZ, `1` = XYZ), `spatial_clear()`, `spatial_insert(entity_id, x, y, z, radius) -> bool`, `spatial_query_radius(qx, qy, qz, radius) -> i32` (deduplicates hash collisions, exact linear fallback on large radii).

### Surface Materials & CSR Fact-Graph (`core/surface.hull`, `core/fact_graph.hull`)
- **`core/surface.hull`:** `SurfaceMaterials[256]` (resizable via `capacities`) stores `friction`, `restitution`, `drag`, `roughness`, `metallic`, `flags` (bit `0` = `SOLID` via `surface_is_solid`), and `color_u32`. Initialize with `core_init_surface_materials()` and write via bounds-checked `core_set_surface_material(...) -> bool`.
- **`core/fact_graph.hull` + `core/host/fact_graph.ts`:** Deterministic zero-forgetting SoA CSR graph (`2048` atoms, `8192` weighted edges) via `createFactGraphHost`: atomic `supersedeAtom`/`setEdges`, $O(1)$ `tombstoneAtom`, `tombstoneDoc`, live-only exact 64-bit symbol lookup (`lookupExact`, `hashSymbol64`), and probability-conserving IDF-weighted multi-hop Personalized PageRank (`runPpr`, 0% stale leakage).

### 5-Mode Universal Camera (`core/render/camera.ts`)
Zero-allocation right-handed Y-up WebGPU `[0, 1]` math supporting 5 `CameraRig` modes:
- `"perspective"` (`mode=0`), `"ortho2d"` (`mode=1`), `"isometric"` (`mode=2`), `"first_person"` (`mode=3`), `"third_person"` (`mode=4`).
- Use `cameraRigFromSlab(prog.tables.Camera, aspect)` -> `computeCameraViewProj(view, proj, viewProj, rig, basis)` -> `mat4InvertInto(invViewProj, viewProj)` -> `screenToWorldRayInto(origin, dir, ndcX, ndcY, invViewProj)`.
- `mat4LookAt` accepts arbitrary `up` vectors with collinear nadir/zenith fallback.

### GPU Frustum Culling, Targets, Debug, glTF 2.0 `.glb`, Assets, Levels & Scene (`core/`)
- **`createGpuFrustumCuller`** (`core/render/cull.ts`): Metal-safe 3-pass `dispatchChainedCompute` (`reset -> cull_transforms|cull_items -> clamp`) for up to `CullItems.cap` / `CullVisible.cap` items (default `2048`) / `8` batches. Read `culler.batchIndirectOffset(b)` and `culler.batchBase(b)`. **Allocate one culler per view** (`encode()` throws if called twice on the same `GPUCommandEncoder`).
- **`createCoreRenderTargets`** (`core/render/targets.ts`, supports optional `{ depthFormat: "depth32float", copyableDepth: true }` for depth-aware post-processing), **`createDebugLinePass`** (`core/render/debug.ts`), **`createCorePassTimer` / `installCoreGpuLeakGuard`** (`core/render/graph.ts`), and **`projectAabb` / `exportGbufferFrame`** (`core/render/projection.ts`).
- **glTF 2.0 `.glb` + `@gpu_fn` GPU Skinning (`core/mesh/`):**
  - Prefer `.glb` authored by standard glTF 2.0 producers over hand-typed TS vertex soup.
  - `parseGlbScene` (`core/mesh/glb.ts`): walks node hierarchies, reads multi-primitive PBR materials, `COLOR_0`, `TANGENT`, `TEXCOORD_1`, `KHR_mesh_quantization`, embedded Albedo/Normal/Packed ORM (`R=AO, G=Roughness, B=Metallic`) PNGs (`decodeGlbImageToRgba`, `uploadGlbTexture` in `core/mesh/textures.ts`), `UCX_*`/`col_*` collision hulls, `*_LOD*` submeshes, deterministic named node `partId` (`normals.w`), scene markers, and `JOINTS_0`/`WEIGHTS_0`/`skins`/`animations`.
  - `buildMegaBuf` / `validateMegaBuf` / `packRgba8Safe` (`core/mesh/codec.ts`): 16-byte-aligned `hull-megabuf-v1` with optional `tangents`, `joints`, and `weights` sections. Always pack vertex colors in `uvsColors.z` via `packRgba8Safe(r, g, b, a)` (never raw `alpha=255` + `blue>=128`, which produces IEEE-754 float32 NaN bits; `buildMegaBuf` and `cookAssets` fail closed on NaN colors).
  - `core/mesh/skin.hull` + `core/mesh/anim.ts` + `core/mesh/bone_upload.ts`: `gpu hull BoneMats[256]` + `@gpu_fn` `skin_pos` / `skin_normal` / `skin_dir` + zero-alloc `evaluateClipPose` (`STEP`/`LINEAR`/`CUBICSPLINE`), `crossFadePoses`, `computeSkinMatricesInto`, and `createBoneMatrixUpload`.
- **`AssetCatalog`, Turntable QA & Cooker (`core/assets/`):**
  - `defineAsset` / `createAssetCatalog` (`catalog.ts`), `renderAssetSheet` (`turntable.ts` — 4-view auto-framed static turntable over pure `.hull?render` studio shader OR custom `.hull?render` multi-pose sheets + pure-TS PNG contact sheets with `0/0/0` leaks), and fail-closed `cookAssets` / `emitAssetsJs` / `emitAssetsDts` (`cook.ts`). Always inspect asset silhouettes/poses on the turntable before placing them into a level.
- **Data-Driven Levels & Lean Scene Primitives (`core/level/`, `core/scene/`):**
  - `parseLevelJson`, `parseLdtkLevel`, `extractLevelFromGlbNodes` (`col_solid_*`/`UCX_*`/`spawn_*`/`hazard_*`/`trigger_*`/`light_*`), and atomic `hydrateLevelToSlab` (`core/level/`).
  - Canonical 256B std140 `SceneUniforms` (`core/scene/uniforms.hull`, `writeSceneUniforms`), opt-in `SCENE_PALETTES` + `createSceneLightingRig` (unconstrained overrides, zero rigid art-direction clamps), transactional `SceneManager`, and advisory `measureFrameReadability` (`core/scene/`).

---

## 3. Opt-In `parts/` Systems

| Part | Entry Points | Presets & Key Contract |
| :--- | :--- | :--- |
| **PBR & `hull-ntc`** | `parts/pbr/{surface,brdf,ntc,ntc_codec,material_bank,pass,mesh_pbr}` | Pure-`.hull` Cook-Torrance GGX BRDF (`pbr_direct_ggx`, `pbr_env_hemisphere`, `pbr_apply_normal_map`, `pbr_aces_tonemap`, `pbr_bayer4x4`, `shade_pbr`). `createPbrMaterialBank` ingests `parseGlbScene` materials/PNGs, flat materials, RGBA layers, and 51 KB INT4 / 99 KB INT8 `hull-ntc` neural blobs decoded on load via `@workgroup hull` + `f16` `decode_ntc_material`. `createPbrMeshPass` renders vertex-pulled `MegaBuf` + `Transforms` (+ optional `CullVisible` indirect & `BoneMats` skinning) and accepts an optional `shader: CustomPbrShaderHook` + `userParam` so games can author custom stylized shading (toon/PS1/pixel-2.5D) in user-space `.hull?render` shaders. |
| **Lighting & Shadows** | `parts/lighting/{lights,shadow,shadow_math,lit_pbr}` | `gpu hull Lights[64]` point & spot lights (`createLightBank`, `pbr_eval_lights`). Single-pass texel-snapped `depth32float` directional shadow map (`createShadowPass`, `computeTexelSnappedLightViewProj`, optional `vs_shadow_skinned`, `@gpu_fn shadow_pcf_3x3`). Drop-in `createLitPbrMeshPass` composes `PbrMaterialBank` + `ShadowPass` + `LightBank` and exposes the same `shader: CustomPbrShaderHook` + `userParam` extension point. |
| **2D/2.5D Sprites** | `parts/sprites/{sprites,anim}` | Single-draw instanced `gpu hull Sprites[4096]` (`createSpritePass`) with `"2d"`, `"billboard"`, and `"upright"` (2.5D Y-aligned) modes, packed atlas layers (`addAtlasLayer`), and optional normal-map relighting wired to `SceneUniforms` + `Lights[64]`. Deterministic `stepSpriteAnim` / `getSpriteUvRect`, `sortSpritesByDepth`, and direct LDtk chunk builder `buildTilemapSprites`. |
| **Character Controller** | `parts/character/controller.hull` | Rollback-safe 3D/2.5D/2D kinematic controller (`CharParams[1]`, `CharState[32]`, `@ephemeral CharPushOut[1]`): `init_char_params_defaults()`, `reset_char_states()`, `init_char_state(idx, x, y, z)`, `step_character_controller(idx, move_x, move_z, jump_pressed, dt)` — move-and-slide vs SOLID `Colliders`, ground detection, coyote time, jump buffer, slope limit, curb step-up, optional 2D Z-lock. |
| **Spatial Audio SFX** | `parts/audio/bank.ts` | `createSpatialAudioBank` auto-drains `SoundEvents[64]` with `registerBuffer`/`decodeAndRegister` + 7 built-in procedural synths (`impact`, `footstep`, `pickup`, `ui_click`, `explosion`, `laser`, `whoosh`), polyphony cap with oldest-voice stealing, 3D inverse-distance rolloff, stereo pan, deterministic pitch jitter, and headless-safe `AudioContextLike`. |
| **SDF 2D HUD** | `parts/ui/{hud,font}` | Single-draw `createHudPass` (`gpu hull HudQuads[2048]` + built-in 8×8 ASCII bitmap font `HudFontGlyphs`) for rounded rects, borders, progress bars, circles/reticles, and crisp text in both browsers and headless Dawn VQA (`0/0/0` leaks). |
| **Post-Process** | `parts/post/post.{hull,ts}` | `createPostPass` consumes offscreen color (`COPY_SRC`) + optional `depth32float` (`createCoreRenderTargets(..., { depthFormat: "depth32float", copyableDepth: true })`) for Sobel depth/luma ink outlines, threshold bloom, pixel-grid quantization, vignette, and hit-flash / shake driven by `Camera.shake` (default `PostColorBuf`/`PostDepthBuf` `2,097,152` px = 1080p; call `clampPostResolution(w, h)` on Retina/4K displays or resize via `capacities`). |
| **Atmosphere** | `parts/atmosphere/sky.{ts,hull}` | `createSkyPass({ device, format, preset, overrides })` with `"clear_day" \| "overcast" \| "storm" \| "night" \| "space"`. `rainStrength = 0` disables all rain math. Re-exportable `@shared fn`: `tonemap_output`, `atmos_fog`, `atmos_horizon`, `atmos_reflection`. |
| **Water** | `parts/water/{surface,buoyancy,ocean}.{hull,ts}` | `WaveParams[1]` (`init_wave_preset(0..3)` — zero amplitude floor), `BuoyancyParams[1]` (`init_buoyancy_defaults()`, `sample_buoyancy_4pt`, `step_floating_body` using `WaveParams[0]` directly for CPU/GPU parity), `createOceanPass` (`"calm" \| "swell" \| "storm"`, `readWaveParamsFromSlab`, custom `waves` + `wakes`). Compose custom water shaders over `@shared fn ocean_surface_shade`. |
| **Particles** | `parts/particles/{pool,pool_tune,render}.{hull,ts}` | `pool.hull` annotates `step_particles` with `@tune(workgroup: [32, 64, 128, 256], items: [1, 2, 4], vec: [1, 4])`. Use `createGpuParticlePool({ device, killY: null })` for sync defaults (`killY` disabled by default so negative `Y` survives), or `await createTunedGpuParticlePool({ device, killY: null, tune? })` for isolated scratch-buffer autotuning (`0/0/0` leaks). Pair with `createParticleRenderPass` (defaults to `msaaCount: 4`, auto-sRGB, `"alpha" \| "additive"`). |
| **Neural Primitives** | `parts/nn/{mlp_infer,rl_slab,weights,online_adapt,ortho_cell}` | `64 -> 64 -> 6` Wasm SIMD128 MLP (`18,200 B` weights): `createWasmMlpRunner`, `AgentObs[32]`, `Episode[1]`. Damped logit-space Kaczmarz online adaptation (`createOnlineAdaptRunner`, up to `16 -> 4`). Reduction-free `DyT` + $O(k)$ rank-1 Householder orthogonal cell (`createOrthoCellRunner`, `k <= 16`). |
| **Netcode** | `parts/net/{snapshot_ring,timing}.ts` | `SnapshotRing` (`saveFromMemory`, `restoreToMemory`, `pruneBefore`; rejects negative ticks) + `NetTimingController` (RFC 6298 RTT/jitter EWMA, `computeDesiredClientTick`, clock slew). |

---

## 4. Host Runtime, Glass-Box Inspector & Verification

- **Host utilities (`core/host/`):** `SlabRuntime` (`snapshotInto`, `restore`, `fork`/`forkAsync` preserving `@tune` configs, `safeStep` with pre-tick trap rollback, `autotune(probeInvoke, opts?)` delegating to `@hull-lang/sdk` `tuneWasmProgram` with full-slab snapshot/restore and mid-tune disposal safety, `readCell`/`writeCell`, `diffWith`), `createFixedStepAccumulator({ hz })`, `KeyboardState`/`PointerTracker` (auto-reset on blur/hidden/pointercancel), `createCoreAudioContext`, `RollingCommandTape`/`saveCapture`, and headless benchmarking/parity helpers (`core/host/bench.ts`: `measureParity`, `runInterleavedAB`, `parseWgslCostReport`).
- **Glass-box terminal CLI (`core/host/inspect.ts`):** Always pass `--reset="action(args)"` or `--snap=<file>` (fails closed otherwise):
  ```sh
  bun core/host/inspect.ts look --module=dist/game/program.js --reset="reset_world(42,0.0166667)" --ticks=10 --json
  bun core/host/inspect.ts fork --module=dist/game/program.js --reset="reset_world(42,0.0166667)" --ticks=30 --set Transforms.0.pos_x=12 --json
  ```
- **Required verification before shipping:**
  1. `hull check --budget <entry.hull>` and `hull check --wgsl --json` on every `.hull` shader.
  2. `hull run <entry.hull> --rollback-check="<reset>:<step>:60:16" --reset-leak-check="<reset>:<step>"`.
  3. `tsc -b --force` (verifies layer project references with zero `as any` / `!` / `@ts-ignore`).
  4. Headless Dawn GPU render test (`HULL_REQUIRE_DAWN=1`) asserting non-black pixels and `0/0/0` leaks under `installCoreGpuLeakGuard`, plus full Tier 1–2 visual/perf checks in [hull-verify-gpu](../hull-verify-gpu/SKILL.md).
