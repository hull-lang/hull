---
name: hull-verify-gpu
description: Fail-closed 3-tier verification, visual QA, Retina 120 Hz benchmarking, GPU resource leak detection, and anti-pattern triage for Hull (https://hull-lang.org), WebGPU, and Wasm simulation apps. Use before shipping or when debugging visual glitches, shader errors, slow frames, or GPU leaks.
---

# Hull WebGPU & Simulation Verification

Fail-closed 3-tier verification protocol for **[Hull](https://hull-lang.org)** WebGPU and Wasm simulation apps — works for pure WGSL/WebGPU apps (`@hull-lang/sdk` + `@hull-lang/vite`) and full `.hull` SoA engines alike. Run tiers strictly in order (`Tier 0 -> Tier 1 -> Tier 2`): never spend browser cycles on code that fails `<5 ms` static checks, and never ship visual changes without inspecting the rendered contact sheet.

Install portable skills into any agent environment:

```sh
npx skills add hull-lang/skills
hull guide verify   # Offline, version-exact verification & determinism reference from the installed CLI
```

---

## Tier 0 — `<5 ms` Static Verification (Fail-Fast)

Run before launching any browser or build deploy:

```sh
# 1. Hull syntax, memory budgets, architectural [layers], lint.max_file_lines (W_FILE_TOO_LARGE), dimensional units, prover & layout checks (when using .hull)
hull fmt --check src/*.hull
hull check --budget src/<entry>.hull
# On .hull sources, mismatches attribute the exact Table.column[row] (diff_table/diff_column/diff_row in --json)
hull run src/<entry>.hull --rollback-check="reset:step(0.016):120:16" --reset-leak-check="reset:step(0.016)"
# When using CPU @tune, sweep configs against an independent untuned compile and assert exercised: true + full_coverage: true for every entry in tuned_functions (add calls or raise tune.budget_ms if incomplete; E_TUNE_UNEXERCISED fires only when no @tune function runs; E_TUNE_NONDETERMINISTIC fires on divergence)
hull run src/<entry>.hull --call="reset(42)" --call="step(0.016)*16" --tune --json

# 2. Offline <5 ms WGSL validator + static fragment-cost analyzer + tune_spaces reflection
hull check --wgsl --json src/shaders

# 3. Generated module declarations + strict TypeScript (with @webgpu/types) + Vite dev boot smoke check
hull-vite types --check && tsc --noEmit
hull-vite smoke --json
```

*(If using the opt-in `@hull-lang/engine` game layer, also verify game slabs via `core/host/inspect.ts` `look`/`fork`/`diff` and `tsc -b --force`; see [hull-engine](../hull-engine/SKILL.md).)*

### What `hull check --wgsl --json` Enforces

- **Hard errors (`ok: false`, exit 1):**
  - `E_WGSL_RESERVED_WORD` / `E_WGSL_RESERVED_COLUMN` — WGSL §15.2/§15.3 reserved identifiers or table columns referenced by GPU shaders (e.g., `active`, `filter`, `meta`, `mod`, `pass`, `range`, `ref`, `self`, `type`, `use`).
  - `E_WGSL_DUPLICATE_BINDING` — WGSL §13.3 per-entry-point `@group(g) @binding(b)` conflicts.
  - `E_WGSL_DUPLICATE_DECLARATION` — two declarations of one name in the same function scope.
  - `E_WGSL_STORAGE_BUFFER_LIMIT` (`<= 8` per stage), `E_WGSL_STORAGE_TEXTURE_LIMIT` (`<= 4`), `E_WGSL_UNIFORM_BUFFER_LIMIT` (`<= 12`).
  - `E_WGSL_UNSUPPORTED_STORAGE_TEXTURE_ACCESS` — Core WebGPU allows `read_write` ONLY on `r32uint`, `r32sint`, `r32float`.
  - `E_WGSL_DERIVATIVE_UNIFORMITY` — `dpdx*`, `dpdy*`, `fwidth*`, `textureSample`, `textureSampleCompare`, `textureSampleBias` inside non-uniform control flow.
  - `E_WGSL_UNIFORM_ARRAY_STRIDE`, `E_WGSL_UNIFORM_RUNTIME_ARRAY`, `E_WGSL_UNIFORM_STRUCT_ALIGN`, `E_WGSL_STORAGE_RUNTIME_ARRAY_POSITION`, `E_WGSL_INVALID_ALIGN_ATTR`, `E_WGSL_MISSING_WORKGROUP_SIZE`, `E_WGSL_UNBALANCED_DELIMITER`, `E_WGSL_INVALID_TUNE_META` (strict `// @hull-tune-meta` validation + top-level `tune_spaces` reflection for `@hull-lang/vite` `TUNE_SPACES`).
  - `E_WGSL_MISSING_ENABLE_F16` / `E_WGSL_MISSING_ENABLE_SUBGROUPS` (`hull >= 0.13.0`) — using `f16` / `vec*h` / `mat*h` or `subgroup*` builtins without top-level `enable f16;` / `enable subgroups;` (reflected via `enable_f16`, `enable_subgroups`, and `workgroup_bytes` in `--json`).
- **Static fragment-cost, SRAM-budget & compute-deadlock warnings (inspect `frag_costs` / `workgroup_bytes` / diagnostics in JSON & fix hot shaders):**
  - `W_WGSL_WORKGROUP_STORAGE_LIMIT` (`hull >= 0.13.0`) — total `var<workgroup>` static SRAM exceeds WebGPU Core `16,384 B` (`16 KiB`); pack weights as `f16` (`enable f16;`) or tile workgroup arrays.
  - `W_WGSL_FRAG_TAP_BUDGET` — `> 16` unconditional texture taps or `> 28` total static taps per `@fragment`.
  - `W_WGSL_FRAG_LOOP_MAT_MUL` — `mat3`/`mat4` multiplication inside a `@fragment` loop (hoist linear step outside loop).
  - `W_WGSL_FRAG_LOOP_SAMPLE` — implicit-derivative sample inside a `@fragment` loop (blocks early-out; switch to `textureSampleLevel`/`textureSampleGrad`) or `> 4` unconditional loop taps.
  - `W_WGSL_SPIN_WAIT` — unbounded `while`/`loop`/`for` atomic spin-wait reachable from a `@compute` entry point (deadlocks GPUs without inter-workgroup forward-progress guarantees such as Apple Silicon or mobile TBDR; split across dispatches via `dispatchCoalescedCompute` / `dispatchResidentLoop` or bound the loop).

---

## Tier 1 — Pixel, Artifact & Visual Oracles (`hull vqa`)

Capture deterministic rendered PNG frames and verify them with `hull vqa`:

```sh
hull vqa --json \
  --expect-motion \
  --min-ssim=0.85 \
  --max-frozen-ssim=0.999 \
  --max-flicker=1.0 \
  --max-aliasing=2.0 \
  --max-seam-step=6.0 \
  --max-tiling=0.85 \
  --min-region-variance=0,100,320,80:4.0 \
  --soa=soa-rects.json \
  --contact-sheet=out/contact-sheet.png \
  --heatmap=out/diff-heatmap.png \
  out/frame0.png out/frame1.png out/frame2.png
```

### Oracles Checked by `hull vqa`

1. **Framebuffer health:** NaN/Inf, all-black, or flat-color stalls.
2. **Wang SSIM (`--min-ssim`, `--expect-motion`, `--max-frozen-ssim`):** Catches frozen renders (`ssim > max-frozen-ssim` when motion is expected) and severe corruption.
3. **Temporal flicker (`--max-flicker`):** Detects tile-level luminance oscillation and sudden pops across consecutive frames.
4. **Spatial aliasing (`--max-aliasing`):** Detects high-frequency checkerboard/stair-step shimmer (`Laplacian-4` + alternating sign runs).
5. **Region variance (`--min-region-variance=x,y,w,h:min_var`):** Verifies key screen regions (sky, water, hero mesh, HUD) contain expected detail.
6. **Seam step (`--max-seam-step`):** Detects hard cascade/tile boundary discontinuities.
7. **Tiling periodicity (`--max-tiling`):** Detects repeating texture/wave autocorrelation artifacts (`lag 16..256`).
8. **SoA-to-pixel projection (`--soa=rects.json`):** Confirms entities in Wasm SoA tables rendered non-background pixels inside their projected screen rects.
9. **Compact contact sheet (`--contact-sheet`, `--sheet-max-width`) & diff heatmap (`--heatmap`):** Packs multi-view frames + dirty crops into one inspectable PNG.

### Sparse frames (`--keyframes`)

The SSIM spike and sudden-pop oracles assume that frames are neighbours in time. Pass `--keyframes` when they are not (for example, one frame each second). It turns off the default `--min-ssim` limit and the sudden-pop failure, and it puts each frame in the contact sheet in full. Health, frozen-frame, aliasing and all explicit `--min-ssim` / `--max-*` limits still apply. `hull-vite capture` passes it when `--step-every` is more than 1. A keyframe PASS is not proof of smooth motion: check adjacent frames (`--step-every=1`) for that.

### Mandatory Visual Inspection Gate

**Numeric PASS alone is never sufficient.** Before shipping any rendering change:
- Inspect the generated contact sheet PNG (and diff heatmap when applicable) directly as an image.
- Confirm geometry continuity, lighting/exposure, horizon seam, silhouettes, HUD legibility, and zero banding, shimmer, or detached geometry.

---

## Tier 2 — Retina 120 Hz Performance & Resource Leak Soak (`hull-vite perf`)

Run against the built app (`dist/public`) or a live URL:

```sh
hull-vite perf dist/public
# Custom scenario setup or longer soak:
hull-vite perf dist/public --warmup-sec 2 --soak-sec 6 --budget-ms 8.33 \
  --setup-js "window.__app?.setStressMode(true)" --json
```

### Default Fail-Closed Gate Contract (Exit 1 on Any Breach)

Runs headless Chrome with `--disable-gpu-vsync --disable-frame-rate-limit --run-all-compositor-stages-before-draw` and 2-frame swapchain backpressure at **`1728×1117` @ `DPR=2` (`3456×2234` physical pixels)**:

| Metric | Fail-Closed Gate | Catches |
| :--- | :--- | :--- |
| `timing.p95Ms` | `<= 8.33 ms` (120 Hz) | Fragment overdraw, excessive taps, heavy MSAA resolve |
| `timing.driftRatio` (`lateP50 / earlyP50`) | `<= 1.15×` (with `>= 0.5 ms` delta floor) | Progressive memory/queue/GC FPS leaks over soak |
| `gpu.liveTexturesDelta` | `=== 0` | Per-frame or resize texture leaks |
| `gpu.liveBuffersDelta` | `=== 0` | Per-frame staging/uniform buffer leaks |
| `gpu.bindGroupsPerFrame` | `<= 2` | Per-frame `createBindGroup` churn |
| `gpu.msaaStoreViolations` | `=== 0` | MSAA `resolveTarget` pass using `storeOp: "store"` |
| `consoleErrors` / `pageErrors` / `webgpuErrors` | `=== 0` | Runtime JS exceptions, WebGPU validation errors |

### Per-Pass GPU Breakdown (`gpuPassUs`) & Leak Guard API

- `installGpuLeakGuard(device)` (`@hull-lang/sdk`) returns `{ getStats(), resetFrameBaseline(), getDeltaSinceBaseline(), dispose() }`:
  - `getStats()` — cumulative totals plus current `liveTextures`, `liveBuffers`, `bindGroupsCreated`, and `msaaStoreViolations`.
  - `resetFrameBaseline()` + `getDeltaSinceBaseline()` — per-soak / per-frame delta (`liveTexturesDelta`, `liveBuffersDelta`, `bindGroupsCreated`, `msaaStoreViolations`).
  - `dispose()` — idempotent; restores `device` methods when the last guard detaches.
- When `p95Ms > 8.33 ms`, instrument passes with `createGpuPassTimer(device, passLabels)` (or `graph.timer` from `createGpuGraph`) in `@hull-lang/sdk` and expose `timer.getPassUs()` on the app's perf hook. Always call `timer.resolve(encoder)` before `encoder.finish()`, submit the command buffer (`device.queue.submit([cmd])`), and call `timer.poll()` **after** `submit()` (calling `poll()` before `submit()` throws fail-fast). Optimize the single largest `µs` pass first — never guess.
- `hull-vite capture` automatically requests Dawn `timestamp-query` when the adapter supports it, enabling headless GPU pass timing alongside `hull vqa`.
- **GPU `@tune @compute` parity & leak gate:** When autotuning compute kernels with `tuneComputeKernel` (`@hull-lang/sdk`) or `createTunedGpuParticlePool` (`@hull-lang/engine`), run a headless Dawn/WebGPU check asserting **0-byte output diff** across `(workgroup, items, vec)` configs (including `vec: 4` non-multiple-of-4 tails) and **`0/0/0` GPU leaks** (`liveTexturesDelta === 0`, `liveBuffersDelta === 0`, `msaaStoreViolations === 0`) under `installGpuLeakGuard(device)` after tuning and disposal.

---

## Anti-Pattern Triage Table

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| Simulation runs 2× fast on 120 Hz display | Stepping physics directly per `requestAnimationFrame` | Switch to `prog.createFixedLoop({ hz: 60, targetMs: 1000 / 120, ... })` (or `createFixedStepLoop` from `@hull-lang/sdk`) and gate GPU uploads on `stepsRan > 0` |
| High compute pass-transition overhead or per-step CPU readback stalls | Opening a new compute pass or calling `queue.submit()` / `mapAsync()` per simulation substep | WebGPU defines each dispatch as its own usage scope — batch dependent storage-buffer dispatches in one pass via `dispatchCoalescedCompute`, multi-step ping-pong/indirect loops via `dispatchResidentLoop`, or multi-step training/sim batches with one reusable scalar staging buffer via `createComputeBatchRunner` (`@hull-lang/sdk`); reserve `dispatchChainedCompute` for per-pass labels or `timestampWrites` |
| `W_WGSL_SPIN_WAIT` or GPU hang on Apple Silicon / mobile TBDR | Inter-workgroup atomic spin-wait loop in a `@compute` shader (no inter-workgroup forward-progress guarantee) | Replace spin-wait barriers with multi-dispatch passes (`dispatchCoalescedCompute` / `dispatchResidentLoop`) or add an unconditional literal-step loop bound |
| Silent browser tab kills on large GPU allocations | Exceeding device VRAM/UMA memory limits without persistence across reloads | Guard large allocations via `createMemoryBudgetSentinel` (`@hull-lang/sdk`) to classify `discrete`/`uma`/`mobile` tiers and auto-ratchet budgets after OOM kills |
| Mobile Wasm thread stall or slow WebGPU shader compile on startup | Spawning 2–3 threads on mobile `big.LITTLE` cores, or blocking startup on slow Naga/mobile pipeline compiles | Route execution via `selectComputeBackend` + `recommendedWasmThreads`, and seed GPU/CPU autotuners with `warmStart` / `selectPortableSeeds` / `useBuiltinPriors` (`@hull-lang/sdk`) |
| `msaaStoreViolations > 0` or high Retina fragment time | MSAA color attachment with `resolveTarget` uses `storeOp: "store"` (flushes 4× MSAA tile to DRAM) | Use `createMsaaTarget(ctx.device, { width, height, format: ctx.hdrFormat, samples: 4 })` (`@hull-lang/sdk`), which enforces `storeOp: "discard"` by construction |
| `liveTexturesDelta > 0`, `liveBuffersDelta > 0`, or `driftRatio > 1.15` | Creating textures/buffers/bindGroups inside `render()` or forgetting `.destroy()` on resize/unmount | Manage context/targets via `createGpuContext` + `createGpuGraph`, mount via `createHullStage` (`@hull-lang/sdk/solid`) or `useHullStage` (`@hull-lang/sdk/react`), and cache bind groups (`bindGroupsPerFrame <= 2`) |
| Multiple canvases exhaust WebGPU devices or stall | Spawning a separate `GPUDevice` per preview card | Host all live panels on one fixed canvas and single `GPUDevice` via `createViewportHost(ctx, panels, { signal })` (`@hull-lang/sdk`) |
| `W_WGSL_FRAG_TAP_BUDGET` / `W_WGSL_FRAG_LOOP_MAT_MUL` / `W_WGSL_FRAG_LOOP_SAMPLE` | Heavy per-pixel taps, `mat4 * vec4` inside raymarch/PCF loop, or `textureSample` blocking early-out | Hoist linear matrix steps outside loops; switch loop/branch samples to `textureSampleLevel`/`textureSampleGrad`; keep unconditional taps `<= 16` |
| `E_WGSL_DERIVATIVE_UNIFORMITY` on pipeline creation | `textureSample` / `fwidth` inside non-uniform `if`/`for` | Compute derivatives/LOD outside branch and call `textureSampleLevel` or `textureSampleGrad` inside branch |
| `E_WGSL_UNSUPPORTED_STORAGE_TEXTURE_ACCESS` | `texture_storage_2d<rgba16float, read_write>` (invalid in WebGPU Core) | Ping-pong two `rgba16float` textures (`texture_2d` read + `texture_storage_2d<rgba16float, write>`), or use `r32*` |
| `E_WGSL_RESERVED_WORD` only at shader compile | Variable named `filter`, `meta`, `mod`, `pass`, `range`, `ref`, `self`, `type`, or `use` | Rename identifier; run `hull check --wgsl` in Tier 0 before launching browser |
| Solid 2 UI lags or drops 120 Hz frames | Calling reactive signal setters every rAF frame (60–120 Hz DOM churn) | Throttle HUD signal updates to 10 Hz (`>= 100 ms`) and keep Wasm/GPU reads in plain typed arrays (or `prog.simd`) |
| Browser crashes with `strips inline base64 Wasm` or Solid 2 `[STRICT_READ_UNTRACKED]` / `[REACTIVITY_HALTED]` | Client bundle called sync `createProgram()` on `.hull?wasm` (which works in `vite.ssrLoadModule` but throws in browser bundles), or read reactive props outside a tracking scope | Always load `.hull?wasm` in browser hosts via `await createProgramStreaming(wasmUrl)`, wrap setup-time prop reads in `untrack()`, and run a `happy-dom` `@solidjs/web` `render()` mount test asserting zero `console.warn`/`console.error` |
| Neon `#0000FF` vertex colors or `null` JSON color channels | Packing `alpha = 255` with `blue >= 128` into `Float32Array` produces IEEE-754 float32 NaN bits (`0xff80xxxx..0xffffffff`) | Pack RGBA8 vertex colors via `packRgba8Safe(r, g, b, a)` (subtracts `1` from `alpha` when `(alpha & 127) === 127`, turning `127 -> 126` and `255 -> 254`) and transport packed colors over JSON as `Uint32Array` bit integers |
| Visible grid/stripe artifacts on procedural surface | Repeating tile period or un-blended cascade seam (`hull vqa` `--max-tiling` / `--max-seam-step` fail) | Non-commensurate multi-octave tile scales, smooth distance blend across cascade seams, re-verify with `hull vqa` + contact sheet |
