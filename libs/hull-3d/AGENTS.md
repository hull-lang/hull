# `hull-3d` — Agent Instructions

100% pure `.hull` parametric 3D solid modeling kernel, rigid mate solver, zero-GPU dimensioned blueprint renderer, headless stdio MCP server, and 3 fail-closed verification gates compiling directly to WebAssembly 2.0 (`dist/wasm/program.wasm`, `52,511 B`, zero external CAD runtime, zero `.zig` files).

## Architecture

- **`src/kernel.hull`:** Compiles via `hull build src/kernel.hull --target=wasm --out=dist/wasm` (`[env.memory]` only, zero JS `Math` imports, `1,856,176 B` SoA memory, zero heap allocations). Owns watertight primitives (`Box`, `BeveledBox`, `ShelledBox`, `ChamferedPrism`, `HollowEnclosure`, `ExtrudedProfile`, `PocketedBlock`, `Cylinder`/`Frustum`, `Ellipsoid`, `FoilLoft`, `LoftedHull`, `PlateWithFourHoles`, `BoredBossWeb`), `solve_mates`, and `GATE_MANIFOLD`, `GATE_MATE_CLEARANCE`, `GATE_CONNECTIVITY`.
- **Declarative `.hull` API:** `src/primitives.hull`, `src/mates.hull`, `src/verify.hull`, plus assembly examples in `examples/vessel.hull` and `examples/bracket.hull`.
- **Zero-GPU Engineering Blueprints (`blueprint.mjs`):** Renders `1600×1100` 4-view dimensioned SVG sheets (Front, Top with `InnerBore` centerlines & `Ø` callouts, Side, Isometric Shaded, and Title Block) directly from `WebAssembly.Memory` SoA buffers.
- **Headless Stdio MCP Server (`mcp.mjs`):** Zero-dependency JSON-RPC 2.0 stdio server exposing `hull3d_list_scenes`, `hull3d_eval_inspect`, `hull3d_blueprint` (with path-traversal guards), and fail-closed `hull3d_export`.
- **Zero-Dep Host & Exporter (`cli.mjs`, `test.mjs`):** Reads SoA buffers straight from `WebAssembly.Memory`, blocks `.glb`/`.stl` export (`VerificationGateBlocked`) when any gate fails, and writes blueprints, 4-view PNG/SVG contact sheets, and `report.json` with SHA-256 & FNV-1a mesh hashes.

## Rules

- **100% pure `.hull` user-space package (zero `.zig` files):** Never add CAD, CSG, or mesh logic to `hull-lang/hull`. If a compiler gap blocks `.hull` code, add the generic primitive to `hull` separately.
- **Semantic tags only:** Never expose raw numeric face or vertex indices in public APIs; address geometry via `SemanticTag`.
- **Fail-closed gates:** Never weaken or bypass `GATE_MANIFOLD`, `GATE_MATE_CLEARANCE`, or `GATE_CONNECTIVITY`. Keep negative fault-injection presets (`vessel_floating_mast`, `vessel_overlapping_parts`, `bracket_open_face`, `vessel_open_face`, `bracket_overlapping_parts`, `enclosure_detached_lid`) proving export refusal.
- **Bit-exact determinism:** Preserve cross-instance SHA-256 and FNV-1a parity across runs. Rebuild `dist/wasm/` after editing `src/kernel.hull`.

## Verification

```sh
hull check --budget src/primitives.hull src/mates.hull src/verify.hull examples/vessel.hull examples/bracket.hull
hull test src/primitives.hull src/verify.hull examples/vessel.hull examples/bracket.hull
hull build src/kernel.hull --target=wasm --out=dist/wasm
node test.mjs
node cli.mjs verify-all --out /tmp/hull3d-out
```
