![hull-3d](docs/assets/banner.png)

# `hull-3d`

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Kernel APIs, `.hull` syntax, and binary formats will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

Pure `.hull` parametric 3D solid modeling kernel, rigid mate solver, and fail-closed mesh verifier compiling directly to a **45 KB WebAssembly 2.0 binary** (`45,040 B`, zero Blender, zero JS `Math` imports, zero `.zig` files). It solves silent non-manifold exports, broken face indices, and detached or intersecting assemblies by addressing geometry via semantic tags and blocking GLB/STL emission whenever any topological, clearance, or connectivity gate fails.

```sh
hull build src/kernel.hull --target=wasm --out=dist/wasm
node test.mjs
node cli.mjs verify-all --out out
```

Part of the **[Hull](https://hull-lang.org)** ecosystem (`npx skills add hull-lang/skills`). Strictly enforces the Layer-1 compiler boundary: zero CAD/CSG/mesh logic inside `hull-lang/hull`.

## What Compiles Into `dist/wasm/program.wasm`

- **Binary & Memory Budget (`src/kernel.hull`):** `45,040 B` Wasm 2.0 binary importing only `[env.memory]`, `1,827,488 B` fixed-capacity SoA linear memory across 17 tables (`0 B` heap allocation at runtime, verified by `hull check --budget`).
- **Watertight Primitives & Manifold CSG:** `Box`, `BeveledBox`, `ShelledBox`, `Cylinder`/`Frustum`, `Ellipsoid`, `FoilLoft` (NACA0012), `RevolveSolid`/`RevolveClosedProfile`, 11-station Catmull-Rom `LoftedHull`, genus-4 `PlateWithFourHoles` (`chi = -6`), and genus-1 `BoredBossWeb` (`chi = 0`).
- **Semantic Face/Edge Tagging:** Zero raw numeric face or vertex indices in the public API. Operations and mates reference typed `SemanticTag`s (`Top`/Deck, `Bottom`, `Port`, `Starboard`, `Bow`, `Stern`, `OuterRim`/Rim, `InnerBore`, `KeelSeat`/Keel, `MastStep`).
- **Rigid Mate Frame Solver (`solve_mates`):** BFS spanning-tree solver computing 3×4 rigid world transforms `M_c = M_p * F_p * O * H * F_c^{-1}` (`H = R_x(pi)`) into world SoA buffers (`Vertices`, `Triangles`) with position and normal residual tracking.

## 3 Fail-Closed Verification Gates (Pure `.hull`)

Exporting `.glb` or `.stl` is refused (`VerificationGateBlocked`) unless all three Wasm32 gates pass:

| Gate | Mechanism | Failure Receipt |
| :--- | :--- | :--- |
| **`GATE_MANIFOLD`** (`verify_manifold`) | O(1)-epoch-cleared open-addressing half-edge hash map: exact twin count `== 1` (`open_edges == 0`, `non_manifold_edges == 0`), vertex-link `S^1` walk, positive area & signed volume, Euler `V - E + F` | `E_NON_MANIFOLD_MESH` |
| **`GATE_MATE_CLEARANCE`** (`verify_mates`) | Mate position/angular residuals `<= tolerance`, inscribed-polygon bore clearance (`>= 0.018 mm` on bracket), and exact Van Oosterom & Strackee solid-angle polyhedral SDF interpenetration check | `E_MATE_RESIDUAL`, `E_BORE_CLEARANCE_VIOLATION`, `E_INTERPENETRATION` |
| **`GATE_CONNECTIVITY`** (`verify_connectivity`) | BFS connected-component walk (`connected_components == 1`) emitting exact gap distance and 3D `close_delta` witness vector on detached parts | `E_DETACHED_COMPONENT` |

## Verified Scene Matrix (`node cli.mjs verify-all`)

| Scene | Parts | Verts / Tris | Euler `chi` | Eval Time | Gate Result & Export Policy |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `vessel_clean` | 13 | 2,040 / 4,028 | `26` | ~25 ms | **3/3 PASS** — exports `.glb`, `.stl`, 4-view `.svg`/`.png`, `.json` |
| `bracket_clean` | 6 | 4,988 / 9,976 | `0` | ~28 ms | **3/3 PASS** (`>= 0.018 mm` bore clearance) — exports `.glb`, `.stl`, `.svg`/`.png`, `.json` |
| `vessel_floating_mast` | 13 | 2,040 / 4,028 | `26` | ~27 ms | **BLOCKED** (`GATE_CONNECTIVITY` / `E_DETACHED_COMPONENT`, `~0.45 m` gap) |
| `vessel_overlapping_parts` | 13 | 2,040 / 4,028 | `26` | ~21 ms | **BLOCKED** (`GATE_MATE_CLEARANCE` / `E_INTERPENETRATION`) |
| `bracket_open_face` | 6 | 4,988 / 9,975 | `1` | ~27 ms | **BLOCKED** (`GATE_MANIFOLD` / `E_NON_MANIFOLD_MESH`, open edges `>= 3`) |

Cross-instance determinism is verified across independent `WebAssembly.Instance` runs by bit-exact SHA-256 and FNV-1a mesh digests.

## Repository Layout

- [`src/kernel.hull`](./src/kernel.hull) — Full Wasm 2.0 solid modeling kernel, mate solver, and 3 fail-closed gates.
- [`src/primitives.hull`](./src/primitives.hull), [`src/mates.hull`](./src/mates.hull), [`src/verify.hull`](./src/verify.hull) — Declarative `.hull` user-space tables and pure actions.
- [`examples/vessel.hull`](./examples/vessel.hull) & [`examples/bracket.hull`](./examples/bracket.hull) — Declarative multi-part assemblies verified with `hull check --budget` and `hull test`.
- [`cli.mjs`](./cli.mjs) & [`test.mjs`](./test.mjs) — Zero-dep Node/Bun runner reading SoA buffers directly from `WebAssembly.Memory`, enforcing fail-closed GLB 2.0 / binary STL export, and emitting 4-view orthographic/isometric SVG/PNG contact sheets + `report.json`.

## Full Verification

```sh
# 1. Verify all .hull modules, memory budgets, and inline tests
hull check --budget src/*.hull examples/*.hull
hull test src/primitives.hull src/verify.hull examples/vessel.hull examples/bracket.hull

# 2. Compile pure-.hull kernel to WebAssembly 2.0
hull build src/kernel.hull --target=wasm --out=dist/wasm

# 3. Run unit, negative fault-injection, exporter, and cross-instance determinism tests
node test.mjs

# 4. Regenerate clean + fault-injected verification artifacts in out/
node cli.mjs verify-all --out out
```

## License

MIT — see [LICENSE](LICENSE).
