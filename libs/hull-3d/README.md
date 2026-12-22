![hull-3d](docs/assets/banner.png)

# `hull-3d`

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Kernel APIs, `.hull` syntax, and binary formats will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

Pure `.hull` parametric 3D solid modeling kernel, rigid mate solver, zero-GPU dimensioned engineering blueprint renderer, headless stdio MCP server, and fail-closed mesh verifier compiling directly to a **52 KB WebAssembly 2.0 binary** (`52,511 B`, zero external CAD runtime, zero JS `Math` imports, zero `.zig` files). It solves silent non-manifold exports, broken face indices, and detached or intersecting assemblies by addressing geometry via semantic tags and blocking GLB/STL emission whenever any topological, clearance, or connectivity gate fails.

```sh
hull build src/kernel.hull --target=wasm --out=dist/wasm
node test.mjs
node cli.mjs verify-all --out /tmp/hull3d-out
node cli.mjs blueprint enclosure_clean --out /tmp/hull3d-out/enclosure_clean.blueprint.svg
```

Part of the **[Hull](https://hull-lang.org)** ecosystem (`npx skills add hull-lang/skills`). Strictly enforces the Layer-1 compiler boundary: zero CAD/CSG/mesh logic inside `hull-lang/hull`.

## What Compiles Into `dist/wasm/program.wasm`

- **Binary & Memory Budget (`src/kernel.hull`):** `52,511 B` Wasm 2.0 binary importing only `[env.memory]`, `1,856,176 B` fixed-capacity SoA linear memory across 18 tables (`0 B` heap allocation at runtime).
- **Watertight Primitives & Manifold Operations:**
  - `Box`, `BeveledBox`, `ShelledBox`, `Cylinder`/`Frustum`, `Ellipsoid`, `FoilLoft` (NACA0012), `RevolveSolid`/`RevolveClosedProfile`, 11-station Catmull-Rom `LoftedHull`
  - `ChamferedPrism` (`make_chamfered_prism_part`): semantic-tag-addressed bevel/chamfer rectangular solid (`chi = 2`)
  - `HollowEnclosure` (`make_hollow_enclosure_part`): parametric shelled enclosure with open top cavity (`Top`, `Bottom`, `OuterRim`, `InnerBore`, `chi = 2`)
  - `ExtrudedProfile` (`make_extruded_profile_part`): watertight Z-extrusion of a 9-sided chamfered/notched L-bracket flange profile (`chi = 2`)
  - `PocketedBlock` (`make_pocketed_block_part`): genus-1 (`chi = 0`) chamfered mounting block with centered through-bore and recessed counterbore ledge (`InnerBore`)
  - Genus-4 `PlateWithFourHoles` (`chi = -6`) and genus-1 `BoredBossWeb` (`chi = 0`)
- **Semantic Face/Edge Tagging:** Zero raw numeric face or vertex indices in the public API. Operations and mates reference typed `SemanticTag`s (`Top`/Deck, `Bottom`, `Port`, `Starboard`, `Bow`, `Stern`, `OuterRim`/Rim, `InnerBore`, `KeelSeat`/Keel, `MastStep`).
- **Rigid Mate Frame Solver (`solve_mates`):** BFS spanning-tree solver computing 3×4 rigid world transforms `M_c = M_p * F_p * O * H * F_c^{-1}` (`H = R_x(pi)`) into world SoA buffers (`Vertices`, `Triangles`) with position and normal residual tracking.

## 3 Fail-Closed Verification Gates (Pure `.hull`)

Exporting `.glb` or `.stl` is refused (`VerificationGateBlocked`) unless all three Wasm32 gates pass:

| Gate | Mechanism | Failure Receipt |
| :--- | :--- | :--- |
| **`GATE_MANIFOLD`** (`verify_manifold`) | O(1)-epoch-cleared open-addressing half-edge hash map: exact twin count `== 1` (`open_edges == 0`, `non_manifold_edges == 0`), vertex-link `S^1` walk, positive area & signed volume, Euler `V - E + F` | `E_NON_MANIFOLD_MESH` |
| **`GATE_MATE_CLEARANCE`** (`verify_mates`) | Mate position/angular residuals `<= tolerance`, inscribed-polygon bore clearance (`>= 0.018 mm` on bracket), and polyhedral SDF interpenetration check (block-pruned closest triangle, `+Z` ray winding, exact Van Oosterom & Strackee solid angle near surfaces) | `E_MATE_RESIDUAL`, `E_BORE_CLEARANCE_VIOLATION`, `E_INTERPENETRATION` |
| **`GATE_CONNECTIVITY`** (`verify_connectivity`) | BFS connected-component walk (`connected_components == 1`) emitting exact gap distance and 3D `close_delta` witness vector on detached parts | `E_DETACHED_COMPONENT` |

## Verified Scene Matrix (`node cli.mjs verify-all`)

| Scene | Parts | Verts / Tris | Euler `chi` | Gate Result & Export Policy |
| :--- | ---: | ---: | ---: | :--- |
| `vessel_clean` | 13 | 2,040 / 4,028 | `26` | **3/3 PASS** — exports `.glb`, `.stl`, `.blueprint.svg`, `.svg`/`.png`, `.json` |
| `bracket_clean` | 6 | 4,988 / 9,976 | `0` | **3/3 PASS** (`>= 0.018 mm` bore clearance) — exports `.glb`, `.stl`, `.blueprint.svg`, `.svg`/`.png`, `.json` |
| `enclosure_clean` | 5 | 602 / 1,188 | `8` | **3/3 PASS** (hollow enclosure + chamfered lid + extruded L-ears + genus-1 counterbored boss) — exports `.glb`, `.stl`, `.blueprint.svg`, `.svg`/`.png`, `.json` |
| `vessel_floating_mast` | 13 | 2,040 / 4,028 | `26` | **BLOCKED** (`GATE_CONNECTIVITY` / `E_DETACHED_COMPONENT`, `~0.45 m` gap) |
| `vessel_overlapping_parts` | 13 | 2,040 / 4,028 | `26` | **BLOCKED** (`GATE_MATE_CLEARANCE` / `E_INTERPENETRATION`) |
| `bracket_open_face` | 6 | 4,988 / 9,975 | `1` | **BLOCKED** (`GATE_MANIFOLD` / `E_NON_MANIFOLD_MESH`, open edges `>= 3`) |
| `enclosure_detached_lid` | 5 | 602 / 1,188 | `8` | **BLOCKED** (`GATE_CONNECTIVITY` / `E_DETACHED_COMPONENT`, `24 mm` lid gap) |

Cross-instance determinism is verified across independent `WebAssembly.Instance` runs by bit-exact SHA-256 and FNV-1a mesh digests.

## Zero-GPU Dimensioned Engineering Blueprints (`blueprint.mjs`)

Generate a high-contrast `1600×1100` 4-view engineering blueprint SVG directly from `WebAssembly.Memory` SoA buffers (Front Elevation, Top Plan with dashed centerlines & `Ø` callouts for cylindrical `InnerBore` features, Side Elevation, Isometric Shaded view, and bottom-right Engineering Title Block):

```sh
node cli.mjs blueprint enclosure_clean --out /tmp/enclosure_clean.blueprint.svg
```

## Headless Stdio Agent MCP Server (`mcp.mjs`)

Zero-dependency JSON-RPC 2.0 MCP server over newline-delimited stdin/stdout:

```sh
node mcp.mjs
```

Exposed MCP tools:
- `hull3d_list_scenes` — lists available assembly scenes, semantic tags, and unit builders.
- `hull3d_eval_inspect` — evaluates a scene in Wasm32 and returns structured gate status, receipts, part manifest, mesh metrics, AABB, Euler `chi`, semantic tag triangle counts, and SHA-256/FNV-1a hashes.
- `hull3d_blueprint` — renders the `1600×1100` dimensioned blueprint SVG (writes to validated `outPath` and/or returns inline SVG; rejects `..` path traversal).
- `hull3d_export` — fail-closed `.glb`/`.stl` exporter refusing emission (`isError: true` + gate failure receipts) whenever any Wasm32 gate fails.

## Repository Layout

- [`src/kernel.hull`](./src/kernel.hull) — Full Wasm 2.0 solid modeling kernel, mate solver, and 3 fail-closed gates.
- [`src/primitives.hull`](./src/primitives.hull), [`src/mates.hull`](./src/mates.hull), [`src/verify.hull`](./src/verify.hull) — Declarative `.hull` user-space tables and pure actions.
- [`examples/vessel.hull`](./examples/vessel.hull) & [`examples/bracket.hull`](./examples/bracket.hull) — Declarative multi-part assemblies verified with `hull check --budget` and `hull test`.
- [`blueprint.mjs`](./blueprint.mjs) — Zero-dep, zero-GPU `1600×1100` dimensioned engineering blueprint SVG renderer.
- [`mcp.mjs`](./mcp.mjs) — Zero-dep headless stdio MCP JSON-RPC 2.0 server for agent workflows.
- [`cli.mjs`](./cli.mjs) & [`test.mjs`](./test.mjs) — Zero-dep Node/Bun runner reading SoA buffers directly from `WebAssembly.Memory`, enforcing fail-closed GLB 2.0 / binary STL export, rendering blueprints & contact sheets, and verifying unit, fault-injection, blueprint, MCP, and determinism suites.

## Full Verification

```sh
# 1. Compile pure-.hull kernel to WebAssembly 2.0
hull build src/kernel.hull --target=wasm --out=dist/wasm

# 2. Run unit, negative fault-injection, blueprint, live stdio MCP, exporter, and determinism tests
node test.mjs

# 3. Regenerate clean + fault-injected verification artifacts
node cli.mjs verify-all --out /tmp/hull3d-out
```

## License

MIT — see [LICENSE](LICENSE).
