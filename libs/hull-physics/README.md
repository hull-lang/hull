![hull-physics](docs/assets/banner.png)

# `hull-physics`

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Solver APIs, `.hull` syntax, and binary layouts will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

Pure `.hull` deterministic 6-DOF XPBD rigid-body and aerodynamic cloth physics kernel compiling directly to a **31 KB WebAssembly 2.0 binary** (`32,161 B`, `0.16 ms/tick` p95, `0 B/frame` GC, zero `.zig` files). It eliminates physics heap pauses and multiplayer desyncs by running O(N) 3D spatial hashing, collision solving, thin-airfoil cloth aerodynamics, and 16-tick rollback inside flat SoA linear memory with bit-exact SHA-256 replay.

```sh
hull build src/solver.hull --target=wasm --out=dist/wasm
node test.mjs
node --expose-gc bench.mjs
```

Part of the **[Hull](https://hull-lang.org)** ecosystem (`npx skills add hull-lang/skills`). Strictly enforces the Layer-1 compiler boundary: zero physics logic inside `hull-lang/hull`.

## Measured Benchmark (`node --expose-gc bench.mjs`)

128 mixed 6-DOF rigid bodies (spheres, capsules, AABBs) in a 5-plane arena + 128-particle (`8×16`) pinned aerodynamic cloth (337 distance + 208 bending + 210 aero triangles), 600 ticks @ 60 Hz (2 substeps, 4 solver iterations, 67,372 contacts):

| Metric | Measured Result | Fail-Closed Ceiling |
| :--- | :--- | :--- |
| Wasm 2.0 binary size | **`32,161 B` (`31.41 KB`)** | `< 40 KB`, `[env.memory]` only (0 JS `Math` imports) |
| SoA memory / rollback state | **`411,680 B`** / `16,576 B` | Static `@budget` verified |
| Frame time (60 Hz tick) | **`0.1499 ms` p50** · **`0.1576 ms` p95** · `0.1738 ms` p99 (`0.1490 ms` mean) | `< 2.0 ms` |
| Heap & Wasm memory churn | **`0 B/frame`** (`0 B` net across 600 & 6,000 frames; `0 B` Wasm growth) | `=== 0 B/frame` |
| Max unresolved penetration | **`0.002466 m`** | `<= 0.015 m` (`GATE_PENETRATION`) |
| Max kinetic energy | **`2,341.98 J`** | `<= 500,000 J` (`GATE_ENERGY_BOUND`) |
| 16-tick rollback determinism | **Bit-exact SHA-256 + FNV-1a** (`Instance #1 === Instance #2 === Rollback-16`) | `GATE_ROLLBACK_EXACT` |

## 4 Fail-Closed Physics Gates

Every step evaluates and enforces four invariants (verified by negative fault-injection tests in `test.mjs`):

1. **`GATE_FINITE`:** Zero NaN or ±Inf across all active rigid bodies and cloth particles; bounded unit quaternion norm.
2. **`GATE_PENETRATION`:** Post-solve maximum unresolved overlap `<= max_penetration_eps` (default `0.015 m`).
3. **`GATE_ENERGY_BOUND`:** Total translational + rotational kinetic energy `<= max_energy_bound`.
4. **`GATE_ROLLBACK_EXACT`:** Bit-exact 256-bit SHA-256 (over `WebAssembly.Memory` SoA state) and in-Wasm FNV-1a equality across continuous execution, an independent Wasm instance, and 16-tick misprediction divergence -> rollback -> authoritative replay.

## Layer Boundary: `hull` Compiler vs. `hull-physics`

`hull-physics` uses zero physics-specific compiler intrinsics or solver passes from `hull`:

| Concern | `hull` (Layer 1 Primitives) | `hull-physics` (User-Space `.hull`) |
| :--- | :--- | :--- |
| **Memory & Budgets** | Fixed-capacity SoA `hull Table[N]`, power-of-2 `[N, ring]`, `@budget(...)` | `RigidBodies[128]`, `ClothParticles[128]`, `SpatialGrid[4096]`, `Contacts[1024]`, rollback rings |
| **Dimensional Safety** | Zero-cost `@unit(Meters\|Seconds\|Rad\|Ratio)` | Contracts on positions, penetrations, rest lengths, timesteps, friction/damping (`src/{body,cloth,broadphase,world}.hull`) |
| **Step FSM** | `machine` + `@never(...)` reachability proofs | `PhysicsStepPhase` FSM blocking `Faulted -> Committed` (`src/world.hull`) |
| **Deterministic Math** | IEEE-754 scalars & self-contained Wasm math (`sin`/`cos`/`sqrt`) | Pure `.hull` quaternion integration and canonical `-0.0`/NaN bit normalization (`f32_to_canon_bits`) |
| **Broadphase & Solvers** | None | O(1)-epoch-cleared 3D spatial hash (100% parity vs O(N^2) brute-force), Sphere/Capsule/AABB/Plane narrowphase, 6-DOF XPBD rigid + aerodynamic cloth solver (`src/solver.hull`) |

## Repository Layout

```text
hull-physics/
├── src/
│   ├── solver.hull        # Full pure-.hull 6-DOF XPBD rigid + cloth + broadphase + 16-tick rollback solver
│   ├── body.hull          # RigidBodies[256] + BodyImpulses[256, ring] (@budget 64 KB)
│   ├── cloth.hull         # ClothParticles[256] + Distance/BendingConstraints (@budget 64 KB)
│   ├── broadphase.hull    # SpatialHashGrid[4096] + ContactPairs[1024] (@budget 192 KB)
│   └── world.hull         # PhysicsConfig[1] + RollbackRing[16, ring] + PhysicsStepPhase FSM
├── dist/wasm/
│   ├── program.wasm       # Compiled WebAssembly 2.0 binary (32,161 B)
│   ├── program.js         # Zero-copy WebAssembly.Memory SoA bindings
│   ├── program.d.ts       # Generated zero-any TypeScript declarations
│   └── structs.wgsl       # 1-for-1 WGSL struct definitions
├── test.mjs               # 9 unit tests (kinematics, bounce, stack, cloth, broadphase parity, fault gates, rollback)
└── bench.mjs              # 600-tick Wasm32 benchmark, 0 B/frame GC check & 16-tick SHA-256 verifier
```

## Full Verification

```sh
# 1. Verify all .hull modules & compile-time budgets (0 errors)
hull check --budget src/body.hull src/broadphase.hull src/cloth.hull src/world.hull src/solver.hull

# 2. Compile pure-.hull solver directly to WebAssembly 2.0
hull build src/solver.hull --target=wasm --out=dist/wasm

# 3. Run all 9 deterministic physics, broadphase parity, negative gate & rollback unit tests
node test.mjs

# 4. Verify 0 B/frame heap churn, sub-2ms 60 Hz ticks, and bit-exact 16-tick SHA-256 rollback
node --expose-gc bench.mjs
```

## License

MIT — see [LICENSE](LICENSE).
