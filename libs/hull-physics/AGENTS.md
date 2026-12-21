# `hull-physics` — Agent Instructions

100% pure `.hull` deterministic 6-DOF XPBD rigid-body and aerodynamic cloth physics kernel with O(N) 3D spatial hash and 16-tick rollback compiling directly to WebAssembly 2.0 (`dist/wasm/program.wasm`, `32,161 B`, `0 B/frame` GC, zero `.zig` files).

## Architecture

- **`src/solver.hull`:** Full pure `.hull` 6-DOF XPBD rigid + cloth + broadphase + 16-tick rollback solver compiled via `hull build src/solver.hull --target=wasm --out=dist/wasm` (`[env.memory]` only, zero JS `Math` imports, `< 40 KB` Wasm ceiling, `411,680 B` SoA memory).
- **Schema & Contracts (`src/body.hull`, `src/cloth.hull`, `src/broadphase.hull`, `src/world.hull`):** Fixed-capacity SoA tables with `@budget(...)`, `@unit(...)` dimensional checks, and `PhysicsStepPhase` fail-closed FSM.
- **Harnesses:** `test.mjs` (9 unit, broadphase parity, negative gate & rollback tests) and `bench.mjs` (600-tick 60 Hz frame time, `0 B/frame` GC churn, and bit-exact 16-tick SHA-256 rollback verification).

## Rules

- **100% pure `.hull` user-space package (zero `.zig` files):** Never push physics solvers or collision logic into `hull-lang/hull`.
- **Bit-exact determinism:** Normalize `-0.0` and quiet NaNs (`f32_to_canon_bits`), keep iteration order deterministic, and preserve bit-exact SHA-256 + FNV-1a parity across independent Wasm instances and 16-tick rollback replays.
- **Fail-closed physics gates:** Never weaken `GATE_FINITE`, `GATE_PENETRATION` (`<= 0.015 m`), `GATE_ENERGY_BOUND`, or `GATE_ROLLBACK_EXACT`.
- **Zero allocation & budget discipline:** Rebuild `dist/wasm/` after editing `src/solver.hull` and maintain `< 2.0 ms` tick time with `0 B/frame` heap and linear-memory growth.

## Verification

```sh
hull check --budget src/body.hull src/broadphase.hull src/cloth.hull src/world.hull src/solver.hull
hull build src/solver.hull --target=wasm --out=dist/wasm
node test.mjs
node --expose-gc bench.mjs
```
