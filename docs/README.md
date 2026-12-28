# Hull Documentation

Interactive guides, visual WebGPU demos, and copy-pasteable agent prompts live at **[hull-lang.org/docs](https://hull-lang.org/docs)**.

## Repository References

| Resource | Purpose |
| :--- | :--- |
| [README.md](../README.md) | Ecosystem overview, CLI reference, 9 build targets, package DAG, and benchmarks |
| [docs/guide/](guide/) | Offline, version-locked, compile-checked topic cards embedded directly into `hull guide [overview\|list\|<topic>] [--json]` |
| [AGENTS.md](../AGENTS.md) | Compiler invariants, Zig 0.16 layer boundaries, PR/release rules, and contributor discipline |
| [docs/RELEASING.md](RELEASING.md) | Deterministic PR, lockstep versioning, security, and automated release-notes runbook |
| [docs/zig-0.16-guide.md](zig-0.16-guide.md) | Verified Zig 0.16 stdlib idioms (`std.Io`, unmanaged containers, `std.process.Init`) |
| [.agents/skills/hull-dev/SKILL.md](../.agents/skills/hull-dev/SKILL.md) | Locked `.hull` SoA syntax, `@shared fn`, `@compute fn`, `@hull-lang/vite`, `prog.simd`, and `@hull-lang/sdk` |
| [.agents/skills/hull-verify-gpu/SKILL.md](../.agents/skills/hull-verify-gpu/SKILL.md) | 3-tier fail-closed verification (`hull check --wgsl`, `hull vqa`, `hull-vite perf`) |
| [.agents/skills/hull-release/SKILL.md](../.agents/skills/hull-release/SKILL.md) | Maintainer release skill and supply-chain verification checklist |
| [tests/fixtures/](../tests/fixtures/) | Verified `.hull` fixtures covering tables, state machines, views, GPU compute, charts, and media |

## Compute Kernels

`@compute(x)`, `@compute(x, y)`, or `@compute(x, y, z)` before a `fn` compiles one kernel to a Wasm action (`program.wasm`) and to a WGSL entry point with that workgroup size (`compute.wgsl`). Limits: `x <= 256`, `y <= 256`, `z <= 64`, `x * y * z <= 256`. `--target=wasm` and `--target=rust` write `compute.wgsl`; `@compute fn` without a size uses 64. A rebuild deletes `compute.wgsl` when the source has no kernels.

```hull
hull Params[1] {
  dt: f32
}

hull Bodies[1024] {
  x: [1024]f32
  vx: [1024]f32
}

@compute(64)
fn integrate(i: u32, b: mut Bodies, p: Params) {
  b.x[i] += b.vx[i] * p.dt
}
```

- **Signature:** one to three immutable `u32` or `i32` parameters, bound in order to `global_invocation_id.x`, `.y`, and `.z`. All other parameters are `hull` tables. No return value and no host effects.
- **Calls:** `@shared fn`s with scalar signatures, casts, `atomic_add`, and `abs`, `atan2`, `ceil`, `clamp`, `cos`, `exp`, `floor`, `fma`, `fract`, `hash_u32`, `max`, `min`, `mix`, `pow`, `rand_f32`, `round`, `sign`, `sin`, `smoothstep`, `sqrt`, `trunc`, `wrapping_add`, `wrapping_mul`, `wrapping_sub`.
- **Bindings:** `@group(0) @binding(k) var<storage, ...> _tbl_<Table>`, numbered by first use across all kernels in the file. Tables that a kernel writes are `read_write`.
- **Bounds:** a kernel with one id returns when the invocation id is not less than `len` of its primary table. The primary table is the first table that the kernel writes, or the first table if it writes none; parameters come before direct `Table.column` references. A kernel with two or three ids has no guard: compare the row index with the capacity in the kernel.
- **Loop variables** are `i32`, as in Wasm. Compare them with a `u32` id through a cast: `u32(j) != i`.
- **Loop unrolling:** in `compute.wgsl`, a `for` loop with constant bounds of at most 32 passes in a kernel becomes one copy of its body per pass. At most 8 KB of WGSL replaces one loop, and nested copies count. The driver also inlines each `@shared fn`, `hash_u32`, and `rand_f32` call, so the compiler counts the text of these helpers once per call, through nested calls. If the WGSL that replaces the loop has no loop, its copies can use at most 128 KB of helper text; otherwise helper text counts against the 8 KB. Loops with more than 32 passes or whose copies do not fit keep their original `for` form. A loop also keeps its form if a bound is not constant (`b.len`), if its body has a `break` or `continue` for that loop, if its body always returns, or if the body assigns to the loop variable. Loops in `@shared fn`s and in Wasm do not change. The order of operations stays the same, but the GPU driver can round `f32` math differently in copies, so the last bits can change. A hash such as `fract(sin(x) * 43758.5)` amplifies that into different values; use `hash_u32` or `rand_f32`. `b.cap` is constant, so prefer it to `b.len` in a loop over a full table. A kernel with copies takes longer to create its GPU pipeline, so create pipelines at startup.

| Column type | In `@compute fn` |
| :--- | :--- |
| `f32`, `i32`, `u32`, `Handle(T)` | Read and write |
| `Vec2`, `Vec3`, `Vec4`, `Quat` | Read and write one component at a time (`b.pos[i].x`) |
| `u8`, `i8`, `u16`, `i16`, `bool`, enums | Rejected: rows share a 32-bit GPU word, so parallel writes race |
| `f64`, `i64`, `u64` | Rejected: WGSL has no 64-bit types |
| `Mat4`, `Aabb`, `Utf8`, `Arena`, `order` | Rejected |

`hull check` reports `E_COMPUTE_FN_SIGNATURE`, `E_COMPUTE_FN_ATOMIC`, `E_COMPUTE_FN_CALL`, `E_COMPUTE_FN_NAME` (WGSL reserved names), `E_COMPUTE_FN_COLUMN_TYPE`, and `E_COMPUTE_FN_WRITE`.

Wasm and WGSL differ in three cases. Wasm traps on integer division by zero, out-of-range float-to-integer casts, and out-of-range indexes, but WGSL returns a defined value. `sin`, `cos`, `exp`, `pow`, and `atan2` agree only within the precision of the GPU. Kernel invocations run in parallel on the GPU but in caller order in Wasm, so a kernel that reads rows that other invocations write can give different results.

### Atomics

`atomic_add(Table.col[i], v)` adds `v` with 32-bit wrapping and returns the old value. The column must be `u32` or `i32`, and the call is valid only in `@compute` kernels. WGSL declares the column as `array<atomic<T>, N>`; other reads and writes of the column in kernels become `atomicLoad`, `atomicStore`, or the matching atomic operation. `*=`, `/=`, `<<=`, and `>>=` on such a column are errors.

WGSL does not permit atomics in a `var<storage, read>` binding. Bind such a table as `<Name>SlabRead` (same layout, plain columns) in render shaders.

### GPU-Only Tables

`gpu hull Name[Cap] { ... }` declares a table that uses no Wasm memory and does not count in `hull_kb`.

- `HULL_LAYOUT.tables.<Name>` has `gpuOnly: true`, `byteLength`, and `columns` offsets from the start of the buffer. `HULL_LAYOUT.gpuBytes` is the total size.
- `createTableBuffers` in `@hull-lang/sdk` allocates the buffer and writes `len = capacity`. The columns start at zero.
- `.hull?compute`, `.hull?render`, and `.wgsl` modules export deeply frozen `GPU_TABLES` with `capacity`, `totalBytes`, `gpuOnly: true`, `byteLength`, and exact per-column `columns.<col>.{ relOffset, bytes, elemSize, len }` matching `HULL_LAYOUT` 1-for-1 (zero hardcoded offsets in host code).
- Kernels that use a GPU-only table exist only in `compute.wgsl`, not in `program.wasm`.
- CPU code that uses the table fails with `E_GPU_ONLY_TABLE`. Only `--target=wasm` and `--target=rust` accept `gpu hull`.

## Render Shaders

Hull supports a thin, typed `.hull -> WGSL` render shader subset (`--target=wasm` emits `render.wgsl`, imported in Vite via `.hull?render`):

- `uniform hull Name[1] { ... }` emits std140-aligned `<Name>Uniform` structs bound as `var<uniform>`.
- `@varying struct Name { ... }` declares vertex-to-fragment interpolants (`@builtin(position)` + `@location(k)`).
- `@gpu_fn` declares GPU-only WGSL helpers that share `hull`, `gpu hull`, `uniform hull`, and (in compute) `mut` / `@workgroup hull` table logic across passes without duplicating code (never emitted to Wasm; direct/mutual recursion fails with `E_GPU_FN_RECURSION`; render stages reject `mut` tables with `E_GPU_FN_STAGE`).
- `@vertex fn` and `@fragment fn` read `uniform hull` and `hull` / `gpu hull` tables, call `@shared fn` and `@gpu_fn` math, and support `fwidth`, `dpdx`, `dpdy`, and `discard`.
- Unused CPU tables are stripped from `render.wgsl` and `compute.wgsl`; shader-referenced tables with WGSL §15.2/§15.3 reserved column names fail closed at `hull check` (`E_WGSL_RESERVED_COLUMN`).
- Keep `.hull` render shaders focused on typed procedural/uniform/storage pipelines; complex texture/sampler/MRT shaders remain explicit `.wgsl` with `// @hull-structs`.

## Architectural Layers (`.config.hull` `[layers]`)

Declare compile-time dependency boundaries in `.config.hull` so `hull check`, `hull build`, and `hull check --wgsl` fail closed before code runs:

```hull
config {
  packages { "hull-engine": "../../hull-engine" }
  layers {
    layer content { dir: "content", allow: ["hull-engine", "self"], data_only: true }
    layer sim { dir: "sim", allow: ["hull-engine", "content", "self"], deny_libs: ["hull-3d"] }
  }
}
```

- `allow` accepts sibling layer names, `"self"` (same wildcard subtree only), and configured package names (unscoped `pkg` or scoped `@scope/pkg`). Package and layer names cannot collide or use `"self"`.
- `deny_libs` rejects workspace prefixes and package prefixes/subpaths (including aliases and nested packages) with `E_LAYER_DENY_LIB`.
- `data_only: true` restricts files to `use`, `hull`, `enum`, and pure literal `populate_defs*` actions (no `if`, `for`, `while`, `match`, host effects, or non-constructor calls).
- Enforced across both `.hull` `use` imports and WGSL `// @hull-structs "..."` directives.

## Compile-Time Table Capacity Overrides (`.config.hull` `capacities`)

Override static `hull` table capacities per workspace without forking shared packages or introducing generic syntax:

```hull
config {
  packages { "@hull-lang/engine": "./node_modules/@hull-lang/engine" }
  capacities {
    Transforms: 8192
    Colliders: 8192
    SurfaceMaterials: 256
    VfxParticles: 16384
  }
}
```

- Rewrites matching `hull Name[Cap]` headers and matching `[Cap]` column lengths at link time with exact line preservation across `hull check`, `hull build`, `hull run`, `hull audit`, `hull test` (including `--headless`), `hull render`, and `hull dev` (Wasm, WGSL, `structs.wgsl`, `HULL_LAYOUT`, `hull-prover`, and `@budget` proofs).
- Library/engine `.hull` code should loop and bounds-check against `Table.cap` rather than hardcoded capacity literals.
- Tables not declared in a given compilation unit are ignored cleanly; overriding a `uniform hull` to a capacity other than `1`, or overriding a `ring` table to a non-power-of-2 capacity, fails closed (`E_CONFIG_CAPACITY`).
- **Precedence:** each compilation loads the nearest ancestor `.config.hull`. Passing `--capacities-from=<path>` merges only `capacities` from `<path>` on top of the nearest config (higher precedence) while preserving the nearest config's `layers` and `packages`.
- `@hull-lang/vite` automatically forwards the nearest workspace `.config.hull` (walking up from the Vite root) via `--capacities-from=<path>` **only** for package-owned entries (inside `node_modules/`, configured `packages` including symlinked workspace packages, or outside the Vite root), so app-owned nested `.config.hull` files keep exact CLI parity while package shaders (`?compute`/`?render`/`?wasm`) inherit workspace capacities and invalidate cache on edit.

## State Safety, Handles & Rollback Proofs

- **Generational `Handle(T)` & `lru` eviction:** `hull Name[Cap, lru]` and `Handle(T)` columns enforce generational validity checks on slot lookup so stale handles never alias recycled rows.
- **Exhaustive `match` & `W_BOOL_STATE_SOUP`:** Model entity phases as `enum` + exhaustive `match` (compiler rejects missing arms; `W_BOOL_STATE_SOUP` flags tables accumulating sprawling boolean flags).
- **`@ephemeral` tables & authoritative hashing:** Mark scratch/render-only tables `@ephemeral hull ...` so compiler-generated `hull_slab_hash()` hashes only authoritative gameplay state and `hull_reset_authoritative()` zeroes authoritative tables cleanly. `HULL_LAYOUT` separates `layoutHash` (storage schema) from `buildHash` (code changes) for safe `migrateHullSlab` hot-reload.
- **Headless determinism gates:** `hull run sim.hull --rollback-check=reset:step:120:16` proves save/restore bit-exactness across rollbacks, and `--reset-leak-check=reset:step` proves clean resets leave zero stale authoritative bytes — mapping any mismatched byte offset directly to `Table.column[row]` (`diff_table`, `diff_column`, `diff_row` in `--json`).
- **Configurable module-size lint:** `.config.hull` defaults `lint { max_file_lines: 500 }` (non-blocking `W_FILE_TOO_LARGE` per module; set `0` or `strict_lint: false` to disable).

## Deterministic Math

| Builtin | Result |
| :--- | :--- |
| `hash_u32(x: u32) -> u32` | 32-bit integer hash, bit-exact in Wasm, WGSL, and Rust |
| `rand_f32(seed: u32) -> f32` | `f32(hash_u32(seed) >> 8) / 16777216`, in `[0, 1)`, bit-exact |
| `wrapping_add`, `wrapping_mul`, `wrapping_sub` | `u32` or `i32` arithmetic modulo 2^32, with no `E_PROVER_OVERFLOW` |

These names are reserved: a user function with the same name is an error.

Install portable agent skills in any project:

```sh
npx skills add hull-lang/skills
```
