# Hull Documentation

Interactive guides, visual WebGPU demos, and copy-pasteable agent prompts live at **[hull-lang.org/docs](https://hull-lang.org/docs)**.

## Repository References

| Resource | Purpose |
| :--- | :--- |
| [README.md](../README.md) | Ecosystem overview, CLI reference, 8 build targets, package DAG, and benchmarks |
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
- `.hull?compute` and `.wgsl` modules export `GPU_TABLES` with the same metadata when the source has GPU-only tables.
- Kernels that use a GPU-only table exist only in `compute.wgsl`, not in `program.wasm`.
- CPU code that uses the table fails with `E_GPU_ONLY_TABLE`. Only `--target=wasm` and `--target=rust` accept `gpu hull`.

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
