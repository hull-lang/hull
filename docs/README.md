# Hull Documentation

Interactive guides, visual WebGPU demos, and copy-pasteable agent prompts live at **[hull-lang.org/docs](https://hull-lang.org/docs)**.

## Repository References

| Resource | Purpose |
| :--- | :--- |
| [README.md](../README.md) | Ecosystem overview, CLI reference, 8 build targets, package DAG, and benchmarks |
| [AGENTS.md](../AGENTS.md) | Compiler invariants, Zig 0.16 layer boundaries, and contributor discipline |
| [docs/zig-0.16-guide.md](zig-0.16-guide.md) | Verified Zig 0.16 stdlib idioms (`std.Io`, unmanaged containers, `std.process.Init`) |
| [.agents/skills/hull-dev/SKILL.md](../.agents/skills/hull-dev/SKILL.md) | Locked `.hull` SoA syntax, `@shared fn`, `@compute fn`, `@hull-lang/vite`, `prog.simd`, and `@hull-lang/sdk` |
| [.agents/skills/hull-verify-gpu/SKILL.md](../.agents/skills/hull-verify-gpu/SKILL.md) | 3-tier fail-closed verification (`hull check --wgsl`, `hull vqa`, `hull-vite perf`) |
| [tests/fixtures/](../tests/fixtures/) | Verified `.hull` fixtures covering tables, state machines, views, GPU compute, charts, and media |

## Compute Kernels

`@compute(N) fn` compiles one kernel to a Wasm action (`program.wasm`) and to a WGSL entry point with workgroup size `N` (`compute.wgsl`). `--target=wasm` and `--target=rust` write `compute.wgsl`; `@compute fn` without `(N)` uses size 64. A rebuild deletes `compute.wgsl` when the source has no kernels.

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

- **Signature:** exactly one immutable `u32` or `i32` parameter (the invocation id). All other parameters are `hull` tables. No return value and no host effects.
- **Calls:** `@shared fn`s with scalar signatures, casts, and `abs`, `atan2`, `ceil`, `clamp`, `cos`, `exp`, `floor`, `fma`, `fract`, `max`, `min`, `mix`, `pow`, `round`, `sign`, `sin`, `smoothstep`, `sqrt`, `trunc`.
- **Bindings:** `@group(0) @binding(k) var<storage, ...> _tbl_<Table>`, numbered by first use across all kernels in the file. Tables that a kernel writes are `read_write`.
- **Bounds:** the kernel returns when the invocation id is not less than `len` of its primary table. The primary table is the first table that the kernel writes, or the first table if it writes none; parameters come before direct `Table.column` references.
- **Loop variables** are `i32`, as in Wasm. Compare them with a `u32` id through a cast: `u32(j) != i`.

| Column type | In `@compute fn` |
| :--- | :--- |
| `f32`, `i32`, `u32`, `Handle(T)` | Read and write |
| `Vec2`, `Vec3`, `Vec4`, `Quat` | Read and write one component at a time (`b.pos[i].x`) |
| `u8`, `i8`, `u16`, `i16`, `bool`, enums | Rejected: rows share a 32-bit GPU word, so parallel writes race |
| `f64`, `i64`, `u64` | Rejected: WGSL has no 64-bit types |
| `Mat4`, `Aabb`, `Utf8`, `Arena`, `order` | Rejected |

`hull check` reports `E_COMPUTE_FN_SIGNATURE`, `E_COMPUTE_FN_CALL`, `E_COMPUTE_FN_NAME` (WGSL reserved names), `E_COMPUTE_FN_COLUMN_TYPE`, and `E_COMPUTE_FN_WRITE`.

Wasm and WGSL differ in three cases. Wasm traps on integer division by zero, out-of-range float-to-integer casts, and out-of-range indexes, but WGSL returns a defined value. `sin`, `cos`, `exp`, `pow`, and `atan2` agree only within the precision of the GPU. Kernel invocations run in parallel on the GPU but in caller order in Wasm, so a kernel that reads rows that other invocations write can give different results.

Install portable agent skills in any project:

```sh
npx skills add hull-lang/skills
```
