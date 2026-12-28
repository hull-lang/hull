# Shared Math & GPU Compute (`hull guide compute`)

## `@shared fn` (Single-Source CPU + GPU Math)
`@shared fn` compiles once into `program.wasm` (deterministic Wasm32, zero JS `Math` imports), `structs.wgsl` (WGSL), and `hull_layout.rs` (`--target=rust`).

## `@compute` Kernels & `gpu hull`
`@compute(x)`, `@compute(x, y)`, or `@compute(x, y, z)` compiles one kernel to a Wasm action and a WGSL entry point in `compute.wgsl` (limits: `x <= 256`, `y <= 256`, `z <= 64`, `x * y * z <= 256`; bare `@compute fn` defaults to 64).

```hull
hull Params[1] {
  dt: f32
  time: f32
}

hull Bodies[1024] {
  x: [1024]f32
  vx: [1024]f32
}

gpu hull Volume[4096] {
  density: [4096]f32
  hits: [4096]u32
}

@shared
fn wave_force(x: f32, t: f32) -> f32 {
  return clamp(sin(x + t) * 0.5, -1.0, 1.0)
}

@compute(64)
fn integrate(i: u32, b: mut Bodies, p: Params) {
  b.vx[i] += wave_force(b.x[i], p.time) * p.dt
  b.x[i] += b.vx[i] * p.dt
}

@compute(64)
fn stamp_volume(i: u32, v: mut Volume) {
  let prev = atomic_add(v.hits[i], 1u)
  v.density[i] = rand_f32(hash_u32(wrapping_add(i, prev)))
}
```

## Compute Rules & Constraints
- **Signature:** 1–3 immutable `u32`/`i32` ids (bound to `global_invocation_id.x/.y/.z`) + `hull` / `gpu hull` table params; no return value; no host effects.
- **Allowed columns:** `f32`, `i32`, `u32`, `Handle(T)`, and single components of `Vec2`/`Vec3`/`Vec4`/`Quat` (`b.pos[i].x`).
- **Rejected columns (`E_COMPUTE_FN_COLUMN_TYPE`):** `u8`/`i8`/`u16`/`i16`/`bool`/enums (shared 32-bit word races), 64-bit (`f64`/`i64`/`u64`), `Mat4`, `Aabb`, `Utf8`, `Arena`, `order`.
- **Bindings:** `@group(0) @binding(k) var<storage, ...> _tbl_<Table>`, numbered by first use. Mutable tables are `read_write`.
- **Bounds guard:** 1D kernels auto-guard `i >= primary.len`; 2D/3D kernels have no auto-guard (check bounds manually against `Table.cap`).
- **Loop vars:** `for j in ...` binds `i32`; compare with `u32` id via `u32(j) != i`.
- **Loop unrolling:** constant-bound loops (`<= 32` passes, `<= 8 KB` WGSL) unroll in `compute.wgsl`; prefer `b.cap` over `b.len` for full-table loops.
- **Atomics & packing:** `atomic_add(Table.col[i], v)` and `atomic_exchange(Table.col[i], v)` (`u32`/`i32`, `@compute` only) emit `array<atomic<T>, N>` (usable on both `hull`/`gpu hull` and `@workgroup hull`). In render shaders, bind atomic storage tables as `<Name>SlabRead`. Compute/shader packing builtins: `pack4x8snorm`/`unpack4x8snorm`/`pack4x8unorm`/`unpack4x8unorm`.
- **`gpu hull`:** zero Wasm memory, excluded from `hull_kb`, rejected in CPU code (`E_GPU_ONLY_TABLE`). Kernels touching `gpu hull` emit only into `compute.wgsl`. Read column offsets from `GPU_TABLES.<Name>.columns.<col>.relOffset`.
- **`@workgroup hull` & low-level GPU primitives (`hull >= 0.14.0`):** Declare workgroup-shared SRAM tables with `@workgroup hull Tile { w: [32]Vec4h, part: [512]f32 }` (`var<workgroup>`, 0 B Wasm RAM, 0 storage bindings, omitted from `structs.wgsl`/`HULL_LAYOUT`). Pair with `@builtin(local_invocation_index|local_invocation_id|global_invocation_id|workgroup_id|num_workgroups|subgroup_invocation_id|subgroup_size)` compute params (`u32`, or `Vec3u` for vec3 builtins; `hull-prover` seeds `local_invocation_index` to `[0, wg_total - 1]`), half-precision `f16`/`Vec2h`/`Vec3h`/`Vec4h` (auto-emits `enable f16;`), `workgroup_barrier()`/`storage_barrier()`, and `subgroup_add`/`subgroup_min`/`subgroup_max`/`subgroup_elect`/`subgroup_broadcast` (auto-emits `enable subgroups;`). Kernels using any of these emit only into `compute.wgsl` (0 B Wasm).
- **`@gpu_fn`:** GPU-only read-only WGSL helper callable from `@compute`, `@vertex`, `@fragment`, or another `@gpu_fn` (never CPU `action`/`@shared fn` -> `E_GPU_FN_CPU_CALL`; no `mut` tables -> `E_GPU_FN_MUT_TABLE`; no recursion -> `E_GPU_FN_RECURSION`). A `@compute fn` calling a `@gpu_fn` emits only into `compute.wgsl`.
- **Unused table stripping & reserved columns:** `compute.wgsl` and `render.wgsl` emit `<Table>Slab`/`<Table>Uniform` structs only for referenced tables; shader-referenced tables with WGSL §15.2/§15.3 reserved column names fail closed at `hull check` (`E_WGSL_RESERVED_COLUMN`).
- **GPU `@tune`:** annotate eligible 1D row-independent `@compute` kernels with `@tune` or `@tune(workgroup: [...], items: [...], vec: [1, 4])` to emit `_hull_items_*`, shared `_hull_body_<fn>`, loop-free `<fn>` + coarsened `<fn>_items` (when `defaultItems == 1` and `items` includes `> 1`), `<fn>_vec4` (eligible even when reading read-only tables at constant/computed non-`gid` indices), and `// @hull-tune-meta`, reflected by `hull check --wgsl --json` (`tune_spaces`) and `@hull-lang/vite` (`TUNE_SPACES`, marker-preserving minification) for `@hull-lang/sdk` `tuneComputeKernel`.

## Deterministic Bit-Exact Builtins
- `hash_u32(x: u32) -> u32`: bit-exact across Wasm, WGSL, and Rust.
- `rand_f32(seed: u32) -> f32`: `f32(hash_u32(seed) >> 8) / 16777216`, in `[0, 1)`.
- `wrapping_add`, `wrapping_mul`, `wrapping_sub`: `u32`/`i32` mod `2^32` with no `E_PROVER_OVERFLOW`.
- All three names are reserved; do not redeclare them.
