# Render Shaders & WGSL Verification (`hull guide render`)

## Typed `.hull` Render Shaders (`render.wgsl`)
Author procedural/uniform/storage render pipelines directly in `.hull` (`--target=wasm` emits `render.wgsl`, imported via `.hull?render`):

```hull
uniform hull FrameU[1] {
  view_proj: Mat4
  cam_pos: Vec3
  time: f32
}

hull Transforms[32] {
  model: [32]Mat4
  color: [32]Vec4
}

@varying struct VsOut {
  @builtin(position) clip_pos: Vec4
  @location(0) wp: Vec3
  @location(1) color: Vec4
}

@vertex fn vs_main(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
  u: FrameU,
  t: Transforms,
) -> VsOut {
  let lp = Vec4(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.0, 1.0)
  let wp = t.model[ii & 31] * lp
  return VsOut(u.view_proj * wp, wp.xyz, t.color[ii & 31])
}

@fragment fn fs_main(fin: VsOut, @builtin(front_facing) front: bool, u: FrameU) -> Vec4 {
  let fw = fwidth(fin.wp.x) + abs(dpdx(fin.wp.y)) + abs(dpdy(fin.wp.z))
  if fin.color.a < 0.01 {
    discard
  }
  let k = if front {
    1.0
  } else {
    0.5
  }
  return Vec4(fin.color.rgb * k + Vec3((fw + u.time) * 0.0), fin.color.a)
}
```

- `uniform hull Name[1] { ... }` emits std140-aligned `<Name>Uniform` bound as `var<uniform>`.
- `@gpu_fn` marks a GPU-only WGSL helper that may read `hull`, `gpu hull`, and `uniform hull` tables (never emitted to Wasm and never callable from CPU `action`/`@shared fn` -> `E_GPU_FN_CPU_CALL`; `mut` table params, `@workgroup hull`, and atomics are compute-only -> `E_GPU_FN_STAGE` if reached from `@vertex`/`@fragment`). Table parameters are stripped from the WGSL signature and lowered to `_tbl_<Table>` module-scope bindings, with reachable tables added to `ENTRY_BINDINGS`. Direct or mutual recursion fails closed (`E_GPU_FN_RECURSION`).
- `@vertex fn` and `@fragment fn` call `@shared fn` and `@gpu_fn`, read `uniform hull` / `hull` / `gpu hull`, and support `fwidth`, `dpdx`, `dpdy` (fragment-only, including fragment-only `@gpu_fn` -> `E_GPU_FN_STAGE` if reached from `@vertex`/`@compute`), `discard`, `bitcast_u32`, `bitcast_f32`.
- Unused CPU tables are stripped from `render.wgsl` and `compute.wgsl`; tables referenced by any GPU shader cannot declare WGSL §15.2/§15.3 reserved column names (`active`, `filter`, `pass`, `type`, ...) -> `E_WGSL_RESERVED_COLUMN`.
- Keep complex texture/sampler/MRT shaders in explicit `.wgsl` files with `// @hull-structs`.

## Explicit `.wgsl` + `// @hull-structs`
Place `// @hull-structs "./sim.hull"` (or `"pkg/sim.hull"`) at the top of any `.wgsl` file. `@hull-lang/vite` injects compiler-emitted `structs.wgsl`, runs `hull check --wgsl --json`, and exports:
- `default` (combined WGSL source), `ENTRY_POINTS`, `BINDINGS`, `ENTRY_BINDINGS`, `STRUCT_SIZES`, `GPU_TABLES`, `FRAG_COSTS`.
- Pass `ENTRY_BINDINGS` into `createShaderBindGroup` / `createRenderBindGroup` from `@hull-lang/sdk` for compile-time binding key + resource kind checking.

## Offline Static WGSL Verifier (`hull check --wgsl`)
Runs in `<5 ms` with zero browser/GPU:
- Balanced delimiters, entry points, WGSL §15.3 reserved words, §13.3 duplicate bindings.
- Core limits (`<= 8` storage buffers, `<= 4` storage textures, `<= 12` uniforms), `read_write` storage texture formats (`r32uint`/`r32sint`/`r32float`), `derivative_uniformity`, `var<uniform>` alignment.
- Fragment perf budgets: `W_WGSL_FRAG_TAP_BUDGET` (`<= 16` unconditional / `<= 28` total taps), `W_WGSL_FRAG_LOOP_MAT_MUL`, `W_WGSL_FRAG_LOOP_SAMPLE` (`<= 4` loop taps or implicit-derivative samples in loops).
- Compute deadlock guard: `W_WGSL_SPIN_WAIT` flags unbounded atomic spin-wait loops reachable from `@compute` entry points (deadlocks GPUs without inter-workgroup forward-progress guarantees).
- Native Rust hosts: `hull check --wgsl --rust-out=bindings.rs <file.wgsl>` emits typed binding tables.
