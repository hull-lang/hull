# Hull Language & SoA Memory (`hull guide language`)

## Locked LL(1) Syntax Rules
- **Zero `<...>` generics:** use `Handle(T)`, `[N]T`, `?T`, `Result(T, E)`.
- **Boolean operators:** `and`, `or`, `not` (never `&&`, `||`, `!`).
- **Explicit braces:** `{ ... }`, zero semicolons `;`, zero ternaries, zero exceptions, zero barrel files.
- **Formatting:** `hull fmt --write <files>` (zero style knobs; 80-col breathing room, sorted sets).
- **Modules:** `use "./math"` (relative) or `use "pkg/mod"` (via nearest `.config.hull` `packages`).

## Flat SoA Tables & Eviction
All state lowers to compile-time-bounded Struct-of-Arrays (SoA) linear memory shared bit-for-bit across Wasm, WGSL, and Native:

```hull
@budget(hull_kb: 32, tables: 2)

enum Phase {
  Idle
  Active
  Done
}

hull Bodies[256, lru] {
  pos: [256]Vec3
  vel: [256]Vec3
  phase: [256]Phase
  mass: [256]f32
}

@ephemeral hull Scratch[64, ring] {
  slot: [64]u32
}

pub action step(bodies: mut Bodies, dt: f32) effects pure {
  let n = bodies.len
  for i in 0..n {
    match bodies.phase[i] {
      Phase.Idle => {}
      Phase.Active => {
        bodies.pos[i] = bodies.pos[i] + bodies.vel[i] * dt
      }
      Phase.Done => {}
    }
  }
}
```

- **Eviction policies:** `reject` (default), `ring` (power-of-2 capacity), `lru` (generational handle eviction), `drop_newest`.
- **Generational `Handle(T)`:** entity references check generation tags on lookup so recycled rows never alias stale handles.
- **Exhaustive `match` & `W_BOOL_STATE_SOUP`:** model entity phases with `enum` + exhaustive `match`. Tables accumulating sprawling boolean flags trigger `W_BOOL_STATE_SOUP`.
- **`@ephemeral hull`:** scratch/render-only tables excluded from compiler-generated `hull_slab_hash()` and `hull_reset_authoritative()`.
- **Capacity-agnostic loops:** write library bounds against `Table.cap` (compile-time constant) and `Table.len` so `.config.hull` `capacities` overrides scale tables cleanly.

## Types, Units, Contracts & Inline Tests
- **Scalars:** `f32`, `f64`, `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `bool`.
- **Math:** `Vec2`, `Vec3`, `Vec4`, `Quat`, `Mat4`, `Aabb`.
- **Strings / buffers:** `Utf8(N)`, `Arena(N, ring)`.
- **Zero-cost dimensional units:** `@unit(Meters)`, `@unit(Seconds)`, `@unit(Rad)`, `@unit(Ratio)`.
- **Static contracts & budgets:** `requires(...)`, `ensures(...)`, `@budget(hull_kb: ..., hull_bytes: ..., tables: ..., machines: ...)` verified in `<5 ms` by `preventer` + `hull-prover`.
- **Inline tests:** `test "name" { ... }` blocks run via `hull test <file.hull>` (`fuzz` and `bench` blocks are parsed by the frontend but not executed by `hull test`).
