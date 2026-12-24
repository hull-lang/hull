export const TUNED_HULL_SRC = `hull Params[1] { dt: f32, damping: f32 }
hull Constants[16] { scale: [16]f32 }
hull Bodies[256] { alive: [256]u32, x: [256]f32, vx: [256]f32 }
@tune(workgroup: [32, 64, 128], items: [1, 2, 4], vec: [1, 4])
@compute(64)
fn integrate(i: u32, b: mut Bodies, p: Params, c: Constants) {
  if b.alive[i] == 0 { return }
  let v = b.vx[i] * p.damping * c.scale[3]
  b.vx[i] = v
  b.x[i] += v * p.dt
}
@tune(workgroup: [32, 64], items: [1, 2], vec: [1, 4])
@compute(64)
fn clamp_hp(i: u32, b: mut Bodies) {
  for k in 0..3 {
    if b.x[i] >= 5.0 { return }
    b.x[i] += 1.0
  }
}
`;
