// @hull-structs "./field.hull"

@group(0) @binding(0) var<storage, read> particles: ParticlesSlab;
@group(0) @binding(1) var<storage, read> params: ParamsSlab;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec3<f32>,
  @location(2) alpha: f32,
}

fn palette(t: f32, shift: f32) -> vec3<f32> {
  let a = vec3<f32>(0.42, 0.46, 0.56);
  let b = vec3<f32>(0.44, 0.42, 0.44);
  let c = vec3<f32>(1.0, 1.0, 1.0);
  let d = vec3<f32>(0.02 + shift, 0.24 + shift * 0.7, 0.54 + shift * 0.4);
  return max(a + b * cos(6.2831853 * (c * t + d)), vec3<f32>(0.02));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  let clamped = max(c, vec3<f32>(0.0));
  let lo = clamped * 12.92;
  let hi = 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

@vertex
fn vs_particle(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
  );
  let corner = corners[vid];
  let px = particles.px[iid];
  let py = particles.py[iid];
  let vx = particles.vx[iid];
  let vy = particles.vy[iid];
  let age = particles.age[iid];
  let energy = particles.energy[iid];

  let speed = max(length(vec2<f32>(vx, vy)), 0.001);
  let dir = vec2<f32>(vx, vy) / speed;
  let perp = vec2<f32>(-dir.y, dir.x);

  let radius = mix(0.0055, 0.014, clamp(energy, 0.0, 1.0));
  let stretch = 1.0 + clamp(speed * 0.85, 0.0, 2.2);
  let local_off = dir * (corner.x * radius * stretch) + perp * (corner.y * radius);

  let aspect = max(params.aspect, 0.25);
  let ndc = vec2<f32>((px + local_off.x) / aspect, py + local_off.y);

  let fade_in = smoothstep(0.0, 0.08, age);
  let fade_out = 1.0 - smoothstep(0.72, 1.0, age);
  let life = fade_in * fade_out;

  var out: VsOut;
  out.pos = vec4<f32>(ndc, 0.0, 1.0);
  out.uv = corner;
  out.color = palette(energy * 0.55 + age * 0.35, params.color_shift) * (0.65 + energy * 0.9);
  out.alpha = life * (0.32 + clamp(energy * 0.35, 0.0, 0.55));
  return out;
}

@fragment
fn fs_particle(in: VsOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.uv, in.uv);
  let halo = exp(-r2 * 4.2) * clamp(1.0 - r2, 0.0, 1.0);
  let core = exp(-r2 * 14.0);
  let mask = clamp(halo * 0.72 + core * 0.65, 0.0, 1.0);
  let linear_rgb = in.color * (0.7 + core * 0.9);
  let srgb = linear_to_srgb(linear_rgb);
  return vec4<f32>(srgb, mask * in.alpha);
}
