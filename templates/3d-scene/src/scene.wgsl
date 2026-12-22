// @hull-structs "./scene.hull"

@group(0) @binding(0) var<storage, read> cam: CameraSlab;
@group(0) @binding(1) var<storage, read> instances: InstancesSlab;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) face_uv: vec2<f32>,
  @location(3) hue: f32,
}

fn load_view_proj() -> mat4x4<f32> {
  return mat4x4<f32>(
    vec4<f32>(cam.view_proj[0], cam.view_proj[1], cam.view_proj[2], cam.view_proj[3]),
    vec4<f32>(cam.view_proj[4], cam.view_proj[5], cam.view_proj[6], cam.view_proj[7]),
    vec4<f32>(cam.view_proj[8], cam.view_proj[9], cam.view_proj[10], cam.view_proj[11]),
    vec4<f32>(cam.view_proj[12], cam.view_proj[13], cam.view_proj[14], cam.view_proj[15]),
  );
}

fn rotate_yx(v: vec3<f32>, rx: f32, ry: f32) -> vec3<f32> {
  let cx = cos(rx);
  let sx = sin(rx);
  let cy = cos(ry);
  let sy = sin(ry);
  let p1 = vec3<f32>(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
  return vec3<f32>(p1.x * cy + p1.z * sy, p1.y, -p1.x * sy + p1.z * cy);
}

fn hsv_albedo(h: f32) -> vec3<f32> {
  let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
  let rgb = clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
  return mix(vec3<f32>(0.22, 0.27, 0.36), rgb, 0.62);
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  let clamped = max(c, vec3<f32>(0.0));
  let lo = clamped * 12.92;
  let hi = 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> VsOut {
  var face_normals = array<vec3<f32>, 6>(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(-1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(0.0, 0.0, -1.0),
  );
  var face_tangents = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 0.0, -1.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(-1.0, 0.0, 0.0),
  );
  var face_bitangents = array<vec3<f32>, 6>(
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, -1.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
  );
  var quad_uv = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
  );

  let face = vid / 6u;
  let corner = quad_uv[vid % 6u];
  let n_local = face_normals[face];
  let t_local = face_tangents[face];
  let b_local = face_bitangents[face];
  let p_local = (n_local + t_local * corner.x + b_local * corner.y) * 0.5;

  let sc = instances.scale[iid];
  let rx = instances.rx[iid];
  let ry = instances.ry[iid];
  let center = vec3<f32>(instances.px[iid], instances.py[iid], instances.pz[iid]);

  let world_pos = center + rotate_yx(p_local * sc, rx, ry);
  let world_n = normalize(rotate_yx(n_local, rx, ry));
  let vp = load_view_proj();

  var out: VsOut;
  out.pos = vp * vec4<f32>(world_pos, 1.0);
  out.world_pos = world_pos;
  out.normal = world_n;
  out.face_uv = corner;
  out.hue = instances.hue[iid];
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let n = normalize(in.normal);
  let eye = vec3<f32>(cam.eye_x, cam.eye_y, cam.eye_z);
  let view_dir = normalize(eye - in.world_pos);

  let key_dir = normalize(vec3<f32>(0.62, 0.78, 0.45));
  let rim_dir = normalize(vec3<f32>(-0.72, 0.35, -0.58));

  let ndl_key = max(dot(n, key_dir), 0.0);
  let ndl_rim = max(dot(n, rim_dir), 0.0);
  let hemi_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
  let hemi = mix(vec3<f32>(0.08, 0.1, 0.15), vec3<f32>(0.28, 0.38, 0.52), hemi_t);

  let half_vec = normalize(key_dir + view_dir);
  let spec = pow(max(dot(n, half_vec), 0.0), 36.0);
  let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);

  let edge = max(abs(in.face_uv.x), abs(in.face_uv.y));
  let bevel = smoothstep(0.84, 0.99, edge);

  let base = hsv_albedo(in.hue);
  let lit = base * (hemi + vec3<f32>(1.35, 1.24, 1.12) * ndl_key + vec3<f32>(0.32, 0.55, 0.85) * ndl_rim)
    + vec3<f32>(0.42, 0.48, 0.58) * spec
    + vec3<f32>(0.18, 0.32, 0.52) * fresnel * 0.45
    + vec3<f32>(0.16, 0.2, 0.26) * bevel;

  let mapped = aces_tonemap(lit);
  return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
