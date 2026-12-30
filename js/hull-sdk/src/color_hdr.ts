// Zero-dependency HDR color conversions, IEEE-754 float16 decode, and AgX display transform.
// Matches pure-`.hull` `pbr_agx_tonemap` bit-closely for CPU/GPU parity during HDR accumulation.

/** Decodes an IEEE-754 binary16 (uint16) value into a JavaScript float64/float32 number. */
export function float16ToFloat32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x03ff;
  if (exp === 0) {
    return frac === 0 ? sign * 0 : sign * Math.pow(2, -14) * (frac / 1024);
  }
  if (exp === 31) {
    return frac === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

/** Exact IEC 61966-2-1 sRGB to scene-linear transfer. */
export function srgbToLinear(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

/** Exact IEC 61966-2-1 scene-linear to sRGB transfer. */
export function linearToSrgb(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

function agxDefaultContrastApprox(x: number): number {
  const x2 = x * x;
  const x4 = x2 * x2;
  return (
    15.5 * x4 * x2 -
    40.14 * x4 * x +
    31.96 * x4 -
    6.868 * x2 * x +
    0.4298 * x2 +
    0.1191 * x -
    0.00232
  );
}

/**
 * AgX filmic display transform (Troy Sobotka inset/outset matrices + 6th-order sigmoid).
 * Maps non-negative scene-linear RGB to display-referred linear RGB in `[0, 1]`,
 * naturally desaturating intense highlights without ACES hue skew.
 */
export function agxTonemapLinear(
  rIn: number,
  gIn: number,
  bIn: number,
  exposure = 1.0,
): readonly [number, number, number] {
  const e = Math.max(exposure, 0.0001);
  const r0 = Math.max(0, Number.isFinite(rIn) ? rIn * e : 0);
  const g0 = Math.max(0, Number.isFinite(gIn) ? gIn * e : 0);
  const b0 = Math.max(0, Number.isFinite(bIn) ? bIn * e : 0);

  // AgX inset matrix (column-major transpose applied to linear Rec.709 RGB)
  let r = 0.842479062253094 * r0 + 0.0784335999999992 * g0 + 0.0792237451477643 * b0;
  let g = 0.0423282422610123 * r0 + 0.878468636469772 * g0 + 0.0791661274605434 * b0;
  let b = 0.0423756549057051 * r0 + 0.0784336 * g0 + 0.879142973793104 * b0;

  // Log2 encoding over [-12.47393, 4.026069] EV
  const minEv = -12.47393;
  const maxEv = 4.026069;
  const invSpan = 1 / (maxEv - minEv);
  const enc = (v: number): number => {
    const lv = Math.log2(Math.max(v, 1e-10));
    return Math.max(0, Math.min(1, (lv - minEv) * invSpan));
  };
  r = agxDefaultContrastApprox(enc(r));
  g = agxDefaultContrastApprox(enc(g));
  b = agxDefaultContrastApprox(enc(b));

  // AgX outset matrix (inverse of inset; rows sum to ~1.0 so neutral white stays neutral)
  const or = 1.19687900512017 * r - 0.0980208811401368 * g - 0.0990297440797205 * b;
  const og = -0.0528968517574562 * r + 1.15190312990417 * g - 0.0989611768448433 * b;
  const ob = -0.0529716355144438 * r - 0.0980434501171241 * g + 1.15107367264116 * b;

  // Convert AgX display-curve output back to display-linear [0, 1]
  const c = (v: number): number => Math.pow(Math.max(0, Math.min(1, v)), 2.2);
  return [c(or), c(og), c(ob)];
}

/** AgX filmic display transform returning display-referred sRGB-encoded RGB in `[0, 1]`. */
export function agxTonemapSrgb(
  rIn: number,
  gIn: number,
  bIn: number,
  exposure = 1.0,
): readonly [number, number, number] {
  const [lr, lg, lb] = agxTonemapLinear(rIn, gIn, bIn, exposure);
  return [linearToSrgb(lr), linearToSrgb(lg), linearToSrgb(lb)];
}
