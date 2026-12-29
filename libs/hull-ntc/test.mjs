import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";
import {
  bakeBatchToHntc,
  bakePbrToHntc,
  decodeHntcGpu,
  detectPbrDirectoryMaps,
  loadDawnWebGpu,
  resolveHullBin,
} from "./baker.mjs";
import {
  decodeNtcMaterial,
  decodePng,
  encodeNtcMaterial,
  encodePng,
  evalPbrPsnr,
  evaluateNtcGridCpu,
  evaluateNtcMaterialCpu,
  extractGlbPbrMaterials,
  float16ToFloat32,
  float32ToFloat16,
  inspectNtcMaterial,
  linearToSrgb,
  NTC_COARSE_COUNT,
  NTC_DEFAULT_RES,
  NTC_FINE_COUNT,
  NTC_INT4_BYTES,
  NTC_INT8_BYTES,
  NTC_MLP_PARAMS,
  packPbrMapsToSlab,
  quantizeLatentScalar,
  srgbToLinear,
} from "./codec.mjs";

const ROOT = dirname(fileURLToPath(import.meta.url));
const HULL_BIN = resolveHullBin();
const TEST_TMP = join(ROOT, "dist/test_tmp");

let passed = 0;
async function test(name, fn) {
  await fn();
  passed += 1;
  console.log(`PASS [${passed}]: ${name}`);
}

function clamp(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

// ============================================================================
// 1. Static Prover, Formatter, Build & WGSL Audit Gates (Always Run)
// ============================================================================

await test("hull fmt --check & hull check pass with 0 errors and 0 warnings on all .hull files", () => {
  execFileSync(HULL_BIN, ["fmt", "--check", "src/ntc_train_math.hull", "src/ntc_train.hull", "src/ntc_eval.hull"], {
    cwd: ROOT,
    encoding: "utf8",
  });
  for (const src of ["src/ntc_train.hull", "src/ntc_eval.hull"]) {
    const out = execFileSync(HULL_BIN, ["check", src], { cwd: ROOT, encoding: "utf8" });
    assert(!out.includes("warning["), `Unexpected warning on ${src}:\n${out}`);
  }
});

await test("hull build & hull check --wgsl --json verify <=16 KiB SRAM, f16, storageBarrier in adam_mlp, and 0 _pad0", () => {
  execFileSync(HULL_BIN, ["build", "src/ntc_train.hull", "--target=wasm", "--format=esm", "--out=dist/ntc_train"], {
    cwd: ROOT,
    encoding: "utf8",
  });
  execFileSync(HULL_BIN, ["build", "src/ntc_eval.hull", "--target=wasm", "--format=esm", "--out=dist/ntc_eval"], {
    cwd: ROOT,
    encoding: "utf8",
  });

  const wgslFiles = ["dist/ntc_train/compute.wgsl", "dist/ntc_eval/compute.wgsl"];
  const rawJson = execFileSync(HULL_BIN, ["check", "--wgsl", "--json", ...wgslFiles], {
    cwd: ROOT,
    encoding: "utf8",
  });
  const reports = JSON.parse(rawJson);
  assert.equal(reports.length, 2);

  const [trainRep, evalRep] = reports;
  assert.equal(trainRep.ok, true, `ntc_train WGSL check failed: ${JSON.stringify(trainRep.diagnostics)}`);
  assert.equal(trainRep.enable_f16, true, "ntc_train must auto-emit enable f16;");
  assert(trainRep.workgroup_bytes <= 16384, `ntc_train SRAM ${trainRep.workgroup_bytes}B > 16384B`);
  assert.equal(trainRep.workgroup_bytes, 15760, `ntc_train SRAM ${trainRep.workgroup_bytes}B != 15760B`);

  assert.equal(evalRep.ok, true, `ntc_eval WGSL check failed: ${JSON.stringify(evalRep.diagnostics)}`);
  assert.equal(evalRep.enable_f16, true, "ntc_eval must auto-emit enable f16;");
  assert.equal(evalRep.diagnostics.length, 0, `ntc_eval diagnostics: ${JSON.stringify(evalRep.diagnostics)}`);
  assert.equal(evalRep.workgroup_bytes, 3472, `ntc_eval SRAM ${evalRep.workgroup_bytes}B != 3472B`);
  assert(evalRep.compute_costs[0].peak_live_scalars <= 64, `ntc_eval peak_live_scalars > 64`);

  const trainWgsl = readFileSync(join(ROOT, wgslFiles[0]), "utf8");
  const evalWgsl = readFileSync(join(ROOT, wgslFiles[1]), "utf8");
  assert(!trainWgsl.includes("_pad0"), "ntc_train must have 0 _pad0 padding fields");
  assert(!evalWgsl.includes("_pad0"), "ntc_eval must have 0 _pad0 padding fields");
  const adamMlpSection = trainWgsl.slice(trainWgsl.indexOf("fn ntc_adam_mlp"));
  assert(
    adamMlpSection.includes("storageBarrier();"),
    "ntc_adam_mlp must synchronize st.step[wid] read/write with storageBarrier()",
  );
});

// ============================================================================
// 2. HNTC v1 Codec, Quantization, CPU Evaluator, PNG & GLB 2.0 Unit Tests
// ============================================================================

await test("IEEE-754 f16, WGSL ties-to-even quantization, HNTC v1 codec & bit-identical CPU grid evaluator", () => {
  assert.equal(float16ToFloat32(float32ToFloat16(0)), 0);
  assert.equal(float16ToFloat32(float32ToFloat16(1.0)), 1.0);
  assert.equal(float16ToFloat32(float32ToFloat16(-0.5)), -0.5);
  assert(Math.abs(float16ToFloat32(float32ToFloat16(0.33333334)) - 0.333251953125) < 1e-7);

  // WGSL f32 round() ties-to-even boundary check (-1e-8 rounds to 1.0*7.5=7.5->8 for INT4 and 127.5->128 for INT8)
  assert.equal(quantizeLatentScalar(-1e-8, 15), 8);
  assert.equal(quantizeLatentScalar(-1e-8, 255), 128);
  assert.equal(quantizeLatentScalar(-1.0, 15), 0);
  assert.equal(quantizeLatentScalar(1.0, 15), 15);

  for (const mode of ["int4", "int8"]) {
    const weightsF16 = new Uint16Array(NTC_MLP_PARAMS);
    for (let i = 0; i < NTC_MLP_PARAMS; i++) weightsF16[i] = float32ToFloat16(((i % 19) - 9) * 0.05);
    const maxQ = mode === "int8" ? 255 : 15;
    const coarseLatents = new Uint8Array(NTC_COARSE_COUNT);
    const fineLatents = new Uint8Array(NTC_FINE_COUNT);
    for (let i = 0; i < NTC_COARSE_COUNT; i++) coarseLatents[i] = (i * 7 + 3) % (maxQ + 1);
    for (let i = 0; i < NTC_FINE_COUNT; i++) fineLatents[i] = (i * 11 + 5) % (maxQ + 1);

    const blob = encodeNtcMaterial({
      mode,
      coarseScale: Math.fround(2 / maxQ),
      coarseMin: -1.0,
      fineScale: Math.fround(2 / maxQ),
      fineMin: -1.0,
      weightsF16,
      coarseLatents,
      fineLatents,
    });
    assert.equal(blob.byteLength, mode === "int8" ? NTC_INT8_BYTES : NTC_INT4_BYTES);
    for (let b = 40; b < 64; b++) assert.equal(blob[b], 0, `header byte ${b} must be 0`);

    const dec = decodeNtcMaterial(blob);
    assert.equal(dec.mode, mode);
    assert.equal(dec.coarseMin, -1.0);
    assert.deepEqual(dec.weightsF16, weightsF16);
    assert.deepEqual(dec.coarseLatents, coarseLatents);
    assert.deepEqual(dec.fineLatents, fineLatents);

    // Exact bit-identical parity between evaluateNtcGridCpu and evaluateNtcMaterialCpu
    const grid = evaluateNtcGridCpu(dec, 16, 16);
    for (let py = 0; py < 16; py++) {
      for (let px = 0; px < 16; px++) {
        const ref = evaluateNtcMaterialCpu(dec, (px + 0.5) / 16, (py + 0.5) / 16);
        const o = (py * 16 + px) * 8;
        assert.equal(grid.slab[o + 0], Math.fround(ref.albedo[0]));
        assert.equal(grid.slab[o + 1], Math.fround(ref.albedo[1]));
        assert.equal(grid.slab[o + 2], Math.fround(ref.albedo[2]));
        assert.equal(grid.slab[o + 5], Math.fround(ref.ao));
        assert.equal(grid.slab[o + 6], Math.fround(ref.roughness));
        assert.equal(grid.slab[o + 7], Math.fround(ref.metallic));
      }
    }

    const info = inspectNtcMaterial(blob);
    assert.equal(info.magic, "HNTC");
    assert.equal(info.version, 1);
    assert.equal(info.mlpParams, NTC_MLP_PARAMS);
  }

  assert.throws(() => decodeNtcMaterial(new Uint8Array(10)), /too short/);
  assert.throws(() => decodeNtcMaterial(new Uint8Array(NTC_INT4_BYTES)), /Invalid NTC blob magic/);
});

function makePngChunkRaw(type, data) {
  const crcTbl = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let v = n;
    for (let k = 0; k < 8; k++) v = v & 1 ? 0xedb88320 ^ (v >>> 1) : v >>> 1;
    crcTbl[n] = v >>> 0;
  }
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  let c = 0xffffffff;
  for (let i = 0; i < body.length; i++) c = crcTbl[(c ^ body[i]) & 0xff] ^ (c >>> 8);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE((c ^ 0xffffffff) >>> 0, 0);
  return Buffer.concat([len, body, crc]);
}

function makeFilteredRgbaPng(width, height, rgba, filterType) {
  const bpp = 4;
  const rowBytes = width * bpp;
  const raw = Buffer.alloc(height * (1 + rowBytes));
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; y < height; y++) {
    const dst = y * (1 + rowBytes);
    raw[dst] = filterType;
    for (let i = 0; i < rowBytes; i++) {
      const cur = rgba[y * rowBytes + i];
      const a = i >= bpp ? rgba[y * rowBytes + i - bpp] : 0;
      const b = y > 0 ? rgba[(y - 1) * rowBytes + i] : 0;
      const c = y > 0 && i >= bpp ? rgba[(y - 1) * rowBytes + i - bpp] : 0;
      let enc = cur;
      if (filterType === 1) enc = (cur - a) & 0xff;
      else if (filterType === 2) enc = (cur - b) & 0xff;
      else if (filterType === 3) enc = (cur - ((a + b) >>> 1)) & 0xff;
      else if (filterType === 4) enc = (cur - paeth(a, b, c)) & 0xff;
      raw[dst + 1 + i] = enc;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = 6;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    makePngChunkRaw("IHDR", ihdr),
    makePngChunkRaw("IDAT", deflateSync(raw)),
    makePngChunkRaw("IEND", Buffer.alloc(0)),
  ]);
}

await test("pure-JS PNG codec: filters 0..4, plain arrays, tRNS gray/RGB, CRC/IEND/budget checks & linear albedo filtering", () => {
  const w = 13, h = 11;
  const rgba = new Uint8Array(w * h * 4);
  const rgb = new Uint8Array(w * h * 3);
  const gray = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const r = (x * 19 + y * 7) & 0xff;
      const g = (x * 5 + y * 23) & 0xff;
      const b = (x * 11 + y * 13) & 0xff;
      const a = ((x + y) * 17) & 0xff;
      rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = a;
      rgb[i * 3] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b;
      gray[i] = r;
    }
  }

  for (let filter = 0; filter <= 4; filter++) {
    const dec = decodePng(makeFilteredRgbaPng(w, h, rgba, filter));
    assert.equal(dec.width, w);
    assert.equal(dec.height, h);
    assert.deepEqual(dec.rgba, rgba, `filter ${filter} round-trip mismatch`);
  }

  // Plain JS array input to encodePng
  const plainPng = encodePng(2, 1, [255, 0, 128, 255, 10, 20, 30, 255], 4);
  const plainDec = decodePng(plainPng);
  assert.deepEqual(Array.from(plainDec.rgba), [255, 0, 128, 255, 10, 20, 30, 255]);

  // Grayscale tRNS transparency key
  const grayPng = encodePng(1, 1, Uint8Array.of(87), 1);
  const trnsChunk = makePngChunkRaw("tRNS", Buffer.from([0x00, 87]));
  const grayWithTrns = Buffer.concat([grayPng.subarray(0, 33), trnsChunk, grayPng.subarray(33)]);
  assert.deepEqual(Array.from(decodePng(grayWithTrns).rgba), [87, 87, 87, 0]);

  // Corrupted CRC rejected
  const badCrc = Buffer.from(plainPng);
  badCrc[badCrc.length - 1] ^= 0xff;
  assert.throws(() => decodePng(badCrc), /CRC mismatch/);

  // Missing IEND rejected
  const noIend = plainPng.subarray(0, plainPng.length - 12);
  assert.throws(() => decodePng(noIend), /missing IEND/);

  // Zip bomb / excess inflate rejected
  const bombIhdr = Buffer.alloc(13);
  bombIhdr.writeUInt32BE(1, 0);
  bombIhdr.writeUInt32BE(1, 4);
  bombIhdr[8] = 8;
  bombIhdr[9] = 6;
  const bombPng = Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    makePngChunkRaw("IHDR", bombIhdr),
    makePngChunkRaw("IDAT", deflateSync(Buffer.alloc(1024))),
    makePngChunkRaw("IEND", Buffer.alloc(0)),
  ]);
  assert.throws(() => decodePng(bombPng), /inflate failed|budget|mismatch/i);

  // Linear-space albedo downsampling (2x2 black/white checkerboard -> 0.500 linear, NOT 0.216 sRGB-averaged)
  const checker = new Uint8Array([
    0, 0, 0, 255, 255, 255, 255, 255,
    255, 255, 255, 255, 0, 0, 0, 255,
  ]);
  const slab1 = packPbrMapsToSlab({ albedo: { width: 2, height: 2, rgba: checker }, res: 1, albedoIsSrgb: true });
  assert(Math.abs(slab1[0] - 0.5) < 1e-5, `Expected 0.5 linear albedo after 2x2 downsample, got ${slab1[0]}`);
});

function buildSyntheticGlb(materialsSpec, mutateGltf) {
  const binChunks = [];
  const bufferViews = [];
  const images = [];
  const textures = [];
  const materials = [];
  let binOffset = 0;

  const pushPngBufferView = (pngBuf, useDataUri = false) => {
    const imgIdx = images.length;
    if (useDataUri) {
      images.push({ mimeType: "image/png", uri: `data:image/png;base64,${pngBuf.toString("base64")}` });
    } else {
      const paddedLen = (pngBuf.byteLength + 3) & ~3;
      const padded = Buffer.alloc(paddedLen);
      pngBuf.copy(padded, 0);
      const bvIdx = bufferViews.length;
      bufferViews.push({ buffer: 0, byteOffset: binOffset, byteLength: pngBuf.byteLength });
      binChunks.push(padded);
      binOffset += paddedLen;
      images.push({ mimeType: "image/png", bufferView: bvIdx });
    }
    const texIdx = textures.length;
    textures.push({ source: imgIdx });
    return texIdx;
  };

  for (const m of materialsSpec) {
    const mat = { name: m.name, pbrMetallicRoughness: {} };
    if (m.baseColorFactor) mat.pbrMetallicRoughness.baseColorFactor = m.baseColorFactor;
    if (typeof m.roughnessFactor === "number") mat.pbrMetallicRoughness.roughnessFactor = m.roughnessFactor;
    if (typeof m.metallicFactor === "number") mat.pbrMetallicRoughness.metallicFactor = m.metallicFactor;
    if (m.albedoPng) {
      mat.pbrMetallicRoughness.baseColorTexture = {
        index: pushPngBufferView(m.albedoPng, m.useDataUri),
        ...(m.albedoExtensions ? { extensions: m.albedoExtensions } : {}),
      };
    }
    if (m.ormPng) {
      const ormTex = pushPngBufferView(m.ormPng, false);
      mat.pbrMetallicRoughness.metallicRoughnessTexture = { index: ormTex };
      if (m.shareOcclusionWithOrm) mat.occlusionTexture = { index: ormTex, strength: 1.0 };
    }
    if (m.normalPng) mat.normalTexture = { index: pushPngBufferView(m.normalPng, false), scale: 1.0 };
    if (m.aoPng && !m.shareOcclusionWithOrm) mat.occlusionTexture = { index: pushPngBufferView(m.aoPng, false), strength: 1.0 };
    materials.push(mat);
  }

  const binBuf = Buffer.concat(binChunks);
  const gltf = {
    asset: { version: "2.0", generator: "hull-ntc-test" },
    buffers: binBuf.byteLength > 0 ? [{ byteLength: binBuf.byteLength }] : [],
    bufferViews,
    images,
    textures,
    materials,
  };
  if (mutateGltf) mutateGltf(gltf);
  let jsonStr = JSON.stringify(gltf);
  while (Buffer.byteLength(jsonStr, "utf8") % 4 !== 0) jsonStr += " ";
  const jsonBuf = Buffer.from(jsonStr, "utf8");
  const totalLen = 12 + 8 + jsonBuf.byteLength + (binBuf.byteLength > 0 ? 8 + binBuf.byteLength : 0);
  const glb = Buffer.alloc(totalLen);
  glb.writeUInt32LE(0x46546c67, 0);
  glb.writeUInt32LE(2, 4);
  glb.writeUInt32LE(totalLen, 8);
  glb.writeUInt32LE(jsonBuf.byteLength, 12);
  glb.writeUInt32LE(0x4e4f534a, 16);
  jsonBuf.copy(glb, 20);
  if (binBuf.byteLength > 0) {
    const bh = 20 + jsonBuf.byteLength;
    glb.writeUInt32LE(binBuf.byteLength, bh);
    glb.writeUInt32LE(0x004e4942, bh + 4);
    binBuf.copy(glb, bh + 8);
  }
  return glb;
}

await test("GLB 2.0 extractor: embedded/data-URI PNGs, collision-free deduplication, strict ref & transform checks", () => {
  const solidPng = (r, g, b) => {
    const px = new Uint8Array(4 * 4 * 4);
    for (let i = 0; i < 16; i++) {
      px[i * 4] = r; px[i * 4 + 1] = g; px[i * 4 + 2] = b; px[i * 4 + 3] = 255;
    }
    return encodePng(4, 4, px, 4);
  };
  const glb = buildSyntheticGlb([
    {
      name: "Stone",
      albedoPng: solidPng(200, 100, 50),
      normalPng: solidPng(128, 128, 255),
      ormPng: solidPng(230, 80, 240),
      shareOcclusionWithOrm: true,
      roughnessFactor: 1.0,
      metallicFactor: 1.0,
    },
    {
      name: "Stone",
      albedoPng: solidPng(60, 180, 90),
      useDataUri: true,
      roughnessFactor: 0.42,
      metallicFactor: 0.15,
    },
    {
      name: "Stone_2",
      baseColorFactor: [0.5, 0.5, 0.5, 1.0],
      roughnessFactor: 0.7,
      metallicFactor: 0.0,
    },
  ]);

  const mats = extractGlbPbrMaterials(glb);
  assert.equal(mats.length, 3);
  assert.equal(new Set(mats.map((m) => m.name)).size, 3, "GLB material slugs must never collide");
  assert.deepEqual(mats.map((m) => m.name), ["stone", "stone_2", "stone_2_2"]);

  const slab0 = packPbrMapsToSlab({ ...mats[0].maps, factors: mats[0].factors, res: 8 });
  assert(Math.abs(slab0[0] - srgbToLinear(200 / 255)) < 1e-3);
  assert(Math.abs(slab0[5] - 230 / 255) < 1e-2);
  assert(Math.abs(slab0[6] - 80 / 255) < 1e-2);
  assert(Math.abs(slab0[7] - 240 / 255) < 1e-2);

  const slab1 = packPbrMapsToSlab({ ...mats[1].maps, factors: mats[1].factors, res: 8 });
  assert(Math.abs(slab1[6] - 0.42) < 1e-3);
  assert(Math.abs(slab1[7] - 0.15) < 1e-3);

  // Invalid texture reference must throw instead of falling back silently
  const badRefGlb = buildSyntheticGlb([{ name: "Broken" }], (gltf) => {
    gltf.materials[0].pbrMetallicRoughness.baseColorTexture = { index: 99 };
  });
  assert.throws(() => extractGlbPbrMaterials(badRefGlb), /invalid index 99/);

  // Non-identity KHR_texture_transform must throw explicitly
  const xformGlb = buildSyntheticGlb([
    {
      name: "Tiled",
      albedoPng: solidPng(128, 128, 128),
      albedoExtensions: { KHR_texture_transform: { scale: [2, 2] } },
    },
  ]);
  assert.throws(() => extractGlbPbrMaterials(xformGlb), /KHR_texture_transform/);
});

await test("PBR folder auto-detection never misclassifies NormalGL as ORM and keeps metallic=0 when absent", () => {
  const dir = join(TEST_TMP, "detect_test");
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const flatNrm = new Uint8Array(2 * 2 * 4);
  for (let i = 0; i < 4; i++) {
    flatNrm[i * 4] = 128; flatNrm[i * 4 + 1] = 128; flatNrm[i * 4 + 2] = 255; flatNrm[i * 4 + 3] = 255;
  }
  const tiny = encodePng(2, 2, new Uint8Array(16).fill(180), 4);
  writeFileSync(join(dir, "Bricks051_1K_Color.png"), tiny);
  writeFileSync(join(dir, "Bricks051_1K_NormalDX.png"), encodePng(2, 2, flatNrm, 4));
  writeFileSync(join(dir, "Bricks051_1K_NormalGL.png"), encodePng(2, 2, flatNrm, 4));
  writeFileSync(join(dir, "Bricks051_1K_Roughness.png"), tiny);
  writeFileSync(join(dir, "Bricks051_1K_AmbientOcclusion.png"), tiny);

  const maps = detectPbrDirectoryMaps(dir);
  assert(maps.albedo?.endsWith("Bricks051_1K_Color.png"));
  assert(maps.normal?.endsWith("Bricks051_1K_NormalGL.png"));
  assert(maps.roughness?.endsWith("Bricks051_1K_Roughness.png"));
  assert(maps.ao?.endsWith("Bricks051_1K_AmbientOcclusion.png"));
  assert.equal(maps.orm, null, "NormalGL must NEVER match as ORM");
  assert.equal(maps.metallic, null);

  const slab = packPbrMapsToSlab({
    albedo: decodePng(readFileSync(maps.albedo)),
    normal: decodePng(readFileSync(maps.normal)),
    roughness: decodePng(readFileSync(maps.roughness)),
    ao: decodePng(readFileSync(maps.ao)),
    orm: null,
    metallic: null,
    res: 4,
  });
  assert.equal(slab[7], 0.0, "Absent metallic map must remain 0.0 (not inherit normal Z=1.0)");
  rmSync(dir, { recursive: true, force: true });
});

await test("CLI rejects malformed flags, non-integer --steps, extra positionals & .glb with map overrides", () => {
  const runBad = (args) => spawnSync(process.execPath, ["cli.mjs", ...args], { cwd: ROOT, encoding: "utf8" });
  const r1 = runBad(["bake", "/nonexistent", "--steps", "1e3"]);
  assert.notEqual(r1.status, 0);
  assert(/Invalid --steps/.test(r1.stderr));

  const r2 = runBad(["bake", "/nonexistent", "--typo", "no"]);
  assert.notEqual(r2.status, 0);
  assert(/Unknown flag --typo/.test(r2.stderr));

  const r3 = runBad(["bake", "model.glb", "--albedo", "a.png"]);
  assert.notEqual(r3.status, 0);
  assert(/cannot be combined with \.glb/.test(r3.stderr));

  const r4 = runBad(["inspect", "a.hntc", "extra.hntc"]);
  assert.notEqual(r4.status, 0);
  assert(/Unexpected extra/.test(r4.stderr));
});

await test("decodeHntcGpu rejects res > 512 before allocating GPU buffers", async () => {
  const weightsF16 = new Uint16Array(NTC_MLP_PARAMS);
  const blob = encodeNtcMaterial({
    mode: "int4",
    coarseScale: 2 / 15,
    coarseMin: -1,
    fineScale: 2 / 15,
    fineMin: -1,
    weightsF16,
    coarseLatents: new Uint8Array(NTC_COARSE_COUNT),
    fineLatents: new Uint8Array(NTC_FINE_COUNT),
  });
  await assert.rejects(() => decodeHntcGpu(blob, { res: 513 }), /integer res in \[1, 512\]/);
  await assert.rejects(() => decodeHntcGpu(blob, { res: 0 }), /integer res in \[1, 512\]/);
});

// ============================================================================
// 3. Procedural PBR Test Material Generator (HNTC v1 Channel Order)
// ============================================================================

function makeProceduralBrickSlab(res = NTC_DEFAULT_RES) {
  const count = res * res;
  const h = new Float32Array(count);
  const slab = new Float32Array(count * 8);
  const frac = (x) => x - Math.floor(x);

  for (let y = 0; y < res; y++) {
    const vv = y / res;
    const rowId = Math.floor(vv * 12);
    const sv = frac(vv * 12);
    for (let x = 0; x < res; x++) {
      const uu = x / res;
      const su = frac(uu * 6 + 0.5 * (rowId % 2));
      const mx = Math.min(su, 1 - su);
      const my = Math.min(sv, 1 - sv);
      const mEdge = Math.min(mx / 0.06, my / 0.1);
      const mortar = clamp(1 - mEdge, 0, 1);
      const n1 = 0.5 * Math.sin(uu * 6 * Math.PI + Math.cos(vv * 8 * Math.PI)) * Math.cos(vv * 10 * Math.PI);
      const n2 = 0.3 * Math.sin(uu * 14 * Math.PI - vv * 12 * Math.PI);
      const idx = y * res + x;
      h[idx] = clamp((1 - mortar) * (0.68 + 0.12 * n1 + 0.05 * n2) + mortar * (0.2 + 0.04 * n2), 0, 1);
      const bv = Math.sin(rowId * 3.7 + Math.floor(uu * 6 + 0.5 * (rowId % 2)) * 7.1) * 0.07;
      const o = idx * 8;
      slab[o + 0] = clamp((1 - mortar) * (0.56 + bv + 0.06 * n1) + mortar * (0.62 + 0.04 * n2), 0, 1);
      slab[o + 1] = clamp((1 - mortar) * (0.22 + 0.4 * bv + 0.04 * n1) + mortar * (0.59 + 0.04 * n2), 0, 1);
      slab[o + 2] = clamp((1 - mortar) * (0.15 + 0.03 * n1) + mortar * (0.53 + 0.04 * n2), 0, 1);
      slab[o + 5] = clamp(1.0 - 0.42 * mortar + 0.06 * n1, 0.25, 1.0);
      slab[o + 6] = clamp(0.72 + 0.18 * mortar + 0.06 * n2, 0.12, 1.0);
      slab[o + 7] = 0.0;
    }
  }
  for (let y = 0; y < res; y++) {
    const ym = (y + res - 1) % res;
    const yp = (y + 1) % res;
    for (let x = 0; x < res; x++) {
      const xm = (x + res - 1) % res;
      const xp = (x + 1) % res;
      const dhx = (h[y * res + xp] - h[y * res + xm]) * 14.0;
      const dhy = (h[yp * res + x] - h[ym * res + x]) * 14.0;
      const invLen = 1 / Math.sqrt(dhx * dhx + dhy * dhy + 1);
      const o = (y * res + x) * 8;
      slab[o + 3] = clamp(-dhx * invLen * 0.5 + 0.5, 0, 1);
      slab[o + 4] = clamp(-dhy * invLen * 0.5 + 0.5, 0, 1);
    }
  }
  return slab;
}

function makeProceduralMetalSlab(res = NTC_DEFAULT_RES) {
  const count = res * res;
  const h = new Float32Array(count);
  const slab = new Float32Array(count * 8);
  const frac = (x) => x - Math.floor(x);
  for (let y = 0; y < res; y++) {
    const vv = y / res;
    const gv = frac(vv * 4);
    for (let x = 0; x < res; x++) {
      const uu = x / res;
      const gu = frac(uu * 4);
      const seam = gu < 0.025 || gu > 0.975 || gv < 0.025 || gv > 0.975 ? 1 : 0;
      const n1 = Math.sin(uu * 6 * Math.PI + 0.5) * Math.cos(vv * 6 * Math.PI - 0.3);
      const n2 = Math.sin(uu * 12 * Math.PI + vv * 10 * Math.PI) * 0.5;
      const rust = clamp((n1 + 0.45 * n2 - 0.1) * 2.4, 0, 1);
      const idx = y * res + x;
      h[idx] = clamp(0.6 - 0.35 * seam + 0.05 * n2 - 0.06 * rust, 0, 1);
      const o = idx * 8;
      slab[o + 0] = clamp((1 - rust) * (0.54 + 0.05 * n2) + rust * (0.44 + 0.06 * n1), 0, 1);
      slab[o + 1] = clamp((1 - rust) * (0.58 + 0.05 * n2) + rust * (0.20 + 0.04 * n1), 0, 1);
      slab[o + 2] = clamp((1 - rust) * (0.64 + 0.05 * n2) + rust * (0.09 + 0.03 * n1), 0, 1);
      slab[o + 5] = clamp(1.0 - 0.5 * seam - 0.1 * rust, 0.2, 1.0);
      slab[o + 6] = clamp(0.22 + 0.62 * rust + 0.12 * seam, 0.08, 1.0);
      slab[o + 7] = clamp(0.95 * (1 - rust) * (1 - seam), 0, 1);
    }
  }
  for (let y = 0; y < res; y++) {
    const ym = (y + res - 1) % res;
    const yp = (y + 1) % res;
    for (let x = 0; x < res; x++) {
      const xm = (x + res - 1) % res;
      const xp = (x + 1) % res;
      const dhx = (h[y * res + xp] - h[y * res + xm]) * 14.0;
      const dhy = (h[yp * res + x] - h[ym * res + x]) * 14.0;
      const invLen = 1 / Math.sqrt(dhx * dhx + dhy * dhy + 1);
      const o = (y * res + x) * 8;
      slab[o + 3] = clamp(-dhx * invLen * 0.5 + 0.5, 0, 1);
      slab[o + 4] = clamp(-dhy * invLen * 0.5 + 0.5, 0, 1);
    }
  }
  return slab;
}

// ============================================================================
// 4. Optional Dawn WebGPU Bake, HNTC v1 Parity, Leak Guard & CLI E2E Tests
// ============================================================================

let hasDawn = false;
try {
  await loadDawnWebGpu();
  hasDawn = true;
} catch (err) {
  if (process.env.HULL_DAWN_WEBGPU_PATH) {
    throw new Error(`HULL_DAWN_WEBGPU_PATH is set (${process.env.HULL_DAWN_WEBGPU_PATH}) but failed to load: ${err.message}`);
  }
  hasDawn = false;
}

if (hasDawn) {
  const brickSlab = makeProceduralBrickSlab(NTC_DEFAULT_RES);
  const metalSlab = makeProceduralMetalSlab(NTC_DEFAULT_RES);

  await test("Dawn GPU INT4 parallel bake hits high relit PSNR (>35 dB brick, >27.5 dB sharp-seam metal), 0 GPU leaks, and matches CPU reference", async () => {
    const batch = await bakeBatchToHntc(
      [
        { name: "weathered_brick", slab: brickSlab },
        { name: "oxidized_metal", slab: metalSlab },
      ],
      { mode: "int4", steps: 1500 },
    );
    assert.equal(batch.gpuLeaks, 0, "Expected 0 GPU leaks");
    assert.equal(batch.materials.length, 2);

    const minRelitByName = { weathered_brick: 35.0, oxidized_metal: 27.5 };
    for (const mat of batch.materials) {
      assert.equal(mat.blob.byteLength, NTC_INT4_BYTES);
      console.log(
        `  [INT4] ${mat.name}: ${mat.blob.byteLength} B, ${mat.bakeMs} ms/mat, relit=${mat.metrics.relitPsnr} dB, ch=${mat.metrics.chPsnr} dB, alb=${mat.metrics.albPsnr} dB, nrm=${mat.metrics.normalPsnr} dB, orm=${mat.metrics.ormPsnr} dB`,
      );
      const minRelit = minRelitByName[mat.name] ?? 30.0;
      assert(
        mat.metrics.relitPsnr >= minRelit,
        `${mat.name} INT4 relit PSNR ${mat.metrics.relitPsnr} dB < ${minRelit} dB`,
      );

      const decoded = decodeNtcMaterial(mat.blob);
      let maxDiff = 0;
      let maxByteDiff = 0;
      for (let i = 0; i < 64; i++) {
        const px = (i * 53 + 7) & 511;
        const py = (i * 97 + 13) & 511;
        const u = (px + 0.5) / NTC_DEFAULT_RES;
        const v = (py + 0.5) / NTC_DEFAULT_RES;
        const cpu = evaluateNtcMaterialCpu(decoded, u, v);
        const pix = py * NTC_DEFAULT_RES + px;
        const o = pix * 8;
        const p4 = pix * 4;
        const diffs = [
          Math.abs(mat.decodedSlab[o + 0] - cpu.albedo[0]),
          Math.abs(mat.decodedSlab[o + 1] - cpu.albedo[1]),
          Math.abs(mat.decodedSlab[o + 2] - cpu.albedo[2]),
          Math.abs((mat.decodedSlab[o + 3] * 2 - 1) - cpu.normal[0]),
          Math.abs((mat.decodedSlab[o + 4] * 2 - 1) - cpu.normal[1]),
          Math.abs(mat.decodedSlab[o + 5] - cpu.ao),
          Math.abs(mat.decodedSlab[o + 6] - cpu.roughness),
          Math.abs(mat.decodedSlab[o + 7] - cpu.metallic),
        ];
        for (const d of diffs) if (d > maxDiff) maxDiff = d;

        const bDiffs = [
          Math.abs(mat.albedoRgba[p4 + 0] - Math.round(linearToSrgb(cpu.albedo[0]) * 255)),
          Math.abs(mat.albedoRgba[p4 + 1] - Math.round(linearToSrgb(cpu.albedo[1]) * 255)),
          Math.abs(mat.albedoRgba[p4 + 2] - Math.round(linearToSrgb(cpu.albedo[2]) * 255)),
          Math.abs(mat.normalRgba[p4 + 0] - Math.round((cpu.normal[0] * 0.5 + 0.5) * 255)),
          Math.abs(mat.normalRgba[p4 + 1] - Math.round((cpu.normal[1] * 0.5 + 0.5) * 255)),
          Math.abs(mat.normalRgba[p4 + 2] - Math.round((cpu.normal[2] * 0.5 + 0.5) * 255)),
          Math.abs(mat.ormRgba[p4 + 0] - Math.round(cpu.ao * 255)),
          Math.abs(mat.ormRgba[p4 + 1] - Math.round(cpu.roughness * 255)),
          Math.abs(mat.ormRgba[p4 + 2] - Math.round(cpu.metallic * 255)),
        ];
        for (const bd of bDiffs) if (bd > maxByteDiff) maxByteDiff = bd;
      }
      assert(maxDiff < 5e-3, `${mat.name} GPU vs CPU evaluator maxDiff=${maxDiff} >= 5e-3`);
      assert(maxByteDiff <= 2, `${mat.name} GPU packed RGBA8 vs CPU maxByteDiff=${maxByteDiff} > 2`);
    }
  });

  await test("Dawn GPU INT8 bake produces 101,840 B blob with >32 dB relit PSNR, CPU parity & 0 GPU leaks", async () => {
    const res = await bakePbrToHntc({ name: "weathered_brick_int8", slab: brickSlab, mode: "int8", steps: 1200 });
    assert.equal(res.gpuLeaks, 0);
    assert.equal(res.blob.byteLength, NTC_INT8_BYTES);
    console.log(
      `  [INT8] ${res.name}: ${res.blob.byteLength} B, ${res.bakeMs} ms, relit=${res.metrics.relitPsnr} dB, ch=${res.metrics.chPsnr} dB`,
    );
    assert(res.metrics.relitPsnr >= 32.0, `INT8 relit PSNR ${res.metrics.relitPsnr} dB < 32.0 dB`);

    const gpuDec = await decodeHntcGpu(res.blob);
    assert.equal(gpuDec.gpuLeaks, 0);
    const psnr2 = evalPbrPsnr(gpuDec.slab, brickSlab, NTC_DEFAULT_RES);
    assert.equal(psnr2.relitPsnr, res.metrics.relitPsnr);

    const decoded = decodeNtcMaterial(res.blob);
    let maxDiff = 0;
    for (let i = 0; i < 64; i++) {
      const px = (i * 41 + 3) & 511;
      const py = (i * 89 + 11) & 511;
      const cpu = evaluateNtcMaterialCpu(decoded, (px + 0.5) / NTC_DEFAULT_RES, (py + 0.5) / NTC_DEFAULT_RES);
      const o = (py * NTC_DEFAULT_RES + px) * 8;
      const d = Math.max(
        Math.abs(gpuDec.slab[o + 0] - cpu.albedo[0]),
        Math.abs(gpuDec.slab[o + 1] - cpu.albedo[1]),
        Math.abs(gpuDec.slab[o + 2] - cpu.albedo[2]),
        Math.abs(gpuDec.slab[o + 5] - cpu.ao),
        Math.abs(gpuDec.slab[o + 6] - cpu.roughness),
        Math.abs(gpuDec.slab[o + 7] - cpu.metallic),
      );
      if (d > maxDiff) maxDiff = d;
    }
    assert(maxDiff < 5e-3, `INT8 GPU vs CPU maxDiff=${maxDiff} >= 5e-3`);
  });

  await test("CLI end-to-end: bake PBR PNG folder + preview + inspect --decode-dir --gpu + streamed multi-mat .glb", () => {
    rmSync(TEST_TMP, { recursive: true, force: true });
    const pbrDir = join(TEST_TMP, "brick_pbr");
    const decodeDir = join(TEST_TMP, "decoded_maps");
    const glbOutDir = join(TEST_TMP, "glb_out");
    mkdirSync(pbrDir, { recursive: true });

    const mapRes = 128;
    const albPx = new Uint8Array(mapRes * mapRes * 4);
    const nrmPx = new Uint8Array(mapRes * mapRes * 4);
    const aoPx = new Uint8Array(mapRes * mapRes);
    const rghPx = new Uint8Array(mapRes * mapRes);
    for (let y = 0; y < mapRes; y++) {
      for (let x = 0; x < mapRes; x++) {
        const sy = Math.floor((y / mapRes) * NTC_DEFAULT_RES);
        const sx = Math.floor((x / mapRes) * NTC_DEFAULT_RES);
        const o = (sy * NTC_DEFAULT_RES + sx) * 8;
        const p = (y * mapRes + x) * 4;
        albPx[p] = Math.round(linearToSrgb(brickSlab[o]) * 255);
        albPx[p + 1] = Math.round(linearToSrgb(brickSlab[o + 1]) * 255);
        albPx[p + 2] = Math.round(linearToSrgb(brickSlab[o + 2]) * 255);
        albPx[p + 3] = 255;
        const nx = brickSlab[o + 3] * 2 - 1;
        const ny = brickSlab[o + 4] * 2 - 1;
        const nz = Math.sqrt(Math.max(1 - nx * nx - ny * ny, 0.0001));
        nrmPx[p] = Math.round(brickSlab[o + 3] * 255);
        nrmPx[p + 1] = Math.round(brickSlab[o + 4] * 255);
        nrmPx[p + 2] = Math.round((nz * 0.5 + 0.5) * 255);
        nrmPx[p + 3] = 255;
        aoPx[y * mapRes + x] = Math.round(brickSlab[o + 5] * 255);
        rghPx[y * mapRes + x] = Math.round(brickSlab[o + 6] * 255);
      }
    }
    const albPng = encodePng(mapRes, mapRes, albPx, 4);
    const nrmPng = encodePng(mapRes, mapRes, nrmPx, 4);
    const aoPng = encodePng(mapRes, mapRes, aoPx, 1);
    const rghPng = encodePng(mapRes, mapRes, rghPx, 1);
    writeFileSync(join(pbrDir, "Brick_Color.png"), albPng);
    writeFileSync(join(pbrDir, "Brick_NormalGL.png"), nrmPng);
    writeFileSync(join(pbrDir, "Brick_AO.png"), aoPng);
    writeFileSync(join(pbrDir, "Brick_Roughness.png"), rghPng);

    const outHntc = join(TEST_TMP, "brick.hntc");
    const previewPng = join(TEST_TMP, "brick_preview.png");
    const bakeOut = execFileSync(
      process.execPath,
      ["cli.mjs", "bake", pbrDir, "--out", outHntc, "--mode", "int4", "--steps", "600", "--preview", previewPng],
      { cwd: ROOT, encoding: "utf8" },
    );
    const bakeJson = JSON.parse(bakeOut);
    assert.equal(bakeJson.bytes, NTC_INT4_BYTES);
    assert.equal(bakeJson.gpuLeaks, 0);
    assert.equal(bakeJson.detectedMaps.orm, null);
    assert(existsSync(outHntc));
    assert(existsSync(previewPng));
    const prevDec = decodePng(readFileSync(previewPng));
    assert(prevDec.width > 512 && prevDec.height > 256);

    const inspOut = execFileSync(
      process.execPath,
      ["cli.mjs", "inspect", outHntc, "--decode-dir", decodeDir, "--gpu"],
      { cwd: ROOT, encoding: "utf8" },
    );
    const inspJson = JSON.parse(inspOut);
    assert.equal(inspJson.magic, "HNTC");
    assert.equal(inspJson.mode, "int4");
    for (const f of ["albedo.png", "normal.png", "orm.png"]) {
      const dec = decodePng(readFileSync(join(decodeDir, f)));
      assert.equal(dec.width, NTC_DEFAULT_RES);
      assert.equal(dec.height, NTC_DEFAULT_RES);
    }

    const ormPx = new Uint8Array(mapRes * mapRes * 4);
    for (let i = 0; i < mapRes * mapRes; i++) {
      ormPx[i * 4] = aoPx[i];
      ormPx[i * 4 + 1] = rghPx[i];
      ormPx[i * 4 + 2] = 0;
      ormPx[i * 4 + 3] = 255;
    }
    const glbPath = join(TEST_TMP, "scene.glb");
    writeFileSync(
      glbPath,
      buildSyntheticGlb([
        { name: "Brick Wall", albedoPng: albPng, normalPng: nrmPng, ormPng: encodePng(mapRes, mapRes, ormPx, 4), shareOcclusionWithOrm: true },
        { name: "Matte Plaster", baseColorFactor: [0.75, 0.72, 0.68, 1.0], roughnessFactor: 0.85, metallicFactor: 0.0 },
      ]),
    );
    const glbPreview = join(TEST_TMP, "glb_preview.png");
    const glbBakeOut = execFileSync(
      process.execPath,
      ["cli.mjs", "bake", glbPath, "--out", glbOutDir, "--mode", "int4", "--steps", "400", "--preview", glbPreview],
      { cwd: ROOT, encoding: "utf8" },
    );
    const glbJson = JSON.parse(glbBakeOut);
    assert.equal(glbJson.gpuLeaks, 0);
    assert.equal(glbJson.materials.length, 2);
    for (const m of glbJson.materials) {
      assert.equal(m.bytes, NTC_INT4_BYTES);
      assert(existsSync(m.preview), `Expected per-material preview ${m.preview}`);
      const parsed = decodeNtcMaterial(readFileSync(m.file));
      assert.equal(parsed.mode, "int4");
    }

    rmSync(TEST_TMP, { recursive: true, force: true });
  });
} else {
  console.log("INFO: Dawn WebGPU not installed; skipped GPU bake tests (set HULL_DAWN_WEBGPU_PATH or install `webgpu`)");
}

console.log(`hull-ntc: ${passed} tests passed (dawn=${hasDawn})`);
