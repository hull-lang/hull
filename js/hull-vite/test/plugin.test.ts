import { describe, expect, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { createServer as createHttpServer } from "node:http";
import { join } from "node:path";
import { createServer as createViteServer } from "vite";
import { compileHullFile, parseHullImportId, resolveHullBin } from "../src/compiler.ts";
import { generateHullTypes } from "../src/dts.ts";
import { scaffoldHullViteSite } from "../src/init.ts";
import { hull, loadHullComputeJs, rewriteHullWasmJs } from "../src/plugin.ts";
import {
  createRenderBindGroup,
  createShaderBindGroup,
  dispatchChainedCompute,
  type BindGroupDescriptorLike,
  type ComputeDispatchSpec,
  type ShaderBindingMap,
} from "../src/runtime.ts";
import {
  buildWgslModuleDtsBody,
  buildWgslModuleJs,
  parseWgslCheckJson,
  processWgslFile,
} from "../src/wgsl.ts";

const PLUGIN_DIR = join(import.meta.dir, "..");
const HULL_BIN = resolveHullBin(PLUGIN_DIR);

describe("@hull-lang/vite: WGSL validation, @hull-structs injection, SIMD preservation, typed reflection & runtime", () => {
  test("a types cache hit still checks the entry and invalidates same-size edits", () => {
    const root = "/tmp/hull-vite-test-checked-cache";
    rmSync(root, { recursive: true, force: true });
    mkdirSync(join(root, "src"), { recursive: true });
    const entryFile = join(root, "src", "sim.hull");
    const source = "hull State[1] { value: i32 }\npub action step() effects pure { State.value += 1 }\n";
    writeFileSync(entryFile, source);
    utimesSync(entryFile, 1, 1);
    writeFileSync(join(root, "src", "app.ts"), 'import { HULL_LAYOUT } from "./sim.hull?wasm";');
    generateHullTypes({ root, hullBin: HULL_BIN });
    const opts = { root, hullBin: HULL_BIN, entryFile, target: "wasm" } as const;
    const cached = compileHullFile({ ...opts, check: false });
    const receipt = join(cached.outDir, ".checked");
    expect(existsSync(receipt)).toBe(false);
    const checked = compileHullFile({ ...opts, check: true });
    expect(checked.cacheKey).toBe(cached.cacheKey);
    expect(existsSync(receipt)).toBe(true);
    writeFileSync(entryFile, source.replace("+= 1", "+= 2"));
    utimesSync(entryFile, 1, 1);
    const changed = compileHullFile({ ...opts, check: true });
    expect(changed.cacheKey).not.toBe(checked.cacheKey);
    expect(readFileSync(changed.jsPath)).not.toEqual(readFileSync(checked.jsPath));
    rmSync(root, { recursive: true, force: true });
  });

  test("the dev server keeps only the current wasm bytes of an edited module", async () => {
    const root = "/tmp/hull-vite-test-dev-blobs";
    rmSync(root, { recursive: true, force: true });
    mkdirSync(join(root, "src"), { recursive: true });
    const entryFile = join(root, "src", "sim.hull");
    const source = "hull State[1] { value: i32 }\npub action step() effects pure { State.value += 1 }\n";
    writeFileSync(entryFile, source);

    const vite = await createViteServer({
      root,
      configFile: false,
      mode: "development",
      logLevel: "silent",
      plugins: [hull({ hullBin: HULL_BIN, dts: false })],
      server: { middlewareMode: true, ws: false, watch: null },
    });
    const http = createHttpServer(vite.middlewares);
    await new Promise<void>((done) => http.listen(0, "127.0.0.1", done));
    const addr = http.address();
    if (!addr || typeof addr === "string") throw new Error("no port");

    const loadWasmUrl = async (): Promise<string> => {
      const loaded = await vite.pluginContainer.load(`\0hull:${entryFile}?wasm`);
      const code = typeof loaded === "string" ? loaded : loaded?.code;
      const url = /export const wasmUrl = "([^"]+)"/.exec(code ?? "")?.[1];
      if (!url) throw new Error("missing wasmUrl");
      return `http://127.0.0.1:${addr.port}${url}`;
    };
    const contentType = async (url: string) => (await fetch(url)).headers.get("content-type");

    const first = await loadWasmUrl();
    expect(await loadWasmUrl()).toBe(first);
    expect(await contentType(first)).toBe("application/wasm");
    writeFileSync(entryFile, source.replace("+= 1", "+= 2"));
    const second = await loadWasmUrl();
    expect(second).not.toBe(first);
    expect(await contentType(second)).toBe("application/wasm");
    expect(await contentType(first)).not.toBe("application/wasm");

    http.closeAllConnections();
    await new Promise((done) => http.close(done));
    await vite.close();
    rmSync(root, { recursive: true, force: true });
  });

  test("injects // @hull-structs from .hull, validates via hull check --wgsl, and emits ENTRY_POINTS/BINDINGS/STRUCT_SIZES", () => {
    const tmp = "/tmp/hull-vite-test-wgsl-ok";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    writeFileSync(
      join(tmp, "src", "sim.hull"),
      `@budget(hull_kb: 16, tables: 1)
hull Fleet[64] {
  pos: [64]Vec4
  vel: [64]Vec4
}
pub action step() effects pure {
  Fleet.pos[0].x += 1.0
}
`,
      "utf8",
    );

    const wgslPath = join(tmp, "src", "render.wgsl");
    writeFileSync(
      wgslPath,
      `// @hull-structs "./sim.hull"
struct SceneUniforms {
  view_proj: mat4x4<f32>,
  cam_pos: vec4<f32>,
}
@group(0) @binding(0) var<uniform> scene: SceneUniforms;
@group(0) @binding(1) var<storage, read> fleet: FleetSlab;
@compute @workgroup_size(64)
fn cs_update(@builtin(global_invocation_id) gid: vec3<u32>) {
  let _p = fleet.pos[gid.x] + scene.cam_pos;
}
`,
      "utf8",
    );

    const res = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: wgslPath });
    expect(res.code).toContain("struct FleetSlab");
    expect(res.hullDeps.length).toBe(1);
    expect(res.entryPoints).toEqual([{ name: "cs_update", stage: "compute" }]);
    expect(res.bindings).toEqual([
      { name: "scene", group: 0, binding: 0, kind: "uniform" },
      { name: "fleet", group: 0, binding: 1, kind: "storage" },
    ]);
    const sceneStruct = res.structs.find((s) => s.name === "SceneUniforms");
    expect(sceneStruct?.size).toBe(80);

    const js = buildWgslModuleJs(res);
    expect(js).toContain("ENTRY_POINTS");
    expect(js).toContain("ENTRY_BINDINGS");
    expect(js).toContain('"cs_update":"cs_update"');
    expect(js).toContain('"SceneUniforms":80');

    const dts = buildWgslModuleDtsBody(res);
    expect(dts).toContain('readonly "cs_update": "cs_update"');
    expect(dts).toContain(
      'readonly "scene": { readonly group: 0; readonly binding: 0; readonly kind: "uniform" }',
    );
    expect(dts).toContain("export const ENTRY_BINDINGS:");
    expect(dts).toContain(
      'readonly "cs_update": {\n    readonly "scene": { readonly group: 0; readonly binding: 0; readonly kind: "uniform" };\n    readonly "fleet": { readonly group: 0; readonly binding: 1; readonly kind: "storage" };\n  };',
    );
    expect(dts).toContain('readonly "SceneUniforms": 80');

    rmSync(tmp, { recursive: true, force: true });
  });

  test("emits per-entry ENTRY_BINDINGS (including 0-binding entry points) compatible with createShaderBindGroup and createRenderBindGroup", async () => {
    const tmp = "/tmp/hull-vite-test-entry-bindings";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    const wgslPath = join(tmp, "src", "multi.wgsl");
    writeFileSync(
      wgslPath,
      `struct Camera {
  view_proj: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var albedo_tex: texture_2d<f32>;
@group(0) @binding(2) var albedo_samp: sampler;
@group(0) @binding(3) var<storage, read_write> scratch: array<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  return cam.view_proj * vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return textureSampleLevel(albedo_tex, albedo_samp, pos.xy, 0.0) + cam.view_proj[0];
}

@vertex
fn vs_empty(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}

@compute @workgroup_size(64)
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  scratch[gid.x] = cam.view_proj[0][0];
}
`,
      "utf8",
    );

    const processed = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: wgslPath });
    expect(processed.entryPoints.map((e) => e.name)).toEqual([
      "vs_main",
      "fs_main",
      "vs_empty",
      "cs_step",
    ]);

    const js = buildWgslModuleJs(processed);
    const dts = buildWgslModuleDtsBody(processed);
    expect(dts).toContain('readonly "vs_empty": {};');
    expect(dts).toContain('readonly "cs_step": {');

    const modFile = join(tmp, "multi-wgsl.mjs");
    writeFileSync(modFile, js, "utf8");
    const mod: {
      ENTRY_BINDINGS: {
        readonly vs_main: ShaderBindingMap;
        readonly fs_main: ShaderBindingMap;
        readonly vs_empty: ShaderBindingMap;
        readonly cs_step: ShaderBindingMap;
      };
    } = await import(`${modFile}?t=${Date.now()}`);

    expect(Object.isFrozen(mod.ENTRY_BINDINGS)).toBe(true);
    expect(Object.isFrozen(mod.ENTRY_BINDINGS.vs_empty)).toBe(true);
    expect(Object.keys(mod.ENTRY_BINDINGS.vs_empty)).toEqual([]);
    expect(Object.keys(mod.ENTRY_BINDINGS.vs_main)).toEqual(["cam"]);
    expect(Object.keys(mod.ENTRY_BINDINGS.fs_main)).toEqual(["cam", "albedo_tex", "albedo_samp"]);
    expect(Object.keys(mod.ENTRY_BINDINGS.cs_step)).toEqual(["cam", "scratch"]);

    const captured: BindGroupDescriptorLike<string, unknown>[] = [];
    const fakeDevice = {
      createBindGroup(desc: BindGroupDescriptorLike<string, unknown>): string {
        captured.push(desc);
        return `bg:${desc.label ?? ""}`;
      },
    };
    const fakePipeline = {
      getBindGroupLayout(index: number): string {
        return `layout:${index}`;
      },
    };

    const camBuf = { __brand: "GPUBuffer" as const, size: 64 };
    const scratchBuf = { __brand: "GPUBuffer" as const, size: 256 };
    const texView = { __brand: "GPUTextureView" as const, label: "albedo" };
    const samp = { __brand: "GPUSampler" as const, label: "linear" };

    const csBg = createShaderBindGroup(
      fakeDevice,
      fakePipeline,
      mod.ENTRY_BINDINGS.cs_step,
      0,
      { cam: camBuf, scratch: scratchBuf },
      { label: "cs" },
    );
    expect(csBg).toBe("bg:cs");

    const renderBg = createRenderBindGroup(
      fakeDevice,
      fakePipeline,
      mod.ENTRY_BINDINGS.vs_main,
      mod.ENTRY_BINDINGS.fs_main,
      0,
      { cam: camBuf, albedo_tex: texView, albedo_samp: samp },
      { label: "render" },
    );
    expect(renderBg).toBe("bg:render");

    expect(captured.length).toBe(2);
    expect(captured[0]?.entries).toEqual([
      { binding: 0, resource: { buffer: camBuf } },
      { binding: 3, resource: { buffer: scratchBuf } },
    ]);
    expect(captured[1]?.entries).toEqual([
      { binding: 0, resource: { buffer: camBuf } },
      { binding: 1, resource: texView },
      { binding: 2, resource: samp },
    ]);

    rmSync(tmp, { recursive: true, force: true });
  });

  test("preserves SIMD_WASM_BYTES and prog.simd in ?wasm virtual module while stripping main _b64, and emits strict zero-any .hull-types/hull-modules.d.ts", async () => {
    const tmp = "/tmp/hull-vite-test-wasm-simd";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    const simPath = join(tmp, "src", "sim.hull");
    writeFileSync(
      simPath,
      `@budget(hull_kb: 16, tables: 2)
hull SimState[1] {
  tick: i32
}
hull Samples[128] {
  values: [128]f32
}
pub action fill_wave() effects pure {
  SimState.tick += 1
  for i in 0..128 {
    Samples.values[i] = f32(i) * 0.5
  }
}
`,
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "app.ts"),
      `import { createProgramStreaming, HULL_LAYOUT, SIMD_WASM_BYTES, wasmUrl } from "./sim.hull?wasm";
export { createProgramStreaming, HULL_LAYOUT, SIMD_WASM_BYTES, wasmUrl };
`,
      "utf8",
    );

    const compiled = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: simPath,
      target: "wasm",
      check: true,
    });
    expect(compiled.wasmPath).not.toBeNull();
    const rawJs = readFileSync(compiled.jsPath, "utf8");
    const rewritten = rewriteHullWasmJs(rawJs, JSON.stringify("/@hull-wasm/sim.wasm"), true);

    expect(rewritten).not.toContain("const _b64 =");
    expect(rewritten).toContain("export const WASM_BYTES = new Uint8Array(0);");
    expect(rewritten).toContain("export const WASM_MODULE = null;");
    expect(rewritten).toContain("const _simdB64 =");
    expect(rewritten).toContain("export const SIMD_WASM_BYTES = _dec(_simdB64);");
    expect(rewritten).toContain("export const wasmUrl =");

    // Dynamically import the rewritten virtual module and verify SIMD kernels execute on shared memory
    const modFile = join(tmp, "virtual-sim.mjs");
    writeFileSync(modFile, rewritten, "utf8");
    const mod: {
      WASM_BYTES: Uint8Array;
      WASM_MODULE: WebAssembly.Module | null;
      SIMD_WASM_BYTES: Uint8Array;
      HULL_LAYOUT: {
        tables: {
          Samples: { columns: { values: { offset: number; len: number } } };
        };
      };
      wasmUrl: string;
      createProgram: () => unknown;
      createProgramFromBytes: (bytes: Uint8Array) => {
        actions: { fill_wave: () => void };
        tables: { SimState: { tick: Int32Array }; Samples: { values: Float32Array } };
        simd: {
          simd_minmax_f32: (ptr: number, len: number, outPtr: number) => void;
        };
        memory: WebAssembly.Memory;
        dispose: () => void;
      };
    } = await import(`${modFile}?t=${Date.now()}`);

    expect(mod.WASM_BYTES.byteLength).toBe(0);
    expect(mod.WASM_MODULE).toBeNull();
    expect(mod.SIMD_WASM_BYTES.byteLength).toBeGreaterThan(1000);
    expect(mod.wasmUrl).toBe("/@hull-wasm/sim.wasm");
    expect(() => mod.createProgram()).toThrow("createProgramStreaming");

    expect(compiled.wasmPath).not.toBeNull();
    if (!compiled.wasmPath) throw new Error("expected compiled.wasmPath");
    const wasmBytes = new Uint8Array(readFileSync(compiled.wasmPath));
    const prog = mod.createProgramFromBytes(wasmBytes);
    prog.actions.fill_wave();
    expect(prog.tables.SimState.tick[0]).toBe(1);
    expect(prog.tables.Samples.values[10]).toBeCloseTo(5.0, 4);

    // Execute SIMD128 kernel directly on Hull linear memory
    const col = mod.HULL_LAYOUT.tables.Samples.columns.values;
    const scratchPtr = 0; // first 64B header scratch area is safe for 8-byte out [min, max]
    prog.simd.simd_minmax_f32(col.offset, col.len, scratchPtr);
    const outView = new Float32Array(prog.memory.buffer, scratchPtr, 2);
    expect(outView[0]).toBeCloseTo(0.0, 4);
    expect(outView[1]).toBeCloseTo(63.5, 4);
    prog.dispose();

    // Verify generated .hull-types/hull-modules.d.ts is strict zero-any and exposes full HullProgram + simd API
    const dtsRes = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    expect(dtsRes.count).toBe(1);
    expect(dtsRes.outFile).toBe(join(tmp, ".hull-types", "hull-modules.d.ts"));
    const dtsText = readFileSync(dtsRes.outFile, "utf8");
    expect(dtsText).toContain("export declare const HULL_LAYOUT: HullLayout;");
    expect(dtsText).toContain("export interface HullProgram {");
    expect(dtsText).toContain("readonly simd: HullSimdKernels;");
    expect(dtsText).toContain("export interface HullFixedLoop {");
    expect(dtsText).toContain("export interface HullPerfStats {");
    expect(dtsText).toContain("export declare const SIMD_WASM_BYTES: Uint8Array;");
    expect(dtsText).toContain("export function createProgramStreaming(");
    expect(dtsText).toContain("wasmUrl?: string | URL");
    expect(dtsText).toContain("export const wasmUrl: string;");
    const dtsCodeOnly = dtsText.replace(/\/\/.*$/gm, "");
    expect(dtsCodeOnly).not.toMatch(/\bany\b/);

    rmSync(tmp, { recursive: true, force: true });
  });

  test("fails closed in <5ms on WGSL reserved words, >8 storage buffers, and rgba16float read_write storage textures", () => {
    const tmp = "/tmp/hull-vite-test-wgsl-bad";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(tmp, { recursive: true });

    const reservedPath = join(tmp, "reserved.wgsl");
    writeFileSync(
      reservedPath,
      `struct Bad { meta: vec4<f32>, filter: f32 }
@group(0) @binding(0) var<uniform> pass: Bad;
@compute @workgroup_size(1) fn cs_bad() { let _x = pass.filter; }
`,
      "utf8",
    );
    expect(() => processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: reservedPath })).toThrow(
      "E_WGSL_RESERVED_WORD",
    );

    const limitPath = join(tmp, "limit.wgsl");
    writeFileSync(
      limitPath,
      Array.from(
        { length: 9 },
        (_, i) => `@group(0) @binding(${i}) var<storage, read_write> b${i}: array<f32>;`,
      ).join("\n") +
        `\n@group(1) @binding(0) var rw: texture_storage_2d<rgba16float, read_write>;
@compute @workgroup_size(1) fn cs_lim() {
  b8[0] = b0[0] + b1[0] + b2[0] + b3[0] + b4[0] + b5[0] + b6[0] + b7[0];
  textureStore(rw, vec2<i32>(0, 0), vec4<f32>(b8[0]));
}
`,
      "utf8",
    );
    let errMsg = "";
    try {
      processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: limitPath });
    } catch (e) {
      errMsg = e instanceof Error ? e.message : String(e);
    }
    expect(errMsg).toContain("E_WGSL_STORAGE_BUFFER_LIMIT");
    expect(errMsg).toContain("E_WGSL_UNSUPPORTED_STORAGE_TEXTURE_ACCESS");

    rmSync(tmp, { recursive: true, force: true });
  });

  test("dispatchChainedCompute inserts separate beginComputePass/end boundaries per pass", () => {
    const events: string[] = [];
    const fakeEncoder = {
      beginComputePass(desc?: { readonly label?: string }) {
        events.push(`begin:${desc?.label ?? ""}`);
        return {
          setPipeline(p: string) {
            events.push(`pipe:${p}`);
          },
          setBindGroup(g: number, bg: string | null) {
            events.push(`bg:${g}:${bg ?? "null"}`);
          },
          dispatchWorkgroups(x: number, y?: number, z?: number) {
            events.push(`dispatch:${x}x${y ?? 1}x${z ?? 1}`);
          },
          end() {
            events.push("end");
          },
        };
      },
    };

    const specs: ComputeDispatchSpec<string, string>[] = [
      { label: "p0", pipeline: "pipe0", bindGroups: ["bg0"], workgroups: [16, 16, 1] },
      { label: "p1", pipeline: "pipe1", bindGroups: ["bg1"], workgroups: [2, 2] },
    ];
    dispatchChainedCompute(fakeEncoder, specs);
    expect(events).toEqual([
      "begin:p0",
      "pipe:pipe0",
      "bg:0:bg0",
      "dispatch:16x16x1",
      "end",
      "begin:p1",
      "pipe:pipe1",
      "bg:0:bg1",
      "dispatch:2x2x1",
      "end",
    ]);
  });

  test("scaffolded Solid 2 + Vite 8 site with @hull-lang/sdk, @webgpu/types, and typed .wgsl + // @hull-structs passes tsc --noEmit and vite build", () => {
    const tmp = "/tmp/hull-vite-test-scaffold-e2e";
    rmSync(tmp, { recursive: true, force: true });
    scaffoldHullViteSite({ targetDir: tmp, workerName: "hull-e2e-app", pluginDir: PLUGIN_DIR });

    // Add a custom .wgsl shader using `// @hull-structs "./sim.hull"` and import its typed reflection!
    writeFileSync(
      join(tmp, "src", "custom.wgsl"),
      `// @hull-structs "./sim.hull"
struct DrawUniforms {
  mvp: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> draw_u: DrawUniforms;
@group(0) @binding(1) var<storage, read> samples: SamplesSlab;
@group(0) @binding(2) var lut_tex: texture_2d<f32>;
@group(0) @binding(3) var lut_samp: sampler;
@compute @workgroup_size(64)
fn cs_copy(@builtin(global_invocation_id) gid: vec3<u32>) {
  let _v = samples.values[gid.x] + draw_u.mvp[0][0];
}
@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  return draw_u.mvp * vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}
@fragment
fn fs_quad(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return textureSampleLevel(lut_tex, lut_samp, pos.xy, 0.0) + draw_u.mvp[0];
}
`,
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "gpuCheck.ts"),
      `import { createRenderBindGroup, createShaderBindGroup } from "@hull-lang/vite/runtime";
import shaderCode, { BINDINGS, ENTRY_BINDINGS, ENTRY_POINTS, STRUCT_SIZES } from "./custom.wgsl";
export const shaderMeta = {
  len: shaderCode.length,
  ep: ENTRY_POINTS.cs_copy,
  uSize: STRUCT_SIZES.DrawUniforms,
  uGroup: BINDINGS.draw_u.group,
  uBinding: BINDINGS.draw_u.binding,
} as const;
export function buildTypedBindGroups(
  device: GPUDevice,
  computePipe: GPUComputePipeline,
  renderPipe: GPURenderPipeline,
  drawBuf: GPUBuffer,
  samplesBuf: GPUBuffer,
  lutView: GPUTextureView,
  lutSamp: GPUSampler,
): readonly [GPUBindGroup, GPUBindGroup] {
  const csBg = createShaderBindGroup(device, computePipe, ENTRY_BINDINGS.cs_copy, 0, {
    draw_u: drawBuf,
    samples: samplesBuf,
  });
  const renderBg = createRenderBindGroup(
    device,
    renderPipe,
    ENTRY_BINDINGS.vs_quad,
    ENTRY_BINDINGS.fs_quad,
    0,
    {
      draw_u: drawBuf,
      lut_tex: lutView,
      lut_samp: lutSamp,
    },
  );
  return [csBg, renderBg];
}
export function assertWebGpuTypes(desc: GPURenderPassDepthStencilAttachment): GPURenderPassDepthStencilAttachment {
  return { ...desc, depthStoreOp: "store" };
}
`,
      "utf8",
    );

    execFileSync("bun", ["install"], { cwd: tmp, stdio: "pipe" });
    const dtsRes = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    expect(dtsRes.count).toBe(3); // sim.hull?wasm + chart.hull?gpu + custom.wgsl
    execFileSync("bun", ["run", "build"], {
      cwd: tmp,
      stdio: "pipe",
      env: { ...process.env, HULL_BIN, HULL_NO_DOWNLOAD: "1" },
    });
    expect(existsSync(join(tmp, ".cloudflare/output/v1/workers/default/worker.config.json"))).toBe(
      true,
    );

    rmSync(tmp, { recursive: true, force: true });
  });

  test("fails fast on missing entry_point_bindings, preserves Object.prototype binding names, respects checkWgsl: false, detects ambient collisions, and invalidates package use edits", async () => {
    // 1. Missing entry_point_bindings fails fast with upgrade guidance; empty array is valid
    expect(() =>
      parseWgslCheckJson(
        { ok: true, entry_point_list: [], binding_list: [], struct_list: [] },
        "/tmp/old.wgsl",
      ),
    ).toThrow("upgrade hull");
    const emptyOk = parseWgslCheckJson(
      { ok: true, entry_point_list: [], binding_list: [], entry_point_bindings: [], struct_list: [] },
      "/tmp/empty.wgsl",
    );
    expect(emptyOk.entryPointBindings).toEqual([]);

    // 2. Object.prototype binding name ("constructor") is preserved via Object.hasOwn
    const protoJs = buildWgslModuleJs({
      code: "",
      entryPoints: [{ name: "cs_main", stage: "compute" }],
      bindings: [{ name: "constructor", group: 0, binding: 0, kind: "uniform" }],
      entryPointBindings: [
        { entryPoint: "cs_main", name: "constructor", group: 0, binding: 0, kind: "uniform" },
      ],
      structs: [],
      hullDeps: [],
    });
    expect(protoJs).toContain('"constructor":{"group":0,"binding":0,"kind":"uniform"}');

    // 3. checkWgsl: false skips .wgsl scanning/validation in generateHullTypes
    const tmp = "/tmp/hull-vite-test-extra-guards";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    writeFileSync(
      join(tmp, "src", "sim.hull"),
      "hull State[1] { value: i32 }\npub action step() effects pure { State.value += 1 }\n",
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "broken.wgsl"),
      "@group(G) @binding(1+2) var<uniform> bad: vec4<f32>;\n@compute fn cs_no_wg() { let x = (; }\n",
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "app.ts"),
      'import { HULL_LAYOUT } from "./sim.hull?wasm";\nimport broken from "./broken.wgsl";\nexport { HULL_LAYOUT, broken };\n',
      "utf8",
    );
    const skipRes = generateHullTypes({ root: tmp, hullBin: HULL_BIN, checkWgsl: false });
    expect(skipRes.count).toBe(1);
    expect(() => generateHullTypes({ root: tmp, hullBin: HULL_BIN, checkWgsl: true })).toThrow();

    // 4. Ambient module pattern collision across two distinct files throws naming both paths
    const colRoot = "/tmp/hull-vite-test-collision";
    rmSync(colRoot, { recursive: true, force: true });
    mkdirSync(join(colRoot, "src", "a"), { recursive: true });
    mkdirSync(join(colRoot, "src", "b"), { recursive: true });
    writeFileSync(join(colRoot, "src", "a", "sim.hull"), "hull A[1] { v: i32 }\n", "utf8");
    writeFileSync(join(colRoot, "src", "b", "sim.hull"), "hull B[1] { v: i32 }\n", "utf8");
    writeFileSync(join(colRoot, "src", "a", "one.ts"), 'import { HULL_LAYOUT } from "./sim.hull?wasm";\nexport { HULL_LAYOUT };\n', "utf8");
    writeFileSync(join(colRoot, "src", "b", "two.ts"), 'import { HULL_LAYOUT } from "./sim.hull?wasm";\nexport { HULL_LAYOUT };\n', "utf8");
    expect(() => generateHullTypes({ root: colRoot, hullBin: HULL_BIN })).toThrow(
      "Ambient module pattern collision",
    );

    // 5. Package `use "pkg/mod"` via .config.hull invalidates cache on package edit
    const pkgRoot = "/tmp/hull-vite-test-pkg-deps";
    rmSync(pkgRoot, { recursive: true, force: true });
    mkdirSync(join(pkgRoot, "pkg"), { recursive: true });
    mkdirSync(join(pkgRoot, "src"), { recursive: true });
    writeFileSync(
      join(pkgRoot, ".config.hull"),
      'config {\n  packages {\n    "my-pkg": "./pkg"\n  }\n}\n',
      "utf8",
    );
    const pkgMod = join(pkgRoot, "pkg", "math.hull");
    const entryMod = join(pkgRoot, "src", "entry.hull");
    writeFileSync(pkgMod, "pub @shared fn bump(x: f32) -> f32 {\n  return x + 1.0\n}\n", "utf8");
    utimesSync(pkgMod, 1, 1);
    writeFileSync(
      entryMod,
      'use "my-pkg/math"\nhull S[1] { v: f32 }\npub action go() effects pure { S.v = bump(S.v) }\n',
      "utf8",
    );
    const first = compileHullFile({
      hullBin: HULL_BIN,
      root: pkgRoot,
      entryFile: entryMod,
      target: "wasm",
      check: false,
    });
    expect(first.deps).toContain(pkgMod);
    writeFileSync(pkgMod, "pub @shared fn bump(x: f32) -> f32 {\n  return x + 2.0\n}\n", "utf8");
    utimesSync(pkgMod, 1, 1);
    const second = compileHullFile({
      hullBin: HULL_BIN,
      root: pkgRoot,
      entryFile: entryMod,
      target: "wasm",
      check: true,
    });
    expect(second.cacheKey).not.toBe(first.cacheKey);
    expect(existsSync(join(pkgRoot, "src", ".hull"))).toBe(false);
    expect(existsSync(join(pkgRoot, ".hull", "cas"))).toBe(true);

    rmSync(tmp, { recursive: true, force: true });
    rmSync(colRoot, { recursive: true, force: true });
    rmSync(pkgRoot, { recursive: true, force: true });
  });

  test("supports .hull?compute virtual module import with WGSL validation, ENTRY_BINDINGS, STRUCT_SIZES, and .d.ts generation", async () => {
    const tmp = "/tmp/hull-vite-test-hull-compute";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    const simPath = join(tmp, "src", "sim.hull");
    writeFileSync(
      simPath,
      `hull Params[1] {
  dt: f32
  damping: f32
}

hull Bodies[64] {
  x: [64]f32
  vx: [64]f32
}

@shared
fn damp(v: f32, k: f32) -> f32 {
  return v * k
}

@compute(64)
fn integrate(i: u32, b: mut Bodies, p: Params) {
  let v = damp(b.vx[i], p.damping)
  b.vx[i] = v
  b.x[i] += v * p.dt
}
`,
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "app.ts"),
      `import computeWgsl, { ENTRY_BINDINGS, ENTRY_POINTS, STRUCT_SIZES } from "./sim.hull?compute";
export { computeWgsl, ENTRY_BINDINGS, ENTRY_POINTS, STRUCT_SIZES };
`,
      "utf8",
    );

    expect(parseHullImportId("./sim.hull?compute")).toEqual({
      filePath: "./sim.hull",
      target: "compute",
    });

    const compiled = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: simPath,
      target: "compute",
      check: true,
    });
    expect(compiled.wgslComputePath).not.toBeNull();

    // Exercise the exact `.hull?compute` module loader used by the Vite plugin
    const loaded = loadHullComputeJs({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: simPath,
      check: true,
      wgslComputePath: compiled.wgslComputePath,
    });
    expect(() =>
      loadHullComputeJs({
        hullBin: HULL_BIN,
        root: tmp,
        entryFile: simPath,
        check: true,
        wgslComputePath: null,
      }),
    ).toThrow("@compute fn");

    const modFile = join(tmp, "compute-virtual.mjs");
    writeFileSync(modFile, loaded, "utf8");
    const mod: {
      default: string;
      ENTRY_POINTS: { readonly integrate: string };
      ENTRY_BINDINGS: { readonly integrate: ShaderBindingMap };
      STRUCT_SIZES: { readonly BodiesSlab: number; readonly ParamsSlab: number };
    } = await import(`${modFile}?t=${Date.now()}`);

    expect(mod.default).toContain("@compute @workgroup_size(64)");
    expect(mod.default).toContain("if (_hull_gid.x >= _tbl_Bodies._len) { return; }");
    expect(mod.ENTRY_POINTS.integrate).toBe("integrate");
    expect(mod.ENTRY_BINDINGS.integrate).toEqual({
      _tbl_Bodies: { group: 0, binding: 0, kind: "storage" },
      _tbl_Params: { group: 0, binding: 1, kind: "storage" },
    });
    expect(mod.STRUCT_SIZES.ParamsSlab).toBeGreaterThan(0);
    expect(mod.STRUCT_SIZES.BodiesSlab).toBeGreaterThan(0);

    // Ambient .d.ts generation for .hull?compute
    const dtsRes = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    expect(dtsRes.count).toBe(1);
    const dtsText = readFileSync(dtsRes.outFile, "utf8");
    expect(dtsText).toContain('declare module "*sim.hull?compute"');
    expect(dtsText).toContain("export const ENTRY_BINDINGS:");
    expect(dtsText).toContain('readonly "integrate":');
    expect(dtsText).toContain('readonly "_tbl_Bodies": { readonly group: 0; readonly binding: 0; readonly kind: "storage" };');
    expect(dtsText).toContain('readonly "_tbl_Params": { readonly group: 0; readonly binding: 1; readonly kind: "storage" };');

    rmSync(tmp, { recursive: true, force: true });
  });

  test("exposes gpu hull tables through ?wasm HULL_LAYOUT and ?compute / .wgsl GPU_TABLES", async () => {
    const tmp = "/tmp/hull-vite-test-gpu-tables";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    const simPath = join(tmp, "src", "volume.hull");
    writeFileSync(
      simPath,
      `gpu hull Volume[4096] {
  density: [4096]f32
  hits: [4096]u32
}

hull Params[1] {
  dt: f32
}

@compute(4, 4, 4)
fn splat(x: u32, y: u32, z: u32, v: mut Volume, p: Params) {
  let c = x + y * 16 + z * 256
  if c < 4096 {
    v.density[c] = p.dt
    atomic_add(v.hits[c], 1)
  }
}

action set_dt(dt: f32) {
  Params.dt = dt
}
`,
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "draw.wgsl"),
      `// @hull-structs "./volume.hull"
@group(0) @binding(0) var<storage, read> volume: VolumeSlabRead;
@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(volume.density[u32(pos.x)], f32(volume.hits[u32(pos.y)]), 0.0, 1.0);
}
`,
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "app.ts"),
      `import { createTableBuffers } from "@hull-lang/sdk";
import { GPU_TABLES } from "./volume.hull?compute";
import { HULL_LAYOUT } from "./volume.hull?wasm";
import { GPU_TABLES as DRAW_TABLES } from "./draw.wgsl";
export const gpuOnly: true = HULL_LAYOUT.tables.Volume.gpuOnly;
export const bytes: number = HULL_LAYOUT.tables.Volume.byteLength + DRAW_TABLES.Volume.byteLength;
export function allocate(device: GPUDevice): readonly GPUBuffer[] {
  const all = createTableBuffers(device, HULL_LAYOUT, ["Params", "Volume"]);
  const gpu = createTableBuffers(device, { tables: GPU_TABLES }, ["Volume"]);
  return [all.buffers.Params, all.buffers.Volume, gpu.buffers.Volume];
}
`,
      "utf8",
    );

    const opts = { hullBin: HULL_BIN, root: tmp, entryFile: simPath, check: true } as const;
    const compute = compileHullFile({ ...opts, target: "compute" });
    const computeFile = join(tmp, "compute.mjs");
    writeFileSync(computeFile, loadHullComputeJs({ ...opts, wgslComputePath: compute.wgslComputePath }), "utf8");
    const computeMod: {
      GPU_TABLES: Record<string, { capacity: number; totalBytes: number; gpuOnly: true; byteLength: number }>;
      STRUCT_SIZES: Record<string, number>;
    } = await import(computeFile);

    const wasmFile = join(tmp, "program.mjs");
    writeFileSync(wasmFile, readFileSync(compileHullFile({ ...opts, target: "wasm" }).jsPath));
    const wasmMod: {
      HULL_LAYOUT: { totalBytes: number; gpuBytes: number; tables: { Volume: { gpuOnly: true; byteLength: number } } };
      createProgram(): { tables: Record<string, object>; dispose(): void };
    } = await import(wasmFile);

    const byteLength = wasmMod.HULL_LAYOUT.tables.Volume.byteLength;
    expect(byteLength).toBeGreaterThan(4096 * 8);
    expect(wasmMod.HULL_LAYOUT.tables.Volume.gpuOnly).toBe(true);
    expect(wasmMod.HULL_LAYOUT.gpuBytes).toBe(byteLength);
    expect(wasmMod.HULL_LAYOUT.totalBytes).toBeLessThan(256);
    expect(computeMod.STRUCT_SIZES.VolumeSlab).toBe(byteLength);
    expect(computeMod.GPU_TABLES).toEqual({
      Volume: { capacity: 4096, totalBytes: byteLength, gpuOnly: true, byteLength },
    });
    const prog = wasmMod.createProgram();
    expect(Object.keys(prog.tables)).toEqual(["Params"]);
    prog.dispose();

    // The generated metadata type-checks against the SDK (`skipLibCheck` as in the templates).
    const { outFile } = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    const dts = readFileSync(outFile, "utf8");
    expect(dts.match(/export const GPU_TABLES: \{/g)?.length).toBe(2);
    writeFileSync(
      join(tmp, "tsconfig.json"),
      JSON.stringify({
        compilerOptions: {
          target: "ES2022",
          module: "ESNext",
          moduleResolution: "Bundler",
          lib: ["ES2022", "DOM"],
          strict: true,
          skipLibCheck: true,
          noEmit: true,
          types: [join(PLUGIN_DIR, "node_modules/@webgpu/types")],
          paths: {
            "@hull-lang/sdk": [join(PLUGIN_DIR, "../hull-sdk/src/index.ts")],
          },
        },
        include: ["src/app.ts", ".hull-types/*.d.ts"],
      }),
      "utf8",
    );
    const tsc = spawnSync("bun", ["x", "tsc", "-p", tmp], { cwd: PLUGIN_DIR, encoding: "utf8" });
    expect(tsc.stdout).toBe("");
    expect(tsc.status).toBe(0);

    rmSync(tmp, { recursive: true, force: true });
  });
});
