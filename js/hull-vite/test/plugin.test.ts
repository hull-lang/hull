import { describe, expect, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, symlinkSync, utimesSync, writeFileSync } from "node:fs";
import { createServer as createHttpServer } from "node:http";
import { join } from "node:path";
import { createServer as createViteServer, resolveConfig } from "vite";
import {
  compileHullFile,
  gpuTablesDts,
  gpuTablesJs,
  gpuTablesOf,
  parseHullImportId,
  resolveHullBin,
} from "../src/compiler.ts";
import { generateHullTypes } from "../src/dts.ts";
import { scaffoldHullViteSite } from "../src/init.ts";
import {
  discoverHullPackages,
  hull,
  loadHullComputeJs,
  loadHullRenderJs,
  rewriteHullWasmJs,
} from "../src/plugin.ts";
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
    expect(dtsRes.count).toBe(3); // sim.hull?wasm + chart.hull?canvas + custom.wgsl
    expect(() => parseHullImportId("./chart.hull?gpu")).toThrow(".hull?canvas");
    const badGpuTmp = "/tmp/hull-vite-test-removed-gpu-query";
    rmSync(badGpuTmp, { recursive: true, force: true });
    mkdirSync(join(badGpuTmp, "src"), { recursive: true });
    writeFileSync(join(badGpuTmp, "src", "chart.hull"), "hull S[4] { v: [4]f32 }\n", "utf8");
    writeFileSync(
      join(badGpuTmp, "src", "entry.ts"),
      'import { createHullHost } from "./chart.hull?gpu";\nexport { createHullHost };\n',
      "utf8",
    );
    expect(() => generateHullTypes({ root: badGpuTmp, hullBin: HULL_BIN })).toThrow(".hull?canvas");
    rmSync(badGpuTmp, { recursive: true, force: true });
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
      { ok: true, entry_point_list: [], binding_list: [], entry_point_bindings: [], struct_list: [], tune_spaces: [] },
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

    // 4. Colliding basenames across distinct directories upgrade to exact path-qualified ambient declarations
    const colRoot = "/tmp/hull-vite-test-collision";
    rmSync(colRoot, { recursive: true, force: true });
    mkdirSync(join(colRoot, "src", "a"), { recursive: true });
    mkdirSync(join(colRoot, "src", "b"), { recursive: true });
    writeFileSync(join(colRoot, "src", "a", "sim.hull"), "hull A[1] { v: i32 }\n", "utf8");
    writeFileSync(join(colRoot, "src", "b", "sim.hull"), "hull B[1] { v: i32 }\n", "utf8");
    writeFileSync(join(colRoot, "src", "a", "one.ts"), 'import { HULL_LAYOUT } from "./sim.hull?wasm";\nexport { HULL_LAYOUT };\n', "utf8");
    writeFileSync(join(colRoot, "src", "b", "two.ts"), 'import { HULL_LAYOUT } from "./sim.hull?wasm";\nexport { HULL_LAYOUT };\n', "utf8");
    const scopedRes = generateHullTypes({ root: colRoot, hullBin: HULL_BIN });
    expect(scopedRes.count).toBe(2);
    const scopedDts = readFileSync(scopedRes.outFile, "utf8");
    expect(scopedDts).toContain('declare module "*src/a/sim.hull?wasm"');
    expect(scopedDts).toContain('declare module "*src/b/sim.hull?wasm"');
    expect(scopedDts).not.toContain('declare module "*sim.hull?wasm"');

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
      GPU_TABLES: Record<
        string,
        {
          capacity: number;
          totalBytes: number;
          gpuOnly: true;
          byteLength: number;
          columns: Record<string, { relOffset: number; bytes: number; elemSize: number; len: number }>;
        }
      >;
      STRUCT_SIZES: Record<string, number>;
    } = await import(computeFile);

    const wasmFile = join(tmp, "program.mjs");
    writeFileSync(wasmFile, readFileSync(compileHullFile({ ...opts, target: "wasm" }).jsPath));
    const wasmMod: {
      HULL_LAYOUT: {
        totalBytes: number;
        gpuBytes: number;
        tables: {
          Volume: {
            gpuOnly: true;
            byteLength: number;
            columns: Record<string, { relOffset: number; bytes: number; elemSize: number; len: number }>;
          };
        };
      };
      createProgram(): { tables: Record<string, object>; dispose(): void };
    } = await import(wasmFile);

    const byteLength = wasmMod.HULL_LAYOUT.tables.Volume.byteLength;
    expect(byteLength).toBeGreaterThan(4096 * 8);
    expect(wasmMod.HULL_LAYOUT.tables.Volume.gpuOnly).toBe(true);
    expect(wasmMod.HULL_LAYOUT.gpuBytes).toBe(byteLength);
    expect(wasmMod.HULL_LAYOUT.totalBytes).toBeLessThan(256);
    expect(computeMod.STRUCT_SIZES.VolumeSlab).toBe(byteLength);
    const volCols = wasmMod.HULL_LAYOUT.tables.Volume.columns;
    const densityCol = volCols.density;
    const hitsCol = volCols.hits;
    if (!densityCol || !hitsCol) throw new Error("expected density and hits columns");
    expect(computeMod.GPU_TABLES).toEqual({
      Volume: {
        capacity: 4096,
        totalBytes: byteLength,
        gpuOnly: true,
        byteLength,
        columns: {
          density: {
            relOffset: densityCol.relOffset,
            bytes: densityCol.bytes,
            elemSize: densityCol.elemSize,
            len: densityCol.len,
          },
          hits: {
            relOffset: hitsCol.relOffset,
            bytes: hitsCol.bytes,
            elemSize: hitsCol.elemSize,
            len: hitsCol.len,
          },
        },
      },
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

  test("forwards opts.memory in SSR/test in-memory createProgramStreaming wrapper", async () => {
    const tmp = "/tmp/hull-vite-test-ssr-memory";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    const entryFile = join(tmp, "src", "sim.hull");
    writeFileSync(
      entryFile,
      "hull State[1] { value: i32 }\npub action bump() effects pure { State.value += 1 }\n",
      "utf8",
    );

    const vite = await createViteServer({
      root: tmp,
      configFile: false,
      mode: "test",
      logLevel: "silent",
      plugins: [hull({ hullBin: HULL_BIN, dts: false })],
      server: { middlewareMode: true, ws: false, watch: null },
    });

    try {
      const loaded = await vite.pluginContainer.load(`\0hull:${entryFile}?wasm`, { ssr: true });
      const code = typeof loaded === "string" ? loaded : loaded?.code;
      expect(code).toBeDefined();
      if (!code) throw new Error("missing loaded code");
      expect(code).toContain("createProgramFromBytes(WASM_BYTES, opts?.memory)");

      const modFile = join(tmp, "ssr-sim.mjs");
      writeFileSync(modFile, code, "utf8");
      const mod: {
        HULL_LAYOUT: {
          readonly minPages: number;
          readonly tables: { readonly State: { readonly columns: { readonly value: { readonly offset: number } } } };
        };
        createProgramStreaming: (
          url?: string | URL,
          opts?: { readonly memory?: WebAssembly.Memory },
        ) => Promise<{
          readonly memory: WebAssembly.Memory;
          readonly tables: { readonly State: { readonly value: Int32Array } };
          readonly actions: { readonly bump: () => void };
          dispose(): void;
        }>;
      } = await import(`${modFile}?t=${Date.now()}`);

      // Default call (no memory supplied) allocates fresh memory
      const fresh = await mod.createProgramStreaming();
      fresh.actions.bump();
      expect(fresh.tables.State.value[0]).toBe(1);
      fresh.dispose();

      // Supplied WebAssembly.Memory is preserved and mutated in place
      const sharedMem = new WebAssembly.Memory({ initial: mod.HULL_LAYOUT.minPages });
      const valOff = mod.HULL_LAYOUT.tables.State.columns.value.offset;
      new DataView(sharedMem.buffer).setInt32(valOff, 41, true);

      const prog = await mod.createProgramStreaming(undefined, { memory: sharedMem });
      expect(prog.memory).toBe(sharedMem);
      expect(prog.tables.State.value[0]).toBe(41);
      prog.actions.bump();
      expect(prog.tables.State.value[0]).toBe(42);
      expect(new DataView(sharedMem.buffer).getInt32(valOff, true)).toBe(42);
      prog.dispose();
    } finally {
      await vite.close();
      rmSync(tmp, { recursive: true, force: true });
    }
  });

  test("supports .hull?render virtual module validation, reflection, GPU_TABLES, and strict fail-closed errors", async () => {
    const tmp = "/tmp/hull-vite-test-hull-render";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });

    expect(parseHullImportId("./scene.hull?render")).toEqual({
      filePath: "./scene.hull",
      target: "render",
    });

    const entryPath = join(tmp, "src", "scene.hull");
    writeFileSync(
      entryPath,
      `hull Params[1] {
  time: f32
}
gpu hull Sprites[32] {
  x: [32]f32
}
pub action tick() effects pure {
  Params.time += 0.016
}
`,
      "utf8",
    );

    // Missing render.wgsl fails clearly
    expect(() =>
      loadHullRenderJs({
        hullBin: HULL_BIN,
        root: tmp,
        entryFile: entryPath,
        check: false,
        wgslRenderPath: null,
      }),
    ).toThrow("@vertex fn");

    // Compute-only WGSL fails ?render stage check
    const computeOnlyPath = join(tmp, "compute_only.wgsl");
    writeFileSync(
      computeOnlyPath,
      `@compute @workgroup_size(1)
fn cs_only() {}
`,
      "utf8",
    );
    expect(() =>
      loadHullRenderJs({
        hullBin: HULL_BIN,
        root: tmp,
        entryFile: entryPath,
        check: false,
        wgslRenderPath: computeOnlyPath,
      }),
    ).toThrow("@vertex");

    // Valid render.wgsl with @vertex, @fragment, and gpuOnly table header
    const renderWgslPath = join(tmp, "render.wgsl");
    writeFileSync(
      renderWgslPath,
      `// Table \`Sprites\`: capacity=32, gpuOnly, totalBytes=144
struct SpritesSlab {
  _len: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
  x: array<f32, 32>,
}

struct Uniforms {
  time: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> sprites: SpritesSlab;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(sprites.x[vi] + u.time * 0.0, 0.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(pos.x * 0.0 + u.time, 0.2, 0.4, 1.0);
}
`,
      "utf8",
    );

    const loaded = loadHullRenderJs({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: entryPath,
      check: false,
      wgslRenderPath: renderWgslPath,
    });
    const modFile = join(tmp, "render-virtual.mjs");
    writeFileSync(modFile, loaded, "utf8");
    const mod: {
      default: string;
      ENTRY_POINTS: { readonly vs_main: string; readonly fs_main: string };
      BINDINGS: { readonly u: { group: number; binding: number; kind: string }; readonly sprites: { group: number; binding: number; kind: string } };
      ENTRY_BINDINGS: { readonly vs_main: ShaderBindingMap; readonly fs_main: ShaderBindingMap };
      GPU_TABLES: { readonly Sprites: { capacity: number; totalBytes: number; gpuOnly: true; byteLength: number } };
    } = await import(`${modFile}?t=${Date.now()}`);

    expect(mod.default).toContain("@vertex");
    expect(mod.default).toContain("@fragment");
    expect(mod.ENTRY_POINTS).toEqual({ vs_main: "vs_main", fs_main: "fs_main" });
    expect(mod.BINDINGS.u).toEqual({ group: 0, binding: 0, kind: "uniform" });
    expect(mod.BINDINGS.sprites).toEqual({ group: 0, binding: 1, kind: "storage" });
    expect(mod.ENTRY_BINDINGS.vs_main).toEqual({
      u: { group: 0, binding: 0, kind: "uniform" },
      sprites: { group: 0, binding: 1, kind: "storage" },
    });
    expect(mod.ENTRY_BINDINGS.fs_main).toEqual({
      u: { group: 0, binding: 0, kind: "uniform" },
    });
    expect(mod.GPU_TABLES.Sprites).toEqual({
      capacity: 32,
      totalBytes: 144,
      gpuOnly: true,
      byteLength: 144,
      columns: {},
    });

    // End-to-end Vite plugin + dts.ts `.hull?render` using compiled cache dir seeded with render.wgsl
    const compiled = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: entryPath,
      target: "render",
      check: false,
    });
    writeFileSync(join(compiled.outDir, "render.wgsl"), readFileSync(renderWgslPath, "utf8"), "utf8");
    writeFileSync(
      join(tmp, "src", "viewer.ts"),
      'import renderCode, { ENTRY_BINDINGS, ENTRY_POINTS, GPU_TABLES } from "./scene.hull?render";\nexport { renderCode, ENTRY_BINDINGS, ENTRY_POINTS, GPU_TABLES };\n',
      "utf8",
    );

    const dtsRes = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    expect(dtsRes.count).toBe(1);
    const dtsText = readFileSync(dtsRes.outFile, "utf8");
    expect(dtsText).toContain('declare module "*scene.hull?render"');
    expect(dtsText).toContain('readonly "vs_main": "vs_main"');
    expect(dtsText).toContain('readonly "fs_main": "fs_main"');
    expect(dtsText).toContain("export const GPU_TABLES:");

    const vite = await createViteServer({
      root: tmp,
      configFile: false,
      mode: "development",
      logLevel: "silent",
      plugins: [hull({ hullBin: HULL_BIN, dts: false })],
      server: { middlewareMode: true, ws: false, watch: null },
    });
    try {
      const loadedPlugin = await vite.pluginContainer.load(`\0hull:${entryPath}?render`);
      const pluginCode = typeof loadedPlugin === "string" ? loadedPlugin : loadedPlugin?.code;
      expect(pluginCode).toContain("ENTRY_BINDINGS");
      expect(pluginCode).toContain("GPU_TABLES");
      expect(pluginCode).toContain("vs_main");
      expect(pluginCode).toContain("fs_main");
    } finally {
      await vite.close();
    }

    rmSync(tmp, { recursive: true, force: true });
  });

  test("generateHullTypes scans src/, games/, parts/, and core/ and scopes colliding multi-game sim.hull & .wgsl declarations", () => {
    const tmp = "/tmp/hull-vite-test-multigame-dts";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    mkdirSync(join(tmp, "games", "fleet"), { recursive: true });
    mkdirSync(join(tmp, "games", "arena"), { recursive: true });
    mkdirSync(join(tmp, "parts", "hud"), { recursive: true });
    mkdirSync(join(tmp, "core"), { recursive: true });

    writeFileSync(join(tmp, "games", "fleet", "sim.hull"), "hull Fleet[4] { hp: [4]f32 }\n", "utf8");
    writeFileSync(join(tmp, "games", "arena", "sim.hull"), "hull Arena[4] { score: [4]i32 }\n", "utf8");
    writeFileSync(join(tmp, "parts", "hud", "meter.hull"), "hull Meter[1] { pct: f32 }\n", "utf8");
    writeFileSync(join(tmp, "core", "clock.hull"), "hull Clock[1] { tick: i32 }\n", "utf8");

    const wgslSrc = `@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return vec4<f32>(p.x * 0.0, 0.5, 0.5, 1.0); }\n`;
    writeFileSync(join(tmp, "games", "fleet", "shade.wgsl"), wgslSrc, "utf8");
    writeFileSync(join(tmp, "games", "arena", "shade.wgsl"), wgslSrc, "utf8");

    writeFileSync(
      join(tmp, "games", "fleet", "stage.ts"),
      'import { HULL_LAYOUT } from "./sim.hull?wasm";\nimport shade from "./shade.wgsl";\nexport { HULL_LAYOUT, shade };\n',
      "utf8",
    );
    writeFileSync(
      join(tmp, "games", "arena", "stage.ts"),
      'import { HULL_LAYOUT } from "./sim.hull?wasm";\nimport shade from "./shade.wgsl";\nexport { HULL_LAYOUT, shade };\n',
      "utf8",
    );
    writeFileSync(
      join(tmp, "parts", "hud", "view.ts"),
      'import { HULL_LAYOUT } from "./meter.hull?wasm";\nexport { HULL_LAYOUT };\n',
      "utf8",
    );
    writeFileSync(
      join(tmp, "core", "loop.ts"),
      'import { HULL_LAYOUT } from "./clock.hull?wasm";\nexport { HULL_LAYOUT };\n',
      "utf8",
    );
    writeFileSync(
      join(tmp, "src", "index.ts"),
      'import { HULL_LAYOUT } from "../games/fleet/sim.hull?wasm";\nexport { HULL_LAYOUT };\n',
      "utf8",
    );

    const res = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    // 4 hull modules (games/fleet/sim, games/arena/sim, parts/hud/meter, core/clock) + 2 wgsl modules
    expect(res.count).toBe(6);
    const dts = readFileSync(res.outFile, "utf8");
    // Colliding sim.hull and shade.wgsl are path-qualified instead of emitting colliding wildcards
    expect(dts).toContain('declare module "*games/fleet/sim.hull?wasm"');
    expect(dts).toContain('declare module "*games/arena/sim.hull?wasm"');
    expect(dts).not.toContain('declare module "*sim.hull?wasm"');
    expect(dts).toContain('declare module "*games/fleet/shade.wgsl"');
    expect(dts).toContain('declare module "*games/arena/shade.wgsl"');
    expect(dts).not.toContain('declare module "*shade.wgsl"');
    // Non-colliding modules in parts/ and core/ are discovered and declared cleanly
    expect(dts).toContain('declare module "*meter.hull?wasm"');
    expect(dts).toContain('declare module "*clock.hull?wasm"');

    rmSync(tmp, { recursive: true, force: true });
  });

  test("modifying .config.hull invalidates the .checked cache key and re-runs hull check", () => {
    const tmp = "/tmp/hull-vite-test-config-invalidation";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "core"), { recursive: true });
    mkdirSync(join(tmp, "parts"), { recursive: true });

    const cfgPath = join(tmp, ".config.hull");
    const corePath = join(tmp, "core", "types.hull");
    const partsPath = join(tmp, "parts", "move.hull");

    writeFileSync(corePath, "hull CoreTypes[1] { tick: i32 }\n", "utf8");
    writeFileSync(
      partsPath,
      'use "../core/types"\nhull Mover[1] { speed: f32 }\npub action step() effects pure { Mover.speed += 1.0 }\n',
      "utf8",
    );
    writeFileSync(
      cfgPath,
      `config {
  layers {
    layer core { dir: "core", allow: ["core"] }
    layer parts { dir: "parts", allow: ["core", "parts"] }
  }
}
`,
      "utf8",
    );

    const first = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: partsPath,
      target: "wasm",
      check: true,
    });
    expect(first.deps).toContain(cfgPath);
    expect(existsSync(join(first.outDir, ".checked"))).toBe(true);

    // Tighten .config.hull so `parts` can no longer import `core`
    writeFileSync(
      cfgPath,
      `config {
  layers {
    layer core { dir: "core", allow: ["core"] }
    layer parts { dir: "parts", allow: ["parts"] }
  }
}
`,
      "utf8",
    );

    expect(() =>
      compileHullFile({
        hullBin: HULL_BIN,
        root: tmp,
        entryFile: partsPath,
        target: "wasm",
        check: true,
      }),
    ).toThrow();

    rmSync(tmp, { recursive: true, force: true });
  });

  test("GPU_TABLES emits exact per-column relOffset/bytes/elemSize/len matching HULL_LAYOUT 1-for-1", async () => {
    const tmp = "/tmp/hull-vite-test-gpu-table-columns";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    const shaderPath = join(tmp, "src", "pool.hull");
    writeFileSync(
      shaderPath,
      `gpu hull Particles[64] {
  pos: [64]Vec4
  vel: [64]Vec3
  life: [64]f32
  active_count: u32
}

@compute(workgroup: 64)
fn step(i: u32, p: mut Particles) {
  if i < 64 {
    p.life[i] = p.life[i] - 0.016
  }
}
`,
      "utf8",
    );

    const compiled = compileHullFile({
      hullBin: HULL_BIN,
      root: tmp,
      entryFile: shaderPath,
      target: "compute",
      check: true,
    });
    expect(compiled.wgslComputePath).not.toBeNull();
    if (compiled.wgslComputePath === null) throw new Error("expected compute.wgsl");
    const wgsl = readFileSync(compiled.wgslComputePath, "utf8");
    const tables = gpuTablesOf(wgsl);
    const pTable = tables.Particles;
    expect(pTable).toBeDefined();
    if (!pTable) throw new Error("expected Particles in GPU_TABLES");
    expect(pTable.capacity).toBe(64);
    expect(pTable.gpuOnly).toBe(true);
    expect(pTable.columns.pos?.elemSize).toBe(16);
    expect(pTable.columns.pos?.len).toBe(64);
    expect(pTable.columns.vel?.elemSize).toBe(16);
    expect(pTable.columns.vel?.len).toBe(64);
    expect(pTable.columns.life?.elemSize).toBe(4);
    expect(pTable.columns.life?.len).toBe(64);
    expect(pTable.columns.active_count?.len).toBe(1);
    expect(pTable.columns.active_count?.bytes).toBe(4);
    expect(pTable.columns._len).toBeUndefined();
    expect(pTable.columns._gen).toBeUndefined();

    // Verify 1-for-1 parity with HULL_LAYOUT emitted in program.js
    const progMod: {
      readonly HULL_LAYOUT: {
        readonly tables: Record<string, { readonly columns: Record<string, { readonly relOffset: number; readonly bytes: number }> }>;
      };
    } = await import(compiled.jsPath);
    const layoutCols = progMod.HULL_LAYOUT.tables.Particles?.columns;
    expect(layoutCols).toBeDefined();
    if (!layoutCols) throw new Error("expected HULL_LAYOUT.tables.Particles.columns");
    for (const colName of ["pos", "vel", "life", "active_count"] as const) {
      expect(pTable.columns[colName]?.relOffset).toBe(layoutCols[colName]?.relOffset);
      expect(pTable.columns[colName]?.bytes).toBe(layoutCols[colName]?.bytes);
    }

    const jsOut = gpuTablesJs(wgsl);
    expect(jsOut).toContain("columns:Object.freeze(");
    expect(jsOut).toContain('["Particles"]:Object.freeze(');
    expect(jsOut).toContain('["pos"]:Object.freeze(');
    const dtsOut = gpuTablesDts(wgsl);
    expect(dtsOut).toContain(`readonly "pos": { readonly relOffset: ${pTable.columns.pos?.relOffset};`);
    expect(dtsOut).toContain(`readonly "active_count": { readonly relOffset: ${pTable.columns.active_count?.relOffset};`);

    // Computed property keys preserve even __proto__ without prototype mutation.
    const protoWgsl =
      "// Table `Safe`: capacity=4, gpuOnly, totalBytes=16\nstruct SafeSlab {\n  __proto__: u32, // relOffset: 8, absOffset: 8, bytes: 4 — u32 (4B, align 4)\n};\n";
    expect(gpuTablesJs(protoWgsl)).toContain('["__proto__"]:Object.freeze(');

    rmSync(tmp, { recursive: true, force: true });
  });

  test("discoverHullPackages, hull().config/configEnvironment, bare package .hull imports, and package @hull-structs", async () => {
    const tmp = "/tmp/hull-vite-test-auto-optimize-deps";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    mkdirSync(join(tmp, "ext-engine", "core"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "@test", "engine"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "@test", "trans-hull"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "@test", "shaders"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "@test", "src-pkg", "src"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "false-pos"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "plain-lib"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "@hull-lang", "vite", "templates"), { recursive: true });

    writeFileSync(
      join(tmp, "package.json"),
      JSON.stringify({
        name: "consumer-app",
        dependencies: {
          "@test/engine": "1.0.0",
          "@test/shaders": "1.0.0",
          "@test/src-pkg": "1.0.0",
          "false-pos": "1.0.0",
          "plain-lib": "1.0.0",
        },
        devDependencies: {
          "@hull-lang/vite": "0.5.0",
        },
      }),
      "utf8",
    );
    writeFileSync(
      join(tmp, "node_modules", "@test", "engine", "package.json"),
      JSON.stringify({ name: "@test/engine", dependencies: { "@test/trans-hull": "1.0.0" } }),
      "utf8",
    );
    writeFileSync(join(tmp, "node_modules", "@test", "engine", ".config.hull"), "config {}\n", "utf8");
    writeFileSync(join(tmp, "node_modules", "@test", "trans-hull", "package.json"), '{"name":"@test/trans-hull"}', "utf8");
    writeFileSync(join(tmp, "node_modules", "@test", "trans-hull", ".config.hull"), "config {}\n", "utf8");
    writeFileSync(
      join(tmp, "node_modules", "@test", "shaders", "package.json"),
      JSON.stringify({ name: "@test/shaders", exports: { "./*.hull": "./*.hull" } }),
      "utf8",
    );
    writeFileSync(
      join(tmp, "node_modules", "@test", "shaders", "foo.hull"),
      "hull Foo[4] { x: [4]f32 }\npub action bump(f: mut Foo) effects pure { f.x[0] += 1.0 }\n",
      "utf8",
    );
    writeFileSync(join(tmp, "node_modules", "@test", "src-pkg", "package.json"), '{"name":"@test/src-pkg"}', "utf8");
    writeFileSync(join(tmp, "node_modules", "@test", "src-pkg", "src", "sim.hull"), "hull S { x: i32 }\n", "utf8");
    // False positive guard: `.hull.js` and `.hull-types/*.d.ts` must NOT trigger `.hull` package discovery.
    writeFileSync(
      join(tmp, "node_modules", "false-pos", "package.json"),
      JSON.stringify({
        name: "false-pos",
        exports: { "./sim": "./dist/sim.hull.js", "./types": "./.hull-types/index.d.ts" },
      }),
      "utf8",
    );
    writeFileSync(join(tmp, "node_modules", "plain-lib", "package.json"), '{"name":"plain-lib"}', "utf8");
    writeFileSync(join(tmp, "node_modules", "@hull-lang", "vite", "package.json"), '{"name":"@hull-lang/vite"}', "utf8");
    writeFileSync(join(tmp, "node_modules", "@hull-lang", "vite", "templates", "sim.hull"), "hull T { x: i32 }\n", "utf8");

    const expectedPkgs = ["@test/engine", "@test/shaders", "@test/src-pkg", "@test/trans-hull"];
    expect(discoverHullPackages(tmp)).toEqual(expectedPkgs);
    // Walking upward from root="src" finds parent package.json.
    expect(discoverHullPackages(join(tmp, "src"))).toEqual(expectedPkgs);

    const resolvedServe = await resolveConfig(
      {
        root: tmp,
        configFile: false,
        environments: { worker: {} },
        plugins: [hull({ hullBin: HULL_BIN, dts: false })],
      },
      "serve",
    );
    expect(resolvedServe.optimizeDeps.exclude).toEqual(expect.arrayContaining(expectedPkgs));
    expect(resolvedServe.ssr.noExternal).toEqual(expect.arrayContaining(expectedPkgs));
    expect(resolvedServe.environments.worker?.optimizeDeps.exclude).toEqual(expect.arrayContaining(expectedPkgs));
    expect(resolvedServe.environments.worker?.resolve.noExternal).toEqual(expect.arrayContaining(expectedPkgs));

    const resolvedOptOut = await resolveConfig(
      {
        root: tmp,
        configFile: false,
        plugins: [hull({ hullBin: HULL_BIN, dts: false, autoExcludeHullPackages: false })],
      },
      "serve",
    );
    expect(resolvedOptOut.optimizeDeps.exclude).not.toContain("@test/engine");

    const resolvedTrue = await resolveConfig(
      {
        root: tmp,
        configFile: false,
        ssr: { noExternal: true },
        plugins: [hull({ hullBin: HULL_BIN, dts: false })],
      },
      "build",
    );
    expect(resolvedTrue.ssr.noExternal).toBe(true);
    expect(resolvedTrue.optimizeDeps.exclude).toEqual(expect.arrayContaining(expectedPkgs));

    // Bare package `.hull?wasm` import resolves in both generateHullTypes and Vite dev server.
    writeFileSync(
      join(tmp, "src", "use-bare.ts"),
      'import { createProgramStreaming } from "@test/shaders/foo.hull?wasm";\nexport { createProgramStreaming };\n',
      "utf8",
    );
    const bareTypes = generateHullTypes({ root: tmp, hullBin: HULL_BIN });
    expect(bareTypes.count).toBe(1);
    expect(readFileSync(bareTypes.outFile, "utf8")).toContain('declare module "@test/shaders/foo.hull?wasm"');

    // Package-prefixed `// @hull-structs` resolves identically in Vite processWgslFile via .config.hull packages.
    writeFileSync(
      join(tmp, ".config.hull"),
      'config {\n  packages { "@acme/engine": "./ext-engine" }\n}\n',
      "utf8",
    );
    writeFileSync(join(tmp, "ext-engine", "core", "slab.hull"), "hull ExtSlab[8] { val: [8]f32 }\n", "utf8");
    const pkgWgsl = join(tmp, "src", "pkg.wgsl");
    writeFileSync(
      pkgWgsl,
      '// @hull-structs "@acme/engine/core/slab.hull"\n@group(0) @binding(0) var<storage, read> ext: ExtSlabSlab;\n@compute @workgroup_size(1) fn cs_main() { let _v = ext.val[0]; }\n',
      "utf8",
    );
    const procPkg = processWgslFile({ hullBin: HULL_BIN, root: tmp, wgslFile: pkgWgsl, checkHull: true });
    expect(procPkg.structs.some((s) => s.name === "ExtSlabSlab")).toBe(true);
    expect(procPkg.hullDeps).toContain(join(tmp, ".config.hull"));

    rmSync(tmp, { recursive: true, force: true });
  });

  test("capacities in .config.hull override both imported and direct package .hull entries and invalidate cache on edit", () => {
    const tmp = "/tmp/hull-vite-capacities-test";
    rmSync(tmp, { recursive: true, force: true });
    mkdirSync(join(tmp, "src"), { recursive: true });
    mkdirSync(join(tmp, "node_modules", "@test", "engine", "core"), { recursive: true });

    // Package ships its own .config.hull with layers and small default table capacities
    writeFileSync(
      join(tmp, "node_modules", "@test", "engine", ".config.hull"),
      'config {\n  layers {\n    layer core { dir: "core", allow: ["core"] }\n  }\n}\n',
      "utf8",
    );
    writeFileSync(
      join(tmp, "node_modules", "@test", "engine", "core", "surface.hull"),
      "hull SurfaceMaterials[16] {\n  friction: [16]f32\n}\nfn mat_cap() -> i32 {\n  return i32(SurfaceMaterials.cap)\n}\n",
      "utf8",
    );

    const cfgPath = join(tmp, ".config.hull");
    writeFileSync(
      cfgPath,
      'config {\n  packages { "@test/engine": "./node_modules/@test/engine" }\n  capacities { SurfaceMaterials: 128 }\n}\n',
      "utf8",
    );
    const appSim = join(tmp, "src", "sim.hull");
    writeFileSync(appSim, 'use "@test/engine/core/surface.hull"\nfn app_cap() -> i32 {\n  return mat_cap()\n}\n', "utf8");

    // 1. App entry importing package table gets capacity 128 in HULL_LAYOUT and structs.wgsl
    const appRes1 = compileHullFile({ hullBin: HULL_BIN, root: tmp, entryFile: appSim, target: "wasm", check: true });
    expect(readFileSync(appRes1.jsPath, "utf8")).toContain("capacity: 128");
    expect(appRes1.wgslStructsPath).toBeTruthy();
    if (appRes1.wgslStructsPath) {
      expect(readFileSync(appRes1.wgslStructsPath, "utf8")).toContain("array<f32, 128>");
    }

    // 2. Direct package entry (whose nearest .config.hull is inside node_modules) receives root capacities via --capacities-from
    const pkgEntry = join(tmp, "node_modules", "@test", "engine", "core", "surface.hull");
    const pkgRes1 = compileHullFile({ hullBin: HULL_BIN, root: tmp, entryFile: pkgEntry, target: "wasm", check: true });
    expect(pkgRes1.deps).toContain(cfgPath);
    expect(readFileSync(pkgRes1.jsPath, "utf8")).toContain("capacity: 128");
    expect(pkgRes1.wgslStructsPath).toBeTruthy();
    if (pkgRes1.wgslStructsPath) {
      expect(readFileSync(pkgRes1.wgslStructsPath, "utf8")).toContain("array<f32, 128>");
    }

    // 3. Editing root .config.hull capacities invalidates cache and recompiles both to 256
    writeFileSync(
      cfgPath,
      'config {\n  packages { "@test/engine": "./node_modules/@test/engine" }\n  capacities { SurfaceMaterials: 256 }\n}\n',
      "utf8",
    );
    const appRes2 = compileHullFile({ hullBin: HULL_BIN, root: tmp, entryFile: appSim, target: "wasm", check: true });
    const pkgRes2 = compileHullFile({ hullBin: HULL_BIN, root: tmp, entryFile: pkgEntry, target: "wasm", check: true });
    expect(appRes2.outDir).not.toBe(appRes1.outDir);
    expect(pkgRes2.outDir).not.toBe(pkgRes1.outDir);
    expect(readFileSync(appRes2.jsPath, "utf8")).toContain("capacity: 256");
    expect(readFileSync(pkgRes2.jsPath, "utf8")).toContain("capacity: 256");

    // 4. App-owned nested .config.hull retains precedence over root .config.hull (matches CLI)
    mkdirSync(join(tmp, "src", "nested"), { recursive: true });
    writeFileSync(
      join(tmp, "src", "nested", ".config.hull"),
      "config {\n  capacities { LocalTbl: 64 }\n}\n",
      "utf8",
    );
    writeFileSync(
      cfgPath,
      'config {\n  packages { "@test/engine": "./node_modules/@test/engine" }\n  capacities { SurfaceMaterials: 256, LocalTbl: 128 }\n}\n',
      "utf8",
    );
    const nestedFile = join(tmp, "src", "nested", "local.hull");
    writeFileSync(nestedFile, "hull LocalTbl[16] {\n  v: [16]f32\n}\nfn cap_v() -> i32 {\n  return i32(LocalTbl.cap)\n}\n", "utf8");
    const nestedRes = compileHullFile({ hullBin: HULL_BIN, root: tmp, entryFile: nestedFile, target: "wasm", check: true });
    expect(readFileSync(nestedRes.jsPath, "utf8")).toContain("capacity: 64");
    expect(nestedRes.deps).not.toContain(cfgPath);

    // 5. Monorepo-level .config.hull above Vite root is tracked in deps and invalidates cache on edit
    const monoRoot = "/tmp/hull-vite-monorepo-cap-test";
    rmSync(monoRoot, { recursive: true, force: true });
    mkdirSync(join(monoRoot, "apps", "g", "src"), { recursive: true });
    const monoCfg = join(monoRoot, ".config.hull");
    const monoEntry = join(monoRoot, "apps", "g", "src", "t.hull");
    writeFileSync(monoCfg, "config { capacities { MonoTbl: 64 } }\n", "utf8");
    writeFileSync(monoEntry, "hull MonoTbl[16] { v: [16]f32 }\nfn m() -> i32 { return i32(MonoTbl.cap) }\n", "utf8");
    const monoRes1 = compileHullFile({ hullBin: HULL_BIN, root: join(monoRoot, "apps", "g"), entryFile: monoEntry, target: "wasm", check: true });
    expect(monoRes1.deps).toContain(monoCfg);
    expect(readFileSync(monoRes1.jsPath, "utf8")).toContain("capacity: 64");
    writeFileSync(monoCfg, "config { capacities { MonoTbl: 128 } }\n", "utf8");
    const monoRes2 = compileHullFile({ hullBin: HULL_BIN, root: join(monoRoot, "apps", "g"), entryFile: monoEntry, target: "wasm", check: true });
    expect(monoRes2.outDir).not.toBe(monoRes1.outDir);
    expect(readFileSync(monoRes2.jsPath, "utf8")).toContain("capacity: 128");

    // 6. Monorepo config above Vite root is also forwarded to package entries with their own .config.hull
    mkdirSync(join(monoRoot, "node_modules", "@test", "mono-pkg", "core"), { recursive: true });
    writeFileSync(
      join(monoRoot, "node_modules", "@test", "mono-pkg", ".config.hull"),
      'config { layers { layer core { dir: "core", allow: ["core"] } } }\n',
      "utf8",
    );
    const monoPkgEntry = join(monoRoot, "node_modules", "@test", "mono-pkg", "core", "mat.hull");
    writeFileSync(monoPkgEntry, "hull MonoTbl[16] { v: [16]f32 }\nfn p() -> i32 { return i32(MonoTbl.cap) }\n", "utf8");
    const monoPkgRes = compileHullFile({
      hullBin: HULL_BIN,
      root: join(monoRoot, "apps", "g"),
      entryFile: monoPkgEntry,
      target: "wasm",
      check: true,
    });
    expect(monoPkgRes.deps).toContain(monoCfg);
    expect(readFileSync(monoPkgRes.jsPath, "utf8")).toContain("capacity: 128");

    // 7. Symlinked workspace package (resolved to realpath packages/e inside Vite root) inherits workspace capacities
    mkdirSync(join(tmp, "packages", "sym-eng", "core"), { recursive: true });
    writeFileSync(
      join(tmp, "packages", "sym-eng", ".config.hull"),
      'config { layers { layer core { dir: "core", allow: ["core"] } } }\n',
      "utf8",
    );
    const symRealEntry = join(tmp, "packages", "sym-eng", "core", "mat.hull");
    writeFileSync(symRealEntry, "hull SurfaceMaterials[16] { v: [16]f32 }\nfn s() -> i32 { return i32(SurfaceMaterials.cap) }\n", "utf8");
    symlinkSync(join(tmp, "packages", "sym-eng"), join(tmp, "node_modules", "@test", "sym-eng"), "dir");
    writeFileSync(
      cfgPath,
      'config {\n  packages { "@test/engine": "./node_modules/@test/engine", "@test/sym-eng": "./node_modules/@test/sym-eng" }\n  capacities { SurfaceMaterials: 256 }\n}\n',
      "utf8",
    );
    const symRes = compileHullFile({ hullBin: HULL_BIN, root: tmp, entryFile: symRealEntry, target: "wasm", check: true });
    expect(symRes.deps).toContain(cfgPath);
    expect(readFileSync(symRes.jsPath, "utf8")).toContain("capacity: 256");

    rmSync(monoRoot, { recursive: true, force: true });
    rmSync(tmp, { recursive: true, force: true });
  });
});
