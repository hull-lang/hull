//! Tests for composable `@canvas` `ComputePass` (`var<storage, read_write>`),
//! shared ComputePass + ShaderPass single-GPUDevice/single-GPUBuffer pipeline,
//! `_cpSeeded` one-time upload + `state_rev` re-seed, custom inline `wgsl:` with `aux`,
//! and strict 0-byte tree-shaking when unused.
//! Pure Layer 1 test suite using `std.testing.allocator` (zero memory leaks).

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const tutil = @import("tests.zig");

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

test "ComputePass(mode: integrate) + ShaderPass share 1 GPUDevice, 1 GPUBuffer, and 1 GPUCommandEncoder" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Sim {
        \\  bg: #08111f
        \\  primary: #38bdf8
        \\  accent: #34d399
        \\  border: #1e293b
        \\  dark { bg: #030712, primary: #0ea5e9, accent: #10b981, border: #0f172a }
        \\}
        \\hull Particles[256] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }
        \\view Swarm(particles: Particles) uses Sim {
        \\  @canvas Canvas(label: "GPU Particle Sim", role: Img, width: 800px, height: 600px, bg: Sim.bg) {
        \\    @canvas ComputePass(source: Particles, workgroup: 64, mode: "integrate")
        \\    ShaderPass(source: Particles, mode: "procedural")
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), bundle.canvas_count);
    try std.testing.expectEqual(@as(usize, 1), bundle.compute_pass_count);
    try std.testing.expectEqual(@as(usize, 1), bundle.shader_pass_count);
    try std.testing.expectEqualStrings("Particles", bundle.table_name);
    try std.testing.expectEqual(@as(u32, 256), bundle.ring_capacity);

    for (&[_][]const u8{
        "struct ComputeU{dt:f32,time_s:f32,count:u32,cap:u32,cam_x:f32,cam_y:f32,viewport_w:f32,viewport_h:f32};",
        "@group(0) @binding(0) var<uniform> cp_u: ComputeU;",
        "@group(0) @binding(1) var<storage, read_write> cp_src: array<f32>;",
        "@compute @workgroup_size(64) fn cs_cp_0(@builtin(global_invocation_id) gid: vec3<u32>)",
        "x+=vx*dt;y+=vy*dt;",
        "@group(0) @binding(1) var<storage,read> source: array<f32>;",
        "@vertex fn vs_sp_0(",
        "@fragment fn fs_sp_0(",
    }) |tok| try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "cp_aux") == null);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Particles = { cap: 256, count: 256, state_rev: 1, x: new Float32Array(256), y: new Float32Array(256), vx: new Float32Array(256).fill(12), vy: new Float32Array(256).fill(-8) };
        \\Particles.x[0] = 100; Particles.y[0] = 200;
        \\globalThis.__hull = { tables: { Particles } };
        \\const listeners = {}, rafs = [], computePipelines = [], renderPipelines = [], frameLog = [];
        \\let deviceCalls = 0, shaderModules = 0, storageWrites = 0, lastCpU = null, computeBg = null, renderBg = null;
        \\globalThis.window = { addEventListener: (t, f) => (listeners[t] ||= []).push(f), dispatchEvent: (e) => (listeners[e.type] || []).forEach((f) => f(e)) };
        \\globalThis.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => {
        \\    deviceCalls++;
        \\    return {
        \\      createShaderModule: (d) => { shaderModules++; return d; },
        \\      createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d, createBuffer: (d) => ({ ...d }),
        \\      createComputePipeline: (d) => { computePipelines.push(d.compute.entryPoint); return { cs: d.compute.entryPoint, getBindGroupLayout: () => ({}) }; },
        \\      createRenderPipeline: (d) => { renderPipelines.push(d.vertex.entryPoint); return { vs: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }; },
        \\      createBindGroup: (d) => { if (d.layout?.entries?.[0]?.visibility === 4) computeBg = d; else renderBg = d; return d; },
        \\      queue: {
        \\        writeBuffer: (buf, bo, data, dOff, len) => {
        \\          if (buf.usage & 128) storageWrites++;
        \\          if ((buf.usage & 64) && len === 32 && computeBg && buf === computeBg.entries[0].resource.buffer) {
        \\            const ab = data.slice(dOff, dOff + 32);
        \\            lastCpU = { f: Array.from(new Float32Array(ab)), u: Array.from(new Uint32Array(ab)) };
        \\          }
        \\        },
        \\        submit: () => {},
        \\      },
        \\      createCommandEncoder: () => {
        \\        const encOps = []; frameLog.push(encOps);
        \\        return {
        \\          beginComputePass: () => ({ setPipeline(p) { encOps.push(["cp:pipe", p.cs]); }, setBindGroup(s, bg) { encOps.push(["cp:bg", bg.entries[1].resource.buffer]); }, dispatchWorkgroups(n) { encOps.push(["cp:dispatch", n]); }, end() { encOps.push(["cp:end"]); } }),
        \\          beginRenderPass: () => ({ setPipeline(p) { encOps.push(["rp:pipe", p.vs]); }, setBindGroup(s, bg) { encOps.push(["rp:bg", bg.entries[1].resource.buffer]); }, draw(v, i) { encOps.push(["rp:draw", v, i]); }, end() { encOps.push(["rp:end"]); } }),
        \\          finish: () => ({}),
        \\        };
        \\      },
        \\    };
        \\  } }) } },
        \\});
        \\const cv = { clientWidth: 800, clientHeight: 600, width: 800, height: 600, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", watchTables: true, canvases: { 0: { canvas: cv } } });
        \\assert.equal(deviceCalls, 1, "exactly 1 GPUDevice");
        \\assert.equal(shaderModules, 1, "exactly 1 GPUShaderModule");
        \\assert.deepEqual(computePipelines, ["cs_cp_0"]);
        \\assert.deepEqual(renderPipelines, ["vs_sp_0"]);
        \\assert.strictEqual(computeBg.entries[1].resource.buffer, renderBg.entries[1].resource.buffer, "shared GPUBuffer");
        \\assert.equal(storageWrites, 1, "_cpSeeded uploads initial SoA buffer ONCE");
        \\assert.equal(lastCpU.u[2], 256); assert.equal(lastCpU.u[3], 256); assert.ok(lastCpU.f[0] > 0);
        \\const f0 = frameLog[0], cpIdx = f0.findIndex(op => op[0] === "cp:dispatch" && op[1] === 4), rpIdx = f0.findIndex(op => op[0] === "rp:draw" && op[1] === 4);
        \\assert.ok(cpIdx >= 0 && rpIdx > cpIdx, "beginComputePass -> dispatchWorkgroups(4) BEFORE beginRenderPass in SAME encoder");
        \\assert.strictEqual(f0.find(op => op[0] === "cp:bg")[1], f0.find(op => op[0] === "rp:bg")[1]);
        \\mgr.byId(0).renderFrame(); mgr.byId(0).renderFrame(); rafs.shift()();
        \\assert.equal(storageWrites, 1, "GPU evolves buffer in-place with 0 CPU re-uploads while state_rev unchanged");
        \\assert.equal(mgr.byId(0).getStats().computeDispatches, 3);
        \\assert.equal(mgr.byId(0).getStats().computeUploads, 1);
        \\Particles.x[0] = 0; Particles.state_rev = 2; window.dispatchEvent({ type: "hull:commit" });
        \\assert.equal(storageWrites, 2, "state_rev bump re-uploads reset SoA buffer");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "custom inline wgsl ComputePass with 2 storage buffers (source + aux) + Circle mark" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Lab {
        \\  bg: #0f172a
        \\  primary: #38bdf8
        \\  accent: #f472b6
        \\  border: #334155
        \\  dark { bg: #020617, primary: #0ea5e9, accent: #ec4899, border: #1e293b }
        \\}
        \\hull Bodies[256] { x: [256]f32, y: [256]f32, r: [256]f32 }
        \\hull Forces[256] { fx: [256]f32, fy: [256]f32 }
        \\view Physics(bodies: Bodies, forces: Forces) uses Lab {
        \\  @canvas Canvas(label: "Custom Compute", role: Img, width: 640px, height: 480px, bg: Lab.bg) {
        \\    ComputePass(
        \\      source: bodies, aux: forces, workgroup: 32, count: 128,
        \\      wgsl: "source[idx] = source[idx] + aux[idx] * dt; source[cap + idx] = source[cap + idx] + aux[cap + idx] * dt;"
        \\    )
        \\    Circle(x: bodies.x, y: bodies.y, r: bodies.r, fill: Lab.primary)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), bundle.compute_pass_count);
    try std.testing.expectEqual(@as(usize, 0), bundle.shader_pass_count);
    for (&[_][]const u8{
        "@group(0) @binding(0) var<uniform> cp_u: ComputeU;",
        "@group(0) @binding(1) var<storage, read_write> cp_src: array<f32>;",
        "@group(0) @binding(2) var<storage, read_write> cp_aux: array<f32>;",
        "@compute @workgroup_size(32) fn cs_cp_0(@builtin(global_invocation_id) gid: vec3<u32>)",
        "cp_src[idx] = cp_src[idx] + cp_aux[idx] * dt;",
        "@vertex fn vs_circle(",
    }) |tok| try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) != null);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Bodies = { cap: 256, count: 128, state_rev: 1, x: new Float32Array(256).fill(10), y: new Float32Array(256).fill(20), r: new Float32Array(256).fill(4) };
        \\const Forces = { cap: 256, count: 128, state_rev: 1, fx: new Float32Array(256).fill(1.5), fy: new Float32Array(256).fill(-0.5) };
        \\globalThis.__hull = { tables: { Bodies, Forces } };
        \\globalThis.window = { addEventListener() {} };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
        \\const ops = []; let cpBg = null;
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: (d) => ({ ep: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: (d) => ({ ep: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => { if (d.layout?.entries?.[0]?.visibility === 4) cpBg = d; return d; },
        \\    queue: { writeBuffer() {}, submit() {} },
        \\    createCommandEncoder: () => ({
        \\      beginComputePass: () => ({ setPipeline(p) { ops.push(p.ep); }, setBindGroup() {}, dispatchWorkgroups(n) { ops.push(["wg", n]); }, end() {} }),
        \\      beginRenderPass: () => ({ setPipeline(p) { ops.push(p.ep); }, setBindGroup() {}, draw(v, i) { ops.push(["draw", i]); }, end() {} }),
        \\      finish: () => ({}),
        \\    }),
        \\  }) }) } },
        \\});
        \\const cv = { clientWidth: 640, clientHeight: 480, width: 640, height: 480, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: cv } } });
        \\assert.equal(mgr.byId(0).backend, "webgpu");
        \\assert.deepEqual(cpBg.entries.map(e => e.binding), [0, 1, 2], "uniform@0 + source@1 + aux@2");
        \\assert.deepEqual(ops, ["cs_cp_0", ["wg", 4], "vs_circle", ["draw", 128]], "ceil(128/32)=4 workgroups BEFORE Circle render");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "tree-shaking proof: apps without ComputePass emit 0 bytes of ComputePass WGSL/JS" {
    const gpa = std.testing.allocator;
    const chart_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(chart_src);
    var chart = try compileSrc(gpa, chart_src);
    defer chart.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), chart.compute_pass_count);
    try std.testing.expect(chart.js.len + chart.wgsl.len < 22 * 1024);
    for (&[_][]const u8{ "cs_cp_", "ComputeU", "cp_u", "cp_src", "cp_aux", "_cpPipelines", "_cpSeeded", "cpPool" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, chart.wgsl, tok) == null);
        try std.testing.expect(std.mem.indexOf(u8, chart.js, tok) == null);
    }

    const media_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_media_wall.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(media_src);
    var media = try compileSrc(gpa, media_src);
    defer media.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), media.compute_pass_count);
    for (&[_][]const u8{ "cs_cp_", "dispatchWorkgroups", "beginComputePass", "_cpPipelines", "_cpSeeded", "read_write" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, media.wgsl, tok) == null);
        try std.testing.expect(std.mem.indexOf(u8, media.js, tok) == null);
    }
}

test "single-pass compute coalescing: 3 consecutive ComputePasses share 1 beginComputePass/end and dedup setPipeline" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Sim {
        \\  bg: #08111f
        \\  primary: #38bdf8
        \\  accent: #34d399
        \\  border: #1e293b
        \\  dark { bg: #030712, primary: #0ea5e9, accent: #10b981, border: #0f172a }
        \\}
        \\hull Particles[256] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }
        \\view Multi(particles: Particles) uses Sim {
        \\  @canvas Canvas(label: "Coalesced", role: Img, width: 800px, height: 600px, bg: Sim.bg) {
        \\    ComputePass(source: Particles, workgroup: 64, wgsl: "source[idx] = source[idx] + dt;")
        \\    ComputePass(source: Particles, workgroup: 64, wgsl: "source[idx] = source[idx] * 0.99;")
        \\    ComputePass(source: Particles, workgroup: 64, wgsl: "source[idx] = source[idx] + 1.0;")
        \\    ShaderPass(source: Particles, mode: "procedural")
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), bundle.compute_pass_count);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Particles = { cap: 256, count: 128, state_rev: 1, x: new Float32Array(256), y: new Float32Array(256), vx: new Float32Array(256), vy: new Float32Array(256) };
        \\globalThis.__hull = { tables: { Particles } };
        \\globalThis.window = { addEventListener() {} };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
        \\const frameOps = [];
        \\let beginCpCalls = 0, endCpCalls = 0;
        \\const sharedPipe = { ep: "cs_shared", getBindGroupLayout: () => ({}) };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: (d) => d.compute.entryPoint === "cs_cp_2"
        \\      ? { ep: d.compute.entryPoint, getBindGroupLayout: () => ({}) }
        \\      : sharedPipe,
        \\    createRenderPipeline: (d) => ({ ep: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d,
        \\    queue: { writeBuffer() {}, submit() {} },
        \\    createCommandEncoder: () => {
        \\      const ops = []; frameOps.push(ops);
        \\      return {
        \\        beginComputePass: () => {
        \\          beginCpCalls++;
        \\          ops.push(["cp:begin"]);
        \\          return {
        \\            setPipeline(p) { ops.push(["cp:pipe", p.ep]); },
        \\            setBindGroup() { ops.push(["cp:bg"]); },
        \\            dispatchWorkgroups(n) { ops.push(["cp:dispatch", n]); },
        \\            end() { endCpCalls++; ops.push(["cp:end"]); },
        \\          };
        \\        },
        \\        beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() { ops.push(["rp:end"]); } }),
        \\        finish: () => ({}),
        \\      };
        \\    },
        \\  }) }) } },
        \\});
        \\const cv = { clientWidth: 800, clientHeight: 600, width: 800, height: 600, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: cv } } });
        \\assert.equal(beginCpCalls, 1, "3 consecutive ComputePasses coalesce into exactly 1 beginComputePass");
        \\assert.equal(endCpCalls, 1, "3 consecutive ComputePasses coalesce into exactly 1 end()");
        \\assert.equal(mgr.byId(0).getStats().computeDispatches, 3);
        \\const f0 = frameOps[0];
        \\assert.deepEqual(f0.filter(x => x[0] === "cp:pipe"), [["cp:pipe", "cs_shared"], ["cp:pipe", "cs_cp_2"]], "identical consecutive pipelines deduplicated");
        \\assert.equal(f0.filter(x => x[0] === "cp:dispatch").length, 3);
        \\assert.ok(f0.findIndex(x => x[0] === "cp:end") < f0.findIndex(x => x[0] === "rp:end"));
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
