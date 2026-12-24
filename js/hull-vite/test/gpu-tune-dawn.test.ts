import { describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { compileHullFile, resolveHullBin } from "../src/compiler.ts";
import { loadHullComputeJs } from "../src/plugin.ts";
import { processWgslFile } from "../src/wgsl.ts";
import { TUNED_HULL_SRC } from "./gpu-tune-fixture.ts";

const PLUGIN_DIR = join(import.meta.dir, "..");
const HULL_BIN = resolveHullBin(PLUGIN_DIR);

const dawnPath =
  process.env.HULL_DAWN_WEBGPU_PATH ??
  resolve(import.meta.dir, "../../../../examples/cosmos/node_modules/webgpu/index.js");

describe("@hull-lang/vite Track 9B: Dawn Metal GPU @tune bit-exact parity", () => {
  test.skipIf(!existsSync(dawnPath))(
    "end-to-end compiled .hull -> compute.wgsl -> TUNE_SPACES -> Dawn Metal parity across (wg, items, vec), tail len%4!=0, early return & 0 leaks",
    async () => {
      const root = "/tmp/hull-vite-test-gpu-tune-dawn";
      rmSync(root, { recursive: true, force: true });
      mkdirSync(join(root, "src"), { recursive: true });

      const entryFile = join(root, "src", "sim.hull");
      writeFileSync(entryFile, TUNED_HULL_SRC, "utf8");
      const compiled = compileHullFile({ hullBin: HULL_BIN, root, entryFile, target: "compute", check: false });
      const wgsl = readFileSync(compiled.wgslComputePath ?? "", "utf8");
      const processed = processWgslFile({
        hullBin: HULL_BIN,
        root,
        wgslFile: compiled.wgslComputePath ?? "",
      });
      const intSpace = processed.tuneSpaces?.find((s) => s.entryPoint === "integrate");
      const clampSpace = processed.tuneSpaces?.find((s) => s.entryPoint === "clamp_hp");
      expect(intSpace).toBeDefined();
      expect(clampSpace).toBeDefined();
      expect(intSpace?.itemsEntryPoint).toBe("integrate_items");
      expect(intSpace?.vec4EntryPoint).toBe("integrate_vec4");

      const minModPath = join(root, "sim-min.mjs");
      writeFileSync(
        minModPath,
        loadHullComputeJs({
          hullBin: HULL_BIN,
          root,
          entryFile,
          check: false,
          wgslComputePath: compiled.wgslComputePath,
          minify: true,
        }),
        "utf8",
      );
      const minMod: {
        default: string;
        TUNE_SPACES: { readonly integrate: typeof intSpace };
      } = await import(`${minModPath}?t=${Date.now()}`);
      expect(minMod.default.length).toBeLessThan(wgsl.length * 0.85);

      const sdkBuilt = await Bun.build({
        entrypoints: [resolve(import.meta.dir, "../../hull-sdk/src/index.ts")],
        target: "browser",
        format: "esm",
      });
      expect(sdkBuilt.success).toBe(true);
      const sdkOut = sdkBuilt.outputs[0];
      expect(sdkOut).toBeDefined();
      const sdkUrl = `data:text/javascript;base64,${Buffer.from(await (sdkOut ? sdkOut.text() : Promise.resolve(""))).toString("base64")}`;
      const progJsPath = compiled.jsPath;

      const script = `
        import assert from "node:assert/strict";
        import { create, globals } from ${JSON.stringify(dawnPath)};
        import { createTuneCache, installGpuLeakGuard, specializeComputeWgsl, tuneComputeKernel } from ${JSON.stringify(sdkUrl)};
        import { HULL_LAYOUT } from ${JSON.stringify(progJsPath)};
        Object.assign(globalThis, globals);

        const gpu = create([]);
        const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter) { console.log(JSON.stringify({ skipped: true })); process.exit(0); }
        const reqFeatures = adapter.features.has("timestamp-query") ? ["timestamp-query"] : [];
        const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
        const guard = installGpuLeakGuard(device);

        const wgsl = ${JSON.stringify(wgsl)};
        const minWgsl = ${JSON.stringify(minMod.default)};
        const intSpace = ${JSON.stringify(intSpace)};
        const minIntSpace = ${JSON.stringify(minMod.TUNE_SPACES.integrate)};
        const clampSpace = ${JSON.stringify(clampSpace)};
        const bLayout = HULL_LAYOUT.tables.Bodies;
        const pLayout = HULL_LAYOUT.tables.Params;
        const cLayout = HULL_LAYOUT.tables.Constants;
        const LEN = 131; // non-multiple-of-4 tail!
        const dt = Math.fround(0.016);
        const damping = Math.fround(0.95);

        function buildSlabs() {
          const bodiesBuf = new ArrayBuffer(bLayout.totalBytes);
          const bU32 = new Uint32Array(bodiesBuf);
          const bF32 = new Float32Array(bodiesBuf);
          bU32[0] = LEN;
          const aliveOff = bLayout.columns.alive.relOffset >>> 2;
          const xOff = bLayout.columns.x.relOffset >>> 2;
          const vxOff = bLayout.columns.vx.relOffset >>> 2;
          for (let i = 0; i < bLayout.capacity; i++) {
            bU32[aliveOff + i] = (i % 3 === 0) ? 0 : 1;
            bF32[xOff + i] = Math.fround((i % 7) * 1.25 - 1.5);
            bF32[vxOff + i] = Math.fround((i - 64) * 0.5);
          }
          const paramsBuf = new ArrayBuffer(pLayout.totalBytes);
          new Uint32Array(paramsBuf)[0] = 1;
          const pF32 = new Float32Array(paramsBuf);
          pF32[pLayout.columns.dt.relOffset >>> 2] = dt;
          pF32[pLayout.columns.damping.relOffset >>> 2] = damping;
          const constBuf = new ArrayBuffer(cLayout.totalBytes);
          new Uint32Array(constBuf)[0] = 16;
          const cF32 = new Float32Array(constBuf);
          const scaleOff = cLayout.columns.scale.relOffset >>> 2;
          for (let i = 0; i < 16; i++) cF32[scaleOff + i] = Math.fround(0.5 + i * 0.25);
          return { bodiesBuf, paramsBuf, constBuf };
        }

        async function runOnce(srcWgsl, space, cfg) {
          const { bodiesBuf, paramsBuf, constBuf } = buildSlabs();
          device.pushErrorScope("validation");
          const spec = specializeComputeWgsl(srcWgsl, space, cfg);
          const mod = device.createShaderModule({ code: spec.code });
          const info = await mod.getCompilationInfo();
          const errs = info.messages.filter((m) => m.type === "error");
          assert.equal(errs.length, 0, errs.map((e) => e.message).join("\\n"));
          const pipe = await device.createComputePipelineAsync({
            layout: "auto",
            compute: { module: mod, entryPoint: spec.entryPoint },
          });
          const gBodies = device.createBuffer({ size: bodiesBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
          const gParams = device.createBuffer({ size: paramsBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const gConst = device.createBuffer({ size: constBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const readBuf = device.createBuffer({ size: bodiesBuf.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          device.queue.writeBuffer(gBodies, 0, bodiesBuf);
          device.queue.writeBuffer(gParams, 0, paramsBuf);
          device.queue.writeBuffer(gConst, 0, constBuf);
          const entries = [{ binding: 0, resource: { buffer: gBodies } }];
          if (space.entryPoint === "integrate") {
            entries.push({ binding: 1, resource: { buffer: gParams } });
            entries.push({ binding: 2, resource: { buffer: gConst } });
          }
          const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          pass.setPipeline(pipe);
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(LEN / (spec.workgroupSize * spec.elementsPerInvocation)));
          pass.end();
          enc.copyBufferToBuffer(gBodies, 0, readBuf, 0, bodiesBuf.byteLength);
          device.queue.submit([enc.finish()]);
          const valErr = await device.popErrorScope();
          assert.equal(valErr, null, valErr ? valErr.message : "");
          await device.queue.onSubmittedWorkDone();
          await readBuf.mapAsync(GPUMapMode.READ);
          const out = new Uint8Array(readBuf.getMappedRange()).slice();
          readBuf.unmap();
          gBodies.destroy(); gParams.destroy(); gConst.destroy(); readBuf.destroy();
          return out;
        }

        const refBytes = await runOnce(wgsl, intSpace, { workgroup: 64, items: 1, vec: 1 });
        let checked = 0;
        for (const workgroup of [32, 64, 128]) {
          for (const items of [1, 2, 4]) {
            for (const vec of [1, 4]) {
              const got = await runOnce(wgsl, intSpace, { workgroup, items, vec });
              assert.deepEqual(got, refBytes, \`integrate mismatch at wg=\${workgroup} items=\${items} vec=\${vec}\`);
              checked += 1;
            }
          }
        }
        // Verify minified tuned WGSL matches refBytes with 0-byte diff across items=1, items=2, vec=4!
        for (const cfg of [
          { workgroup: 64, items: 1, vec: 1 },
          { workgroup: 64, items: 2, vec: 1 },
          { workgroup: 128, items: 2, vec: 4 },
        ]) {
          const gotMin = await runOnce(minWgsl, minIntSpace, cfg);
          assert.deepEqual(gotMin, refBytes, \`minified integrate mismatch at \${JSON.stringify(cfg)}\`);
          checked += 1;
        }
        const refF32 = new Float32Array(refBytes.buffer);
        const xOff = bLayout.columns.x.relOffset >>> 2;
        const initF32 = new Float32Array(buildSlabs().bodiesBuf);
        assert.equal(refF32[xOff + 0], initF32[xOff + 0], "dead row 0 must stay untouched");
        assert.notEqual(refF32[xOff + 1], initF32[xOff + 1], "live row 1 must be updated");
        assert.notEqual(refF32[xOff + 130], initF32[xOff + 130], "live tail row 130 must be updated");
        assert.equal(refF32[xOff + 131], initF32[xOff + 131], "OOB row 131 must stay untouched");

        const clampRef = await runOnce(wgsl, clampSpace, { workgroup: 64, items: 1, vec: 1 });
        for (const workgroup of [32, 64]) {
          for (const items of [1, 2]) {
            for (const vec of [1, 4]) {
              const got = await runOnce(wgsl, clampSpace, { workgroup, items, vec });
              assert.deepEqual(got, clampRef, \`clamp_hp mismatch at wg=\${workgroup} items=\${items} vec=\${vec}\`);
              checked += 1;
            }
          }
        }

        const { bodiesBuf, paramsBuf, constBuf } = buildSlabs();
        const gBodies = device.createBuffer({ size: bodiesBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const gParams = device.createBuffer({ size: paramsBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const gConst = device.createBuffer({ size: constBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(gBodies, 0, bodiesBuf);
        device.queue.writeBuffer(gParams, 0, paramsBuf);
        device.queue.writeBuffer(gConst, 0, constBuf);
        guard.resetFrameBaseline();
        const cache = createTuneCache({ indexedDB: null, localStorage: null });
        const tuned = await tuneComputeKernel(
          device,
          minWgsl,
          minIntSpace,
          (p) => device.createBindGroup({
            layout: p.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: gBodies } },
              { binding: 1, resource: { buffer: gParams } },
              { binding: 2, resource: { buffer: gConst } },
            ],
          }),
          LEN,
          { cache, budgetMs: 300, minSampleMs: 1 },
        );
        const delta = guard.getDeltaSinceBaseline();
        gBodies.destroy(); gParams.destroy(); gConst.destroy(); guard.dispose(); device.destroy();
        console.log(JSON.stringify({ skipped: false, checked, config: tuned.config, delta }));
      `;

      const proc = Bun.spawnSync(["node", "--input-type=module", "-e", script]);
      if (proc.exitCode !== 0) {
        throw new Error(`Dawn Metal parity failed:\n${proc.stderr.toString()}\n${proc.stdout.toString()}`);
      }
      const out = JSON.parse(proc.stdout.toString()) as {
        skipped: boolean;
        checked?: number;
        config?: { workgroup: number; items: number; vec: number };
        delta?: { liveBuffersDelta: number; liveTexturesDelta: number };
      };
      if (!out.skipped) {
        expect(out.checked).toBe(29);
        expect(out.delta?.liveBuffersDelta).toBe(0);
        expect(out.delta?.liveTexturesDelta).toBe(0);
        expect([32, 64, 128]).toContain(out.config?.workgroup ?? 0);
      }

      rmSync(root, { recursive: true, force: true });
    },
  );
});
