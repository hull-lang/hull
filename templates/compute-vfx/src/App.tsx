import {
  compileShaders,
  createFixedStepLoop,
  createGpuContext,
  createRenderBindGroup,
  createShaderBindGroup,
  createTableBuffers,
  dispatchChainedCompute,
  type ComputeDispatchSpec,
} from "@hull-lang/sdk";
import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal } from "solid-js";
import computeWgsl, {
  ENTRY_BINDINGS as COMPUTE_BINDINGS,
  ENTRY_POINTS as COMPUTE_ENTRIES,
  TUNE_SPACES as COMPUTE_TUNE_SPACES,
} from "./field.hull?compute";
import { createProgramStreaming, HULL_LAYOUT } from "./field.hull?wasm";
import renderWgsl, {
  ENTRY_BINDINGS as RENDER_BINDINGS,
  ENTRY_POINTS as RENDER_ENTRIES,
} from "./render.wgsl";

const PARTICLE_COUNT = HULL_LAYOUT.tables.Particles.capacity;
const INIT_WORKGROUPS = Math.ceil(PARTICLE_COUNT / 64);
const STEP_TUNE = COMPUTE_TUNE_SPACES.step_particles;
const STEP_WORKGROUPS = Math.ceil(
  PARTICLE_COUNT / (STEP_TUNE.defaultWorkgroup * STEP_TUNE.defaultItems * STEP_TUNE.defaultVec),
);

export function App() {
  let canvasEl: HTMLCanvasElement | undefined;
  const [vortex, setVortex] = createSignal(1.35);
  const [damping, setDamping] = createSignal(0.988);
  const [colorShift, setColorShift] = createSignal(0.15);
  const [paused, setPaused] = createSignal(false);
  const [frameMs, setFrameMs] = createSignal(0);

  let vortexVal = 1.35;
  let dampingVal = 0.988;
  let colorShiftVal = 0.15;
  let pausedVal = false;
  let resetPending = false;

  const updateVortex = (v: number): void => {
    vortexVal = v;
    setVortex(v);
  };
  const updateDamping = (v: number): void => {
    dampingVal = v;
    setDamping(v);
  };
  const updateColorShift = (v: number): void => {
    colorShiftVal = v;
    setColorShift(v);
  };
  const togglePause = (): void => {
    pausedVal = !pausedVal;
    setPaused(pausedVal);
  };
  const requestReset = (): void => {
    resetPending = true;
  };

  const stage = createHullStage(
    () => canvasEl,
    async (canvas, { signal, fallback }) => {
      const [ctxRes, progRes] = await Promise.allSettled([
        createGpuContext(canvas, { signal, srgb: false }),
        createProgramStreaming(),
      ]);
      if (ctxRes.status === "rejected") {
        if (progRes.status === "fulfilled") progRes.value.dispose();
        if (!signal.aborted) fallback(ctxRes.reason);
        return;
      }
      if (progRes.status === "rejected") {
        ctxRes.value.dispose();
        if (!signal.aborted) fallback(progRes.reason);
        return;
      }

      const ctx = ctxRes.value;
      const prog = progRes.value;
      if (signal.aborted || ctx.disposed) {
        prog.dispose();
        ctx.dispose();
        return;
      }

      const tables = createTableBuffers(ctx.device, HULL_LAYOUT, ["Particles", "Params"] as const);
      let compiled;
      try {
        compiled = await compileShaders(
          ctx.device,
          { compute: computeWgsl, render: renderWgsl },
          { signal },
        );
      } catch (err) {
        tables.destroy();
        prog.dispose();
        ctx.dispose();
        if (!signal.aborted) fallback(err);
        return;
      }

      if (signal.aborted || ctx.disposed) {
        tables.destroy();
        prog.dispose();
        ctx.dispose();
        return;
      }

      const initPipeline = ctx.device.createComputePipeline({
        label: "compute-vfx-init",
        layout: "auto",
        compute: {
          module: compiled.modules.compute,
          entryPoint: COMPUTE_ENTRIES.init_particles,
        },
      });

      const computePipeline = ctx.device.createComputePipeline({
        label: "compute-vfx-step",
        layout: "auto",
        compute: {
          module: compiled.modules.compute,
          entryPoint: COMPUTE_ENTRIES.step_particles,
        },
      });

      const renderPipeline = ctx.device.createRenderPipeline({
        label: "compute-vfx-render",
        layout: "auto",
        vertex: {
          module: compiled.modules.render,
          entryPoint: RENDER_ENTRIES.vs_particle,
        },
        fragment: {
          module: compiled.modules.render,
          entryPoint: RENDER_ENTRIES.fs_particle,
          targets: [
            {
              format: ctx.outputFormat,
              blend: {
                color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
                alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
              },
            },
          ],
        },
        primitive: { topology: "triangle-list" },
      });

      const initBindGroup = createShaderBindGroup(
        ctx.device,
        initPipeline,
        COMPUTE_BINDINGS.init_particles,
        0,
        {
          _tbl_Particles: tables.buffers.Particles,
        },
        { label: "compute-vfx-init-bg" },
      );

      const computeBindGroup = createShaderBindGroup(
        ctx.device,
        computePipeline,
        COMPUTE_BINDINGS.step_particles,
        0,
        {
          _tbl_Particles: tables.buffers.Particles,
          _tbl_Params: tables.buffers.Params,
        },
        { label: "compute-vfx-cs-bg" },
      );

      const renderBindGroup = createRenderBindGroup(
        ctx.device,
        renderPipeline,
        RENDER_BINDINGS.vs_particle,
        RENDER_BINDINGS.fs_particle,
        0,
        {
          particles: tables.buffers.Particles,
          params: tables.buffers.Params,
        },
        { label: "compute-vfx-render-bg" },
      );

      const initPasses: readonly ComputeDispatchSpec[] = [
        {
          label: "init-particles",
          pipeline: initPipeline,
          bindGroups: [initBindGroup],
          workgroups: [INIT_WORKGROUPS],
        },
      ];

      const computePasses: readonly ComputeDispatchSpec[] = [
        {
          label: "step-particles",
          pipeline: computePipeline,
          bindGroups: [computeBindGroup],
          workgroups: [STEP_WORKGROUPS],
        },
      ];

      let aspect = 1.6;
      const syncSize = (): void => {
        const size = ctx.resize();
        aspect = size.width / Math.max(1, size.height);
      };
      syncSize();

      const syncParams = (dt: number, simTime: number): void => {
        prog.tables.Params.len = 1;
        prog.tables.Params.dt[0] = dt;
        prog.tables.Params.time[0] = simTime;
        prog.tables.Params.vortex[0] = vortexVal;
        prog.tables.Params.damping[0] = dampingVal;
        prog.tables.Params.color_shift[0] = colorShiftVal;
        prog.tables.Params.aspect[0] = aspect;
      };

      let simTime = 0;
      const resetSimulation = (): void => {
        simTime = 0;
        prog.actions.init_params();
        syncParams(1 / 120, simTime);
        tables.uploadTable(prog, "Params");
        const initEnc = ctx.device.createCommandEncoder({ label: "compute-vfx-init-frame" });
        dispatchChainedCompute(initEnc, initPasses);
        ctx.device.queue.submit([initEnc.finish()]);
      };
      resetSimulation();

      const resizeObserver = new ResizeObserver(() => {
        if (!signal.aborted && !ctx.disposed) syncSize();
      });
      resizeObserver.observe(canvas);

      const onKeyDown = (ev: KeyboardEvent): void => {
        if (ev.target instanceof HTMLInputElement) return;
        if (ev.code === "Space") {
          ev.preventDefault();
          togglePause();
        } else if (ev.key === "r" || ev.key === "R") {
          requestReset();
        }
      };
      window.addEventListener("keydown", onKeyDown);

      let pendingSteps = 0;
      let lastHudMs = 0;
      const clearColor: GPUColorDict = { r: 0.025, g: 0.032, b: 0.055, a: 1 };

      const loop = createFixedStepLoop({
        hz: 120,
        maxSubsteps: 4,
        idleFps: 24,
        step: (dt) => {
          if (resetPending) {
            resetPending = false;
            resetSimulation();
            pendingSteps = 0;
            return;
          }
          if (pausedVal) return;
          simTime += dt;
          pendingSteps += 1;
        },
        render: ({ dt }) => {
          if (signal.aborted || ctx.disposed) return;

          if (resetPending) {
            resetPending = false;
            resetSimulation();
            pendingSteps = 0;
          }

          syncParams(dt, simTime);
          tables.uploadTable(prog, "Params");

          const encoder = ctx.device.createCommandEncoder({ label: "compute-vfx-frame" });
          const steps = pendingSteps;
          pendingSteps = 0;
          for (let i = 0; i < steps; i++) {
            dispatchChainedCompute(encoder, computePasses);
          }

          const renderPass = encoder.beginRenderPass({
            label: "render-particles",
            colorAttachments: [
              {
                view: ctx.getCurrentView(),
                clearValue: clearColor,
                loadOp: "clear",
                storeOp: "store",
              },
            ],
          });
          renderPass.setPipeline(renderPipeline);
          renderPass.setBindGroup(0, renderBindGroup);
          renderPass.draw(6, PARTICLE_COUNT);
          renderPass.end();

          ctx.device.queue.submit([encoder.finish()]);

          const now = performance.now();
          if (now - lastHudMs >= 150) {
            lastHudMs = now;
            setFrameMs(loop.getPerfStats().p50Ms);
          }
        },
      });
      loop.start();

      return () => {
        window.removeEventListener("keydown", onKeyDown);
        resizeObserver.disconnect();
        loop.dispose();
        tables.destroy();
        ctx.dispose();
        prog.dispose();
      };
    },
  );

  return (
    <main class="page">
      <header class="hdr">
        <div>
          <h1>hull-compute-vfx</h1>
          <p class="sub">
            Single-source <code>gpu hull</code> + <code>@tune</code> <code>@compute(64)</code> +{" "}
            <code>rand_f32</code> + <code>@shared fn</code> ({PARTICLE_COUNT.toLocaleString()} GPU
            particles, 0 B Wasm RAM)
          </p>
        </div>
        <span class="pill">
          {stage.status().toUpperCase()} · {paused() ? "PAUSED" : `${frameMs().toFixed(2)} ms`}
        </span>
      </header>

      <canvas ref={canvasEl} class="stage" aria-label="Hull GPU Compute Particle Field" />

      <section class="controls" aria-label="Particle Field Controls">
        <label class="ctrl">
          <span>
            Vortex <strong>{vortex().toFixed(2)}</strong>
          </span>
          <input
            type="range"
            min="-2.5"
            max="2.5"
            step="0.05"
            value={vortex()}
            onInput={(e) => updateVortex(Number(e.currentTarget.value))}
          />
        </label>

        <label class="ctrl">
          <span>
            Damping <strong>{damping().toFixed(3)}</strong>
          </span>
          <input
            type="range"
            min="0.94"
            max="0.998"
            step="0.001"
            value={damping()}
            onInput={(e) => updateDamping(Number(e.currentTarget.value))}
          />
        </label>

        <label class="ctrl">
          <span>
            Palette <strong>{colorShift().toFixed(2)}</strong>
          </span>
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={colorShift()}
            onInput={(e) => updateColorShift(Number(e.currentTarget.value))}
          />
        </label>

        <div class="actions">
          <button type="button" class="btn" onClick={togglePause}>
            {paused() ? "Resume (Space)" : "Pause (Space)"}
          </button>
          <button type="button" class="btn" onClick={requestReset}>
            Reset (R)
          </button>
        </div>
      </section>
    </main>
  );
}
