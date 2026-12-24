import {
  compileShaders,
  createFixedStepLoop,
  createGpuContext,
  createRenderBindGroup,
  createTableBuffers,
} from "@hull-lang/sdk";
import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal } from "solid-js";
import { createProgramStreaming, HULL_LAYOUT } from "./scene.hull?wasm";
import sceneWgsl, { ENTRY_BINDINGS, ENTRY_POINTS } from "./scene.wgsl";

const INSTANCE_COUNT = HULL_LAYOUT.tables.Instances.capacity;
const CUBE_VERTEX_COUNT = 36;
const DEFAULT_YAW = 0.68;
const DEFAULT_PITCH = 0.52;
const DEFAULT_DIST = 22.0;

export function App() {
  let canvasEl: HTMLCanvasElement | undefined;
  const [paused, setPaused] = createSignal(false);
  const [frameMs, setFrameMs] = createSignal(0);

  let yaw = DEFAULT_YAW;
  let pitch = DEFAULT_PITCH;
  let dist = DEFAULT_DIST;
  let aspect = 1.6;
  let pausedVal = false;
  let cameraDirty = true;

  const togglePause = (): void => {
    pausedVal = !pausedVal;
    setPaused(pausedVal);
  };

  const resetCamera = (): void => {
    yaw = DEFAULT_YAW;
    pitch = DEFAULT_PITCH;
    dist = DEFAULT_DIST;
    cameraDirty = true;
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

      const tables = createTableBuffers(ctx.device, HULL_LAYOUT, ["Camera", "Instances"] as const);
      let compiled;
      try {
        compiled = await compileShaders(ctx.device, { scene: sceneWgsl }, { signal });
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

      const renderPipeline = ctx.device.createRenderPipeline({
        label: "scene-3d-cubes",
        layout: "auto",
        vertex: {
          module: compiled.modules.scene,
          entryPoint: ENTRY_POINTS.vs_main,
        },
        fragment: {
          module: compiled.modules.scene,
          entryPoint: ENTRY_POINTS.fs_main,
          targets: [{ format: ctx.outputFormat }],
        },
        primitive: {
          topology: "triangle-list",
          cullMode: "back",
          frontFace: "ccw",
        },
        depthStencil: {
          format: "depth24plus",
          depthWriteEnabled: true,
          depthCompare: "less",
        },
      });

      const renderBindGroup = createRenderBindGroup(
        ctx.device,
        renderPipeline,
        ENTRY_BINDINGS.vs_main,
        ENTRY_BINDINGS.fs_main,
        0,
        {
          cam: tables.buffers.Camera,
          instances: tables.buffers.Instances,
        },
        { label: "scene-3d-bg" },
      );

      let depthTexture: GPUTexture | undefined;
      let depthView: GPUTextureView | undefined;
      let depthW = 0;
      let depthH = 0;

      const destroyDepth = (): void => {
        depthTexture?.destroy();
        depthTexture = undefined;
        depthView = undefined;
        depthW = 0;
        depthH = 0;
      };

      const ensureDepth = (width: number, height: number): GPUTextureView => {
        if (depthTexture && depthView && depthW === width && depthH === height) {
          return depthView;
        }
        destroyDepth();
        depthTexture = ctx.device.createTexture({
          label: "scene-3d-depth",
          size: [width, height],
          format: "depth24plus",
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        depthView = depthTexture.createView();
        depthW = width;
        depthH = height;
        return depthView;
      };

      const syncViewport = (): void => {
        const size = ctx.resize();
        aspect = size.width / Math.max(1, size.height);
        ensureDepth(size.width, size.height);
        cameraDirty = true;
      };

      prog.actions.init_scene();
      syncViewport();
      prog.actions.set_camera(yaw, pitch, dist, aspect);
      tables.uploadAll(prog);
      cameraDirty = false;

      const resizeObserver = new ResizeObserver(() => {
        if (!signal.aborted && !ctx.disposed) syncViewport();
      });
      resizeObserver.observe(canvas);

      let dragging = false;
      let activePointerId = -1;
      let lastX = 0;
      let lastY = 0;

      const onPointerDown = (ev: PointerEvent): void => {
        if (ev.button !== 0) return;
        dragging = true;
        activePointerId = ev.pointerId;
        lastX = ev.clientX;
        lastY = ev.clientY;
        canvas.setPointerCapture(ev.pointerId);
      };

      const onPointerMove = (ev: PointerEvent): void => {
        if (!dragging || ev.pointerId !== activePointerId) return;
        const dx = ev.clientX - lastX;
        const dy = ev.clientY - lastY;
        lastX = ev.clientX;
        lastY = ev.clientY;
        yaw -= dx * 0.007;
        pitch = Math.max(-1.35, Math.min(1.35, pitch + dy * 0.007));
        cameraDirty = true;
      };

      const endDrag = (ev: PointerEvent): void => {
        if (!dragging || ev.pointerId !== activePointerId) return;
        dragging = false;
        activePointerId = -1;
        if (canvas.hasPointerCapture(ev.pointerId)) {
          canvas.releasePointerCapture(ev.pointerId);
        }
      };

      const onWheel = (ev: WheelEvent): void => {
        ev.preventDefault();
        const factor = Math.exp(ev.deltaY * 0.0012);
        dist = Math.max(5.0, Math.min(42.0, dist * factor));
        cameraDirty = true;
      };

      const onKeyDown = (ev: KeyboardEvent): void => {
        if (ev.target instanceof HTMLInputElement) return;
        if (ev.key === "r" || ev.key === "R") {
          resetCamera();
        } else if (ev.code === "Space") {
          ev.preventDefault();
          togglePause();
        }
      };

      canvas.addEventListener("pointerdown", onPointerDown);
      canvas.addEventListener("pointermove", onPointerMove);
      canvas.addEventListener("pointerup", endDrag);
      canvas.addEventListener("pointercancel", endDrag);
      canvas.addEventListener("wheel", onWheel, { passive: false });
      window.addEventListener("keydown", onKeyDown);

      let lastHudMs = 0;
      const clearColor: GPUColorDict = { r: 0.04, g: 0.055, b: 0.09, a: 1 };

      const loop = createFixedStepLoop({
        hz: 120,
        maxSubsteps: 4,
        idleFps: 24,
        step: (dt) => {
          if (!pausedVal) prog.actions.step_scene(dt);
        },
        render: ({ stepsRan }) => {
          if (signal.aborted || ctx.disposed) return;

          if (cameraDirty) {
            prog.actions.set_camera(yaw, pitch, dist, aspect);
            tables.uploadTable(prog, "Camera");
            cameraDirty = false;
          }
          if (stepsRan > 0 && !pausedVal) {
            tables.uploadTable(prog, "Instances");
          }

          const currentDepth = ensureDepth(Math.max(1, canvas.width), Math.max(1, canvas.height));
          const encoder = ctx.device.createCommandEncoder({ label: "scene-3d-frame" });
          const pass = encoder.beginRenderPass({
            label: "scene-3d-pass",
            colorAttachments: [
              {
                view: ctx.getCurrentView(),
                clearValue: clearColor,
                loadOp: "clear",
                storeOp: "store",
              },
            ],
            depthStencilAttachment: {
              view: currentDepth,
              depthClearValue: 1.0,
              depthLoadOp: "clear",
              depthStoreOp: "discard",
            },
          });
          pass.setPipeline(renderPipeline);
          pass.setBindGroup(0, renderBindGroup);
          pass.draw(CUBE_VERTEX_COUNT, INSTANCE_COUNT);
          pass.end();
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
        canvas.removeEventListener("wheel", onWheel);
        canvas.removeEventListener("pointercancel", endDrag);
        canvas.removeEventListener("pointerup", endDrag);
        canvas.removeEventListener("pointermove", onPointerMove);
        canvas.removeEventListener("pointerdown", onPointerDown);
        resizeObserver.disconnect();
        loop.dispose();
        destroyDepth();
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
          <h1>hull-3d-scene</h1>
          <p class="sub">
            Instanced 3D WebGPU scene ({INSTANCE_COUNT} cubes, <code>depth24plus</code>, Wasm orbit
            camera, <code>// @hull-structs</code>, ACES tone mapping)
          </p>
        </div>
        <span class="pill">
          {stage.status().toUpperCase()} · {paused() ? "PAUSED" : `${frameMs().toFixed(2)} ms`}
        </span>
      </header>

      <canvas ref={canvasEl} class="stage" aria-label="Hull Instanced 3D WebGPU Scene" />

      <footer class="bar">
        <span class="hint">Drag to orbit · Scroll to zoom · Space to pause · R to reset</span>
        <div class="actions">
          <button type="button" class="btn" onClick={togglePause}>
            {paused() ? "Resume (Space)" : "Pause (Space)"}
          </button>
          <button type="button" class="btn" onClick={resetCamera}>
            Reset Camera (R)
          </button>
        </div>
      </footer>
    </main>
  );
}
