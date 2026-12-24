import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal } from "solid-js";
import { createHullHost } from "./chart.hull?canvas";
import { createProgramStreaming } from "./sim.hull?wasm";

export function App() {
  let canvasEl: HTMLCanvasElement | undefined;
  const [tick, setTick] = createSignal(0);
  const [backend, setBackend] = createSignal("booting");

  const stage = createHullStage(
    () => canvasEl,
    async (el, { signal, fallback }) => {
      const host = createHullHost(el, { dark: true });
      const disposeHost = () => host.dispose();
      signal.addEventListener("abort", disposeHost, { once: true });

      let handle: Awaited<typeof host.ready>;
      let prog: Awaited<ReturnType<typeof createProgramStreaming>>;
      try {
        [handle, prog] = await Promise.all([host.ready, createProgramStreaming()]);
      } catch (err) {
        signal.removeEventListener("abort", disposeHost);
        host.dispose();
        throw err;
      }
      signal.removeEventListener("abort", disposeHost);

      if (signal.aborted || !handle || host.disposed) {
        host.dispose();
        prog.dispose();
        if (!signal.aborted && !handle) fallback("GPU host unavailable");
        return;
      }

      setBackend(handle.getStats().backend);

      // Fixed-timestep loop invariant across 30/60/120 Hz displays;
      // automatically stops when teardown runs on unmount or route change.
      let lastHudMs = 0;
      const loop = prog.createFixedLoop({
        hz: 60,
        maxSubsteps: 4,
        idleFps: 15,
        step: (dt) => prog.actions.step_wave(dt),
        render: ({ stepsRan }) => {
          if (signal.aborted || handle.disposed || stepsRan === 0) return;
          handle.setSeries(prog.tables.Samples.values);
          const now = performance.now();
          if (lastHudMs === 0 || now - lastHudMs >= 150) {
            lastHudMs = now;
            setTick(prog.tables.SimState.tick[0] ?? 0);
          }
        },
      });
      loop.start();

      return () => {
        loop.dispose();
        host.dispose();
        prog.dispose();
      };
    },
  );

  return (
    <main class="page">
      <header class="hdr">
        <h1>hull-minimal</h1>
        <span class="pill">
          {stage.status() === "fallback" ? "FALLBACK" : backend().toUpperCase()} · tick {tick()}
        </span>
      </header>
      <p class="sub">
        Solid 2 + Vite 8 + <code>@hull-lang/sdk</code> + <code>.hull?wasm</code> +{" "}
        <code>.hull?canvas</code> with strict generated <code>.d.ts</code> and 1-command Cloudflare
        deploy.
      </p>
      <canvas ref={canvasEl} class="stage" aria-label="Live Hull WebGPU Wave" />
    </main>
  );
}
