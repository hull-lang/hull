import { existsSync, lstatSync, mkdirSync, realpathSync, writeFileSync } from "node:fs";
import { basename, isAbsolute, join, relative, resolve } from "node:path";
import { readPackageMetadata } from "./compiler";

export interface ScaffoldOptions {
  readonly targetDir: string;
  readonly workerName?: string;
  readonly pluginDir: string;
}

function sanitizeWorkerName(raw: string): string {
  return (
    raw
      .toLowerCase()
      .replace(/[^a-z0-9-]+/g, "-")
      .replace(/^-+|-+$/g, "") || "hull-app"
  );
}

function resolveLocalPackageSpec(realDir: string, pkgDir: string): string {
  const realPkgDir = realpathSync(resolve(pkgDir));
  const relPkg = relative(realDir, realPkgDir).replaceAll("\\", "/");
  if (isAbsolute(relPkg)) {
    return `file:${realPkgDir}`;
  }
  return `file:${relPkg.startsWith(".") ? relPkg : `./${relPkg}`}`;
}

function lstatOrNull(filePath: string) {
  try {
    return lstatSync(filePath);
  } catch (err) {
    if (
      typeof err === "object" &&
      err !== null &&
      "code" in err &&
      err.code === "ENOENT"
    ) {
      return null;
    }
    throw err;
  }
}

function preflightDirsAndFiles(dir: string, subdirs: readonly string[], files: readonly string[]): void {
  for (const d of [dir, ...subdirs]) {
    const st = lstatOrNull(d);
    if (!st) continue;
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to scaffold into symlink directory: ${d}`);
    }
    if (!st.isDirectory()) {
      throw new Error(`Refusing to overwrite non-directory path: ${d}`);
    }
  }
  for (const f of files) {
    const st = lstatOrNull(f);
    if (st) {
      throw new Error(`Refusing to overwrite existing path: ${f}`);
    }
  }
}

export function scaffoldHullViteSite(opts: ScaffoldOptions): {
  readonly dir: string;
  readonly workerName: string;
} {
  const dir = resolve(opts.targetDir);
  const srcDir = join(dir, "src");
  const workerDir = join(dir, "worker");

  const targetFiles = [
    join(dir, "package.json"),
    join(dir, "tsconfig.json"),
    join(dir, "vite.config.ts"),
    join(dir, "index.html"),
    join(srcDir, "sim.hull"),
    join(srcDir, "chart.hull"),
    join(srcDir, "App.tsx"),
    join(srcDir, "main.tsx"),
    join(srcDir, "styles.css"),
    join(workerDir, "index.ts"),
    join(dir, ".gitignore"),
  ];
  preflightDirsAndFiles(dir, [srcDir, workerDir], targetFiles);

  const workerName = sanitizeWorkerName(opts.workerName ?? basename(dir));
  mkdirSync(srcDir, { recursive: true });
  mkdirSync(workerDir, { recursive: true });

  const realDir = realpathSync(dir);
  const resolvedPluginDir = resolve(opts.pluginDir);
  const pkgMeta = readPackageMetadata(resolvedPluginDir);
  const versionRange = `^${pkgMeta.version}`;
  const isInstalledPackage =
    resolvedPluginDir.includes("/node_modules/") || resolvedPluginDir.includes("\\node_modules\\");
  let pluginSpec: string;
  let sdkSpec: string;
  let hasLocalSdk = false;
  if (isInstalledPackage) {
    pluginSpec = versionRange;
    sdkSpec = versionRange;
  } else {
    pluginSpec = resolveLocalPackageSpec(realDir, resolvedPluginDir);
    const siblingSdkDir = resolve(resolvedPluginDir, "..", "hull-sdk");
    if (existsSync(join(siblingSdkDir, "package.json"))) {
      sdkSpec = resolveLocalPackageSpec(realDir, siblingSdkDir);
      hasLocalSdk = true;
    } else {
      sdkSpec = versionRange;
    }
  }

  const writeExclusive = (filePath: string, content: string): void => {
    writeFileSync(filePath, content, { encoding: "utf8", flag: "wx" });
  };

  writeExclusive(
    join(dir, "package.json"),
    `${JSON.stringify(
      {
        name: workerName,
        version: "0.1.0",
        private: true,
        type: "module",
        scripts: {
          dev: "vite",
          types: "hull-vite types",
          typecheck: "hull-vite types && tsc --noEmit",
          build: "hull-vite types && tsc --noEmit && vite build",
          deploy: "hull-vite deploy",
          perf: "hull-vite perf",
        },
        dependencies: {
          "@hull-lang/sdk": sdkSpec,
          "@solidjs/web": "^2.0.5",
          "solid-js": "^2.0.5",
        },
        devDependencies: {
          "@cloudflare/workers-types": "^4.20260101.0",
          "@hull-lang/vite": pluginSpec,
          "@solidjs/vite-plugin": "^3.0.1",
          "@webgpu/types": "^0.1.60",
          typescript: "^5.8.0",
          vite: "^8.4.4",
        },
        ...(hasLocalSdk ? { overrides: { "@hull-lang/sdk": sdkSpec } } : {}),
      },
      null,
      2,
    )}\n`,
  );

  writeExclusive(
    join(dir, "tsconfig.json"),
    `${JSON.stringify(
      {
        compilerOptions: {
          target: "ES2022",
          module: "ESNext",
          moduleResolution: "Bundler",
          lib: ["ES2022", "DOM", "DOM.Iterable", "WebWorker"],
          types: ["@webgpu/types"],
          jsx: "preserve",
          jsxImportSource: "@solidjs/web",
          strict: true,
          noUncheckedIndexedAccess: true,
          noUnusedLocals: true,
          noUnusedParameters: true,
          noFallthroughCasesInSwitch: true,
          skipLibCheck: true,
          noEmit: true,
        },
        include: ["src/**/*.ts", "src/**/*.tsx", "worker/**/*.ts", ".hull-types/**/*.d.ts"],
        exclude: ["dist", "node_modules"],
      },
      null,
      2,
    )}\n`,
  );

  writeExclusive(
    join(dir, "vite.config.ts"),
    `import { hull, hullCf } from "@hull-lang/vite";
import solid from "@solidjs/vite-plugin";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [
    solid(),
    hull(),
    hullCf({
      name: ${JSON.stringify(workerName)},
      worker: "worker/index.ts",
      runWorkerFirst: ["/api/*"],
    }),
  ],
  build: {
    outDir: "dist/public",
    emptyOutDir: true,
    target: "es2022",
  },
});
`,
  );

  writeExclusive(
    join(dir, "index.html"),
    `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>${workerName} — Solid 2 + Hull</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
`,
  );

  writeExclusive(
    join(srcDir, "sim.hull"),
    `@budget(hull_kb: 16, tables: 2)

hull SimState[1] {
  tick: i32
  phase: f32
}

hull Samples[128] {
  values: [128]f32
}

pub action step_wave(dt: f32) effects pure {
  let next_phase = SimState.phase + dt * 2.4
  SimState.phase = next_phase
  SimState.tick += 1
  for i in 0..128 {
    let x = f32(i) * 0.12 + next_phase
    Samples.values[i] = 0.5 + 0.35 * sin(x) + 0.12 * cos(x * 2.3)
  }
}
`,
  );

  writeExclusive(
    join(srcDir, "chart.hull"),
    `theme Surface {
  bg: #f8fafc
  border: #e2e8f0
  primary: #2563eb
  accent: #0ea5e9
  text: #0f172a
  dark: {
    bg: #0f172a
    border: #1e293b
    primary: #3b82f6
    accent: #38bdf8
    text: #f8fafc
  }
}

hull LiveWave[128] {
  values: [128]f32
}

view WaveChart(s: LiveWave) uses Surface {
  @gpu Canvas(label: "Live Hull Wave", role: Img, bg: Surface.bg, border: Surface.border, height: 260) {
    Path(data: s.values, reduce: minmax(128), stroke: Surface.primary, fill_top: Surface.primary, fill_bottom: Surface.bg)
  }
}
`,
  );

  writeExclusive(
    join(srcDir, "App.tsx"),
    `import { createHullStage } from "@hull-lang/sdk/solid";
import { createSignal } from "solid-js";
import { createHullHost } from "./chart.hull?gpu";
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
      const loop = prog.createFixedLoop({
        hz: 60,
        maxSubsteps: 4,
        idleFps: 15,
        step: (dt) => prog.actions.step_wave(dt),
        render: ({ stepsRan }) => {
          if (signal.aborted || handle.disposed || stepsRan === 0) return;
          handle.setSeries(prog.tables.Samples.values);
          setTick(prog.tables.SimState.tick[0] ?? 0);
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
        <h1>${workerName}</h1>
        <span class="pill">
          {stage.status() === "fallback" ? "FALLBACK" : backend().toUpperCase()} · tick {tick()}
        </span>
      </header>
      <p class="sub">
        Solid 2 + Vite 8 + <code>@hull-lang/sdk</code> + <code>.hull?wasm</code> +{" "}
        <code>.hull?gpu</code> with strict generated <code>.d.ts</code> and 1-command Cloudflare
        deploy.
      </p>
      <canvas ref={canvasEl} class="stage" aria-label="Live Hull WebGPU Wave" />
    </main>
  );
}
`,
  );

  writeExclusive(
    join(srcDir, "main.tsx"),
    `import { render } from "@solidjs/web";
import { App } from "./App";
import "./styles.css";

const root = document.getElementById("root");
if (root) render(() => <App />, root);
`,
  );

  writeExclusive(
    join(srcDir, "styles.css"),
    `:root {
  color-scheme: dark;
  font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
  background: #090d16;
  color: #f8fafc;
}
body { margin: 0; }
.page { max-width: 880px; margin: 0 auto; padding: 32px 20px; }
.hdr { display: flex; align-items: center; justify-content: space-between; gap: 16px; }
.hdr h1 { margin: 0; font-size: 1.5rem; }
.pill {
  font-family: ui-monospace, SFMono-Regular, monospace;
  font-size: 0.75rem;
  padding: 4px 10px;
  border-radius: 999px;
  background: #1e293b;
  color: #38bdf8;
  border: 1px solid #334155;
}
.sub { color: #94a3b8; margin: 10px 0 20px; }
.sub code { color: #e2e8f0; background: #1e293b; padding: 2px 6px; border-radius: 4px; }
.stage {
  display: block;
  width: 100%;
  height: 280px;
  border-radius: 12px;
  border: 1px solid #1e293b;
}
`,
  );

  writeExclusive(
    join(workerDir, "index.ts"),
    `export interface AssetsFetcher {
  fetch(request: Request): Promise<Response>;
}

export interface Env {
  ASSETS: AssetsFetcher;
  HULL_ENV?: string;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (url.pathname === "/api/health") {
      return Response.json({ ok: true, app: ${JSON.stringify(workerName)}, env: env.HULL_ENV ?? "dev" });
    }
    if (url.pathname.startsWith("/api/")) {
      return Response.json({ error: "not_found" }, { status: 404 });
    }
    return env.ASSETS.fetch(request);
  },
};
`,
  );

  writeExclusive(
    join(dir, ".gitignore"),
    `node_modules/
dist/
.cloudflare/
.hull-cache/
.hull-types/
.hull-cf.local.json
`,
  );

  return { dir, workerName };
}
