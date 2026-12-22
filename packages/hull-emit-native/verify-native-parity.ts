#!/usr/bin/env bun
/**
 * Cross-Surface Web vs Native Apple Metal Parity Proof (`verify-native-parity.ts`).
 * Builds `emit_proof_cli` from `slab-syntax` + `slab-ir` + `slab-emit-native` + `slab-emit-web` + `slab-emit-gpu`,
 * emits Native Metal (`.metal` + `native_app.m`) and Web (`web_app.mjs` + `web_gpu.mjs`),
 * compiles & executes live on Apple Silicon Metal GPU + C11 CPU-SDF fallback,
 * verifies 0 MSL errors, real rendered pixels, < 1e-4 linear RGBA theme parity,
 * exact 1-byte machine transition trace parity, and Node + Safari JSC syntax checks.
 */

import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const ROOT = resolve(import.meta.dir, "../..");
const PROOF_DIR = resolve(ROOT, ".hull/native-proof");
const CLI_BIN = resolve(PROOF_DIR, "emit_proof_cli");
const RESULTS_PATH = resolve(PROOF_DIR, "native-parity-proof.json");
const JSC_BIN = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc";

interface MachineStep {
  machine: string;
  event: string;
  from: string;
  to: string;
  ordinal: number;
  accepted: boolean;
}

interface NativeReport {
  surface: string;
  device: string;
  msl_errors: number;
  width: number;
  height: number;
  non_bg_pixels: number;
  marks_drawn: number;
  framebuffer_hash: string;
  slab_hash: string;
  slab_bytes: number;
  machine_trace: MachineStep[];
  theme_light_bg: [number, number, number, number];
  theme_dark_bg: [number, number, number, number];
  theme_light_primary: [number, number, number, number];
  theme_dark_primary: [number, number, number, number];
}

function run(cmd: string, args: string[], cwd = ROOT): string {
  return execFileSync(cmd, args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
}

function maxRgbaDelta(a: number[], b: number[]): number {
  let maxD = 0;
  for (let i = 0; i < 4; i++) {
    const d = Math.abs((a[i] ?? 0) - (b[i] ?? 0));
    if (d > maxD) maxD = d;
  }
  return maxD;
}

const MULTI_MARK_MACHINE_SLAB = `theme Studio {
  surface: #f4f4f5
  primary: #2563eb
  accent: #10b981
  border: #e4e4e7
  radius_md: 10px
  stroke_w: 2px
  shadow_sm: shadow(0px, 4px, 12px, 0px, rgba(0, 0, 0, 0.16))
  dark {
    surface: #141821
    primary: #3b82f6
    accent: #34d399
    border: #27272a
  }
}

slab Metrics[128, ring] {
  timestamps: [128]u32
  values: [128]f32
}

machine DialogState {
  initial: Closed
  state Closed {
    on OPEN -> Open
  }
  state Open {
    on CLOSE -> Closed
    on ESC -> Closed
  }
}

machine JobFlow {
  initial: Pending
  state Pending {
    on START -> Running
    on CANCEL -> Cancelled
  }
  state Running {
    on FINISH -> Done
    on CANCEL -> Cancelled
  }
  @terminal state Done {}
  terminal state Cancelled {}
}

view StudioBoard(m: Metrics) uses Studio {
  @dom Stack(dir: Col, role: Main) {
    Heading(label: "Native Parity Studio")
    @canvas Canvas(label: "All Marks", role: Img, bg: Studio.surface, border: Studio.border, radius: Studio.radius_md, shadow: Studio.shadow_sm) {
      Path(data: m.values, reduce: minmax(64), stroke: Studio.primary, fill_from: Studio.primary, fill_to: Studio.surface, hover: Studio.accent, width: Studio.stroke_w)
      Rect(x: 40, y: 40, w: 110, h: 72, fill: Studio.primary, radius: Studio.radius_md, border: Studio.border, border_width: 2px)
      Segment(x0: 32, y0: 310, x1: 580, y1: 64, stroke: Studio.accent, width: 3px)
      Circle(x: 320, y: 180, r: 42, fill: Studio.accent, stroke: Studio.border, stroke_width: 2px)
      Arc(cx: 500, cy: 180, r_inner: 24, r_outer: 58, start: 0, end: 4.18, fill: Studio.primary)
    }
  }
}
`;

const RECT_ONLY_SLAB = `theme Minimal {
  surface: #fafafa
  primary: #e11d48
  border: #d4d4d8
  radius_md: 12px
  dark {
    surface: #09090b
    primary: #fb7185
    border: #27272a
  }
}

slab Cards[32] {
  score: [32]f32
}

view RectCard(c: Cards) uses Minimal {
  @canvas Canvas(label: "Rect Tree Shake", role: Img, bg: Minimal.surface, border: Minimal.border, radius: Minimal.radius_md) {
    Rect(x: 160, y: 80, w: 320, h: 200, fill: Minimal.primary, radius: Minimal.radius_md, border: Minimal.border, border_width: 2px)
  }
}
`;

interface MachineFixtureSpec {
  name: string;
  events: string[];
}

const MULTI_MACHINES: MachineFixtureSpec[] = [
  { name: "DialogState", events: ["OPEN", "CLOSE", "ESC"] },
  { name: "JobFlow", events: ["START", "CANCEL", "FINISH"] },
];

async function runWebMachineTrace(webAppPath: string, specs: MachineFixtureSpec[]): Promise<MachineStep[]> {
  if (specs.length === 0) return [];
  const g = globalThis as Record<string, unknown>;
  const prevWindow = g.window;
  const fakeWindow: Record<string, unknown> = {};
  g.window = fakeWindow;
  try {
    await import(`${pathToFileURL(webAppPath).href}?t=${Date.now()}`);
    const machines = fakeWindow.__slabMachines as Record<
      string,
      { send: (e: string) => boolean; state: () => string; ordinal: () => number; reset: () => string }
    >;
    if (!machines) throw new Error(`window.__slabMachines missing after importing ${webAppPath}`);
    const trace: MachineStep[] = [];
    for (const spec of specs) {
      const m = machines[spec.name];
      if (!m) throw new Error(`Web machine ${spec.name} missing`);
      m.reset();
      const passes = Math.min(spec.events.length, 3);
      for (let pass = 0; pass < passes; pass++) {
        for (let k = 0; k < spec.events.length; k++) {
          const ei = (k + pass) % spec.events.length;
          const ev = spec.events[ei];
          const from = m.state();
          const accepted = Boolean(m.send(ev));
          const to = m.state();
          const ordinal = m.ordinal();
          trace.push({ machine: spec.name, event: ev, from, to, ordinal, accepted });
        }
      }
    }
    return trace;
  } finally {
    if (prevWindow === undefined) delete g.window;
    else g.window = prevWindow;
  }
}

async function verifyCase(
  caseName: string,
  slabPath: string,
  machineSpecs: MachineFixtureSpec[],
  expectedTreeShakeAbsent: string[],
) {
  const outDir = resolve(PROOF_DIR, caseName);
  mkdirSync(outDir, { recursive: true });

  // 1. Emit Native Metal + Web bundles from the exact same .slab file
  run(CLI_BIN, [slabPath, outDir]);

  const metalSrc = readFileSync(resolve(outDir, "shaders.metal"), "utf8");
  for (const absent of expectedTreeShakeAbsent) {
    if (metalSrc.includes(absent)) {
      throw new Error(`[${caseName}] Tree-shake violation: ${absent} found in shaders.metal`);
    }
  }

  // 2. Compile Objective-C/Metal native binary with -Wall -Wextra -Werror
  const nativeAppM = resolve(outDir, "native_app.m");
  const nativeMetalBin = resolve(outDir, "slab_native_app");
  const nativeCpuBin = resolve(outDir, "slab_native_cpu");
  run("clang", [
    "-Wall", "-Wextra", "-Werror", "-O2",
    "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation",
    nativeAppM, "-o", nativeMetalBin,
  ]);
  // Also compile pure C11 CPU-SDF fallback (Linux/CI portability proof)
  run("clang", [
    "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
    "-x", "c", nativeAppM, "-lm", "-o", nativeCpuBin,
  ]);

  // 3. Execute live on Apple Silicon Metal GPU and C11 CPU-SDF fallback
  const metalReport = JSON.parse(run(nativeMetalBin, []).trim()) as NativeReport;
  const cpuReport = JSON.parse(run(nativeCpuBin, []).trim()) as NativeReport;

  if (metalReport.surface !== "native-metal") {
    throw new Error(`[${caseName}] Expected native-metal surface, got ${metalReport.surface}`);
  }
  if (metalReport.msl_errors !== 0) {
    throw new Error(`[${caseName}] MSL compile errors: ${metalReport.msl_errors}`);
  }
  if (metalReport.non_bg_pixels <= 0) {
    throw new Error(`[${caseName}] Expected non_bg_pixels > 0 on Metal GPU, got ${metalReport.non_bg_pixels}`);
  }
  if (cpuReport.surface !== "native-cpu-sdf" || cpuReport.non_bg_pixels <= 0) {
    throw new Error(`[${caseName}] CPU-SDF fallback failed: ${JSON.stringify(cpuReport)}`);
  }
  if (metalReport.slab_hash !== cpuReport.slab_hash) {
    throw new Error(`[${caseName}] Slab hash mismatch between Metal and CPU-SDF builds`);
  }

  // 4. Cross-browser JS syntax check (Node + Safari JavaScriptCore)
  const webAppPath = resolve(outDir, "web_app.mjs");
  const webGpuPath = resolve(outDir, "web_gpu.mjs");
  run("node", ["--check", webAppPath]);
  run("node", ["--check", webGpuPath]);
  run(JSC_BIN, ["-m", webAppPath]);
  run(JSC_BIN, ["-m", webGpuPath]);

  // 5. Verify exact linear RGBA theme_ir parity between Native Metal and WebGPU
  const webGpuMod = (await import(`${pathToFileURL(webGpuPath).href}?t=${Date.now()}`)) as {
    SCENES: Array<{ th: Array<{ bg: number[]; pr: number[] }> }>;
  };
  const webTh = webGpuMod.SCENES[0].th;
  const deltas = {
    light_bg: maxRgbaDelta(metalReport.theme_light_bg, webTh[0].bg),
    dark_bg: maxRgbaDelta(metalReport.theme_dark_bg, webTh[1].bg),
    light_primary: maxRgbaDelta(metalReport.theme_light_primary, webTh[0].pr),
    dark_primary: maxRgbaDelta(metalReport.theme_dark_primary, webTh[1].pr),
  };
  const maxChannelDelta = Math.max(deltas.light_bg, deltas.dark_bg, deltas.light_primary, deltas.dark_primary);
  if (maxChannelDelta >= 1e-4) {
    throw new Error(`[${caseName}] Theme linear RGBA parity delta ${maxChannelDelta} >= 1e-4`);
  }

  // 6. Verify exact 1-byte machine transition trace parity between Native C11 and Web JS
  const webTrace = await runWebMachineTrace(webAppPath, machineSpecs);
  const nativeTraceStr = JSON.stringify(metalReport.machine_trace);
  const webTraceStr = JSON.stringify(webTrace);
  if (nativeTraceStr !== webTraceStr) {
    throw new Error(`[${caseName}] Machine trace mismatch!\nNative: ${nativeTraceStr}\nWeb:    ${webTraceStr}`);
  }
  if (machineSpecs.length > 0 && webTrace.length === 0) {
    throw new Error(`[${caseName}] Expected non-empty machine trace`);
  }

  return {
    case: caseName,
    source_file: slabPath.replace(`${ROOT}/`, ""),
    metal_bytes: metalSrc.length,
    tree_shake_verified_absent: expectedTreeShakeAbsent,
    native_metal: metalReport,
    native_cpu_fallback: {
      surface: cpuReport.surface,
      device: cpuReport.device,
      non_bg_pixels: cpuReport.non_bg_pixels,
      slab_hash_match: cpuReport.slab_hash === metalReport.slab_hash,
    },
    web_parity: {
      node_check: "pass",
      safari_jsc_module_check: "pass",
      theme_channel_deltas: deltas,
      max_channel_delta: maxChannelDelta,
      theme_parity_pass: maxChannelDelta < 1e-4,
      machine_steps_verified: webTrace.length,
      machine_trace_exact_match: nativeTraceStr === webTraceStr,
    },
  };
}

async function main() {
  mkdirSync(PROOF_DIR, { recursive: true });

  // Build standalone Zig emitter CLI via `zig build-exe` (zero modifications to build.zig)
  run("zig", [
    "build-exe",
    `-femit-bin=${CLI_BIN}`,
    "--dep", "slab_syntax",
    "--dep", "slab_emit_native",
    "--dep", "slab_emit_web",
    "--dep", "slab_emit_gpu",
    "-Mroot=packages/slab-emit-native/emit_proof_cli.zig",
    "-Mslab_syntax=packages/slab-syntax/src/root.zig",
    "--dep", "slab_syntax",
    "-Mslab_ir=packages/slab-ir/src/root.zig",
    "--dep", "slab_syntax", "--dep", "slab_ir",
    "-Mslab_emit_native=packages/slab-emit-native/src/root.zig",
    "--dep", "slab_syntax", "--dep", "slab_ir",
    "-Mslab_emit_web=packages/slab-emit-web/src/root.zig",
    "--dep", "slab_syntax", "--dep", "slab_ir",
    "-Mslab_emit_gpu=packages/slab-emit-gpu/src/root.zig",
  ]);

  const multiPath = resolve(PROOF_DIR, "multi_mark_machine.slab");
  writeFileSync(multiPath, MULTI_MARK_MACHINE_SLAB);
  const rectPath = resolve(PROOF_DIR, "rect_only_treeshake.slab");
  writeFileSync(rectPath, RECT_ONLY_SLAB);

  const gpuChartProof = await verifyCase(
    "gpu_chart",
    resolve(ROOT, "tests/fixtures/gpu_chart.hull"),
    [],
    ["vs_sdf_rect", "vs_segment", "vs_circle", "vs_arc"],
  );
  const multiProof = await verifyCase(
    "multi_mark_machine",
    multiPath,
    MULTI_MACHINES,
    ["decimate_bin"],
  );
  const rectOnlyProof = await verifyCase(
    "rect_only_treeshake",
    rectPath,
    [],
    ["vs_path", "vs_segment", "vs_circle", "vs_arc", "decimate_minmax", "segDist"],
  );

  const summary = {
    generated_at: new Date().toISOString(),
    platform: `${process.platform}-${process.arch}`,
    device: gpuChartProof.native_metal.device,
    all_passed: true,
    cases: [gpuChartProof, multiProof, rectOnlyProof],
  };

  writeFileSync(RESULTS_PATH, JSON.stringify(summary, null, 2) + "\n");
  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
