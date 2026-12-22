import { execFileSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  captureHeadlessFrames,
  formatCaptureHelp,
  formatCaptureReport,
  formatRecordHelp,
  formatRecordReport,
  parseCaptureArgs,
  parseRecordArgs,
  recordHeadlessVideo,
} from "./capture";
import { deployToCloudflare } from "./cf";
import { generateHullTypes } from "./dts";
import {
  HULL_TEMPLATES,
  isHullTemplateName,
  scaffoldHullViteSite,
  type HullTemplateName,
} from "./init";
import { formatPerfHelp, formatPerfTable, parsePerfArgs, runPerfGate } from "./perf";
import { formatSmokeHelp, formatSmokeReport, parseSmokeArgs, runDevSmokeCheck } from "./smoke";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_PLUGIN_DIR = resolve(__dirname, "..");

export function formatCliHelp(): string {
  return `hull-vite — Solid 2 + Vite 8 + Hull + Cloudflare CLI

Usage:
  hull-vite init <dir> [--template=${HULL_TEMPLATES.join("|")}] [--name=<worker-name>]
                                                Scaffold a new Solid 2 + Vite 8 + Hull + CF site
  hull-vite types [root] [--src-dir=<dir>] [--out=<file>] [--check]
                                                Generate strict .hull-types/*.d.ts module declarations
  hull-vite deploy [root] [--skip-build]        Build (types + tsc + vite build) and deploy via cf --prebuilt
  hull-vite perf [target] [options]             Fail-closed Retina 120 Hz + soak WebGPU perf gate
  hull-vite capture <entry> [options]           Headless Dawn/Metal GPU snapshot & temporal VQA strip
  hull-vite record <entry> --out=<video.mp4>    Headless Dawn/Metal GPU MP4 recorder via ffmpeg pipe
  hull-vite smoke [root] [options]              Boot Vite dev server on ephemeral port & verify HTTP 200
`;
}

function parseFlag(args: readonly string[], prefix: string): string | undefined {
  for (const arg of args) {
    if (arg.startsWith(prefix)) return arg.slice(prefix.length);
  }
  return undefined;
}

interface ParsedInitArgs {
  readonly targetDir: string | undefined;
  readonly workerName: string | undefined;
  readonly template: string | undefined;
  readonly error: string | undefined;
}

function parseInitArgs(args: readonly string[]): ParsedInitArgs {
  let targetDir: string | undefined;
  let workerName: string | undefined;
  let template: string | undefined;

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (!arg) continue;
    if (arg.startsWith("--template=")) {
      template = arg.slice("--template=".length);
    } else if (arg.startsWith("-t=")) {
      template = arg.slice("-t=".length);
    } else if (arg === "--template" || arg === "-t") {
      const next = args[i + 1];
      if (!next || next.startsWith("-")) {
        return {
          targetDir,
          workerName,
          template,
          error: `Missing value for ${arg}. Valid templates: ${HULL_TEMPLATES.join(", ")}`,
        };
      }
      template = next;
      i += 1;
    } else if (arg.startsWith("--name=")) {
      workerName = arg.slice("--name=".length);
    } else if (arg === "--name") {
      const next = args[i + 1];
      if (!next || next.startsWith("-")) {
        return { targetDir, workerName, template, error: "Missing value for --name" };
      }
      workerName = next;
      i += 1;
    } else if (arg.startsWith("-")) {
      return { targetDir, workerName, template, error: `Unknown flag for init: ${arg}` };
    } else if (targetDir === undefined) {
      targetDir = arg;
    } else {
      return {
        targetDir,
        workerName,
        template,
        error: `Unexpected positional argument for init: ${arg}`,
      };
    }
  }

  return { targetDir, workerName, template, error: undefined };
}

export async function runCli(
  args: readonly string[],
  pluginDir: string = DEFAULT_PLUGIN_DIR,
): Promise<number> {
  const cmd = args[0];

  if (!cmd || cmd === "-h" || cmd === "--help") {
    console.log(formatCliHelp());
    return 0;
  }

  if (cmd === "init") {
    const parsed = parseInitArgs(args.slice(1));
    if (parsed.error) {
      console.error(parsed.error);
      return 1;
    }
    if (!parsed.targetDir) {
      console.error(
        `Usage: hull-vite init <dir> [--template=${HULL_TEMPLATES.join("|")}] [--name=<worker-name>]`,
      );
      return 1;
    }
    let template: HullTemplateName = "minimal";
    if (parsed.template !== undefined) {
      if (!isHullTemplateName(parsed.template)) {
        console.error(
          `Unknown template "${parsed.template}". Valid templates: ${HULL_TEMPLATES.join(", ")}`,
        );
        return 1;
      }
      template = parsed.template;
    }
    const res = scaffoldHullViteSite({
      targetDir: parsed.targetDir,
      template,
      ...(parsed.workerName !== undefined ? { workerName: parsed.workerName } : {}),
      pluginDir,
    });
    console.log(
      `Created Solid 2 + Vite 8 + Hull (${res.template}) site at ${res.dir} (worker: ${res.workerName})`,
    );
    console.log(
      `\nNext steps:\n  cd ${parsed.targetDir}\n  bun install\n  bun run dev\n  bun run deploy\n\nAgent skills:\n  npx skills add hull-lang/skills`,
    );
    return 0;
  }

  if (cmd === "types") {
    const rest = args.slice(1);
    const rootArg = rest.find((a) => !a.startsWith("-"));
    const root = resolve(rootArg ?? process.cwd());
    const srcDirs: string[] = [];
    for (const a of rest) {
      if (a.startsWith("--src-dir=")) srcDirs.push(a.slice("--src-dir=".length));
    }
    const outFile = parseFlag(rest, "--out=");
    const check = rest.includes("--check");
    const res = generateHullTypes({
      root,
      ...(srcDirs.length === 1 ? { srcDir: srcDirs[0] } : {}),
      ...(srcDirs.length > 1 ? { srcDirs } : {}),
      ...(outFile !== undefined ? { outFile } : {}),
      ...(check ? { check: true } : {}),
    });
    console.log(`[hull-vite] generated ${res.count} module declaration(s) -> ${res.outFile}`);
    return 0;
  }

  if (cmd === "deploy") {
    const root = resolve(args[1] && !args[1].startsWith("-") ? args[1] : process.cwd());
    const skipBuild = args.includes("--skip-build");
    const accountId = parseFlag(args.slice(1), "--account-id=");

    if (!skipBuild) {
      const res = generateHullTypes({ root });
      console.log(`[hull-vite] generated ${res.count} module declaration(s)`);
      execFileSync("bun", ["run", "build"], { cwd: root, stdio: "inherit" });
    }

    deployToCloudflare({
      root,
      ...(accountId !== undefined ? { accountId } : {}),
    });
    return 0;
  }

  if (cmd === "perf") {
    const perfOpts = parsePerfArgs(args.slice(1));
    if (perfOpts.help) {
      console.log(formatPerfHelp());
      return 0;
    }
    const report = await runPerfGate(perfOpts);
    if (perfOpts.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(formatPerfTable(report));
    }
    return report.ok ? 0 : 1;
  }

  if (cmd === "capture") {
    const captureOpts = parseCaptureArgs(args.slice(1));
    if (captureOpts.help) {
      console.log(formatCaptureHelp());
      return 0;
    }
    const report = await captureHeadlessFrames(captureOpts);
    if (captureOpts.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(formatCaptureReport(report));
    }
    return report.ok ? 0 : 1;
  }

  if (cmd === "record") {
    const recordOpts = parseRecordArgs(args.slice(1));
    if (recordOpts.help) {
      console.log(formatRecordHelp());
      return 0;
    }
    const report = await recordHeadlessVideo(recordOpts);
    if (recordOpts.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(formatRecordReport(report));
    }
    return report.ok ? 0 : 1;
  }

  if (cmd === "smoke") {
    const smokeOpts = parseSmokeArgs(args.slice(1));
    if (smokeOpts.help) {
      console.log(formatSmokeHelp());
      return 0;
    }
    const report = await runDevSmokeCheck(smokeOpts);
    if (smokeOpts.json) {
      console.log(JSON.stringify(report, null, 2));
    } else {
      console.log(formatSmokeReport(report));
    }
    return report.ok ? 0 : 1;
  }

  console.error(`Unknown command: ${cmd}`);
  console.log(formatCliHelp());
  return 1;
}
