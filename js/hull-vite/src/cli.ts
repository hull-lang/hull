import { execFileSync } from "node:child_process";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deployToCloudflare } from "./cf";
import { generateHullTypes } from "./dts";
import { scaffoldHullViteSite } from "./init";
import { formatPerfHelp, formatPerfTable, parsePerfArgs, runPerfGate } from "./perf";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DEFAULT_PLUGIN_DIR = resolve(__dirname, "..");

export function formatCliHelp(): string {
  return `hull-vite — Solid 2 + Vite 8 + Hull + Cloudflare CLI

Usage:
  hull-vite init <dir> [--name=<worker-name>]   Scaffold a new Solid 2 + Vite 8 + Hull + CF site
  hull-vite types [root]                        Generate strict .hull-types/hull-modules.d.ts
  hull-vite deploy [root] [--skip-build]        Build (types + tsc + vite build) and deploy via cf --prebuilt
  hull-vite perf [target] [options]             Fail-closed Retina 120 Hz + soak WebGPU perf gate
`;
}

function parseFlag(args: readonly string[], prefix: string): string | undefined {
  for (const arg of args) {
    if (arg.startsWith(prefix)) return arg.slice(prefix.length);
  }
  return undefined;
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
    const targetDir = args[1];
    if (!targetDir || targetDir.startsWith("-")) {
      console.error("Usage: hull-vite init <dir> [--name=<worker-name>]");
      return 1;
    }
    const workerName = parseFlag(args.slice(2), "--name=");
    const res = scaffoldHullViteSite({
      targetDir,
      ...(workerName !== undefined ? { workerName } : {}),
      pluginDir,
    });
    console.log(`Created Solid 2 + Vite 8 + Hull site at ${res.dir} (worker: ${res.workerName})`);
    console.log(
      `\nNext steps:\n  cd ${targetDir}\n  bun install\n  bun run dev\n  bun run deploy\n\nAgent skills:\n  npx skills add hull-lang/skills`,
    );
    return 0;
  }

  if (cmd === "types") {
    const root = resolve(args[1] && !args[1].startsWith("-") ? args[1] : process.cwd());
    const res = generateHullTypes({ root });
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

  console.error(`Unknown command: ${cmd}`);
  console.log(formatCliHelp());
  return 1;
}
