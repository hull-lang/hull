import { execFileSync, spawnSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import type { Plugin, ResolvedConfig } from "vite";

export interface HullCfOptions {
  /** Cloudflare Worker name (e.g. "hull-site"). */
  readonly name: string;
  /** Optional Worker TypeScript entrypoint (default: "worker/index.ts" if present, else static SPA fallback). */
  readonly worker?: string;
  /** Route prefixes handled by the Worker before static assets (default: ["/api/*"]). */
  readonly runWorkerFirst?: readonly string[];
  /** Compatibility date (default: "2026-01-01"). */
  readonly compatibilityDate?: string;
  /** Extra plain-text env vars bound to the Worker. */
  readonly env?: Readonly<Record<string, string>>;
}

const DEFAULT_SPA_WORKER = `export default {
  async fetch(req, env) {
    return env.ASSETS.fetch(req);
  },
};
`;

function bundleWorkerEntry(root: string, entryRel: string, outFile: string): void {
  const entryAbs = resolve(root, entryRel);
  const outDir = resolve(outFile, "..");
  mkdirSync(outDir, { recursive: true });

  if (!existsSync(entryAbs)) {
    writeFileSync(outFile, DEFAULT_SPA_WORKER, "utf8");
    return;
  }

  execFileSync(
    "bun",
    ["build", entryAbs, "--target=browser", "--minify", `--outfile=${outFile}`],
    { cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] },
  );
}

export function stageCloudflarePrebuilt(root: string, outDirAbs: string, opts: HullCfOptions): string {
  const workerRoot = resolve(root, ".cloudflare/output/v1/workers/default");
  const assetsDir = join(workerRoot, "assets");
  const bundleDir = join(workerRoot, "bundle");
  const bundleFile = join(bundleDir, "index.js");

  mkdirSync(bundleDir, { recursive: true });
  rmSync(assetsDir, { recursive: true, force: true });
  cpSync(outDirAbs, assetsDir, { recursive: true });

  const workerEntry = opts.worker ?? "worker/index.ts";
  bundleWorkerEntry(root, workerEntry, bundleFile);

  const envBindings: Record<string, { type: string; value?: string }> = {
    ASSETS: { type: "assets" },
    HULL_ENV: { type: "text", value: "production" },
  };
  if (opts.env) {
    for (const [k, v] of Object.entries(opts.env)) {
      envBindings[k] = { type: "text", value: v };
    }
  }

  const runWorkerFirst =
    opts.runWorkerFirst ?? (existsSync(resolve(root, workerEntry)) ? ["/api/*"] : []);

  const assetsConfig: {
    notFoundHandling: string;
    runWorkerFirst?: readonly string[];
  } = {
    notFoundHandling: "single-page-application",
  };
  if (runWorkerFirst.length > 0) {
    assetsConfig.runWorkerFirst = runWorkerFirst;
  }

  const config = {
    name: opts.name,
    compatibilityDate: opts.compatibilityDate ?? "2026-01-01",
    workersDev: true,
    observability: {
      enabled: true,
      headSamplingRate: 1,
      logs: {
        enabled: true,
        invocationLogs: true,
        headSamplingRate: 1,
      },
      traces: {
        enabled: true,
        headSamplingRate: 1,
      },
    },
    assets: assetsConfig,
    env: envBindings,
    manifest: {
      type: "complete",
      mainModule: "index.js",
      modules: {
        "index.js": { type: "esm" },
      },
    },
  };

  writeFileSync(join(workerRoot, "worker.config.json"), `${JSON.stringify(config, null, 2)}\n`, "utf8");
  return workerRoot;
}

export function hullCf(opts: HullCfOptions): Plugin {
  let resolved: ResolvedConfig | null = null;
  return {
    name: "@hull-lang/vite-cf",
    apply: "build",
    configResolved(cfg) {
      resolved = cfg;
    },
    closeBundle() {
      if (!resolved) return;
      const outDirAbs = resolve(resolved.root, resolved.build.outDir);
      if (!existsSync(outDirAbs)) return;
      stageCloudflarePrebuilt(resolved.root, outDirAbs, opts);
    },
  };
}

interface LocalCfConfig {
  readonly accountId?: string;
  readonly cfBin?: string;
}

function parseCfConfigFile(filePath: string): LocalCfConfig | null {
  if (!existsSync(filePath)) return null;
  try {
    const parsed: unknown = JSON.parse(readFileSync(filePath, "utf8"));
    if (parsed && typeof parsed === "object") {
      const accountId =
        "accountId" in parsed && typeof parsed.accountId === "string"
          ? parsed.accountId
          : undefined;
      const cfBin =
        "cfBin" in parsed && typeof parsed.cfBin === "string" ? parsed.cfBin : undefined;
      return {
        ...(accountId !== undefined ? { accountId } : {}),
        ...(cfBin !== undefined ? { cfBin } : {}),
      };
    }
  } catch {
    // Ignore malformed optional config
  }
  return null;
}

function readLocalCfConfig(root: string): LocalCfConfig {
  let accountId: string | undefined;
  let cfBin: string | undefined;

  const primaryCandidates = [
    join(root, ".hull-cf.local.json"),
    join(homedir(), ".config", "hull-vite", "cf.json"),
  ];
  for (const p of primaryCandidates) {
    const parsed = parseCfConfigFile(p);
    if (!parsed) continue;
    if (accountId === undefined && parsed.accountId !== undefined) {
      accountId = parsed.accountId;
    }
    if (cfBin === undefined && parsed.cfBin !== undefined) {
      cfBin = parsed.cfBin;
    }
  }

  return {
    ...(accountId !== undefined ? { accountId } : {}),
    ...(cfBin !== undefined ? { cfBin } : {}),
  };
}

export function resolveCfBin(explicit?: string): string {
  const candidates = [
    explicit,
    process.env.CF_BIN,
    join(homedir(), ".vite-plus", "bin", "cf"),
  ];
  for (const c of candidates) {
    if (c && existsSync(c)) return c;
  }
  const pathEnv = process.env.PATH ?? "";
  for (const dir of pathEnv.split(":")) {
    if (!dir) continue;
    const c = join(dir, "cf");
    if (existsSync(c)) return c;
  }
  throw new Error("Could not find `cf` CLI binary. Install `@vite-plus/cf` or set CF_BIN.");
}

export function deployToCloudflare(opts: {
  readonly root: string;
  readonly accountId?: string;
  readonly cfBin?: string;
}): { readonly url: string | null; readonly accessProtected: boolean } {
  const root = resolve(opts.root);
  const local = readLocalCfConfig(root);
  const accountId = opts.accountId ?? process.env.CLOUDFLARE_ACCOUNT_ID ?? local.accountId;
  if (!accountId) {
    throw new Error(
      'Missing CLOUDFLARE_ACCOUNT_ID. Set env var or write {"accountId":"..."} to ~/.config/hull-vite/cf.json.',
    );
  }

  const cfBin = resolveCfBin(opts.cfBin ?? local.cfBin);
  const prebuiltConfig = join(root, ".cloudflare/output/v1/workers/default/worker.config.json");
  if (!existsSync(prebuiltConfig)) {
    throw new Error(
      `Missing prebuilt output at ${prebuiltConfig}. Run \`vite build\` with \`hullCf({ name })\` first.`,
    );
  }

  const proc = spawnSync(cfBin, ["deploy", "--prebuilt"], {
    cwd: root,
    env: { ...process.env, CLOUDFLARE_ACCOUNT_ID: accountId },
    encoding: "utf8",
  });
  if (proc.stdout) process.stdout.write(proc.stdout);
  if (proc.stderr) process.stderr.write(proc.stderr);
  if (proc.status !== 0) {
    throw new Error(`cf deploy --prebuilt exited with code ${proc.status ?? 1}`);
  }

  const combined = `${proc.stdout ?? ""}\n${proc.stderr ?? ""}`.replace(/\x1b\[[0-9;]*m/g, "");
  const urlMatch = combined.match(/https:\/\/[a-z0-9-]+\.[a-z0-9-]+\.workers\.dev/i);
  const url = urlMatch ? urlMatch[0] : null;
  let accessProtected = false;

  if (url) {
    try {
      const headers = execFileSync("curl", ["-sSI", `${url}/`], { encoding: "utf8" });
      accessProtected =
        headers.includes(" 302") && headers.toLowerCase().includes("cloudflareaccess.com");
      if (accessProtected) {
        console.log(`[hull-vite] Live: ${url}/ (Cloudflare Access 302)`);
      } else {
        console.log(`[hull-vite] Live: ${url}/ (public)`);
      }
    } catch {
      console.warn(`[hull-vite] Deployed ${url} (skipped curl Access check)`);
    }
  }

  return { url, accessProtected };
}
