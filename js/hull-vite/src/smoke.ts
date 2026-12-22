// Programmatic Vite dev-server smoke gate (`hull-vite smoke`).

import { existsSync } from "node:fs";
import { join, resolve } from "node:path";
import { hull } from "./plugin";

export interface DevSmokeCheckOptions {
  /** Project root directory (default: `process.cwd()`). */
  readonly root?: string;
  /** Additional dev-server paths to HTTP-fetch alongside `/` (e.g. `/src/main.ts`, `/src/sim.hull?wasm`). */
  readonly entryPaths?: readonly string[];
  /** Total timeout budget in milliseconds across boot + fetches (default: 15000). */
  readonly timeoutMs?: number;
  /** Explicit path to `hull` binary when falling back to inline `hull()` plugin without a Vite config file. */
  readonly hullBin?: string;
  /** Explicit Vite config file path, or `false` to skip config loading and attach `hull()` directly. */
  readonly configFile?: string | false;
}

export interface DevSmokePathResult {
  readonly path: string;
  readonly url: string;
  readonly status: number;
  readonly ok: boolean;
  readonly durationMs: number;
  readonly error?: string;
}

export interface DevSmokeCheckReport {
  readonly ok: boolean;
  readonly root: string;
  readonly url: string;
  readonly results: readonly DevSmokePathResult[];
  readonly errors: readonly string[];
  readonly durationMs: number;
}

export interface ParsedSmokeCli extends DevSmokeCheckOptions {
  readonly help: boolean;
  readonly json: boolean;
}

const VITE_CONFIG_FILES = [
  "vite.config.ts",
  "vite.config.mts",
  "vite.config.js",
  "vite.config.mjs",
  "vite.config.cts",
  "vite.config.cjs",
] as const;

const ERROR_BODY_MARKERS = [
  "vite-error-overlay",
  "__vite_error_overlay__",
  "PLUGIN_ERROR",
  "Pre-transform error",
  "Failed to resolve import",
] as const;

function hasViteConfigFile(root: string): boolean {
  for (const name of VITE_CONFIG_FILES) {
    if (existsSync(join(root, name))) return true;
  }
  return false;
}

function normalizeRoutePath(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.length === 0) return "/";
  return trimmed.startsWith("/") ? trimmed : `/${trimmed}`;
}

function isHullOrWgslModulePath(routePath: string): boolean {
  const qIdx = routePath.indexOf("?");
  const filePart = qIdx < 0 ? routePath : routePath.slice(0, qIdx);
  return filePart.endsWith(".hull") || filePart.endsWith(".wgsl");
}

function toViteRequestPath(routePath: string): string {
  if (!isHullOrWgslModulePath(routePath)) return routePath;
  const qIdx = routePath.indexOf("?");
  if (qIdx < 0) return `${routePath}?import`;
  const params = new URLSearchParams(routePath.slice(qIdx + 1));
  if (params.has("import")) return routePath;
  return `${routePath}&import`;
}

function findErrorMarker(body: string): string | null {
  for (const marker of ERROR_BODY_MARKERS) {
    if (body.includes(marker)) return marker;
  }
  return null;
}

/**
 * Boots a Vite dev server programmatically on an ephemeral free port (`port: 0`),
 * HTTP-fetches `/` and every configured entry path (`?wasm`, `?render`, `main.ts`, etc.),
 * asserts HTTP 200 and zero Vite error overlay / `PLUGIN_ERROR` responses or logged errors,
 * and shuts down cleanly.
 */
export async function runDevSmokeCheck(
  opts: DevSmokeCheckOptions = {},
): Promise<DevSmokeCheckReport> {
  const root = resolve(opts.root ?? process.cwd());
  const timeoutMs = opts.timeoutMs ?? 15_000;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    throw new Error(`Invalid smoke timeoutMs: ${String(timeoutMs)} (expected positive number)`);
  }

  const paths: string[] = ["/"];
  const seenPaths = new Set<string>(paths);
  for (const rawPath of opts.entryPaths ?? []) {
    const normalized = normalizeRoutePath(rawPath);
    if (!seenPaths.has(normalized)) {
      seenPaths.add(normalized);
      paths.push(normalized);
    }
  }

  const startMs = performance.now();
  const deadlineMs = startMs + timeoutMs;
  const serverErrors: string[] = [];

  const { createLogger, createServer } = await import("vite");
  const baseLogger = createLogger("error", { allowClearScreen: false });
  const customLogger = {
    ...baseLogger,
    error(msg: string, errOpts?: { readonly error?: Error | null }): void {
      const detail = errOpts?.error?.message ? `${msg} (${errOpts.error.message})` : msg;
      serverErrors.push(detail.trim());
    },
  };

  const useFallbackPlugin =
    opts.configFile === false || (opts.configFile === undefined && !hasViteConfigFile(root));
  const resolvedConfigFile: string | false | undefined =
    opts.configFile !== undefined ? opts.configFile : useFallbackPlugin ? false : undefined;

  const server = await createServer({
    root,
    ...(resolvedConfigFile !== undefined ? { configFile: resolvedConfigFile } : {}),
    ...(useFallbackPlugin
      ? {
          plugins: [
            hull({
              ...(opts.hullBin !== undefined ? { hullBin: opts.hullBin } : {}),
              dts: false,
            }),
          ],
        }
      : {}),
    server: {
      host: "127.0.0.1",
      port: 0,
      strictPort: false,
      hmr: false,
      watch: null,
    },
    logLevel: "error",
    clearScreen: false,
    customLogger,
  });

  const results: DevSmokePathResult[] = [];
  const errors: string[] = [];
  let baseUrl = "";

  try {
    await server.listen(0);
    const addr = server.httpServer?.address();
    if (!addr || typeof addr === "string") {
      throw new Error("Vite dev server did not bind to an ephemeral TCP port");
    }
    baseUrl = `http://127.0.0.1:${addr.port}`;

    for (const path of paths) {
      const requestPath = toViteRequestPath(path);
      const url = `${baseUrl}${requestPath}`;
      const reqStart = performance.now();
      const remainingMs = Math.max(1, Math.floor(deadlineMs - reqStart));
      const errorsBefore = serverErrors.length;

      try {
        const res = await fetch(url, { signal: AbortSignal.timeout(remainingMs) });
        const body = await res.text();
        const contentType = res.headers.get("content-type") ?? "";
        const reqDuration = Math.round((performance.now() - reqStart) * 1000) / 1000;
        const marker = findErrorMarker(body);
        const newServerErrors = serverErrors.slice(errorsBefore);

        let err: string | undefined;
        if (res.status !== 200) {
          err = `HTTP ${res.status} for ${path}`;
        } else if (marker !== null) {
          err = `Vite error marker ${JSON.stringify(marker)} detected in response for ${path}`;
        } else if (newServerErrors.length > 0) {
          err = `Vite server logged error while serving ${path}: ${newServerErrors[0]}`;
        } else if (isHullOrWgslModulePath(path) && !contentType.includes("javascript")) {
          err = `Expected transformed JavaScript module for ${path}, received content-type ${JSON.stringify(contentType || "none")}`;
        }

        if (err !== undefined) {
          errors.push(err);
          results.push({ path, url, status: res.status, ok: false, durationMs: reqDuration, error: err });
        } else {
          results.push({ path, url, status: res.status, ok: true, durationMs: reqDuration });
        }
      } catch (fetchErr) {
        const reqDuration = Math.round((performance.now() - reqStart) * 1000) / 1000;
        const detail = fetchErr instanceof Error ? fetchErr.message : String(fetchErr);
        const err = `Failed to fetch ${path}: ${detail}`;
        errors.push(err);
        results.push({ path, url, status: 0, ok: false, durationMs: reqDuration, error: err });
      }
    }
  } finally {
    await server.close();
  }

  for (const sErr of serverErrors) {
    if (!errors.some((e) => e.includes(sErr))) {
      errors.push(`Vite server error: ${sErr}`);
    }
  }

  const totalDuration = Math.round((performance.now() - startMs) * 1000) / 1000;
  return {
    ok: errors.length === 0 && results.every((r) => r.ok),
    root,
    url: baseUrl,
    results,
    errors,
    durationMs: totalDuration,
  };
}

export function formatSmokeHelp(): string {
  return `hull-vite smoke — Vite dev-server boot & entry-path HTTP 200 smoke gate

Usage:
  hull-vite smoke [root] [options]

Options:
  --entry=<path>       Entry path to HTTP-fetch alongside '/' (repeatable, e.g. --entry=/src/main.ts --entry=/src/sim.hull?wasm)
  --timeout=<ms>       Total timeout budget in milliseconds (default: 15000)
  --no-config          Skip vite.config.* and attach @hull-lang/vite directly
  --json               Print structured JSON report
`;
}

export function parseSmokeArgs(args: readonly string[]): ParsedSmokeCli {
  if (args.includes("-h") || args.includes("--help")) {
    return { help: true, json: false };
  }
  let root: string | undefined;
  const entryPaths: string[] = [];
  let timeoutMs: number | undefined;
  let configFile: false | undefined;
  let json = false;

  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (!arg) continue;
    if (arg.startsWith("--entry=")) {
      entryPaths.push(arg.slice("--entry=".length));
    } else if (arg === "--entry") {
      const next = args[i + 1];
      if (!next || next.startsWith("-")) {
        throw new Error("Missing value for --entry");
      }
      entryPaths.push(next);
      i += 1;
    } else if (arg.startsWith("--timeout=")) {
      const raw = arg.slice("--timeout=".length);
      const parsed = Number(raw);
      if (!Number.isFinite(parsed) || parsed <= 0) {
        throw new Error(`Invalid --timeout value: "${raw}" (expected positive number)`);
      }
      timeoutMs = parsed;
    } else if (arg === "--no-config") {
      configFile = false;
    } else if (arg === "--json") {
      json = true;
    } else if (arg.startsWith("-")) {
      throw new Error(`Unknown smoke flag: ${arg}`);
    } else if (root === undefined) {
      root = arg;
    } else {
      throw new Error(`Unexpected extra smoke argument: ${arg}`);
    }
  }

  return {
    help: false,
    json,
    ...(root !== undefined ? { root } : {}),
    ...(entryPaths.length > 0 ? { entryPaths } : {}),
    ...(timeoutMs !== undefined ? { timeoutMs } : {}),
    ...(configFile !== undefined ? { configFile } : {}),
  };
}

export function formatSmokeReport(report: DevSmokeCheckReport): string {
  const lines = [
    `[hull-vite smoke] ${report.ok ? "PASS" : "FAIL"} — ${report.results.length} path(s) in ${report.durationMs}ms (${report.root})`,
  ];
  for (const r of report.results) {
    lines.push(
      `  ${r.ok ? "OK" : "FAIL"} ${r.status || "ERR"} ${r.path} (${r.durationMs}ms)${r.error ? ` — ${r.error}` : ""}`,
    );
  }
  for (const e of report.errors) {
    if (!report.results.some((r) => r.error === e)) {
      lines.push(`  error: ${e}`);
    }
  }
  return lines.join("\n");
}
