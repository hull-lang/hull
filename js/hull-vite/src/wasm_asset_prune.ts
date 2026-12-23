/**
 * Standalone Vite plugin (`pruneWasm`) for tree-shaking arbitrary `.wasm` assets
 * during `vite build` via `hull shake` — zero `.hull` source files required.
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
} from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import type { Plugin, ResolvedConfig } from "vite";
import { resolveHullBin } from "./compiler";

export interface PruneWasmModuleRule {
  /** Export names to keep as reachability roots. */
  readonly keep: readonly string[];
  /** Optional `fn(args)` trace calls executed in `hull-wasm-vm` for `call_indirect` slot pruning + parity verification. */
  readonly traceCalls?: readonly string[];
  /** Strip all custom sections from the output `.wasm` (default: false). */
  readonly stripCustom?: boolean;
  /** Optional output path (relative to Vite root) for generated strict `.d.ts` declarations. */
  readonly dts?: string;
}

export interface PruneWasmPluginOptions {
  /** Map of `.wasm` filename or path suffix to pruning rules (e.g. `{ "codec.wasm": { keep: ["decode"] } }`). */
  readonly modules: Readonly<Record<string, PruneWasmModuleRule>>;
  /** Explicit path to `hull` binary (otherwise auto-discovered). */
  readonly hullBin?: string;
  /** Optional cache directory for shaken `.wasm` binaries (default: `<root>/.hull-cache`). */
  readonly cacheRoot?: string;
}

export interface ShakeWasmBinaryResult {
  readonly outPath: string;
  readonly dtsPath: string | null;
  readonly bytes: Buffer;
}

const VIRTUAL_WASM_PREFIX = "\0hull-prune-wasm:";

function parseWasmAssetImport(
  id: string,
): { readonly filePath: string; readonly isUrl: boolean } | null {
  const qIdx = id.indexOf("?");
  const filePath = qIdx < 0 ? id : id.slice(0, qIdx);
  if (!filePath.endsWith(".wasm")) return null;
  if (qIdx < 0) return { filePath, isUrl: false };
  const params = new URLSearchParams(id.slice(qIdx + 1));
  if (params.has("url")) return { filePath, isUrl: true };
  return null;
}

function matchRule(
  absPath: string,
  modules: Readonly<Record<string, PruneWasmModuleRule>>,
): { readonly key: string; readonly rule: PruneWasmModuleRule } | null {
  const norm = absPath.replaceAll("\\", "/");
  for (const [key, rule] of Object.entries(modules)) {
    const normKey = key.replaceAll("\\", "/");
    if (
      norm === normKey ||
      norm.endsWith(`/${normKey}`) ||
      (normKey.startsWith("/") && norm.endsWith(normKey))
    ) {
      return { key, rule };
    }
  }
  return null;
}

function validateOptions(options: PruneWasmPluginOptions): void {
  const entries = Object.entries(options.modules);
  if (entries.length === 0) {
    throw new Error("[hull-vite] `pruneWasm({ modules })` requires at least one `.wasm` module rule.");
  }
  for (const [key, rule] of entries) {
    if (key.trim().length === 0) {
      throw new Error("[hull-vite] `pruneWasm` module key must be non-empty.");
    }
    if (rule.keep.length === 0 || rule.keep.some((k) => k.trim().length === 0)) {
      throw new Error(
        `[hull-vite] \`pruneWasm.modules[${JSON.stringify(key)}].keep\` must be a non-empty list of export names.`,
      );
    }
  }
}

function isValidCachedWasm(path: string): boolean {
  try {
    if (statSync(path).size < 8) return false;
    const head = readFileSync(path).subarray(0, 8);
    return (
      head[0] === 0x00 &&
      head[1] === 0x61 &&
      head[2] === 0x73 &&
      head[3] === 0x6d &&
      head[4] === 0x01 &&
      head[5] === 0x00 &&
      head[6] === 0x00 &&
      head[7] === 0x00
    );
  } catch {
    return false;
  }
}

function formatExecError(err: unknown, context: string): Error {
  if (typeof err === "object" && err !== null) {
    const stdout = "stdout" in err && typeof err.stdout === "string" ? err.stdout.trim() : "";
    const stderr = "stderr" in err && typeof err.stderr === "string" ? err.stderr.trim() : "";
    const detail = [stdout, stderr].filter((s) => s.length > 0).join("\n");
    if (detail.length > 0) {
      return new Error(`${context}\n${detail}`);
    }
  }
  const msg = err instanceof Error ? err.message : String(err);
  return new Error(`${context}: ${msg}`);
}

export function shakeWasmFile(opts: {
  readonly hullBin: string;
  readonly root: string;
  readonly inFile: string;
  readonly rule: PruneWasmModuleRule;
  readonly cacheRoot?: string;
}): ShakeWasmBinaryResult {
  const absIn = resolve(opts.inFile);
  const rawBytes = readFileSync(absIn);

  const h = createHash("sha256");
  h.update(rawBytes);
  h.update(
    "\0" +
      JSON.stringify({
        keep: [...opts.rule.keep].sort(),
        traceCalls: opts.rule.traceCalls ?? [],
        stripCustom: opts.rule.stripCustom === true,
      }),
  );
  if (existsSync(opts.hullBin)) {
    const st = statSync(opts.hullBin);
    h.update(`\0${opts.hullBin}:${st.mtimeMs}:${st.size}`);
  }
  const key = h.digest("hex").slice(0, 16);
  const cacheBase =
    opts.cacheRoot !== undefined ? resolve(opts.root, opts.cacheRoot) : join(opts.root, ".hull-cache");
  const outDir = join(cacheBase, `shake-${key}`);
  const outPath = join(outDir, basename(absIn));
  const cachedDtsPath = join(outDir, "exports.d.ts");
  const dtsPath = opts.rule.dts !== undefined ? resolve(opts.root, opts.rule.dts) : null;

  const cacheHit = isValidCachedWasm(outPath) && (dtsPath === null || existsSync(cachedDtsPath));
  if (!cacheHit) {
    mkdirSync(outDir, { recursive: true });
    const suffix = `${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`;
    const tmpWasm = join(outDir, `.tmp-${suffix}.wasm`);
    const tmpDts = join(outDir, `.tmp-${suffix}.d.ts`);
    const args = [
      "shake",
      absIn,
      `--keep=${opts.rule.keep.join(",")}`,
      `--out=${tmpWasm}`,
    ];
    if (dtsPath !== null) args.push(`--dts=${tmpDts}`);
    if (opts.rule.stripCustom) args.push("--strip-custom");
    if (opts.rule.traceCalls) {
      for (const tc of opts.rule.traceCalls) args.push(`--trace-call=${tc}`);
    }
    try {
      execFileSync(opts.hullBin, args, {
        cwd: opts.root,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      });
      renameSync(tmpWasm, outPath);
      if (dtsPath !== null) renameSync(tmpDts, cachedDtsPath);
    } catch (err) {
      rmSync(tmpWasm, { force: true });
      rmSync(tmpDts, { force: true });
      throw formatExecError(err, `[hull-vite] \`hull shake\` failed for ${absIn}`);
    }
  }

  if (dtsPath !== null && existsSync(cachedDtsPath)) {
    mkdirSync(dirname(dtsPath), { recursive: true });
    const tmpTarget = `${dtsPath}.tmp-${process.pid}`;
    copyFileSync(cachedDtsPath, tmpTarget);
    renameSync(tmpTarget, dtsPath);
  }

  return {
    outPath,
    dtsPath,
    bytes: readFileSync(outPath),
  };
}

const workerMatchedRulesByRoot = new Map<string, Set<string>>();

function getWorkerMatchedRules(root: string): Set<string> {
  let set = workerMatchedRulesByRoot.get(root);
  if (!set) {
    set = new Set<string>();
    workerMatchedRulesByRoot.set(root, set);
  }
  return set;
}

/**
 * Standalone Vite plugin that runs `hull shake` on matched `.wasm?url` assets during `vite build`
 * and emits each pruned binary under its own content-hashed asset filename.
 */
export function pruneWasm(options: PruneWasmPluginOptions): Plugin {
  validateOptions(options);
  let config: ResolvedConfig | null = null;
  let hullBin = "";
  let hasServerEnv = false;
  const envMatched = new WeakMap<object, Set<string>>();
  const defaultEnvKey = {};

  const getMatchedSet = (ctx: unknown): Set<string> => {
    const envObj =
      typeof ctx === "object" &&
      ctx !== null &&
      "environment" in ctx &&
      typeof ctx.environment === "object" &&
      ctx.environment !== null
        ? ctx.environment
        : defaultEnvKey;
    let set = envMatched.get(envObj);
    if (!set) {
      set = new Set<string>();
      envMatched.set(envObj, set);
    }
    return set;
  };

  return {
    name: "@hull-lang/vite:prune-wasm",
    enforce: "pre",

    configResolved(resolved) {
      config = resolved;
      hullBin = resolveHullBin(resolved.root, options.hullBin);
      hasServerEnv =
        "environments" in resolved &&
        resolved.environments !== undefined &&
        Object.values(resolved.environments).some((env) => env.consumer === "server");
    },

    buildStart() {
      getMatchedSet(this).clear();
      if (config && !config.isWorker) {
        workerMatchedRulesByRoot.delete(config.root);
      }
    },

    async resolveId(source, importer) {
      if (config?.command !== "build") return null;
      if (source.startsWith(VIRTUAL_WASM_PREFIX)) return source;
      const parsed = parseWasmAssetImport(source);
      if (!parsed || !parsed.isUrl) return null;
      const root = config.root;
      let absPath: string;
      if (!parsed.filePath.startsWith(".") && !parsed.filePath.startsWith("/")) {
        const delegated = await this.resolve(parsed.filePath, importer, { skipSelf: true });
        absPath = delegated
          ? delegated.id.split("?")[0] ?? delegated.id
          : resolve(importer ? dirname(importer) : root, parsed.filePath);
      } else if (parsed.filePath.startsWith("/") && !existsSync(parsed.filePath)) {
        absPath = resolve(root, parsed.filePath.slice(1));
      } else {
        absPath = resolve(importer ? dirname(importer) : root, parsed.filePath);
      }
      const hit = matchRule(absPath, options.modules);
      if (!hit) return null;
      return `${VIRTUAL_WASM_PREFIX}${absPath}`;
    },

    load(id) {
      if (config?.command !== "build") return null;
      if (!id.startsWith(VIRTUAL_WASM_PREFIX)) return null;
      const absPath = id.slice(VIRTUAL_WASM_PREFIX.length);
      const hit = matchRule(absPath, options.modules);
      if (!hit) return null;
      getMatchedSet(this).add(hit.key);
      this.addWatchFile(absPath);

      const shaken = shakeWasmFile({
        hullBin: hullBin || resolveHullBin(config.root, options.hullBin),
        root: config.root,
        inFile: absPath,
        rule: hit.rule,
        ...(options.cacheRoot !== undefined ? { cacheRoot: options.cacheRoot } : {}),
      });
      const refId = this.emitFile({
        type: "asset",
        name: basename(absPath),
        source: shaken.bytes,
      });
      return `export default import.meta.ROLLUP_FILE_URL_${refId};\n`;
    },

    buildEnd(err) {
      if (err !== undefined || config?.command !== "build") return;
      // Skip strict client-asset matching during SSR / server environment builds.
      const isServerEnv =
        Boolean(config.build.ssr) ||
        (typeof this === "object" &&
          this !== null &&
          "environment" in this &&
          typeof this.environment === "object" &&
          this.environment !== null &&
          "config" in this.environment &&
          typeof this.environment.config === "object" &&
          this.environment.config !== null &&
          "consumer" in this.environment.config &&
          this.environment.config.consumer === "server");
      const matched = getMatchedSet(this);
      if (isServerEnv || config.isWorker) {
        const wSet = getWorkerMatchedRules(config.root);
        for (const k of matched) wSet.add(k);
        return;
      }

      const wSet = workerMatchedRulesByRoot.get(config.root);
      for (const key of Object.keys(options.modules)) {
        if (!matched.has(key) && !wSet?.has(key)) {
          const msg = `[hull-vite] \`pruneWasm\` rule "${key}" did not match any imported \`.wasm?url\` asset in this build.`;
          if (hasServerEnv) {
            this.warn(msg);
          } else {
            throw new Error(msg);
          }
        }
      }
      workerMatchedRulesByRoot.delete(config.root);
    },
  };
}
