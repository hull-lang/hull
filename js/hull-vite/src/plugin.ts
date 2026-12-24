import { existsSync, readdirSync, readFileSync } from "node:fs";
import { basename, dirname, extname, join, resolve } from "node:path";
import type { EnvironmentOptions, Plugin, ResolvedConfig, UserConfig } from "vite";
import {
  compileHullFile,
  gpuTablesJs,
  parseHullImportId,
  resolveHullBin,
  supportsBuildWasmPrune,
} from "./compiler";
import type { CompileWasmOptions } from "./compiler";
import { generateHullTypes } from "./dts";
import {
  analyzeModuleAst,
  createBundleUsageState,
  HULL_PUBLIC_ENTRY_EXPORTS,
  isKeepList,
  normalizeTreeShakeConfig,
  parseProgramBridgeMeta,
  replaceQuotedLiteral,
} from "./wasm_prune";
import type { BundleUsageState, HullTreeShakeWasmConfig } from "./wasm_prune";
import {
  encodeTunePayload,
  extractTuneSpacesJson,
  rewriteTuneSpacesForBuild,
} from "./wasm_tune_rewrite";
import { buildWgslModuleJs, minifyWgsl, processWgslFile } from "./wgsl";

export interface HullPluginOptions {
  /** Explicit path to `hull` binary (otherwise auto-discovered from HULL_BIN, workspace, or PATH). */
  readonly hullBin?: string;
  /** Run `hull check` before compiling each `.hull` entry (default: false for fast dev, set true for strict check). */
  readonly check?: boolean;
  /** Validate imported `.wgsl` shaders with Hull's 5 ms offline WGSL checker (default: true). */
  readonly checkWgsl?: boolean;
  /** Minify emitted WGSL strings during `vite build` (default: true; always off in `vite dev`). */
  readonly minifyWgsl?: boolean;
  /** Emit ambient TypeScript declarations for all `.hull?(wasm|canvas|sim|structs|compute|render)` and `.wgsl` imports (default: ".hull-types/hull-modules.d.ts"). */
  readonly dts?: string | false;
  /** Auto-exclude `.hull`-bearing dependencies from Vite `optimizeDeps` and SSR externalization (default: true). */
  readonly autoExcludeHullPackages?: boolean;
  /** Automatically tree-shake `.hull?wasm` exports and unused embedded SIMD kernels during `vite build` (default: true; always off in `vite dev`). */
  readonly shakeWasm?: HullTreeShakeWasmConfig;
}

const VIRTUAL_PREFIX = "\0hull:";
const WGSL_VIRTUAL_PREFIX = "\0hull-wgsl:";

function parseWgslImportId(id: string): { readonly filePath: string; readonly isRaw: boolean } | null {
  const qIdx = id.indexOf("?");
  const filePath = qIdx < 0 ? id : id.slice(0, qIdx);
  if (!filePath.endsWith(".wgsl")) return null;
  if (qIdx < 0) return { filePath, isRaw: false };
  const params = new URLSearchParams(id.slice(qIdx + 1));
  if (params.has("raw")) return { filePath, isRaw: true };
  return null;
}

/**
 * Strips inline main program Wasm base64 + sync main-thread `WebAssembly.Module` compilation
 * when a real hashed `.wasm` asset is served/emitted via `wasmUrl`, while keeping
 * `SIMD_WASM_BYTES` (~2.3 KB), `_dec`, `_getSimdModule()`, and `prog.simd` (`HullSimdKernels`)
 * 100% intact.
 */
export function rewriteHullWasmJs(
  jsSrc: string,
  wasmUrlExpr: string,
  stripInlineBase64: boolean,
): string {
  let rewritten = jsSrc.replace(
    "export async function createProgramStreaming(",
    "async function _hullCreateProgramStreaming(",
  );
  if (stripInlineBase64) {
    rewritten = rewritten
      .replace(/^const _b64 = "[^"]*";\r?\n?/m, "")
      .replace("export const WASM_BYTES = _dec(_b64);", "export const WASM_BYTES = new Uint8Array(0);")
      .replace(
        "export const WASM_MODULE = new WebAssembly.Module(WASM_BYTES);",
        "export const WASM_MODULE = null;",
      )
      .replace(
        "export function createProgram(memory) {\n  const mem = memory ?? new WebAssembly.Memory({ initial: HULL_LAYOUT.minPages });\n  const instance = new WebAssembly.Instance(WASM_MODULE, { env: { memory: mem } });\n  return _bindInstance(instance, mem);\n}",
        'export function createProgram() {\n  throw new Error("@hull-lang/vite strips inline base64 Wasm for fast bundles; use `await createProgramStreaming()` instead.");\n}',
      );
  }
  return `${rewritten}
export const wasmUrl = ${wasmUrlExpr};
export async function createProgramStreaming(url = wasmUrl, opts = {}) {
  return _hullCreateProgramStreaming(url ?? wasmUrl, opts);
}
`;
}

export function loadHullComputeJs(opts: {
  readonly hullBin: string;
  readonly root: string;
  readonly entryFile: string;
  readonly check: boolean;
  readonly wgslComputePath: string | null;
  readonly minify?: boolean;
  readonly warn?: (msg: string) => void;
}): string {
  if (!opts.wgslComputePath) {
    throw new Error(
      `${opts.entryFile}: ?compute import requires at least one \`@compute fn\` declaration`,
    );
  }
  const processed = processWgslFile({
    hullBin: opts.hullBin,
    root: opts.root,
    wgslFile: opts.wgslComputePath,
    checkHull: opts.check,
    ...(opts.warn !== undefined ? { warn: opts.warn } : {}),
  });
  return (
    buildWgslModuleJs(processed, {
      minify: opts.minify === true,
      alwaysEmitTuneSpaces: true,
      ...(opts.warn !== undefined ? { warn: opts.warn } : {}),
    }) + gpuTablesJs(processed.code)
  );
}

export function loadHullRenderJs(opts: {
  readonly hullBin: string;
  readonly root: string;
  readonly entryFile: string;
  readonly check: boolean;
  readonly wgslRenderPath: string | null;
  readonly minify?: boolean;
  readonly warn?: (msg: string) => void;
}): string {
  if (!opts.wgslRenderPath) {
    throw new Error(
      `${opts.entryFile}: ?render import requires at least one \`@vertex fn\` or \`@fragment fn\` declaration`,
    );
  }
  const processed = processWgslFile({
    hullBin: opts.hullBin,
    root: opts.root,
    wgslFile: opts.wgslRenderPath,
    checkHull: opts.check,
    ...(opts.warn !== undefined ? { warn: opts.warn } : {}),
  });
  const hasRenderStage = processed.entryPoints.some(
    (ep) => ep.stage === "vertex" || ep.stage === "fragment",
  );
  if (!hasRenderStage) {
    throw new Error(
      `${opts.entryFile}: ?render import requires at least one \`@vertex\` or \`@fragment\` entry point in render.wgsl`,
    );
  }
  return (
    buildWgslModuleJs(processed, {
      minify: opts.minify === true,
      ...(opts.warn !== undefined ? { warn: opts.warn } : {}),
    }) + gpuTablesJs(processed.code)
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function exportsMentionHull(val: unknown): boolean {
  if (typeof val === "string") return /\.hull$/i.test(val);
  if (Array.isArray(val)) return val.some(exportsMentionHull);
  if (isRecord(val)) {
    for (const [k, v] of Object.entries(val)) {
      if (/\.hull$/i.test(k) || exportsMentionHull(v)) return true;
    }
  }
  return false;
}

function dirHasHullFile(dir: string): boolean {
  try {
    for (const entry of readdirSync(dir)) {
      if (entry.endsWith(".hull")) return true;
    }
  } catch {
    return false;
  }
  return false;
}

function findNearestPackageJson(startDir: string): string | null {
  let cur = resolve(startDir);
  for (let depth = 0; depth <= 6; depth++) {
    const cand = join(cur, "package.json");
    if (existsSync(cand)) return cand;
    const parent = dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return null;
}

function findInstalledPackageDir(searchFrom: string, pkgName: string): string | null {
  const segs = pkgName.split("/");
  let cur = resolve(searchFrom);
  for (let depth = 0; depth <= 6; depth++) {
    const candidate = join(cur, "node_modules", ...segs);
    if (existsSync(join(candidate, "package.json"))) return candidate;
    const parent = dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return null;
}

function readDependencyNames(pkgJson: Record<string, unknown>, includeDev: boolean): readonly string[] {
  const fields = includeDev
    ? (["dependencies", "devDependencies", "optionalDependencies", "peerDependencies"] as const)
    : (["dependencies", "optionalDependencies", "peerDependencies"] as const);
  const out: string[] = [];
  for (const field of fields) {
    const map = pkgJson[field];
    if (!isRecord(map)) continue;
    for (const name of Object.keys(map)) out.push(name);
  }
  return out;
}

/**
 * Discovers direct and transitive `.hull`-bearing dependencies from the nearest `package.json`
 * (via `.config.hull`, `.hull` extension in `package.json#exports`, `hull: true`, or `.hull`
 * files in package root/`src/`) so Vite excludes them from dep pre-bundling (`optimizeDeps.exclude`)
 * and bundles them through `@hull-lang/vite` in SSR/environments (`noExternal`).
 */
export function discoverHullPackages(root: string): readonly string[] {
  const pkgJsonPath = findNearestPackageJson(root);
  if (!pkgJsonPath) return [];
  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(pkgJsonPath, "utf8"));
  } catch {
    return [];
  }
  if (!isRecord(raw)) return [];
  const startDir = dirname(pkgJsonPath);
  const queue: Array<{ readonly name: string; readonly fromDir: string }> = readDependencyNames(raw, true).map(
    (name) => ({ name, fromDir: startDir }),
  );
  const visited = new Set<string>();
  const found = new Set<string>();

  while (queue.length > 0) {
    const item = queue.shift();
    if (!item || visited.has(item.name)) continue;
    visited.add(item.name);
    if (item.name === "@hull-lang/vite" || item.name === "@hull-lang/sdk") continue;
    const pkgDir = findInstalledPackageDir(item.fromDir, item.name) ?? findInstalledPackageDir(startDir, item.name);
    if (!pkgDir) continue;

    let depMeta: Record<string, unknown> | null = null;
    try {
      const parsed: unknown = JSON.parse(readFileSync(join(pkgDir, "package.json"), "utf8"));
      if (isRecord(parsed)) depMeta = parsed;
    } catch {
      // Ignore unreadable dependency package.json
    }

    const isHullPkg =
      existsSync(join(pkgDir, ".config.hull")) ||
      (depMeta !== null && (depMeta.hull === true || exportsMentionHull(depMeta.exports))) ||
      dirHasHullFile(pkgDir) ||
      dirHasHullFile(join(pkgDir, "src"));
    if (!isHullPkg) continue;

    found.add(item.name);
    if (depMeta !== null) {
      for (const dep of readDependencyNames(depMeta, false)) {
        if (!visited.has(dep)) queue.push({ name: dep, fromDir: pkgDir });
      }
    }
  }
  return Array.from(found).sort();
}

interface TrackedBuildWasm {
  readonly entryFile: string;
  readonly stem: string;
  readonly refId: string;
  readonly buildHash: string | null;
  readonly simdB64: string;
  readonly knownExports: readonly string[];
  readonly explicitKeepApplied: boolean;
  readonly tuneTag: string | null;
  readonly tuneToken: string | null;
  readonly tuneJson: string | null;
}

interface PendingWasmRewrite {
  readonly oldRefId: string | null;
  readonly newRefId: string | null;
  readonly oldBuildHash: string | null;
  readonly newBuildHash: string | null;
  readonly oldTuneToken: string | null;
  readonly newTuneToken: string | null;
  readonly stripSimdB64: string;
}

interface BuildPruneState {
  readonly trackedBuildWasm: Map<string, TrackedBuildWasm>;
  readonly usage: BundleUsageState;
  readonly matchedKeepNames: Set<string>;
  readonly matchedKeepKeys: Set<string>;
  readonly rewrites: PendingWasmRewrite[];
  readonly supersededAssets: Set<string>;
  warnedUnsupportedBin: boolean;
}

function createBuildPruneState(): BuildPruneState {
  return {
    trackedBuildWasm: new Map(),
    usage: createBundleUsageState(),
    matchedKeepNames: new Set(),
    matchedKeepKeys: new Set(),
    rewrites: [],
    supersededAssets: new Set(),
    warnedUnsupportedBin: false,
  };
}

interface WorkerMatchedKeep {
  readonly names: Set<string>;
  readonly keys: Set<string>;
}

const workerKeepByRoot = new Map<string, WorkerMatchedKeep>();

function getWorkerMatchedKeep(root: string): WorkerMatchedKeep {
  let rec = workerKeepByRoot.get(root);
  if (!rec) {
    rec = { names: new Set(), keys: new Set() };
    workerKeepByRoot.set(root, rec);
  }
  return rec;
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Replaces an asset path/basename only on whole path-segment boundaries (preceded by `/`,
 * `\`, or a quote, and followed by a quote, `?`, `#`, or `)`) so `sim.wasm` never rewrites
 * `other-sim.wasm` under custom `assetFileNames`.
 */
function replaceAssetSegment(code: string, oldRef: string, newRef: string): string {
  if (oldRef.length === 0 || oldRef === newRef) return code;
  const re = new RegExp(`(["'\`/\\\\])${escapeRegExp(oldRef)}(?=["'\`?#)])`, "g");
  return code.replace(re, `$1${newRef}`);
}

function matchPerModuleKeepKey(
  entryFile: string,
  keepMap: Readonly<Record<string, readonly string[]>>,
): { readonly key: string; readonly names: readonly string[] } | null {
  const normEntry = entryFile.replaceAll("\\", "/");
  for (const [key, names] of Object.entries(keepMap)) {
    const normKey = key.replaceAll("\\", "/");
    if (
      normEntry === normKey ||
      normEntry.endsWith(`/${normKey}`) ||
      (normKey.startsWith("/") && normEntry.endsWith(normKey))
    ) {
      return { key, names };
    }
  }
  return null;
}

export function hull(options: HullPluginOptions = {}): Plugin {
  let config: ResolvedConfig | null = null;
  let hullBin = "";
  let cachedHullPkgs: readonly string[] = [];
  const devWasmBlobs = new Map<string, Buffer>();
  const devWasmKeyByModule = new Map<string, string>();
  const depToVirtualIds = new Map<string, Set<string>>();
  const shakeCfg = normalizeTreeShakeConfig(options.shakeWasm);
  const envStates = new WeakMap<object, BuildPruneState>();
  const defaultEnvKey = {};

  const getBuildState = (ctx: unknown): BuildPruneState => {
    const envObj =
      typeof ctx === "object" &&
      ctx !== null &&
      "environment" in ctx &&
      typeof ctx.environment === "object" &&
      ctx.environment !== null
        ? ctx.environment
        : defaultEnvKey;
    let st = envStates.get(envObj);
    if (!st) {
      st = createBuildPruneState();
      envStates.set(envObj, st);
    }
    return st;
  };

  const resetBuildState = (ctx: unknown): BuildPruneState => {
    const envObj =
      typeof ctx === "object" &&
      ctx !== null &&
      "environment" in ctx &&
      typeof ctx.environment === "object" &&
      ctx.environment !== null
        ? ctx.environment
        : defaultEnvKey;
    const st = createBuildPruneState();
    envStates.set(envObj, st);
    return st;
  };

  return {
    name: "@hull-lang/vite",
    enforce: "pre",

    buildStart() {
      resetBuildState(this);
      if (config && !config.isWorker) {
        workerKeepByRoot.delete(config.root);
      }
    },

    config(userConfig: UserConfig): UserConfig | null {
      if (options.autoExcludeHullPackages === false) {
        cachedHullPkgs = [];
        return null;
      }
      const root = resolve(userConfig.root ?? process.cwd());
      cachedHullPkgs = discoverHullPackages(root);
      if (cachedHullPkgs.length === 0) return null;
      const out: UserConfig = {
        optimizeDeps: {
          exclude: [...cachedHullPkgs],
        },
      };
      if (userConfig.ssr?.noExternal !== true) {
        out.ssr = {
          noExternal: [...cachedHullPkgs],
        };
      }
      return out;
    },

    configEnvironment(_name: string, envConfig: EnvironmentOptions): EnvironmentOptions | null {
      if (options.autoExcludeHullPackages === false || cachedHullPkgs.length === 0) return null;
      const out: EnvironmentOptions = {
        optimizeDeps: {
          exclude: [...cachedHullPkgs],
        },
      };
      if (envConfig.resolve?.noExternal !== true) {
        out.resolve = {
          noExternal: [...cachedHullPkgs],
        };
      }
      return out;
    },

    configResolved(resolved) {
      config = resolved;
      hullBin = resolveHullBin(resolved.root, options.hullBin);
      if (options.dts !== false) {
        generateHullTypes({
          root: resolved.root,
          outFile: options.dts ?? ".hull-types/hull-modules.d.ts",
          hullBin,
          check: options.check ?? false,
          checkWgsl: options.checkWgsl ?? true,
        });
      }
    },

    configureServer(server) {
      server.middlewares.use("/@hull-wasm/", (req, res, next) => {
        const reqPath = (req.url ?? "").split("?")[0] ?? "";
        const key = reqPath.replace(/^\/+/, "");
        const bytes = devWasmBlobs.get(key);
        if (!bytes) {
          next();
          return;
        }
        res.statusCode = 200;
        res.setHeader("Content-Type", "application/wasm");
        res.setHeader("Content-Length", String(bytes.byteLength));
        res.setHeader("Cache-Control", "no-store");
        res.end(bytes);
      });
    },

    async resolveId(source, importer) {
      if (source.startsWith(VIRTUAL_PREFIX) || source.startsWith(WGSL_VIRTUAL_PREFIX)) {
        return source;
      }
      const parsed = parseHullImportId(source);
      if (parsed) {
        const root = config?.root ?? process.cwd();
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
        return `${VIRTUAL_PREFIX}${absPath}?${parsed.target}`;
      }
      if (options.checkWgsl !== false) {
        const wgslParsed = parseWgslImportId(source);
        if (wgslParsed) {
          const root = config?.root ?? process.cwd();
          let absPath: string;
          if (!wgslParsed.filePath.startsWith(".") && !wgslParsed.filePath.startsWith("/")) {
            const delegated = await this.resolve(wgslParsed.filePath, importer, { skipSelf: true });
            absPath = delegated
              ? delegated.id.split("?")[0] ?? delegated.id
              : resolve(importer ? dirname(importer) : root, wgslParsed.filePath);
          } else if (wgslParsed.filePath.startsWith("/") && !existsSync(wgslParsed.filePath)) {
            absPath = resolve(root, wgslParsed.filePath.slice(1));
          } else {
            absPath = resolve(importer ? dirname(importer) : root, wgslParsed.filePath);
          }
          return `${WGSL_VIRTUAL_PREFIX}${absPath}${wgslParsed.isRaw ? "?raw" : ""}`;
        }
      }
      return null;
    },

    load(id, loadOpts) {
      const shouldMinifyWgsl = config?.command === "build" && options.minifyWgsl !== false;
      if (id.startsWith(WGSL_VIRTUAL_PREFIX)) {
        const rawId = id.slice(WGSL_VIRTUAL_PREFIX.length);
        const wgslParsed = parseWgslImportId(rawId);
        if (!wgslParsed) return null;
        const root = config?.root ?? process.cwd();
        const warn = (msg: string) => (config ? config.logger.warn(msg) : console.warn(msg));
        const processed = processWgslFile({
          hullBin: hullBin || resolveHullBin(root, options.hullBin),
          root,
          wgslFile: wgslParsed.filePath,
          checkHull: options.check ?? false,
          warn,
        });
        const watchDeps = [resolve(wgslParsed.filePath), ...processed.hullDeps];
        for (const dep of watchDeps) {
          this.addWatchFile(dep);
          let set = depToVirtualIds.get(dep);
          if (!set) {
            set = new Set<string>();
            depToVirtualIds.set(dep, set);
          }
          set.add(id);
        }
        const canMinifyRaw = shouldMinifyWgsl && (processed.tuneSpaces?.length ?? 0) === 0;
        return wgslParsed.isRaw
          ? `export default ${JSON.stringify(canMinifyRaw ? minifyWgsl(processed.code) : processed.code)};\n`
          : buildWgslModuleJs(processed, { minify: shouldMinifyWgsl, warn }) + gpuTablesJs(processed.code);
      }

      if (!id.startsWith(VIRTUAL_PREFIX)) return null;
      const rawId = id.slice(VIRTUAL_PREFIX.length);
      const parsed = parseHullImportId(rawId);
      if (!parsed) return null;

      const root = config?.root ?? process.cwd();
      const activeBin = hullBin || resolveHullBin(root, options.hullBin);
      const state = getBuildState(this);
      const isInMemoryWasm =
        parsed.target === "wasm" &&
        (loadOpts?.ssr === true || config?.mode === "test" || Boolean(process.env.VITEST));
      const isBuildWasm =
        parsed.target === "wasm" && config?.command === "build" && !isInMemoryWasm;
      const canPruneBuild =
        isBuildWasm && shakeCfg.enabled && !config?.build.lib && supportsBuildWasmPrune(activeBin);
      if (isBuildWasm && shakeCfg.enabled && !config?.build.lib && !canPruneBuild) {
        if (shakeCfg.hasExplicitFlags) {
          throw new Error(
            `[hull-vite] Explicit \`shakeWasm\` options require a \`hull\` binary with \`--keep=\`/\`--no-simd\`/\`--strip-columns\` support (found ${activeBin}). Upgrade \`hull\` or set HULL_BIN.`,
          );
        }
        if (!state.warnedUnsupportedBin) {
          state.warnedUnsupportedBin = true;
          const warnMsg = `[hull-vite] Installed \`hull\` binary (${activeBin}) does not support \`--keep=\`/\`--no-simd\`; skipping build-time Wasm tree-shaking.`;
          if (config) config.logger.warn(warnMsg);
          else console.warn(warnMsg);
        }
      }

      let explicitKeepForModule: readonly string[] | undefined;
      if (canPruneBuild && shakeCfg.keep !== undefined) {
        if (isKeepList(shakeCfg.keep)) {
          const probe = compileHullFile({
            hullBin: activeBin,
            root,
            entryFile: parsed.filePath,
            target: "wasm",
            check: options.check ?? false,
          });
          const probeMeta = parseProgramBridgeMeta(readFileSync(probe.jsPath, "utf8"));
          const knownSet = new Set(probeMeta.knownExports);
          const matched = shakeCfg.keep.filter((name) => knownSet.has(name));
          for (const m of matched) state.matchedKeepNames.add(m);
          if (matched.length > 0) explicitKeepForModule = matched;
        } else {
          const hit = matchPerModuleKeepKey(parsed.filePath, shakeCfg.keep);
          if (hit) {
            state.matchedKeepKeys.add(hit.key);
            explicitKeepForModule = hit.names;
          }
        }
      }

      const loadWasmOptions: CompileWasmOptions | undefined = canPruneBuild
        ? {
            ...(explicitKeepForModule !== undefined ? { keepExports: explicitKeepForModule } : {}),
            ...(shakeCfg.stripSimd === true ? { noSimd: true } : {}),
            ...(shakeCfg.stripColumns ? { stripColumns: true } : {}),
          }
        : undefined;
      const hasLoadWasmOpts =
        loadWasmOptions !== undefined &&
        (loadWasmOptions.keepExports !== undefined ||
          loadWasmOptions.noSimd === true ||
          loadWasmOptions.stripColumns === true);
      const compiled = compileHullFile({
        hullBin: activeBin,
        root,
        entryFile: parsed.filePath,
        target: parsed.target,
        check: options.check ?? false,
        ...(hasLoadWasmOpts ? { wasmOptions: loadWasmOptions } : {}),
      });
      for (const warnMsg of compiled.warnings) {
        if (config) config.logger.warn(warnMsg);
        else console.warn(warnMsg);
      }

      for (const dep of compiled.deps) {
        this.addWatchFile(dep);
        let set = depToVirtualIds.get(dep);
        if (!set) {
          set = new Set<string>();
          depToVirtualIds.set(dep, set);
        }
        set.add(id);
      }

      if (parsed.target === "structs") {
        const rawStructs = compiled.wgslStructsPath
          ? readFileSync(compiled.wgslStructsPath, "utf8")
          : "";
        const structsSrc = shouldMinifyWgsl ? minifyWgsl(rawStructs) : rawStructs;
        return `export default ${JSON.stringify(structsSrc)};\n`;
      }

      if (parsed.target === "compute") {
        return loadHullComputeJs({
          hullBin: hullBin || resolveHullBin(root, options.hullBin),
          root,
          entryFile: parsed.filePath,
          check: options.check ?? false,
          wgslComputePath: compiled.wgslComputePath,
          minify: shouldMinifyWgsl,
          warn: (msg) => (config ? config.logger.warn(msg) : console.warn(msg)),
        });
      }

      if (parsed.target === "render") {
        return loadHullRenderJs({
          hullBin: hullBin || resolveHullBin(root, options.hullBin),
          root,
          entryFile: parsed.filePath,
          check: options.check ?? false,
          wgslRenderPath: compiled.wgslRenderPath,
          minify: shouldMinifyWgsl,
          warn: (msg) => (config ? config.logger.warn(msg) : console.warn(msg)),
        });
      }

      const jsSrc = readFileSync(compiled.jsPath, "utf8");

      if (parsed.target === "wasm") {
        const isInMemory =
          loadOpts?.ssr === true || config?.mode === "test" || Boolean(process.env.VITEST);
        if (isInMemory) {
          const rewritten = jsSrc.replace(
            "export async function createProgramStreaming(",
            "async function _hullCreateProgramStreaming(",
          );
          return `${rewritten}
export const wasmUrl = "";
export async function createProgramStreaming(_url = wasmUrl, opts = {}) {
  return createProgramFromBytes(WASM_BYTES, opts?.memory);
}
`;
        }
        const stem = basename(parsed.filePath, extname(parsed.filePath));
        let wasmUrlExpr = '""';
        let stripInlineBase64 = false;
        let bridgeJs = jsSrc;

        if (compiled.wasmPath) {
          const wasmBytes = readFileSync(compiled.wasmPath);
          if (config?.command === "build") {
            const refId = this.emitFile({
              type: "asset",
              name: `${stem}.wasm`,
              source: wasmBytes,
            });
            wasmUrlExpr = `import.meta.ROLLUP_FILE_URL_${refId}`;
            if (canPruneBuild) {
              const meta = parseProgramBridgeMeta(jsSrc);
              let tuneTag: string | null = null;
              let tuneToken: string | null = null;
              let tuneJson: string | null = null;
              if (shakeCfg.keep === undefined) {
                const candidateTag = meta.buildHash ?? refId;
                const rewrittenTune = rewriteTuneSpacesForBuild(jsSrc, candidateTag);
                if (rewrittenTune) {
                  bridgeJs = rewrittenTune.js;
                  tuneTag = candidateTag;
                  tuneToken = rewrittenTune.token;
                  tuneJson = rewrittenTune.json;
                }
              }
              state.trackedBuildWasm.set(id, {
                entryFile: parsed.filePath,
                stem,
                refId,
                buildHash: meta.buildHash,
                simdB64: meta.simdB64,
                knownExports: meta.knownExports,
                explicitKeepApplied: shakeCfg.keep !== undefined,
                tuneTag,
                tuneToken,
                tuneJson,
              });
            }
          } else {
            const key = `${compiled.cacheKey}/${stem}.wasm`;
            // Every edit makes a new key. Keep only the module's current bytes.
            const staleKey = devWasmKeyByModule.get(id);
            if (staleKey !== undefined) devWasmBlobs.delete(staleKey);
            devWasmKeyByModule.set(id, key);
            devWasmBlobs.set(key, wasmBytes);
            wasmUrlExpr = JSON.stringify(`/@hull-wasm/${key}`);
          }
          stripInlineBase64 = true;
        }

        return rewriteHullWasmJs(bridgeJs, wasmUrlExpr, stripInlineBase64);
      }

      if (parsed.target === "canvas") {
        const rawWgsl = compiled.wgslPath ? readFileSync(compiled.wgslPath, "utf8") : "";
        const wgslSrc = shouldMinifyWgsl ? minifyWgsl(rawWgsl) : rawWgsl;
        const rewritten = jsSrc.replace(
          "export async function mountHullGpu(",
          "async function _hullMountHullGpu(",
        );
        return `${rewritten}
export const wgsl = ${JSON.stringify(wgslSrc)};
export function mountHullGpu(c, o = {}) {
  return _hullMountHullGpu(c, { wgsl, ...o });
}
`;
      }

      return jsSrc;
    },

    moduleParsed(info) {
      if (config?.command !== "build" || !shakeCfg.enabled || config.build.lib) return;
      if (info.id.startsWith(VIRTUAL_PREFIX) || info.id.startsWith(WGSL_VIRTUAL_PREFIX)) return;
      const state = getBuildState(this);
      if (info.isEntry && Array.isArray(info.exports)) {
        for (const exp of info.exports) {
          if (HULL_PUBLIC_ENTRY_EXPORTS.has(exp)) {
            state.usage.hasDynamicActions = true;
            state.usage.usesSimd = true;
          }
        }
      }
      if (!info.code) return;
      try {
        const ast = this.parse(info.code);
        analyzeModuleAst(ast, state.usage, { isEntry: info.isEntry });
      } catch {
        state.usage.hasDynamicActions = true;
        state.usage.usesSimd = true;
      }
    },

    buildEnd() {
      if (config?.command !== "build" || !shakeCfg.enabled || config.build.lib) return;
      const state = getBuildState(this);
      if (state.trackedBuildWasm.size === 0) return;

      // Record matched keep names/keys from worker builds for parent validation;
      // only the main (non-worker) build validates unmatched keep entries across all builds.
      if (shakeCfg.keep !== undefined) {
        if (config.isWorker) {
          const workerRec = getWorkerMatchedKeep(config.root);
          for (const n of state.matchedKeepNames) workerRec.names.add(n);
          for (const k of state.matchedKeepKeys) workerRec.keys.add(k);
        } else {
          const workerRec = workerKeepByRoot.get(config.root);
          if (isKeepList(shakeCfg.keep)) {
            for (const name of shakeCfg.keep) {
              if (!state.matchedKeepNames.has(name) && !workerRec?.names.has(name)) {
                throw new Error(
                  `[hull-vite] \`shakeWasm.keep\` export "${name}" was not found in any .hull?wasm module in this build.`,
                );
              }
            }
          } else {
            for (const key of Object.keys(shakeCfg.keep)) {
              if (!state.matchedKeepKeys.has(key) && !workerRec?.keys.has(key)) {
                throw new Error(
                  `[hull-vite] \`shakeWasm.keep\` key "${key}" did not match any .hull?wasm module in this build.`,
                );
              }
            }
          }
          workerKeepByRoot.delete(config.root);
        }
      }

      const root = config.root;
      const bin = hullBin || resolveHullBin(root, options.hullBin);
      const shouldStripSimd =
        shakeCfg.stripSimd === true || (shakeCfg.stripSimd !== false && !state.usage.usesSimd);

      for (const entry of state.trackedBuildWasm.values()) {
        let newRefId: string | null = null;
        let newBuildHash: string | null = null;
        let newTuneToken: string | null = null;
        if (
          !entry.explicitKeepApplied &&
          !state.usage.hasDynamicActions &&
          entry.knownExports.length > 0
        ) {
          const kept = entry.knownExports.filter((name) => state.usage.referencedNames.has(name));
          if (kept.length > 0 && kept.length < entry.knownExports.length) {
            const shaken = compileHullFile({
              hullBin: bin,
              root,
              entryFile: entry.entryFile,
              target: "wasm",
              check: options.check ?? false,
              wasmOptions: {
                keepExports: kept,
                ...(shouldStripSimd ? { noSimd: true } : {}),
                ...(shakeCfg.stripColumns ? { stripColumns: true } : {}),
              },
            });
            if (shaken.wasmPath) {
              newRefId = this.emitFile({
                type: "asset",
                name: `${entry.stem}.wasm`,
                source: readFileSync(shaken.wasmPath),
              });
            }
            const shakenJs = readFileSync(shaken.jsPath, "utf8");
            if (entry.buildHash) {
              const newMeta = parseProgramBridgeMeta(shakenJs);
              if (newMeta.buildHash && newMeta.buildHash !== entry.buildHash) {
                newBuildHash = newMeta.buildHash;
              }
            }
            if (entry.tuneToken !== null && entry.tuneTag !== null) {
              const shakenTune = extractTuneSpacesJson(shakenJs);
              if (shakenTune !== null && shakenTune.json !== entry.tuneJson) {
                newTuneToken = encodeTunePayload(entry.tuneTag, shakenTune.json);
              }
            }
          }
        }

        const stripSimdB64 = shouldStripSimd && entry.simdB64.length > 0 ? entry.simdB64 : "";
        if (
          newRefId !== null ||
          newBuildHash !== null ||
          newTuneToken !== null ||
          stripSimdB64.length > 0
        ) {
          state.rewrites.push({
            oldRefId: newRefId !== null ? entry.refId : null,
            newRefId,
            oldBuildHash: newBuildHash !== null ? entry.buildHash : null,
            newBuildHash,
            oldTuneToken: newTuneToken !== null ? entry.tuneToken : null,
            newTuneToken,
            stripSimdB64,
          });
        }
      }
    },

    renderChunk(code) {
      if (config?.command !== "build" || !shakeCfg.enabled || config.build.lib) return null;
      const state = getBuildState(this);
      if (state.rewrites.length === 0) return null;

      let next = code;
      for (const rw of state.rewrites) {
        if (rw.oldRefId !== null && rw.newRefId !== null) {
          const oldFile = this.getFileName(rw.oldRefId);
          const newFile = this.getFileName(rw.newRefId);
          if (oldFile !== newFile) {
            state.supersededAssets.add(oldFile);
            next = replaceAssetSegment(next, oldFile, newFile);
            const oldBase = basename(oldFile);
            const newBase = basename(newFile);
            if (oldBase !== newBase) next = replaceAssetSegment(next, oldBase, newBase);
          }
        }
        if (rw.oldBuildHash !== null && rw.newBuildHash !== null) {
          next = replaceQuotedLiteral(next, rw.oldBuildHash, rw.newBuildHash);
        }
        if (rw.oldTuneToken !== null && rw.newTuneToken !== null) {
          next = replaceQuotedLiteral(next, rw.oldTuneToken, rw.newTuneToken);
        }
        if (rw.stripSimdB64.length > 0) {
          next = replaceQuotedLiteral(next, rw.stripSimdB64, "");
        }
      }
      return next === code ? null : { code: next, map: null };
    },

    generateBundle(_outputOptions, bundle) {
      if (config?.command !== "build" || !shakeCfg.enabled || config.build.lib) return;
      const state = getBuildState(this);
      if (state.supersededAssets.size === 0) return;

      for (const oldFile of state.supersededAssets) {
        const oldBase = basename(oldFile);
        let stillReferenced = false;
        for (const item of Object.values(bundle)) {
          if (item.type === "chunk" && (item.code.includes(oldFile) || item.code.includes(oldBase))) {
            stillReferenced = true;
            break;
          }
        }
        if (!stillReferenced) {
          delete bundle[oldFile];
        }
      }
    },

    handleHotUpdate(ctx) {
      if (!ctx.file.endsWith(".hull") && !ctx.file.endsWith(".wgsl")) return;
      const abs = resolve(ctx.file);
      const affected = depToVirtualIds.get(abs);
      if (!affected || affected.size === 0) return;

      if (config && options.dts !== false) {
        generateHullTypes({
          root: config.root,
          outFile: options.dts ?? ".hull-types/hull-modules.d.ts",
          hullBin: hullBin || resolveHullBin(config.root, options.hullBin),
          check: options.check ?? false,
          checkWgsl: options.checkWgsl ?? true,
        });
      }

      const mods = [];
      for (const vid of affected) {
        const mod = ctx.server.moduleGraph.getModuleById(vid);
        if (mod) {
          ctx.server.moduleGraph.invalidateModule(mod);
          mods.push(mod);
        }
      }
      return mods;
    },
  };
}
