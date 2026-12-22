import { existsSync, readFileSync } from "node:fs";
import { basename, dirname, extname, resolve } from "node:path";
import type { Plugin, ResolvedConfig } from "vite";
import { compileHullFile, gpuTablesJs, parseHullImportId, resolveHullBin } from "./compiler";
import { generateHullTypes } from "./dts";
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
  return buildWgslModuleJs(processed, { minify: opts.minify === true }) + gpuTablesJs(processed.code);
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
  return buildWgslModuleJs(processed, { minify: opts.minify === true }) + gpuTablesJs(processed.code);
}

export function hull(options: HullPluginOptions = {}): Plugin {
  let config: ResolvedConfig | null = null;
  let hullBin = "";
  const devWasmBlobs = new Map<string, Buffer>();
  const devWasmKeyByModule = new Map<string, string>();
  const depToVirtualIds = new Map<string, Set<string>>();

  return {
    name: "@hull-lang/vite",
    enforce: "pre",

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

    resolveId(source, importer) {
      if (source.startsWith(VIRTUAL_PREFIX) || source.startsWith(WGSL_VIRTUAL_PREFIX)) {
        return source;
      }
      const parsed = parseHullImportId(source);
      if (parsed) {
        const root = config?.root ?? process.cwd();
        const absPath =
          parsed.filePath.startsWith("/") && !existsSync(parsed.filePath)
            ? resolve(root, parsed.filePath.slice(1))
            : resolve(importer ? dirname(importer) : root, parsed.filePath);
        return `${VIRTUAL_PREFIX}${absPath}?${parsed.target}`;
      }
      if (options.checkWgsl !== false) {
        const wgslParsed = parseWgslImportId(source);
        if (wgslParsed) {
          const root = config?.root ?? process.cwd();
          const absPath =
            wgslParsed.filePath.startsWith("/") && !existsSync(wgslParsed.filePath)
              ? resolve(root, wgslParsed.filePath.slice(1))
              : resolve(importer ? dirname(importer) : root, wgslParsed.filePath);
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
        const processed = processWgslFile({
          hullBin: hullBin || resolveHullBin(root, options.hullBin),
          root,
          wgslFile: wgslParsed.filePath,
          checkHull: options.check ?? false,
          warn: (msg) => (config ? config.logger.warn(msg) : console.warn(msg)),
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
        return wgslParsed.isRaw
          ? `export default ${JSON.stringify(shouldMinifyWgsl ? minifyWgsl(processed.code) : processed.code)};\n`
          : buildWgslModuleJs(processed, { minify: shouldMinifyWgsl }) + gpuTablesJs(processed.code);
      }

      if (!id.startsWith(VIRTUAL_PREFIX)) return null;
      const rawId = id.slice(VIRTUAL_PREFIX.length);
      const parsed = parseHullImportId(rawId);
      if (!parsed) return null;

      const root = config?.root ?? process.cwd();
      const compiled = compileHullFile({
        hullBin: hullBin || resolveHullBin(root, options.hullBin),
        root,
        entryFile: parsed.filePath,
        target: parsed.target,
        check: options.check ?? false,
      });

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

        if (compiled.wasmPath) {
          const wasmBytes = readFileSync(compiled.wasmPath);
          if (config?.command === "build") {
            const refId = this.emitFile({
              type: "asset",
              name: `${stem}.wasm`,
              source: wasmBytes,
            });
            wasmUrlExpr = `import.meta.ROLLUP_FILE_URL_${refId}`;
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

        return rewriteHullWasmJs(jsSrc, wasmUrlExpr, stripInlineBase64);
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
