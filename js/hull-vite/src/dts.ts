import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import {
  compileHullFile,
  gpuTablesDts,
  parseHullImportId,
  resolveHullBin,
  type HullQueryTarget,
} from "./compiler";
import { buildWgslModuleDtsBody, processWgslFile } from "./wgsl";

const IMPORT_SPEC_RE =
  /(?:from\s+|import\s*\(\s*)["']([^"']+\.hull\?(?:wasm|gpu|sim|structs|compute)[^"']*)["']/g;
const WGSL_SPEC_RE =
  /(?:from\s+|import\s*\(\s*)["']([^"']+\.wgsl)["']/g;

interface DiscoveredHullImport {
  readonly specifier: string;
  readonly pattern: string;
  readonly absEntry: string;
  readonly target: HullQueryTarget;
}

interface DiscoveredWgslImport {
  readonly specifier: string;
  readonly pattern: string;
  readonly absEntry: string;
}

function walkSourceFiles(dir: string, out: string[]): void {
  if (!existsSync(dir)) return;
  for (const name of readdirSync(dir)) {
    if (name === "node_modules" || name === "dist" || name.startsWith(".")) continue;
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      walkSourceFiles(full, out);
    } else if (name.endsWith(".ts") || name.endsWith(".tsx") || name.endsWith(".mts")) {
      out.push(full);
    }
  }
}

function toAmbientPattern(specifier: string): string {
  // TypeScript ambient `declare module` does not match relative `./` or `../` prefixes;
  // stripping leading relative segments and prefixing `*` gives concise pattern matches.
  const stripped = specifier.replace(/^(?:\.\.?\/)+/, "");
  return `*${stripped}`;
}

function discoverAllImports(
  root: string,
  srcDir = "src",
  includeWgsl = true,
): {
  readonly hull: readonly DiscoveredHullImport[];
  readonly wgsl: readonly DiscoveredWgslImport[];
} {
  const files: string[] = [];
  walkSourceFiles(resolve(root, srcDir), files);

  const seenHull = new Map<string, DiscoveredHullImport>();
  const seenWgsl = new Map<string, DiscoveredWgslImport>();
  for (const file of files) {
    const text = readFileSync(file, "utf8");
    const fileDir = dirname(file);
    let m: RegExpExecArray | null;

    if (text.includes(".hull?")) {
      IMPORT_SPEC_RE.lastIndex = 0;
      while ((m = IMPORT_SPEC_RE.exec(text)) !== null) {
        const specifier = m[1];
        if (!specifier) continue;
        const parsed = parseHullImportId(specifier);
        if (!parsed) continue;
        const absEntry = resolve(fileDir, parsed.filePath);
        if (!existsSync(absEntry)) continue;
        const pattern = toAmbientPattern(specifier);
        const existing = seenHull.get(pattern);
        if (existing) {
          if (existing.absEntry !== absEntry || existing.target !== parsed.target) {
            throw new Error(
              `Ambient module pattern collision for ${JSON.stringify(pattern)}: ` +
                `both ${existing.absEntry} and ${absEntry} map to the same TypeScript declaration. ` +
                `Use distinct directory-qualified relative paths or filenames.`,
            );
          }
          continue;
        }
        seenHull.set(pattern, { specifier, pattern, absEntry, target: parsed.target });
      }
    }

    if (includeWgsl && text.includes(".wgsl")) {
      WGSL_SPEC_RE.lastIndex = 0;
      while ((m = WGSL_SPEC_RE.exec(text)) !== null) {
        const specifier = m[1];
        if (!specifier) continue;
        const absEntry = resolve(fileDir, specifier);
        if (!existsSync(absEntry)) continue;
        const pattern = toAmbientPattern(specifier);
        const existing = seenWgsl.get(pattern);
        if (existing) {
          if (existing.absEntry !== absEntry) {
            throw new Error(
              `Ambient module pattern collision for ${JSON.stringify(pattern)}: ` +
                `both ${existing.absEntry} and ${absEntry} map to the same TypeScript declaration. ` +
                `Use distinct directory-qualified relative paths or filenames.`,
            );
          }
          continue;
        }
        seenWgsl.set(pattern, { specifier, pattern, absEntry });
      }
    }
  }

  return {
    hull: Array.from(seenHull.values()).sort((a, b) => a.pattern.localeCompare(b.pattern)),
    wgsl: Array.from(seenWgsl.values()).sort((a, b) => a.pattern.localeCompare(b.pattern)),
  };
}

export function discoverHullImports(root: string, srcDir = "src"): readonly DiscoveredHullImport[] {
  return discoverAllImports(root, srcDir, false).hull;
}

export function discoverWgslImports(root: string, srcDir = "src"): readonly DiscoveredWgslImport[] {
  return discoverAllImports(root, srcDir, true).wgsl;
}

function wrapAmbientModule(pattern: string, body: string): string {
  const indented = body
    .trim()
    .split("\n")
    .map((line) => (line.length > 0 ? `  ${line}` : ""))
    .join("\n");
  return `declare module ${JSON.stringify(pattern)} {\n${indented}\n}`;
}

function formatHullModule(pattern: string, target: HullQueryTarget, rawDts: string): string {
  if (target === "structs") {
    return wrapAmbientModule(pattern, "const wgslStructs: string;\nexport default wgslStructs;");
  }
  let body = rawDts.trim();
  if (target === "wasm") {
    body = body
      .replace(
        "export declare const WASM_MODULE: WebAssembly.Module;",
        "export declare const WASM_MODULE: WebAssembly.Module | null;",
      )
      .replace(
        /(\bcreateProgramStreaming\(\s*)wasmUrl:\s*string\s*\|\s*URL/,
        "$1wasmUrl?: string | URL",
      );
    body += "\n\nexport const wasmUrl: string;";
  } else if (target === "gpu") {
    body += "\n\nexport const wgsl: string;";
  }
  return wrapAmbientModule(pattern, body);
}

export interface GenerateTypesOptions {
  readonly root: string;
  readonly srcDir?: string;
  readonly outFile?: string;
  readonly hullBin?: string;
  readonly check?: boolean;
  readonly checkWgsl?: boolean;
}

export function generateHullTypes(opts: GenerateTypesOptions): {
  readonly outFile: string;
  readonly count: number;
} {
  const root = resolve(opts.root);
  const hullBin = resolveHullBin(root, opts.hullBin);
  const includeWgsl = opts.checkWgsl ?? true;
  const { hull: imports, wgsl: wgslImports } = discoverAllImports(
    root,
    opts.srcDir ?? "src",
    includeWgsl,
  );
  const outFile = resolve(root, opts.outFile ?? ".hull-types/hull-modules.d.ts");
  mkdirSync(dirname(outFile), { recursive: true });

  const blocks: string[] = [
    "// Generated by @hull-lang/vite (strict zero-any TypeScript module declarations).",
    "// Re-generated automatically by `vite dev`, `vite build`, and `hull-vite types`.",
  ];

  for (const item of imports) {
    const compiled = compileHullFile({
      hullBin,
      root,
      entryFile: item.absEntry,
      target: item.target,
      check: opts.check ?? false,
    });
    if (item.target === "compute") {
      if (!compiled.wgslComputePath) {
        throw new Error(
          `${item.absEntry}: ?compute import requires at least one \`@compute fn\` declaration`,
        );
      }
      const processed = processWgslFile({
        hullBin,
        root,
        wgslFile: compiled.wgslComputePath,
        checkHull: opts.check ?? false,
      });
      blocks.push(wrapAmbientModule(item.pattern, buildWgslModuleDtsBody(processed) + gpuTablesDts(processed.code)));
      continue;
    }
    const rawDts = compiled.dtsPath
      ? readFileSync(compiled.dtsPath, "utf8")
      : "export const moduleReady: boolean;";
    blocks.push(formatHullModule(item.pattern, item.target, rawDts));
  }

  for (const item of wgslImports) {
    const processed = processWgslFile({
      hullBin,
      root,
      wgslFile: item.absEntry,
      checkHull: opts.check ?? false,
    });
    blocks.push(wrapAmbientModule(item.pattern, buildWgslModuleDtsBody(processed) + gpuTablesDts(processed.code)));
  }

  const nextContent = `${blocks.join("\n\n")}\n`;
  if (!existsSync(outFile) || readFileSync(outFile, "utf8") !== nextContent) {
    writeFileSync(outFile, nextContent, "utf8");
  }

  return { outFile, count: imports.length + wgslImports.length };
}
