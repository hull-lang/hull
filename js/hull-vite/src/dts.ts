import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import {
  compileHullFile,
  gpuTablesDts,
  parseHullImportId,
  resolveBarePackageFile,
  resolveHullBin,
  type HullQueryTarget,
} from "./compiler";
import { buildWgslModuleDtsBody, processWgslFile } from "./wgsl";

const IMPORT_SPEC_RE =
  /(?:from\s+|import\s*\(\s*)["']([^"']+\.hull\?(?:wasm|canvas|gpu|sim|structs|compute|render)[^"']*)["']/g;
const WGSL_SPEC_RE =
  /(?:from\s+|import\s*\(\s*)["']([^"']+\.wgsl)["']/g;
const DEFAULT_SCAN_DIRS = ["src", "games", "parts", "core"] as const;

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

function walkSourceFiles(dir: string, out: string[], seen: Set<string>): void {
  if (!existsSync(dir)) return;
  for (const name of readdirSync(dir)) {
    if (name === "node_modules" || name === "dist" || name.startsWith(".")) continue;
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      walkSourceFiles(full, out, seen);
    } else if (name.endsWith(".ts") || name.endsWith(".tsx") || name.endsWith(".mts")) {
      const abs = resolve(full);
      if (!seen.has(abs)) {
        seen.add(abs);
        out.push(abs);
      }
    }
  }
}

function toAmbientPattern(specifier: string): string {
  // Bare package specifiers (`@scope/pkg/foo.hull?wasm`) match exact TS module names;
  // relative `./` or `../` imports use `*` wildcard patterns because TS ambient modules
  // cannot start with `./` or `../`.
  if (!specifier.startsWith(".") && !specifier.startsWith("/")) {
    return specifier;
  }
  const stripped = specifier.replace(/^(?:\.\.?\/)+/, "");
  return `*${stripped}`;
}

function toPathQualifiedPattern(root: string, absEntry: string, target?: HullQueryTarget): string {
  const rel = relative(root, absEntry).split(sep).join("/");
  const cleanRel = rel.replace(/^(?:\.\.?\/)+/, "");
  return target !== undefined ? `*${cleanRel}?${target}` : `*${cleanRel}`;
}

function resolveScanDirs(srcDir?: string, srcDirs?: readonly string[]): readonly string[] {
  if (srcDirs !== undefined) return srcDirs;
  if (srcDir !== undefined) return [srcDir];
  return DEFAULT_SCAN_DIRS;
}

function discoverAllImports(
  root: string,
  scanDirs: readonly string[] = DEFAULT_SCAN_DIRS,
  includeWgsl = true,
): {
  readonly hull: readonly DiscoveredHullImport[];
  readonly wgsl: readonly DiscoveredWgslImport[];
} {
  const absRoot = resolve(root);
  const files: string[] = [];
  const seenFiles = new Set<string>();
  for (const dir of scanDirs) {
    walkSourceFiles(resolve(absRoot, dir), files, seenFiles);
  }

  interface RawHullHit {
    readonly specifier: string;
    readonly rawPattern: string;
    readonly absEntry: string;
    readonly target: HullQueryTarget;
  }

  interface RawWgslHit {
    readonly specifier: string;
    readonly rawPattern: string;
    readonly absEntry: string;
  }

  const rawHullHits: RawHullHit[] = [];
  const rawWgslHits: RawWgslHit[] = [];
  const hullTargetsByRawPattern = new Map<string, Set<string>>();
  const wgslTargetsByRawPattern = new Map<string, Set<string>>();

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
        const absEntry =
          parsed.filePath.startsWith(".") || parsed.filePath.startsWith("/")
            ? resolve(fileDir, parsed.filePath)
            : (resolveBarePackageFile(parsed.filePath, fileDir) ?? resolve(fileDir, parsed.filePath));
        if (!existsSync(absEntry)) continue;
        const rawPattern = toAmbientPattern(specifier);
        const key = `${absEntry}\0${parsed.target}`;
        let targets = hullTargetsByRawPattern.get(rawPattern);
        if (!targets) {
          targets = new Set<string>();
          hullTargetsByRawPattern.set(rawPattern, targets);
        }
        targets.add(key);
        rawHullHits.push({ specifier, rawPattern, absEntry, target: parsed.target });
      }
    }

    if (includeWgsl && text.includes(".wgsl")) {
      WGSL_SPEC_RE.lastIndex = 0;
      while ((m = WGSL_SPEC_RE.exec(text)) !== null) {
        const specifier = m[1];
        if (!specifier) continue;
        const absEntry =
          specifier.startsWith(".") || specifier.startsWith("/")
            ? resolve(fileDir, specifier)
            : (resolveBarePackageFile(specifier, fileDir) ?? resolve(fileDir, specifier));
        if (!existsSync(absEntry)) continue;
        const rawPattern = toAmbientPattern(specifier);
        let targets = wgslTargetsByRawPattern.get(rawPattern);
        if (!targets) {
          targets = new Set<string>();
          wgslTargetsByRawPattern.set(rawPattern, targets);
        }
        targets.add(absEntry);
        rawWgslHits.push({ specifier, rawPattern, absEntry });
      }
    }
  }

  const seenHull = new Map<string, DiscoveredHullImport>();
  for (const hit of rawHullHits) {
    const collides = (hullTargetsByRawPattern.get(hit.rawPattern)?.size ?? 0) > 1;
    const pattern = collides
      ? toPathQualifiedPattern(absRoot, hit.absEntry, hit.target)
      : hit.rawPattern;
    const existing = seenHull.get(pattern);
    if (existing) {
      if (existing.absEntry !== hit.absEntry || existing.target !== hit.target) {
        throw new Error(
          `Ambient module pattern collision for ${JSON.stringify(pattern)}: ` +
            `both ${existing.absEntry} and ${hit.absEntry} map to the same TypeScript declaration. ` +
            `Use distinct directory-qualified relative paths or filenames.`,
        );
      }
      continue;
    }
    seenHull.set(pattern, {
      specifier: hit.specifier,
      pattern,
      absEntry: hit.absEntry,
      target: hit.target,
    });
  }

  const seenWgsl = new Map<string, DiscoveredWgslImport>();
  for (const hit of rawWgslHits) {
    const collides = (wgslTargetsByRawPattern.get(hit.rawPattern)?.size ?? 0) > 1;
    const pattern = collides ? toPathQualifiedPattern(absRoot, hit.absEntry) : hit.rawPattern;
    const existing = seenWgsl.get(pattern);
    if (existing) {
      if (existing.absEntry !== hit.absEntry) {
        throw new Error(
          `Ambient module pattern collision for ${JSON.stringify(pattern)}: ` +
            `both ${existing.absEntry} and ${hit.absEntry} map to the same TypeScript declaration. ` +
            `Use distinct directory-qualified relative paths or filenames.`,
        );
      }
      continue;
    }
    seenWgsl.set(pattern, {
      specifier: hit.specifier,
      pattern,
      absEntry: hit.absEntry,
    });
  }

  return {
    hull: Array.from(seenHull.values()).sort((a, b) => a.pattern.localeCompare(b.pattern)),
    wgsl: Array.from(seenWgsl.values()).sort((a, b) => a.pattern.localeCompare(b.pattern)),
  };
}

export function discoverHullImports(
  root: string,
  srcDir?: string,
): readonly DiscoveredHullImport[] {
  return discoverAllImports(root, resolveScanDirs(srcDir), false).hull;
}

export function discoverWgslImports(
  root: string,
  srcDir?: string,
): readonly DiscoveredWgslImport[] {
  return discoverAllImports(root, resolveScanDirs(srcDir), true).wgsl;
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
  } else if (target === "canvas") {
    body += "\n\nexport const wgsl: string;";
  }
  return wrapAmbientModule(pattern, body);
}

export interface GenerateTypesOptions {
  readonly root: string;
  readonly srcDir?: string;
  readonly srcDirs?: readonly string[];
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
    resolveScanDirs(opts.srcDir, opts.srcDirs),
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
    if (item.target === "render") {
      if (!compiled.wgslRenderPath) {
        throw new Error(
          `${item.absEntry}: ?render import requires at least one \`@vertex fn\` or \`@fragment fn\` declaration`,
        );
      }
      const processed = processWgslFile({
        hullBin,
        root,
        wgslFile: compiled.wgslRenderPath,
        checkHull: opts.check ?? false,
      });
      const hasRenderStage = processed.entryPoints.some(
        (ep) => ep.stage === "vertex" || ep.stage === "fragment",
      );
      if (!hasRenderStage) {
        throw new Error(
          `${item.absEntry}: ?render import requires at least one \`@vertex\` or \`@fragment\` entry point in render.wgsl`,
        );
      }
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
