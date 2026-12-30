import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { compileHullFile, resolveHullSpecPath } from "./compiler";
import {
  isRecord,
  parseWgslCheckJson,
  type WgslBindingMeta,
  type WgslDiagnostic,
  type WgslEntryPointBindingMeta,
  type WgslEntryPointMeta,
  type WgslFragCostMeta,
  type WgslStructMeta,
} from "./wgsl_parse";
import type { WgslTuneSpaceMeta } from "./wgsl_tune";

export { buildWgslModuleDtsBody, buildWgslModuleJs, minifyWgsl } from "./wgsl_emit";
export {
  parseWgslCheckJson,
  type ParsedWgslCheckOutput,
  type WgslBindingMeta,
  type WgslDiagnostic,
  type WgslEntryPointBindingMeta,
  type WgslEntryPointMeta,
  type WgslFragCostMeta,
  type WgslStructMeta,
} from "./wgsl_parse";
export type { WgslTuneSpaceMeta } from "./wgsl_tune";

export interface ProcessedWgsl {
  readonly code: string;
  readonly entryPoints: readonly WgslEntryPointMeta[];
  readonly bindings: readonly WgslBindingMeta[];
  readonly entryPointBindings: readonly WgslEntryPointBindingMeta[];
  readonly structs: readonly WgslStructMeta[];
  readonly fragCosts?: readonly WgslFragCostMeta[];
  readonly tuneSpaces?: readonly WgslTuneSpaceMeta[];
  readonly warnings?: readonly WgslDiagnostic[];
  readonly hullDeps: readonly string[];
}

const HULL_STRUCTS_LINE_RE = /^([ \t]*)\/\/\s*@hull-structs\s+["']([^"']+)["'][ \t]*$/;
const ENABLE_LINE_RE = /^[ \t]*enable[ \t]+([A-Za-z0-9_,\s]+);[ \t]*(?:\/\/.*)?$/;

function advanceBlockCommentDepth(line: string, initialDepth: number): number {
  let depth = initialDepth;
  let i = 0;
  while (i < line.length) {
    if (depth > 0) {
      if (line[i] === "/" && line[i + 1] === "*") {
        depth += 1;
        i += 2;
      } else if (line[i] === "*" && line[i + 1] === "/") {
        depth -= 1;
        i += 2;
      } else {
        i += 1;
      }
    } else {
      if (line[i] === "/" && line[i + 1] === "/") {
        break;
      }
      if (line[i] === "/" && line[i + 1] === "*") {
        depth = 1;
        i += 2;
      } else {
        i += 1;
      }
    }
  }
  return depth;
}

function skipNestedBlockComment(src: string, start: number): number {
  let i = start + 2;
  let depth = 1;
  while (i < src.length && depth > 0) {
    if (src[i] === "/" && src[i + 1] === "*") {
      depth += 1;
      i += 2;
    } else if (src[i] === "*" && src[i + 1] === "/") {
      depth -= 1;
      i += 2;
    } else {
      i += 1;
    }
  }
  return i;
}

function collectTopLevelEnables(src: string): Set<string> {
  const existing = new Set<string>();
  let i = 0;
  let braceDepth = 0;
  while (i < src.length) {
    if (src[i] === "/" && src[i + 1] === "/") {
      while (i < src.length && src[i] !== "\n") i += 1;
      continue;
    }
    if (src[i] === "/" && src[i + 1] === "*") {
      i = skipNestedBlockComment(src, i);
      continue;
    }
    const ch = src[i] ?? "";
    if (ch === "{") {
      braceDepth += 1;
      i += 1;
      continue;
    }
    if (ch === "}") {
      braceDepth = Math.max(0, braceDepth - 1);
      i += 1;
      continue;
    }
    if (braceDepth === 0 && /[A-Za-z_]/.test(ch)) {
      const start = i;
      while (i < src.length && /[A-Za-z0-9_]/.test(src[i] ?? "")) i += 1;
      if (src.slice(start, i) === "enable") {
        while (i < src.length) {
          while (i < src.length && /\s/.test(src[i] ?? "")) i += 1;
          if (i >= src.length || src[i] === ";") {
            if (i < src.length) i += 1;
            break;
          }
          if (src[i] === ",") {
            i += 1;
            continue;
          }
          if (src[i] === "/" && src[i + 1] === "/") {
            while (i < src.length && src[i] !== "\n") i += 1;
            continue;
          }
          if (src[i] === "/" && src[i + 1] === "*") {
            i = skipNestedBlockComment(src, i);
            continue;
          }
          if (/[A-Za-z_]/.test(src[i] ?? "")) {
            const es = i;
            while (i < src.length && /[A-Za-z0-9_]/.test(src[i] ?? "")) i += 1;
            existing.add(src.slice(es, i));
            continue;
          }
          break;
        }
      }
      continue;
    }
    i += 1;
  }
  return existing;
}

function stripAndHoistEnables(structsText: string, existing: Set<string>, hoisted: string[]): string {
  const outLines: string[] = [];
  let skipBlankAfterEnable = false;
  for (const rawLine of structsText.split("\n")) {
    const clean = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    const match = ENABLE_LINE_RE.exec(clean);
    if (match?.[1]) {
      for (const part of match[1].split(",")) {
        const ext = part.trim();
        if (ext.length > 0 && !existing.has(ext)) {
          existing.add(ext);
          hoisted.push(ext);
        }
      }
      skipBlankAfterEnable = true;
      continue;
    }
    if (skipBlankAfterEnable && clean.trim().length === 0) {
      skipBlankAfterEnable = false;
      continue;
    }
    skipBlankAfterEnable = false;
    outLines.push(rawLine);
  }
  return outLines.join("\n").trimEnd();
}

export function processWgslFile(opts: {
  readonly hullBin: string;
  readonly root: string;
  readonly wgslFile: string;
  readonly checkHull?: boolean;
  readonly cacheRoot?: string;
  readonly warn?: (msg: string) => void;
}): ProcessedWgsl {
  const absWgsl = resolve(opts.wgslFile);
  const wgslDir = dirname(absWgsl);
  const rawSrc = readFileSync(absWgsl, "utf8");
  const hullDeps: string[] = [];
  const existingEnables = collectTopLevelEnables(rawSrc);
  const hoistedEnables: string[] = [];

  const rawLines = rawSrc.split("\n");
  const outLines: string[] = [];
  let blockDepth = 0;
  for (const rawLine of rawLines) {
    const clean = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    const match = blockDepth === 0 ? HULL_STRUCTS_LINE_RE.exec(clean) : null;
    const relHull = match?.[2];
    if (relHull !== undefined) {
      const { absPath: absHull, configPath } = resolveHullSpecPath(relHull, wgslDir, opts.root);
      if (!existsSync(absHull)) {
        throw new Error(`${absWgsl}: @hull-structs target not found: ${relHull} (${absHull})`);
      }
      if (configPath !== null) hullDeps.push(configPath);
      const compiled = compileHullFile({
        hullBin: opts.hullBin,
        root: opts.root,
        entryFile: absHull,
        target: "wasm",
        check: opts.checkHull ?? false,
        ...(opts.cacheRoot !== undefined ? { cacheRoot: opts.cacheRoot } : {}),
      });
      for (const d of compiled.deps) hullDeps.push(d);
      if (opts.warn) {
        for (const w of compiled.warnings) opts.warn(w);
      }
      if (!compiled.wgslStructsPath || !existsSync(compiled.wgslStructsPath)) {
        throw new Error(`${absWgsl}: ${relHull} did not emit structs.wgsl`);
      }
      const rawStructs = readFileSync(compiled.wgslStructsPath, "utf8").trimEnd();
      const structsText = stripAndHoistEnables(rawStructs, existingEnables, hoistedEnables);
      outLines.push(
        `// --- begin @hull-structs "${relHull}" ---\n${structsText}\n// --- end @hull-structs "${relHull}" ---`,
      );
      continue;
    }
    blockDepth = advanceBlockCommentDepth(clean, blockDepth);
    outLines.push(rawLine);
  }
  const body = outLines.join("\n");
  const combined =
    hoistedEnables.length > 0 ? `${hoistedEnables.map((e) => `enable ${e};`).join("\n")}\n${body}` : body;

  const cacheBase = opts.cacheRoot ?? join(opts.root, ".hull-cache");
  mkdirSync(cacheBase, { recursive: true });
  const binStamp = existsSync(opts.hullBin)
    ? (() => {
        const st = statSync(opts.hullBin);
        return `${st.mtimeMs}:${st.size}`;
      })()
    : "unknown";
  const hash = createHash("sha256")
    .update(binStamp)
    .update("\0")
    .update(absWgsl)
    .update("\0")
    .update(combined)
    .digest("hex")
    .slice(0, 16);
  const cacheJsonPath = join(cacheBase, `wgsl-v4-${hash}.json`);

  let parsed: unknown = null;
  let exitStatus: number | null = 0;
  let fromCache = false;
  if (existsSync(cacheJsonPath)) {
    try {
      const cached: unknown = JSON.parse(readFileSync(cacheJsonPath, "utf8"));
      if (
        isRecord(cached) &&
        cached.ok === true &&
        Array.isArray(cached.entry_point_bindings) &&
        Array.isArray(cached.tune_spaces)
      ) {
        parsed = cached;
        fromCache = true;
      }
    } catch {
      parsed = null;
    }
  }

  if (!fromCache) {
    const checkPath = combined === rawSrc ? absWgsl : join(cacheBase, `wgsl-v4-${hash}.wgsl`);
    if (checkPath !== absWgsl && !existsSync(checkPath)) {
      writeFileSync(checkPath, combined, "utf8");
    }

    const proc = spawnSync(opts.hullBin, ["check", "--wgsl", "--json", checkPath], {
      cwd: opts.root,
      encoding: "utf8",
    });
    exitStatus = proc.status;

    const outText = (proc.stdout ?? "").trim();
    if (outText.length > 0) {
      try {
        parsed = JSON.parse(outText);
      } catch {
        parsed = null;
      }
    }

    if (!isRecord(parsed)) {
      throw new Error(
        `hull check --wgsl failed on ${absWgsl}: ${(proc.stderr ?? outText) || `exit ${proc.status}`}`,
      );
    }

    if (parsed.ok === true && proc.status === 0) {
      writeFileSync(cacheJsonPath, outText, "utf8");
    }
  }

  const checked = parseWgslCheckJson(parsed, absWgsl, {
    exitStatus,
    ...(opts.warn !== undefined ? { warn: opts.warn } : {}),
  });

  return {
    code: combined,
    entryPoints: checked.entryPoints,
    bindings: checked.bindings,
    entryPointBindings: checked.entryPointBindings,
    structs: checked.structs,
    fragCosts: checked.fragCosts,
    tuneSpaces: checked.tuneSpaces,
    warnings: checked.warnings,
    hullDeps: Array.from(new Set(hullDeps)),
  };
}
