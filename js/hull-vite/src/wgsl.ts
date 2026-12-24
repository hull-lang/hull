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

const HULL_STRUCTS_RE = /^([ \t]*)\/\/\s*@hull-structs\s+["']([^"']+)["'][ \t]*$/gm;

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

  const combined = rawSrc.replace(HULL_STRUCTS_RE, (_full, _indent: string, relHull: string) => {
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
    const structsText = readFileSync(compiled.wgslStructsPath, "utf8").trimEnd();
    return `// --- begin @hull-structs "${relHull}" ---\n${structsText}\n// --- end @hull-structs "${relHull}" ---`;
  });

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
