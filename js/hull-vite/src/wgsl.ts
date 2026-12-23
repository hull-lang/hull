import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { compileHullFile, resolveHullSpecPath } from "./compiler";

export interface WgslEntryPointMeta {
  readonly name: string;
  readonly stage: string;
}

export interface WgslBindingMeta {
  readonly name: string;
  readonly group: number;
  readonly binding: number;
  readonly kind: string;
}

export interface WgslEntryPointBindingMeta {
  readonly entryPoint: string;
  readonly name: string;
  readonly group: number;
  readonly binding: number;
  readonly kind: string;
}

export interface WgslStructMeta {
  readonly name: string;
  readonly size: number;
  readonly align: number;
}

export interface WgslDiagnostic {
  readonly code: string;
  readonly severity: string;
  readonly line: number;
  readonly col: number;
  readonly message: string;
}

export interface WgslFragCostMeta {
  readonly name: string;
  readonly metrics: Readonly<Record<string, number>>;
}

export interface ProcessedWgsl {
  readonly code: string;
  readonly entryPoints: readonly WgslEntryPointMeta[];
  readonly bindings: readonly WgslBindingMeta[];
  readonly entryPointBindings: readonly WgslEntryPointBindingMeta[];
  readonly structs: readonly WgslStructMeta[];
  readonly fragCosts?: readonly WgslFragCostMeta[];
  readonly warnings?: readonly WgslDiagnostic[];
  readonly hullDeps: readonly string[];
}

const HULL_STRUCTS_RE = /^([ \t]*)\/\/\s*@hull-structs\s+["']([^"']+)["'][ \t]*$/gm;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null;
}

function parseEntryPoint(v: unknown): WgslEntryPointMeta | null {
  if (!isRecord(v)) return null;
  if (typeof v.name !== "string" || typeof v.stage !== "string") return null;
  return { name: v.name, stage: v.stage };
}

function parseBinding(v: unknown): WgslBindingMeta | null {
  if (!isRecord(v)) return null;
  if (
    typeof v.name !== "string" ||
    typeof v.group !== "number" ||
    typeof v.binding !== "number" ||
    typeof v.kind !== "string"
  ) {
    return null;
  }
  return { name: v.name, group: v.group, binding: v.binding, kind: v.kind };
}

function parseEntryPointBinding(v: unknown): WgslEntryPointBindingMeta | null {
  if (!isRecord(v)) return null;
  if (
    typeof v.entry_point !== "string" ||
    typeof v.name !== "string" ||
    typeof v.group !== "number" ||
    typeof v.binding !== "number" ||
    typeof v.kind !== "string"
  ) {
    return null;
  }
  return {
    entryPoint: v.entry_point,
    name: v.name,
    group: v.group,
    binding: v.binding,
    kind: v.kind,
  };
}

function parseStruct(v: unknown): WgslStructMeta | null {
  if (!isRecord(v)) return null;
  if (
    typeof v.name !== "string" ||
    typeof v.size !== "number" ||
    typeof v.align !== "number"
  ) {
    return null;
  }
  return { name: v.name, size: v.size, align: v.align };
}

function parseDiag(v: unknown): WgslDiagnostic | null {
  if (!isRecord(v)) return null;
  if (
    typeof v.code !== "string" ||
    typeof v.severity !== "string" ||
    typeof v.line !== "number" ||
    typeof v.col !== "number" ||
    typeof v.message !== "string"
  ) {
    return null;
  }
  return {
    code: v.code,
    severity: v.severity,
    line: v.line,
    col: v.col,
    message: v.message,
  };
}

function extractNumericMetrics(obj: Record<string, unknown>): Record<string, number> {
  const metrics: Record<string, number> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === "number" && Number.isFinite(v)) {
      metrics[k] = v;
    }
  }
  return metrics;
}

function parseFragCosts(raw: unknown): WgslFragCostMeta[] {
  const out: WgslFragCostMeta[] = [];
  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (!isRecord(item)) continue;
      const name =
        typeof item.name === "string"
          ? item.name
          : typeof item.entry_point === "string"
            ? item.entry_point
            : null;
      if (!name) continue;
      out.push({ name, metrics: extractNumericMetrics(item) });
    }
  } else if (isRecord(raw)) {
    for (const [name, val] of Object.entries(raw)) {
      if (!isRecord(val)) continue;
      out.push({ name, metrics: extractNumericMetrics(val) });
    }
  }
  return out;
}

export interface ParsedWgslCheckOutput {
  readonly entryPoints: readonly WgslEntryPointMeta[];
  readonly bindings: readonly WgslBindingMeta[];
  readonly entryPointBindings: readonly WgslEntryPointBindingMeta[];
  readonly structs: readonly WgslStructMeta[];
  readonly fragCosts: readonly WgslFragCostMeta[];
  readonly warnings: readonly WgslDiagnostic[];
}

export function parseWgslCheckJson(
  parsed: unknown,
  absWgsl: string,
  opts?: {
    readonly exitStatus?: number | null;
    readonly warn?: (msg: string) => void;
  },
): ParsedWgslCheckOutput {
  if (!isRecord(parsed)) {
    throw new Error(`hull check --wgsl returned invalid JSON for ${absWgsl}`);
  }

  const diags: WgslDiagnostic[] = [];
  if (Array.isArray(parsed.diagnostics)) {
    for (const item of parsed.diagnostics) {
      const d = parseDiag(item);
      if (d) diags.push(d);
    }
  }

  const warnings: WgslDiagnostic[] = [];
  const errors: WgslDiagnostic[] = [];
  for (const d of diags) {
    if (d.severity === "warning" || d.severity === "warn") {
      warnings.push(d);
    } else {
      errors.push(d);
    }
  }

  const warnFn = opts?.warn ?? ((msg: string) => console.warn(msg));
  for (const w of warnings) {
    warnFn(`[hull-wgsl] ${absWgsl}:${w.line}:${w.col} [${w.code}] ${w.message}`);
  }

  const badStatus = opts?.exitStatus !== undefined && opts.exitStatus !== null && opts.exitStatus !== 0;
  if (parsed.ok !== true || badStatus || errors.length > 0) {
    const failed = errors.length > 0 ? errors : diags;
    const summary =
      failed.length > 0
        ? failed.map((d) => `${absWgsl}:${d.line}:${d.col} [${d.code}] ${d.message}`).join("\n")
        : `${absWgsl}: WGSL validation failed`;
    throw new Error(`WGSL validation failed:\n${summary}`);
  }

  const entryPoints: WgslEntryPointMeta[] = [];
  if (Array.isArray(parsed.entry_point_list)) {
    for (const item of parsed.entry_point_list) {
      const ep = parseEntryPoint(item);
      if (ep) entryPoints.push(ep);
    }
  }

  const bindings: WgslBindingMeta[] = [];
  if (Array.isArray(parsed.binding_list)) {
    for (const item of parsed.binding_list) {
      const b = parseBinding(item);
      if (b) bindings.push(b);
    }
  }

  if (!Array.isArray(parsed.entry_point_bindings)) {
    throw new Error(
      `hull check --wgsl output for ${absWgsl} is missing entry_point_bindings; please upgrade hull to a compatible version.`,
    );
  }
  const entryPointBindings: WgslEntryPointBindingMeta[] = [];
  for (const item of parsed.entry_point_bindings) {
    const epb = parseEntryPointBinding(item);
    if (epb) entryPointBindings.push(epb);
  }

  const structs: WgslStructMeta[] = [];
  if (Array.isArray(parsed.struct_list)) {
    for (const item of parsed.struct_list) {
      const s = parseStruct(item);
      if (s) structs.push(s);
    }
  }

  const fragCosts = parseFragCosts(parsed.frag_costs ?? parsed.frag_cost_list);

  return { entryPoints, bindings, entryPointBindings, structs, fragCosts, warnings };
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

  // Validate combined WGSL with Hull's 5 ms offline static WGSL checker
  // (content-addressed cache keyed by hull binary mtime/size + file path + expanded WGSL)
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
  const cacheJsonPath = join(cacheBase, `wgsl-v2-${hash}.json`);

  let parsed: unknown = null;
  let exitStatus: number | null = 0;
  let fromCache = false;
  if (existsSync(cacheJsonPath)) {
    try {
      const cached: unknown = JSON.parse(readFileSync(cacheJsonPath, "utf8"));
      if (isRecord(cached) && cached.ok === true && Array.isArray(cached.entry_point_bindings)) {
        parsed = cached;
        fromCache = true;
      }
    } catch {
      parsed = null;
    }
  }

  if (!fromCache) {
    const checkPath = combined === rawSrc ? absWgsl : join(cacheBase, `wgsl-v2-${hash}.wgsl`);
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
    warnings: checked.warnings,
    hullDeps: Array.from(new Set(hullDeps)),
  };
}

function groupEntryPointBindings(
  processed: ProcessedWgsl,
): Map<string, readonly WgslBindingMeta[]> {
  const byEntry = new Map<string, WgslBindingMeta[]>();
  for (const ep of processed.entryPoints) {
    if (!byEntry.has(ep.name)) {
      byEntry.set(ep.name, []);
    }
  }
  for (const epb of processed.entryPointBindings) {
    let list = byEntry.get(epb.entryPoint);
    if (!list) {
      list = [];
      byEntry.set(epb.entryPoint, list);
    }
    if (epb.name && !list.some((b) => b.name === epb.name)) {
      list.push({
        name: epb.name,
        group: epb.group,
        binding: epb.binding,
        kind: epb.kind,
      });
    }
  }
  return byEntry;
}

function isSafeTrimDelimiter(ch: string): boolean {
  return (
    ch === "{" ||
    ch === "}" ||
    ch === "(" ||
    ch === ")" ||
    ch === "[" ||
    ch === "]" ||
    ch === ";" ||
    ch === "," ||
    ch === ":"
  );
}

/**
 * Minifies validated WGSL source for production bundles: strips `//` and nested
 * W3C WGSL §2.1 `/* ... *\/` comments, collapses whitespace, and trims spaces
 * around unambiguous structural delimiters without fusing adjacent operators or
 * generic template tokens (`<`, `>`, `-`, `+`, `*`, `/`).
 */
export function minifyWgsl(source: string): string {
  // Pass 1: strip `//` and nested `/* ... */` comments, replacing each with a single space.
  let noComments = "";
  let i = 0;
  const n = source.length;
  while (i < n) {
    const ch = source[i] ?? "";
    const next = i + 1 < n ? (source[i + 1] ?? "") : "";
    if (ch === "/" && next === "/") {
      i += 2;
      while (i < n && source[i] !== "\n") i += 1;
      noComments += " ";
      continue;
    }
    if (ch === "/" && next === "*") {
      let depth = 1;
      i += 2;
      while (i < n && depth > 0) {
        const a = source[i] ?? "";
        const b = i + 1 < n ? (source[i + 1] ?? "") : "";
        if (a === "/" && b === "*") {
          depth += 1;
          i += 2;
        } else if (a === "*" && b === "/") {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      noComments += " ";
      continue;
    }
    noComments += ch;
    i += 1;
  }

  // Pass 2: collapse all whitespace runs to single spaces, then trim around safe delimiters.
  const collapsed = noComments.replace(/\s+/g, " ").trim();
  let out = "";
  for (let j = 0; j < collapsed.length; j += 1) {
    const ch = collapsed[j] ?? "";
    if (ch === " ") {
      const prev = out.length > 0 ? (out[out.length - 1] ?? "") : "";
      const next = j + 1 < collapsed.length ? (collapsed[j + 1] ?? "") : "";
      if (isSafeTrimDelimiter(prev) || isSafeTrimDelimiter(next)) {
        continue;
      }
    }
    out += ch;
  }
  return out;
}

export function buildWgslModuleJs(processed: ProcessedWgsl, opts?: { readonly minify?: boolean }): string {
  const code = opts?.minify ? minifyWgsl(processed.code) : processed.code;
  const epObj: Record<string, string> = {};
  for (const ep of processed.entryPoints) epObj[ep.name] = ep.name;

  const bndObj: Record<string, { group: number; binding: number; kind: string }> = {};
  for (const b of processed.bindings) {
    if (b.name && !Object.hasOwn(bndObj, b.name)) {
      bndObj[b.name] = { group: b.group, binding: b.binding, kind: b.kind };
    }
  }

  const entryBindingsByEp = groupEntryPointBindings(processed);
  const epBindEntries: string[] = [];
  for (const [epName, epBindings] of entryBindingsByEp) {
    const innerEntries = epBindings.map(
      (b) =>
        `${JSON.stringify(b.name)}:Object.freeze(${JSON.stringify({ group: b.group, binding: b.binding, kind: b.kind })})`,
    );
    epBindEntries.push(`${JSON.stringify(epName)}:Object.freeze({${innerEntries.join(",")}})`);
  }

  const structObj: Record<string, number> = {};
  for (const s of processed.structs) structObj[s.name] = s.size;

  let fragLine = "";
  if (processed.fragCosts && processed.fragCosts.length > 0) {
    const fragEntries = processed.fragCosts.map(
      (fc) => `${JSON.stringify(fc.name)}:Object.freeze(${JSON.stringify(fc.metrics)})`,
    );
    fragLine = `export const FRAG_COSTS = Object.freeze({${fragEntries.join(",")}});\n`;
  }

  return `const code = ${JSON.stringify(code)};
export default code;
export const ENTRY_POINTS = Object.freeze(${JSON.stringify(epObj)});
export const BINDINGS = Object.freeze(${JSON.stringify(bndObj)});
export const ENTRY_BINDINGS = Object.freeze({${epBindEntries.join(",")}});
export const STRUCT_SIZES = Object.freeze(${JSON.stringify(structObj)});
${fragLine}`;
}

export function buildWgslModuleDtsBody(processed: ProcessedWgsl): string {
  const epLines = processed.entryPoints.map(
    (ep) => `  readonly ${JSON.stringify(ep.name)}: ${JSON.stringify(ep.name)};`,
  );

  const seenBindings = new Set<string>();
  const bndLines: string[] = [];
  for (const b of processed.bindings) {
    if (!b.name || seenBindings.has(b.name)) continue;
    seenBindings.add(b.name);
    bndLines.push(
      `  readonly ${JSON.stringify(b.name)}: { readonly group: ${b.group}; readonly binding: ${b.binding}; readonly kind: ${JSON.stringify(b.kind)} };`,
    );
  }

  const entryBindingsByEp = groupEntryPointBindings(processed);
  const epBindLines: string[] = [];
  for (const [epName, epBindings] of entryBindingsByEp) {
    if (epBindings.length === 0) {
      epBindLines.push(`  readonly ${JSON.stringify(epName)}: {};`);
    } else {
      const inner = epBindings
        .map(
          (b) =>
            `    readonly ${JSON.stringify(b.name)}: { readonly group: ${b.group}; readonly binding: ${b.binding}; readonly kind: ${JSON.stringify(b.kind)} };`,
        )
        .join("\n");
      epBindLines.push(`  readonly ${JSON.stringify(epName)}: {\n${inner}\n  };`);
    }
  }

  const structLines = processed.structs.map(
    (s) => `  readonly ${JSON.stringify(s.name)}: ${s.size};`,
  );

  let fragBlock = "";
  if (processed.fragCosts && processed.fragCosts.length > 0) {
    const fragLines = processed.fragCosts.map((fc) => {
      const fields = Object.entries(fc.metrics)
        .map(([k, v]) => `readonly ${JSON.stringify(k)}: ${v}`)
        .join("; ");
      return `  readonly ${JSON.stringify(fc.name)}: { ${fields} };`;
    });
    fragBlock = `\nexport const FRAG_COSTS: {\n${fragLines.join("\n")}\n};`;
  }

  return `const code: string;
export default code;
export const ENTRY_POINTS: {
${epLines.join("\n")}
};
export const BINDINGS: {
${bndLines.join("\n")}
};
export const ENTRY_BINDINGS: {
${epBindLines.join("\n")}
};
export const STRUCT_SIZES: {
${structLines.join("\n")}
};${fragBlock}`;
}
