// Strict parser for `hull check --wgsl --json` output.

import { parseWgslTuneSpaces, type WgslTuneSpaceMeta } from "./wgsl_tune";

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

export interface ParsedWgslCheckOutput {
  readonly entryPoints: readonly WgslEntryPointMeta[];
  readonly bindings: readonly WgslBindingMeta[];
  readonly entryPointBindings: readonly WgslEntryPointBindingMeta[];
  readonly structs: readonly WgslStructMeta[];
  readonly fragCosts: readonly WgslFragCostMeta[];
  readonly tuneSpaces: readonly WgslTuneSpaceMeta[];
  readonly warnings: readonly WgslDiagnostic[];
}

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null;
}

function parseEntryPoint(v: unknown): WgslEntryPointMeta | null {
  if (!isRecord(v) || typeof v.name !== "string" || typeof v.stage !== "string") return null;
  return { name: v.name, stage: v.stage };
}

function parseBinding(v: unknown): WgslBindingMeta | null {
  if (
    !isRecord(v) ||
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
  if (
    !isRecord(v) ||
    typeof v.entry_point !== "string" ||
    typeof v.name !== "string" ||
    typeof v.group !== "number" ||
    typeof v.binding !== "number" ||
    typeof v.kind !== "string"
  ) {
    return null;
  }
  return { entryPoint: v.entry_point, name: v.name, group: v.group, binding: v.binding, kind: v.kind };
}

function parseStruct(v: unknown): WgslStructMeta | null {
  if (!isRecord(v) || typeof v.name !== "string" || typeof v.size !== "number" || typeof v.align !== "number") {
    return null;
  }
  return { name: v.name, size: v.size, align: v.align };
}

function parseDiag(v: unknown): WgslDiagnostic | null {
  if (
    !isRecord(v) ||
    typeof v.code !== "string" ||
    typeof v.severity !== "string" ||
    typeof v.line !== "number" ||
    typeof v.col !== "number" ||
    typeof v.message !== "string"
  ) {
    return null;
  }
  return { code: v.code, severity: v.severity, line: v.line, col: v.col, message: v.message };
}

function extractNumericMetrics(obj: Record<string, unknown>): Record<string, number> {
  const metrics: Record<string, number> = {};
  for (const [k, v] of Object.entries(obj)) {
    if (typeof v === "number" && Number.isFinite(v)) metrics[k] = v;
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
      if (name) out.push({ name, metrics: extractNumericMetrics(item) });
    }
  } else if (isRecord(raw)) {
    for (const [name, val] of Object.entries(raw)) {
      if (isRecord(val)) out.push({ name, metrics: extractNumericMetrics(val) });
    }
  }
  return out;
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
    if (d.severity === "warning" || d.severity === "warn") warnings.push(d);
    else errors.push(d);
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
  const tuneSpaces = parseWgslTuneSpaces(parsed.tune_spaces, absWgsl);

  return { entryPoints, bindings, entryPointBindings, structs, fragCosts, tuneSpaces, warnings };
}
