// Strict parser and JS/.d.ts reflection emitters for GPU `@tune` WGSL metadata (`TUNE_SPACES`).
// Matches `@hull-lang/sdk`'s `HullGpuTuneSpace` 1-for-1 (including `exactOptionalPropertyTypes`).

export interface WgslTuneSpaceMeta {
  readonly entryPoint: string;
  readonly itemsEntryPoint?: string | undefined;
  readonly vec4EntryPoint?: string | undefined;
  readonly workgroups: readonly number[];
  readonly items: readonly number[];
  readonly vecs: readonly (1 | 4)[];
  readonly defaultWorkgroup: number;
  readonly defaultItems: number;
  readonly defaultVec: 1 | 4;
  readonly wgMarker: string;
  readonly itemsMarker: string;
  readonly bitExact: true;
}

const WG_MARKER_RE = /(@workgroup_size\s*\(\s*)\d+/;
const ITEMS_MARKER_RE = /(=\s*)\d+(u?)/;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function parseIntList(
  raw: unknown,
  field: string,
  absWgsl: string,
  check: (n: number) => boolean,
): readonly number[] {
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new Error(`${absWgsl}: invalid tune_spaces.${field} (expected non-empty integer array)`);
  }
  const out: number[] = [];
  for (const el of raw) {
    if (typeof el !== "number" || !Number.isInteger(el) || !check(el)) {
      throw new Error(`${absWgsl}: invalid element ${String(el)} in tune_spaces.${field}`);
    }
    if (out.includes(el)) {
      throw new Error(`${absWgsl}: duplicate element ${el} in tune_spaces.${field}`);
    }
    out.push(el);
  }
  return out;
}

function parseVecList(raw: unknown, absWgsl: string): readonly (1 | 4)[] {
  const nums = parseIntList(raw, "vecs", absWgsl, (n) => n === 1 || n === 4);
  const out: (1 | 4)[] = [];
  for (const n of nums) {
    out.push(n === 4 ? 4 : 1);
  }
  return out;
}

function parseOneTuneSpace(v: unknown, absWgsl: string): WgslTuneSpaceMeta {
  if (!isRecord(v)) {
    throw new Error(`${absWgsl}: tune_spaces entry must be a JSON object`);
  }
  if (typeof v.entryPoint !== "string" || v.entryPoint.length === 0) {
    throw new Error(`${absWgsl}: tune_spaces entry missing non-empty string entryPoint`);
  }
  let itemsEntryPoint: string | undefined;
  if (v.itemsEntryPoint !== undefined && v.itemsEntryPoint !== null) {
    if (
      typeof v.itemsEntryPoint !== "string" ||
      v.itemsEntryPoint.length === 0 ||
      v.itemsEntryPoint === v.entryPoint
    ) {
      throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} has invalid itemsEntryPoint`);
    }
    itemsEntryPoint = v.itemsEntryPoint;
  }
  let vec4EntryPoint: string | undefined;
  if (v.vec4EntryPoint !== undefined && v.vec4EntryPoint !== null) {
    if (
      typeof v.vec4EntryPoint !== "string" ||
      v.vec4EntryPoint.length === 0 ||
      v.vec4EntryPoint === v.entryPoint ||
      v.vec4EntryPoint === itemsEntryPoint
    ) {
      throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} has invalid vec4EntryPoint`);
    }
    vec4EntryPoint = v.vec4EntryPoint;
  }
  const workgroups = parseIntList(v.workgroups, "workgroups", absWgsl, (n) => n >= 1 && n <= 256);
  const items = parseIntList(v.items, "items", absWgsl, (n) => n === 1 || n === 2 || n === 4 || n === 8);
  const vecs = parseVecList(v.vecs, absWgsl);
  if (vecs.includes(4) && vec4EntryPoint === undefined) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} includes vec=4 without vec4EntryPoint`);
  }
  if (typeof v.defaultWorkgroup !== "number" || !workgroups.includes(v.defaultWorkgroup)) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} defaultWorkgroup not in workgroups`);
  }
  if (typeof v.defaultItems !== "number" || !items.includes(v.defaultItems)) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} defaultItems not in items`);
  }
  if (v.defaultItems === 1 && items.some((n) => n > 1) && itemsEntryPoint === undefined) {
    throw new Error(
      `${absWgsl}: tune_spaces.${v.entryPoint} includes items>1 with defaultItems=1 without itemsEntryPoint`,
    );
  }
  if ((v.defaultVec !== 1 && v.defaultVec !== 4) || !vecs.includes(v.defaultVec)) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} defaultVec not in vecs`);
  }
  if (typeof v.wgMarker !== "string" || !WG_MARKER_RE.test(v.wgMarker)) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} has invalid wgMarker`);
  }
  if (typeof v.itemsMarker !== "string" || !ITEMS_MARKER_RE.test(v.itemsMarker)) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} has invalid itemsMarker`);
  }
  if (v.bitExact !== true) {
    throw new Error(`${absWgsl}: tune_spaces.${v.entryPoint} requires bitExact: true`);
  }

  return {
    entryPoint: v.entryPoint,
    ...(itemsEntryPoint !== undefined ? { itemsEntryPoint } : {}),
    ...(vec4EntryPoint !== undefined ? { vec4EntryPoint } : {}),
    workgroups,
    items,
    vecs,
    defaultWorkgroup: v.defaultWorkgroup,
    defaultItems: v.defaultItems,
    defaultVec: v.defaultVec,
    wgMarker: v.wgMarker,
    itemsMarker: v.itemsMarker,
    bitExact: true,
  };
}

export function parseWgslTuneSpaces(raw: unknown, absWgsl: string): WgslTuneSpaceMeta[] {
  if (!Array.isArray(raw)) {
    throw new Error(
      `hull check --wgsl output for ${absWgsl} is missing tune_spaces; please upgrade hull to a compatible version.`,
    );
  }
  const out: WgslTuneSpaceMeta[] = [];
  const seen = new Set<string>();
  for (const item of raw) {
    const sp = parseOneTuneSpace(item, absWgsl);
    if (seen.has(sp.entryPoint)) {
      throw new Error(`${absWgsl}: duplicate tune_spaces entryPoint "${sp.entryPoint}"`);
    }
    seen.add(sp.entryPoint);
    out.push(sp);
  }
  return out;
}

export function emitTuneSpacesJs(
  spaces: readonly WgslTuneSpaceMeta[] | undefined,
  alwaysEmit: boolean,
): string {
  const list = spaces ?? [];
  if (list.length === 0) {
    return alwaysEmit ? "export const TUNE_SPACES = Object.freeze({});\n" : "";
  }
  const entries = list.map((sp) => {
    const fields: string[] = [`entryPoint:${JSON.stringify(sp.entryPoint)}`];
    if (sp.itemsEntryPoint !== undefined) {
      fields.push(`itemsEntryPoint:${JSON.stringify(sp.itemsEntryPoint)}`);
    }
    if (sp.vec4EntryPoint !== undefined) {
      fields.push(`vec4EntryPoint:${JSON.stringify(sp.vec4EntryPoint)}`);
    }
    fields.push(
      `workgroups:Object.freeze(${JSON.stringify(sp.workgroups)})`,
      `items:Object.freeze(${JSON.stringify(sp.items)})`,
      `vecs:Object.freeze(${JSON.stringify(sp.vecs)})`,
      `defaultWorkgroup:${sp.defaultWorkgroup}`,
      `defaultItems:${sp.defaultItems}`,
      `defaultVec:${sp.defaultVec}`,
      `wgMarker:${JSON.stringify(sp.wgMarker)}`,
      `itemsMarker:${JSON.stringify(sp.itemsMarker)}`,
      `bitExact:true`,
    );
    return `${JSON.stringify(sp.entryPoint)}:Object.freeze({${fields.join(",")}})`;
  });
  return `export const TUNE_SPACES = Object.freeze({${entries.join(",")}});\n`;
}

export function emitTuneSpacesDts(
  spaces: readonly WgslTuneSpaceMeta[] | undefined,
  alwaysEmit: boolean,
): string {
  const list = spaces ?? [];
  if (list.length === 0) {
    return alwaysEmit ? "\nexport const TUNE_SPACES: {};" : "";
  }
  const lines = list.map((sp) => {
    const itemsLine =
      sp.itemsEntryPoint !== undefined
        ? `\n    readonly itemsEntryPoint: ${JSON.stringify(sp.itemsEntryPoint)};`
        : "";
    const vec4Line =
      sp.vec4EntryPoint !== undefined
        ? `\n    readonly vec4EntryPoint: ${JSON.stringify(sp.vec4EntryPoint)};`
        : "";
    return (
      `  readonly ${JSON.stringify(sp.entryPoint)}: {\n` +
      `    readonly entryPoint: ${JSON.stringify(sp.entryPoint)};${itemsLine}${vec4Line}\n` +
      `    readonly workgroups: readonly [${sp.workgroups.join(", ")}];\n` +
      `    readonly items: readonly [${sp.items.join(", ")}];\n` +
      `    readonly vecs: readonly [${sp.vecs.join(", ")}];\n` +
      `    readonly defaultWorkgroup: ${sp.defaultWorkgroup};\n` +
      `    readonly defaultItems: ${sp.defaultItems};\n` +
      `    readonly defaultVec: ${sp.defaultVec};\n` +
      `    readonly wgMarker: string;\n` +
      `    readonly itemsMarker: string;\n` +
      `    readonly bitExact: true;\n` +
      `  };`
    );
  });
  return `\nexport const TUNE_SPACES: {\n${lines.join("\n")}\n};`;
}
