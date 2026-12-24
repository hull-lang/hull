// Helpers for keeping `HULL_TUNE_SPACES` synchronized when `@hull-lang/vite` tree-shakes
// `.hull?wasm` exports during `vite build` (`shakeWasm: true`).

interface ParsedTuneSpaceEntry {
  readonly fnName: string;
  readonly tiles: readonly number[];
  readonly unrolls: readonly number[];
  readonly defaultTile: number;
  readonly defaultUnroll: number;
  readonly tileSetter: string;
  readonly unrollSetter: string;
  readonly bitExact: true;
}

export interface ExtractedTuneSpaces {
  readonly rawDecl: string;
  readonly json: string;
}

export interface RewrittenTuneSpaces {
  readonly js: string;
  readonly token: string;
  readonly json: string;
}

const TUNE_DECL_RE = /export const HULL_TUNE_SPACES = Object\.freeze\(\{([\s\S]*?)\}\);/;
const TUNE_ENTRY_RE =
  /^\s*([A-Za-z_][A-Za-z0-9_]*):\s*Object\.freeze\(\{\s*fnName:\s*"([^"]+)",\s*tiles:\s*Object\.freeze\(\[([^\]]*)\]\),\s*unrolls:\s*Object\.freeze\(\[([^\]]*)\]\),\s*defaultTile:\s*(\d+),\s*defaultUnroll:\s*(\d+),\s*tileSetter:\s*"([^"]+)",\s*unrollSetter:\s*"([^"]+)",\s*bitExact:\s*true\s*\}\),?\s*$/gm;

function parseIntList(raw: string): number[] | null {
  const trimmed = raw.trim();
  if (trimmed.length === 0) return [];
  const out: number[] = [];
  for (const part of trimmed.split(",")) {
    const n = Number(part.trim());
    if (!Number.isInteger(n) || n < 0) return null;
    out.push(n);
  }
  return out;
}

/**
 * Parses `export const HULL_TUNE_SPACES = Object.freeze({...});` emitted by `hull-emit-wasm`
 * into canonical JSON so `renderChunk` can swap in the exact pruned tune spaces safely under
 * any minifier or bundler transform.
 */
export function extractTuneSpacesJson(jsSrc: string): ExtractedTuneSpaces | null {
  const match = TUNE_DECL_RE.exec(jsSrc);
  if (!match || match[1] === undefined) return null;
  const rawDecl = match[0];
  const body = match[1].trim();
  if (body.length === 0) {
    return { rawDecl, json: "{}" };
  }
  const entries: Record<string, ParsedTuneSpaceEntry> = {};
  let parsedLines = 0;
  TUNE_ENTRY_RE.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = TUNE_ENTRY_RE.exec(body)) !== null) {
    const key = m[1];
    const fnName = m[2];
    const tilesRaw = m[3];
    const unrollsRaw = m[4];
    const defaultTileRaw = m[5];
    const defaultUnrollRaw = m[6];
    const tileSetter = m[7];
    const unrollSetter = m[8];
    if (
      !key ||
      !fnName ||
      tilesRaw === undefined ||
      unrollsRaw === undefined ||
      !defaultTileRaw ||
      !defaultUnrollRaw ||
      !tileSetter ||
      !unrollSetter
    ) {
      return null;
    }
    const tiles = parseIntList(tilesRaw);
    const unrolls = parseIntList(unrollsRaw);
    if (tiles === null || unrolls === null) return null;
    entries[key] = {
      fnName,
      tiles,
      unrolls,
      defaultTile: Number(defaultTileRaw),
      defaultUnroll: Number(defaultUnrollRaw),
      tileSetter,
      unrollSetter,
      bitExact: true,
    };
    parsedLines += 1;
  }
  const nonEmptyLines = body.split("\n").filter((l) => l.trim().length > 0).length;
  if (parsedLines === 0 || parsedLines !== nonEmptyLines) return null;
  return { rawDecl, json: JSON.stringify(entries) };
}

/**
 * Encodes a per-module tagged JSON payload with zero quotes, backslashes, or whitespace so
 * `replaceQuotedLiteral` matches 100% reliably regardless of minifier string-quote choices.
 */
export function encodeTunePayload(tag: string, json: string): string {
  const safeTag = tag.replace(/[^A-Za-z0-9_-]/g, "_");
  return `${safeTag}:${encodeURIComponent(json).replaceAll("'", "%27")}`;
}

/**
 * Rewrites a non-empty `HULL_TUNE_SPACES` declaration into a deeply-frozen decoder backed by a
 * single tagged string literal so `renderChunk` can update it atomically after `--keep=` pruning.
 */
export function rewriteTuneSpacesForBuild(jsSrc: string, tag: string): RewrittenTuneSpaces | null {
  const extracted = extractTuneSpacesJson(jsSrc);
  if (!extracted || extracted.json === "{}") return null;
  const token = encodeTunePayload(tag, extracted.json);
  const replacement = [
    `const _hullTunePayload = "${token}";`,
    "export const HULL_TUNE_SPACES = ((raw) => {",
    '  const parsed = JSON.parse(decodeURIComponent(raw.slice(raw.indexOf(":") + 1)));',
    "  for (const k of Object.keys(parsed)) {",
    "    Object.freeze(parsed[k].tiles);",
    "    Object.freeze(parsed[k].unrolls);",
    "    Object.freeze(parsed[k]);",
    "  }",
    "  return Object.freeze(parsed);",
    "})(_hullTunePayload);",
  ].join("\n");
  return {
    js: jsSrc.replace(extracted.rawDecl, replacement),
    token,
    json: extracted.json,
  };
}
