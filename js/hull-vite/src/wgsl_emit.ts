// WGSL minifier and ESM / TypeScript declaration module emitters for @hull-lang/vite.

import type { ProcessedWgsl, WgslBindingMeta } from "./wgsl";
import { emitTuneSpacesDts, emitTuneSpacesJs } from "./wgsl_tune";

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

const TUNE_MARKER_COMMENT_RE = /^\/\*\s*@hull-tune:[A-Za-z0-9_]+\s*\*\/$/;
const WG_MARKER_RE = /(@workgroup_size\s*\(\s*)\d+/;
const ITEMS_MARKER_RE = /(=\s*)\d+(u?)/;

function countOccurrences(haystack: string, needle: string): number {
  if (needle.length === 0) return 0;
  let count = 0;
  let pos = 0;
  while (true) {
    const idx = haystack.indexOf(needle, pos);
    if (idx === -1) return count;
    count += 1;
    pos = idx + needle.length;
  }
}

/**
 * Minifies validated WGSL source for production bundles: strips `//` and nested
 * W3C WGSL §2.1 `/* ... *\/` comments (preserving `/* @hull-tune:... *\/` when
 * `preserveTuneMarkers` is set), collapses whitespace, and trims spaces around
 * unambiguous structural delimiters without fusing adjacent operators or
 * generic template tokens (`<`, `>`, `-`, `+`, `*`, `/`).
 */
export function minifyWgsl(
  source: string,
  opts?: { readonly preserveTuneMarkers?: boolean },
): string {
  const preserveTune = opts?.preserveTuneMarkers === true;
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
      const start = i;
      let depth = 1;
      let hadNested = false;
      i += 2;
      while (i < n && depth > 0) {
        const a = source[i] ?? "";
        const b = i + 1 < n ? (source[i + 1] ?? "") : "";
        if (a === "/" && b === "*") {
          depth += 1;
          hadNested = true;
          i += 2;
        } else if (a === "*" && b === "/") {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      const comment = source.slice(start, i);
      if (preserveTune && depth === 0 && !hadNested && TUNE_MARKER_COMMENT_RE.test(comment)) {
        noComments += comment;
      } else {
        noComments += " ";
      }
      continue;
    }
    noComments += ch;
    i += 1;
  }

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

export function buildWgslModuleJs(
  processed: ProcessedWgsl,
  opts?: {
    readonly minify?: boolean;
    readonly alwaysEmitTuneSpaces?: boolean;
    readonly warn?: (msg: string) => void;
  },
): string {
  let code = processed.code;
  let tuneSpaces = processed.tuneSpaces;
  if (opts?.minify) {
    if (tuneSpaces && tuneSpaces.length > 0) {
      const candidateCode = minifyWgsl(processed.code, { preserveTuneMarkers: true });
      const candidateSpaces = tuneSpaces.map((sp) => ({
        ...sp,
        wgMarker: minifyWgsl(sp.wgMarker, { preserveTuneMarkers: true }),
        itemsMarker: minifyWgsl(sp.itemsMarker, { preserveTuneMarkers: true }),
      }));
      const markersIntact = candidateSpaces.every((sp) => {
        const expectedWgSites =
          1 + (sp.itemsEntryPoint ? 1 : 0) + (sp.vec4EntryPoint ? 1 : 0);
        return (
          WG_MARKER_RE.test(sp.wgMarker) &&
          ITEMS_MARKER_RE.test(sp.itemsMarker) &&
          countOccurrences(candidateCode, sp.wgMarker) === expectedWgSites &&
          countOccurrences(candidateCode, sp.itemsMarker) === 1
        );
      });
      if (markersIntact) {
        code = candidateCode;
        tuneSpaces = candidateSpaces;
      } else {
        const msg =
          "[hull-vite] Skipped WGSL minification because @hull-tune specialization markers did not match after minification; keeping unminified source.";
        if (opts.warn) opts.warn(msg);
        else console.warn(msg);
      }
    } else {
      code = minifyWgsl(processed.code);
    }
  }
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
  const tuneLine = emitTuneSpacesJs(tuneSpaces, opts?.alwaysEmitTuneSpaces === true);

  return `const code = ${JSON.stringify(code)};
export default code;
export const ENTRY_POINTS = Object.freeze(${JSON.stringify(epObj)});
export const BINDINGS = Object.freeze(${JSON.stringify(bndObj)});
export const ENTRY_BINDINGS = Object.freeze({${epBindEntries.join(",")}});
export const STRUCT_SIZES = Object.freeze(${JSON.stringify(structObj)});
${fragLine}${tuneLine}`;
}

export function buildWgslModuleDtsBody(
  processed: ProcessedWgsl,
  opts?: { readonly alwaysEmitTuneSpaces?: boolean },
): string {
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
  const tuneBlock = emitTuneSpacesDts(processed.tuneSpaces, opts?.alwaysEmitTuneSpaces === true);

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
};${fragBlock}${tuneBlock}`;
}
