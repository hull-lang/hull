// hull-3d Sculta-Pipe DSL parser and pure-Wasm32 evaluator.
// Compiles concise declarative `.h3d` recipes with `@param` knobs, semantic selectors,
// rigid mates, material painting, sockets, and colliders directly into `kernel.hull`.

import { performance } from "node:perf_hooks";
import {
  MATERIALS,
  SEMANTIC_TAGS,
  computeSemanticTagCounts,
  readGateReport,
  resolveMaterialId,
  resolveSemanticTagId,
} from "./cli.mjs";

const DEG_TO_RAD = Math.PI / 180;

// Safe recursive-descent arithmetic expression evaluator (zero eval/Function).
function tokenizeExpr(src) {
  const tokens = [];
  let i = 0;
  while (i < src.length) {
    const ch = src[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (/[0-9.]/.test(ch)) {
      let j = i;
      while (j < src.length && /[0-9.eE+-]/.test(src[j])) {
        if ((src[j] === "+" || src[j] === "-") && j > i && src[j - 1] !== "e" && src[j - 1] !== "E") break;
        j += 1;
      }
      const num = Number(src.slice(i, j));
      if (!Number.isFinite(num)) throw new Error(`Invalid numeric literal '${src.slice(i, j)}'`);
      tokens.push({ kind: "num", value: num });
      i = j;
      continue;
    }
    if (/[a-zA-Z_]/.test(ch)) {
      let j = i;
      while (j < src.length && /[a-zA-Z0-9_]/.test(src[j])) j += 1;
      tokens.push({ kind: "id", value: src.slice(i, j) });
      i = j;
      continue;
    }
    if ("+-*/%(),".includes(ch)) {
      tokens.push({ kind: ch, value: ch });
      i += 1;
      continue;
    }
    throw new Error(`Unexpected character '${ch}' in expression '${src}'`);
  }
  return tokens;
}

const MATH_FUNCS = {
  sin: (x) => Math.sin(x),
  cos: (x) => Math.cos(x),
  sind: (x) => Math.sin(x * DEG_TO_RAD),
  cosd: (x) => Math.cos(x * DEG_TO_RAD),
  abs: (x) => Math.abs(x),
  sqrt: (x) => Math.sqrt(Math.max(0, x)),
  floor: (x) => Math.floor(x),
  ceil: (x) => Math.ceil(x),
  round: (x) => Math.round(x),
  min: (...xs) => Math.min(...xs),
  max: (...xs) => Math.max(...xs),
  clamp: (x, lo, hi) => Math.min(hi, Math.max(lo, x)),
};

export function evalNumericExpr(exprStr, env) {
  const tokens = tokenizeExpr(exprStr);
  let pos = 0;

  function peek() {
    return tokens[pos] ?? null;
  }
  function next() {
    return tokens[pos++] ?? null;
  }

  function parseAddSub() {
    let left = parseMulDiv();
    while (peek() && (peek().kind === "+" || peek().kind === "-")) {
      const op = next().kind;
      const right = parseMulDiv();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  }

  function parseMulDiv() {
    let left = parseUnary();
    while (peek() && (peek().kind === "*" || peek().kind === "/" || peek().kind === "%")) {
      const op = next().kind;
      const right = parseUnary();
      if ((op === "/" || op === "%") && Math.abs(right) < 1e-12) {
        throw new Error(`Division by zero in expression '${exprStr}'`);
      }
      left = op === "*" ? left * right : op === "/" ? left / right : left % right;
    }
    return left;
  }

  function parseUnary() {
    if (peek()?.kind === "-") {
      next();
      return -parseUnary();
    }
    if (peek()?.kind === "+") {
      next();
      return parseUnary();
    }
    return parsePrimary();
  }

  function parsePrimary() {
    const tok = peek();
    if (!tok) throw new Error(`Unexpected end of expression '${exprStr}'`);
    if (tok.kind === "num") {
      next();
      return tok.value;
    }
    if (tok.kind === "(") {
      next();
      const val = parseAddSub();
      if (next()?.kind !== ")") throw new Error(`Missing closing ')' in '${exprStr}'`);
      return val;
    }
    if (tok.kind === "id") {
      next();
      if (peek()?.kind === "(") {
        const fn = MATH_FUNCS[tok.value];
        if (!fn) throw new Error(`Unknown math function '${tok.value}' in '${exprStr}'`);
        next();
        const args = [];
        if (peek()?.kind !== ")") {
          while (true) {
            args.push(parseAddSub());
            if (peek()?.kind === ",") {
              next();
              continue;
            }
            break;
          }
        }
        if (next()?.kind !== ")") throw new Error(`Missing ')' for ${tok.value}(...) in '${exprStr}'`);
        const res = fn(...args);
        if (!Number.isFinite(res)) throw new Error(`Non-finite result from ${tok.value}(...)`);
        return res;
      }
      if (tok.value === "pi") return Math.PI;
      if (Object.prototype.hasOwnProperty.call(env, tok.value)) return env[tok.value];
      throw new Error(`Unknown identifier '${tok.value}' in '${exprStr}'`);
    }
    throw new Error(`Unexpected token '${tok.value}' in '${exprStr}'`);
  }

  const out = parseAddSub();
  if (pos !== tokens.length) {
    throw new Error(`Trailing token '${tokens[pos].value}' in '${exprStr}'`);
  }
  if (!Number.isFinite(out)) {
    throw new Error(`Non-finite expression result in '${exprStr}'`);
  }
  return out;
}

function splitTopLevel(str, delim) {
  const parts = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    if (ch === "(" || ch === "[" || ch === "{") depth += 1;
    else if (ch === ")" || ch === "]" || ch === "}") depth -= 1;
    else if (ch === delim && depth === 0) {
      parts.push(str.slice(start, i).trim());
      start = i + 1;
    }
  }
  const tail = str.slice(start).trim();
  if (tail.length > 0) parts.push(tail);
  return parts;
}

function parseCall(segment) {
  const trimmed = segment.trim();
  const parenIdx = trimmed.indexOf("(");
  if (parenIdx < 0) {
    return { name: trimmed, rawArgs: [] };
  }
  if (!trimmed.endsWith(")")) {
    throw new Error(`Malformed call '${trimmed}': expected closing ')'`);
  }
  const name = trimmed.slice(0, parenIdx).trim();
  const inner = trimmed.slice(parenIdx + 1, -1).trim();
  return { name, rawArgs: inner ? splitTopLevel(inner, ",") : [] };
}

function parseTuple3(exprStr, env) {
  const t = exprStr.trim();
  const inner = t.startsWith("(") && t.endsWith(")") ? t.slice(1, -1) : t;
  const items = splitTopLevel(inner, ",");
  if (items.length !== 3) throw new Error(`Expected 3-tuple, got '${exprStr}'`);
  return [
    evalNumericExpr(items[0], env),
    evalNumericExpr(items[1], env),
    evalNumericExpr(items[2], env),
  ];
}

function parseCallArgs(rawArgs, env, { allowedNamed = [], callName = "call", line = 0 } = {}) {
  const allowed = new Set(allowedNamed);
  const positional = [];
  const named = Object.create(null);
  const loc = line > 0 ? `Line ${line}: ` : "";
  for (const arg of rawArgs) {
    const eq = findTopLevelChar(arg, "=");
    if (eq >= 0) {
      const k = arg.slice(0, eq).trim();
      const v = arg.slice(eq + 1).trim();
      if (!k) throw new Error(`${loc}${callName}() has empty named argument key`);
      if (!v) throw new Error(`${loc}${callName}() empty value for named argument '${k}'`);
      if (!allowed.has(k)) {
        const hint = allowedNamed.length > 0 ? ` (allowed: ${allowedNamed.join(", ")})` : " (no named args supported)";
        throw new Error(`${loc}${callName}() unknown named argument '${k}'${hint}`);
      }
      if (k in named) {
        throw new Error(`${loc}${callName}() duplicate named argument '${k}'`);
      }
      named[k] = v;
    } else {
      positional.push(arg);
    }
  }
  return { positional, named, num: (idx) => evalNumericExpr(positional[idx], env) };
}

function findTopLevelChar(str, target) {
  let depth = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    if (ch === "(" || ch === "[" || ch === "{") depth += 1;
    else if (ch === ")" || ch === "]" || ch === "}") depth -= 1;
    else if (ch === target && depth === 0) return i;
  }
  return -1;
}

function stripComment(line) {
  const hashIdx = line.indexOf("#");
  const slashIdx = line.indexOf("//");
  let cut = line.length;
  if (hashIdx >= 0 && hashIdx < cut) cut = hashIdx;
  if (slashIdx >= 0 && slashIdx < cut) cut = slashIdx;
  return line.slice(0, cut).trim();
}

function interpolateLoopVars(str, loopEnv) {
  return str.replace(/\{([a-zA-Z_][a-zA-Z0-9_]*)\}/g, (_, k) => {
    if (Object.prototype.hasOwnProperty.call(loopEnv, k)) return String(loopEnv[k]);
    return `{${k}}`;
  });
}

export function parsePipeRecipe(source) {
  if (typeof source !== "string" || source.trim().length === 0) {
    throw new Error("Pipe recipe source must be a non-empty string");
  }
  const lines = source.split(/\r?\n/);
  const meta = {
    model: "custom_model",
    unit: "m",
    look: "pbr",
    tolerances: { pos: 0.002, ang: 0.002, overlap: 0.002, contact: 0.005 },
    budget: { maxTris: 4096, maxVerts: 8192, maxExtent: 16.0 },
  };
  const params = [];
  const statements = [];

  for (let li = 0; li < lines.length; li++) {
    const raw = stripComment(lines[li]);
    if (!raw) continue;

    if (raw.startsWith("@model ")) {
      meta.model = raw.slice(7).trim();
      continue;
    }
    if (raw.startsWith("@unit ")) {
      const u = raw.slice(6).trim();
      if (u !== "m" && u !== "mm") throw new Error(`Line ${li + 1}: @unit must be 'm' or 'mm'`);
      meta.unit = u;
      continue;
    }
    if (raw.startsWith("@look ")) {
      const look = raw.slice(6).trim();
      if (!["pbr", "toon", "ps1", "pixel_25d"].includes(look)) {
        throw new Error(`Line ${li + 1}: invalid @look '${look}'`);
      }
      meta.look = look;
      continue;
    }
    if (raw.startsWith("@tol ")) {
      for (const pair of raw.slice(5).trim().split(/\s+/)) {
        const [k, v] = pair.split("=");
        const n = Number(v);
        if (!Number.isFinite(n) || n <= 0) throw new Error(`Line ${li + 1}: invalid @tol '${pair}'`);
        if (k === "pos" || k === "ang" || k === "overlap" || k === "contact") meta.tolerances[k] = n;
        else throw new Error(`Line ${li + 1}: unknown @tol key '${k}'`);
      }
      continue;
    }
    if (raw.startsWith("@budget ")) {
      for (const pair of raw.slice(8).trim().split(/\s+/)) {
        const [k, v] = pair.split("=");
        const n = Number(v);
        if (!Number.isFinite(n) || n <= 0) throw new Error(`Line ${li + 1}: invalid @budget '${pair}'`);
        if (k === "max_tris") meta.budget.maxTris = Math.floor(n);
        else if (k === "max_verts") meta.budget.maxVerts = Math.floor(n);
        else if (k === "max_extent") meta.budget.maxExtent = n;
        else throw new Error(`Line ${li + 1}: unknown @budget key '${k}'`);
      }
      continue;
    }
    if (raw.startsWith("@param ")) {
      const m = raw.match(
        /^@param\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*([-+]?[0-9]+(?:\.[0-9]+)?)(?:\s*\[\s*([-+]?[0-9]+(?:\.[0-9]+)?)\s*\.\.\s*([-+]?[0-9]+(?:\.[0-9]+)?)(?:\s*:\s*([-+]?[0-9]+(?:\.[0-9]+)?))?\s*\])?$/
      );
      if (!m) throw new Error(`Line ${li + 1}: invalid @param syntax '${raw}'`);
      const defVal = Number(m[2]);
      const minVal = m[3] !== undefined ? Number(m[3]) : defVal * 0.5;
      const maxVal = m[4] !== undefined ? Number(m[4]) : defVal * 1.5;
      const stepVal = m[5] !== undefined ? Number(m[5]) : Number(((maxVal - minVal) / 40).toFixed(4)) || 0.05;
      if (!Number.isFinite(defVal) || !Number.isFinite(minVal) || !Number.isFinite(maxVal) || minVal > maxVal) {
        throw new Error(`Line ${li + 1}: invalid @param numeric bounds in '${raw}'`);
      }
      params.push({ name: m[1], default: defVal, min: minVal, max: maxVal, step: stepVal });
      continue;
    }
    if (raw.startsWith("for ")) {
      const m = raw.match(/^for\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+in\s+([^\.\s]+)\s*\.\.\s*([^\{\s]+)\s*\{$/);
      if (!m) throw new Error(`Line ${li + 1}: invalid for-loop syntax '${raw}'`);
      const body = [];
      let closed = false;
      for (li += 1; li < lines.length; li++) {
        const inner = stripComment(lines[li]);
        if (!inner) continue;
        if (inner === "}") {
          closed = true;
          break;
        }
        body.push({ line: li + 1, text: inner });
      }
      if (!closed) throw new Error(`Unclosed for-loop starting with '${raw}'`);
      statements.push({ kind: "for", line: li + 1, varName: m[1], startExpr: m[2], endExpr: m[3], body });
      continue;
    }
    statements.push({ kind: "stmt", line: li + 1, text: raw });
  }

  return { meta, params, statements };
}

function defaultViewsForUnit(unit) {
  return [
    { title: "01 FRONT ELEVATION (-Y)", dir: [0, -1, 0], up: [0, 0, 1] },
    { title: "02 SIDE ELEVATION (+X)", dir: [1, 0, 0], up: [0, 0, 1] },
    { title: "03 TOP PLAN (+Z)", dir: [0, 0, 1], up: [0, 1, 0] },
    { title: `04 ISOMETRIC (${unit})`, dir: [1.0, -1.0, 0.82], up: [0, 0, 1] },
  ];
}

export function evaluatePipeRecipe(prog, source, paramOverrides = null) {
  const t0 = performance.now();
  const parsed = parsePipeRecipe(source);
  const { meta, params, statements } = parsed;

  // Build evaluation environment from @param defaults + overrides (clamped to declared bounds).
  const env = Object.create(null);
  const resolvedParams = Object.create(null);
  for (const p of params) {
    let val = p.default;
    if (paramOverrides && Object.prototype.hasOwnProperty.call(paramOverrides, p.name)) {
      const rawOv = Number(paramOverrides[p.name]);
      if (!Number.isFinite(rawOv)) throw new Error(`Invalid override for @param '${p.name}'`);
      val = Math.min(p.max, Math.max(p.min, rawOv));
    }
    env[p.name] = val;
    resolvedParams[p.name] = val;
  }

  // Expand loops into flat statements.
  const expanded = [];
  for (const st of statements) {
    if (st.kind === "stmt") {
      expanded.push({ line: st.line, text: st.text, loopEnv: {} });
    } else if (st.kind === "for") {
      const start = Math.round(evalNumericExpr(st.startExpr, env));
      const end = Math.round(evalNumericExpr(st.endExpr, env));
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end)) {
        throw new Error(`Line ${st.line}: loop bounds must be safe integers, got ${start}..${end}`);
      }
      const count = end - start;
      if (count < 0 || count > 32) {
        throw new Error(`Line ${st.line}: loop range ${start}..${end} exceeds max 32 iterations`);
      }
      for (let step = 0; step < count; step++) {
        const v = start + step;
        const loopEnv = { [st.varName]: v };
        for (const b of st.body) {
          expanded.push({
            line: b.line,
            text: interpolateLoopVars(b.text, loopEnv),
            loopEnv,
          });
        }
      }
    }
  }

  const a = prog.actions;
  const tol = meta.tolerances;
  a.init_kernel(200, tol.pos, tol.ang, tol.overlap, tol.contact);

  const partIds = new Map();
  const partNames = [];
  const pendingMates = [];
  const pendingBoreChecks = [];
  const socketDefs = [];
  const colliderDefs = [];
  const partMeta = [];

  for (const item of expanded) {
    const text = item.text;
    const localEnv = Object.assign(Object.create(null), env, item.loopEnv);

    if (text.startsWith("let ")) {
      const eq = text.indexOf("=");
      if (eq < 0) throw new Error(`Line ${item.line}: invalid let statement '${text}'`);
      const k = text.slice(4, eq).trim();
      const val = evalNumericExpr(text.slice(eq + 1).trim(), localEnv);
      env[k] = val;
      continue;
    }

    if (text.startsWith("socket ")) {
      const m = text.match(
        /^socket\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+on\s+([a-zA-Z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)(?:\s+offset\s*=\s*(\([^\)]+\)))?$/
      );
      if (!m) throw new Error(`Line ${item.line}: invalid socket directive '${text}'`);
      const offset = m[4] ? parseTuple3(m[4], localEnv) : [0, 0, 0];
      socketDefs.push({
        name: m[1],
        partName: m[2],
        tagName: m[3],
        tagId: resolveSemanticTagId(m[3]),
        offset,
      });
      continue;
    }

    if (text.startsWith("collider ")) {
      const tokens = text.slice(9).trim().split(/\s+/);
      if (tokens.length < 1 || tokens.length > 3) {
        throw new Error(`Line ${item.line}: collider expects 'collider <box|sphere|capsule> [target] [name]'`);
      }
      const kind = tokens[0];
      const target = tokens[1] ?? "auto";
      if (!["box", "sphere", "capsule"].includes(kind)) {
        throw new Error(`Line ${item.line}: invalid collider kind '${kind}'`);
      }
      colliderDefs.push({ kind, target, name: tokens[2] ?? `${meta.model}_${kind}` });
      continue;
    }

    // Part assignment: `name = primitive(...) | mod1(...) | mod2(...)`
    const eqIdx = findTopLevelChar(text, "=");
    if (eqIdx < 0) throw new Error(`Line ${item.line}: expected part assignment or directive, got '${text}'`);
    const partName = text.slice(0, eqIdx).trim();
    if (!/^[a-zA-Z_][a-zA-Z0-9_]*$/.test(partName)) {
      throw new Error(`Line ${item.line}: invalid part name '${partName}'`);
    }
    if (partIds.has(partName)) {
      throw new Error(`Line ${item.line}: duplicate part name '${partName}'`);
    }
    if (partNames.length >= 32) {
      throw new Error(`Line ${item.line}: exceeded maximum 32 parts in kernel.hull SoA table`);
    }

    const stages = splitTopLevel(text.slice(eqIdx + 1).trim(), "|");
    if (stages.length === 0) throw new Error(`Line ${item.line}: empty pipeline for '${partName}'`);

    const primCall = parseCall(stages[0]);
    const modifiers = stages.slice(1).map(parseCall);

    // Pre-scan modifiers for grounded & base material.
    let matId = 11; // default timber_oak
    let grounded = 0;
    const localMoves = [];
    const localPaints = [];
    const partMates = [];
    const partBores = [];

    for (const mod of modifiers) {
      if (mod.name === "grounded") {
        if (mod.rawArgs.length !== 0) throw new Error(`Line ${item.line}: grounded() expects 0 args`);
        grounded = 1;
      } else if (mod.name === "material" || mod.name === "mat") {
        const ca = parseCallArgs(mod.rawArgs, localEnv, { callName: mod.name, line: item.line });
        if (ca.positional.length !== 1) throw new Error(`Line ${item.line}: ${mod.name}() expects 1 arg`);
        matId = resolveMaterialId(ca.positional[0]);
      } else if (mod.name === "paint") {
        const ca = parseCallArgs(mod.rawArgs, localEnv, { callName: "paint", line: item.line });
        if (ca.positional.length !== 2) throw new Error(`Line ${item.line}: paint(tag, material) expects 2 args`);
        localPaints.push({
          tagId: resolveSemanticTagId(ca.positional[0]),
          matId: resolveMaterialId(ca.positional[1]),
        });
      } else if (mod.name === "move" || mod.name === "translate") {
        const ca = parseCallArgs(mod.rawArgs, localEnv, { callName: mod.name, line: item.line });
        if (ca.positional.length !== 3) throw new Error(`Line ${item.line}: ${mod.name}() expects 3 args`);
        localMoves.push({ dx: ca.num(0), dy: ca.num(1), dz: ca.num(2), rx: 0, ry: 0, rz: 0 });
      } else if (mod.name === "rotate" || mod.name === "rot") {
        const ca = parseCallArgs(mod.rawArgs, localEnv, { callName: mod.name, line: item.line });
        if (ca.positional.length !== 3) throw new Error(`Line ${item.line}: ${mod.name}() expects 3 args`);
        localMoves.push({ dx: 0, dy: 0, dz: 0, rx: ca.num(0), ry: ca.num(1), rz: ca.num(2) });
      } else if (mod.name === "mate") {
        const ca = parseCallArgs(mod.rawArgs, localEnv, {
          allowedNamed: ["offset", "rot", "kind"],
          callName: "mate",
          line: item.line,
        });
        if (ca.positional.length !== 1) {
          throw new Error(`Line ${item.line}: mate() expects 1 positional relation 'parent.tag -> self_tag'`);
        }
        const rel = ca.positional[0];
        if (!rel || !rel.includes("->")) {
          throw new Error(`Line ${item.line}: mate() expects 'parent.tag -> self_tag'`);
        }
        const [lhs, rhs] = rel.split("->").map((s) => s.trim());
        const dotIdx = lhs.indexOf(".");
        if (dotIdx < 0) throw new Error(`Line ${item.line}: mate parent must be 'part.tag', got '${lhs}'`);
        const parentName = lhs.slice(0, dotIdx).trim();
        const parentTag = resolveSemanticTagId(lhs.slice(dotIdx + 1).trim());
        const selfTag = resolveSemanticTagId(rhs);
        const offset = ca.named.offset ? parseTuple3(ca.named.offset, localEnv) : [0, 0, 0];
        const rot = ca.named.rot ? parseTuple3(ca.named.rot, localEnv) : [0, 0, 0];
        let kind = 0;
        if (ca.named.kind !== undefined) {
          if (ca.named.kind === "coaxial") kind = 1;
          else if (ca.named.kind === "planar" || ca.named.kind === "flush") kind = 0;
          else throw new Error(`Line ${item.line}: invalid mate kind '${ca.named.kind}' (expected 'planar' or 'coaxial')`);
        }
        partMates.push({ parentName, parentTag, selfTag, kind, offset, rot, line: item.line });
      } else if (mod.name === "bore_check") {
        const ca = parseCallArgs(mod.rawArgs, localEnv, { callName: "bore_check", line: item.line });
        if (ca.positional.length < 4 || ca.positional.length > 5) {
          throw new Error(`Line ${item.line}: bore_check() expects 4..5 positional args, got ${ca.positional.length}`);
        }
        const rel = ca.positional[0];
        if (!rel || !rel.includes("->")) {
          throw new Error(`Line ${item.line}: bore_check() expects 'outer.tag -> inner_tag'`);
        }
        const [lhs, rhs] = rel.split("->").map((s) => s.trim());
        const dotIdx = lhs.indexOf(".");
        if (dotIdx < 0) throw new Error(`Line ${item.line}: bore_check outer must be 'part.tag', got '${lhs}'`);
        const parentName = lhs.slice(0, dotIdx).trim();
        const outerTag = resolveSemanticTagId(lhs.slice(dotIdx + 1).trim());
        const innerTag = resolveSemanticTagId(rhs);
        partBores.push({
          parentName,
          outerTag,
          innerTag,
          boreR: evalNumericExpr(ca.positional[1], localEnv),
          shaftR: evalNumericExpr(ca.positional[2], localEnv),
          minClearance: evalNumericExpr(ca.positional[3], localEnv),
          segs: ca.positional[4] ? Math.round(evalNumericExpr(ca.positional[4], localEnv)) : 32,
          line: item.line,
        });
      } else {
        throw new Error(`Line ${item.line}: unknown pipe modifier '${mod.name}'`);
      }
    }

    // If this is the first part and nothing was explicitly grounded, ground it automatically if it has no mate.
    if (partNames.length === 0 && partMates.length === 0) grounded = 1;

    const nameId = 1000 + partNames.length;
    const ca = parseCallArgs(primCall.rawArgs, localEnv, { callName: primCall.name, line: item.line });
    const expectArity = (minN, maxN) => {
      if (ca.positional.length < minN || ca.positional.length > maxN) {
        throw new Error(
          `Line ${item.line}: ${primCall.name}() expects ${minN === maxN ? minN : `${minN}..${maxN}`} positional args, got ${ca.positional.length}`
        );
      }
    };
    let pid;
    switch (primCall.name) {
      case "box":
        expectArity(3, 3);
        pid = a.make_box_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), matId);
        break;
      case "beveled_box":
        expectArity(4, 4);
        pid = a.make_beveled_box_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), matId);
        break;
      case "shelled_box":
        expectArity(4, 4);
        pid = a.make_shelled_box_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), matId);
        break;
      case "chamfered_prism": {
        expectArity(4, 5);
        const targetTag = ca.positional[4] ? resolveSemanticTagId(ca.positional[4]) : 6;
        pid = a.make_chamfered_prism_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), targetTag, matId);
        break;
      }
      case "hollow_enclosure":
        expectArity(5, 5);
        pid = a.make_hollow_enclosure_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), ca.num(4), matId);
        break;
      case "extruded_profile":
        expectArity(6, 6);
        pid = a.make_extruded_profile_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), ca.num(4), ca.num(5), matId);
        break;
      case "pocketed_block": {
        expectArity(7, 8);
        const segs = ca.positional[7] ? Math.round(ca.num(7)) : 32;
        pid = a.make_pocketed_block_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), ca.num(4), ca.num(5), ca.num(6), segs, matId);
        break;
      }
      case "cylinder": {
        expectArity(2, 3);
        const r = ca.num(0);
        const h = ca.num(1);
        const segs = ca.positional[2] ? Math.round(ca.num(2)) : 24;
        pid = a.make_frustum_part(nameId, grounded, r, r, r, r, h, segs, matId);
        break;
      }
      case "frustum": {
        expectArity(3, 6);
        if (ca.positional.length <= 4) {
          const r0 = ca.num(0);
          const r1 = ca.num(1);
          const h = ca.num(2);
          const segs = ca.positional[3] ? Math.round(ca.num(3)) : 24;
          pid = a.make_frustum_part(nameId, grounded, r0, r0, r1, r1, h, segs, matId);
        } else {
          const segs = ca.positional[5] ? Math.round(ca.num(5)) : 24;
          pid = a.make_frustum_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), ca.num(4), segs, matId);
        }
        break;
      }
      case "ellipsoid": {
        expectArity(3, 5);
        const segs = ca.positional[3] ? Math.round(ca.num(3)) : 20;
        const stacks = ca.positional[4] ? Math.round(ca.num(4)) : 8;
        pid = a.make_ellipsoid_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), segs, stacks, matId);
        break;
      }
      case "foil": {
        // make_foil_loft_part(name_id, grounded, root_chord, tip_chord, tau, height, sweep_x, half_samples, mat_id)
        expectArity(4, 6);
        const rootChord = ca.num(0);
        const tipChord = ca.num(1);
        const tau = ca.num(2);
        const height = ca.num(3);
        const sweepX = ca.positional[4] ? ca.num(4) : 0.0;
        const halfSamples = ca.positional[5] ? Math.round(ca.num(5)) : 12;
        pid = a.make_foil_loft_part(nameId, grounded, rootChord, tipChord, tau, height, sweepX, halfSamples, matId);
        break;
      }
      case "gusset":
        expectArity(4, 4);
        pid = a.make_gusset_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), matId);
        break;
      case "wedge":
        expectArity(3, 3);
        pid = a.make_wedge_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), matId);
        break;
      case "gable_roof":
        expectArity(3, 3);
        pid = a.make_gable_roof_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), matId);
        break;
      case "gear_wheel": {
        expectArity(3, 4);
        const teeth = ca.positional[3] ? Math.round(ca.num(3)) : 12;
        pid = a.make_gear_wheel_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), teeth, matId);
        break;
      }
      case "bushing": {
        // make_bushing_part(name_id, grounded, r_in, r_out, r_flange, boss_len, flange_thick, segs, mat_id)
        expectArity(5, 6);
        const segs = ca.positional[5] ? Math.round(ca.num(5)) : 32;
        pid = a.make_bushing_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), ca.num(4), segs, matId);
        break;
      }
      case "pin": {
        // make_pin_part(name_id, grounded, r_shank, r_head, head_thick, pin_len, segs, mat_id)
        expectArity(4, 5);
        const segs = ca.positional[4] ? Math.round(ca.num(4)) : 32;
        pid = a.make_pin_part(nameId, grounded, ca.num(0), ca.num(1), ca.num(2), ca.num(3), segs, matId);
        break;
      }
      default:
        throw new Error(`Line ${item.line}: unknown primitive '${primCall.name}'`);
    }

    for (const paint of localPaints) {
      a.retag_face_material(pid, paint.tagId, paint.matId);
    }
    for (const mv of localMoves) {
      a.transform_part_local(pid, mv.dx, mv.dy, mv.dz, mv.rx, mv.ry, mv.rz);
    }

    partIds.set(partName, pid);
    partNames[pid] = partName;
    partMeta[pid] = { name: partName, primitive: primCall.name, material: MATERIALS[matId]?.name ?? "unknown", grounded: grounded === 1 };

    for (const m of partMates) pendingMates.push({ ...m, childPid: pid, childName: partName });
    for (const bc of partBores) pendingBoreChecks.push({ ...bc, childPid: pid, childName: partName });
  }

  // Fail-fast capacity & frame validation before solve_mates / verify_all_gates.
  if (pendingMates.length > 64) {
    throw new Error(`Exceeded maximum 64 mate constraints in kernel.hull (got ${pendingMates.length})`);
  }
  if (pendingBoreChecks.length > 16) {
    throw new Error(`Exceeded maximum 16 bore checks in kernel.hull (got ${pendingBoreChecks.length})`);
  }

  // Register mate constraints and bore checks.
  for (const m of pendingMates) {
    if (!partIds.has(m.parentName)) {
      throw new Error(`Line ${m.line}: mate references unknown parent part '${m.parentName}'`);
    }
    const parentPid = partIds.get(m.parentName);
    if (a.find_frame(parentPid, m.parentTag) < 0) {
      throw new Error(`Line ${m.line}: parent part '${m.parentName}' has no semantic frame for tag '${SEMANTIC_TAGS[m.parentTag]?.name ?? m.parentTag}'`);
    }
    if (a.find_frame(m.childPid, m.selfTag) < 0) {
      throw new Error(`Line ${m.line}: child part '${m.childName}' has no semantic frame for tag '${SEMANTIC_TAGS[m.selfTag]?.name ?? m.selfTag}'`);
    }
    a.add_mate_constraint(
      parentPid,
      m.parentTag,
      m.childPid,
      m.selfTag,
      m.kind,
      m.offset[0],
      m.offset[1],
      m.offset[2],
      m.rot[0],
      m.rot[1],
      m.rot[2]
    );
  }
  for (const bc of pendingBoreChecks) {
    if (!partIds.has(bc.parentName)) {
      throw new Error(`Line ${bc.line}: bore_check references unknown parent part '${bc.parentName}'`);
    }
    const outerPid = partIds.get(bc.parentName);
    if (a.find_frame(outerPid, bc.outerTag) < 0) {
      throw new Error(`Line ${bc.line}: bore_check outer part '${bc.parentName}' has no semantic frame for tag '${SEMANTIC_TAGS[bc.outerTag]?.name ?? bc.outerTag}'`);
    }
    if (a.find_frame(bc.childPid, bc.innerTag) < 0) {
      throw new Error(`Line ${bc.line}: bore_check inner part '${bc.childName}' has no semantic frame for tag '${SEMANTIC_TAGS[bc.innerTag]?.name ?? bc.innerTag}'`);
    }
    a.add_bore_check(
      outerPid,
      bc.childPid,
      bc.outerTag,
      bc.innerTag,
      bc.boreR,
      bc.shaftR,
      bc.minClearance,
      bc.segs
    );
  }

  a.solve_mates();
  a.verify_all_gates();
  const evalMs = performance.now() - t0;

  const report = readGateReport(prog, meta.model, meta.unit, evalMs, 0, partNames);

  // Resolve world-space sockets (CAD Z-up + Engine Y-up).
  const frames = prog.tables.Frames;
  const parts = prog.tables.Parts;
  const ks = prog.tables.KernelState;
  const minZ = ks.aabb_min_z[0];
  const sockets = socketDefs.map((s) => {
    const pid = partIds.get(s.partName);
    if (pid === undefined) throw new Error(`Socket '${s.name}' references unknown part '${s.partName}'`);
    const fi = a.find_frame(pid, s.tagId);
    if (fi < 0) throw new Error(`Socket '${s.name}': part '${s.partName}' has no frame for tag '${s.tagName}'`);
    const ox = frames.ox[fi] + frames.xx[fi] * s.offset[0] + frames.yx[fi] * s.offset[1] + frames.zx[fi] * s.offset[2];
    const oy = frames.oy[fi] + frames.xy[fi] * s.offset[0] + frames.yy[fi] * s.offset[1] + frames.zy[fi] * s.offset[2];
    const oz = frames.oz[fi] + frames.xz[fi] * s.offset[0] + frames.yz[fi] * s.offset[1] + frames.zz[fi] * s.offset[2];
    const nx = frames.zx[fi], ny = frames.zy[fi], nz = frames.zz[fi];
    return {
      name: s.name,
      part: s.partName,
      tag: SEMANTIC_TAGS[s.tagId]?.name ?? s.tagName,
      positionCad: [Number(ox.toFixed(5)), Number(oy.toFixed(5)), Number(oz.toFixed(5))],
      normalCad: [Number(nx.toFixed(5)), Number(ny.toFixed(5)), Number(nz.toFixed(5))],
      // Engine Y-up grounded at y=0: (x, z - minZ, -y)
      positionEngine: [Number(ox.toFixed(5)), Number((oz - minZ).toFixed(5)), Number((-oy).toFixed(5))],
      normalEngine: [Number(nx.toFixed(5)), Number(nz.toFixed(5)), Number((-ny).toFixed(5))],
    };
  });

  // Resolve fitted AssetColliderMetadata in Engine Y-up grounded space (minY == 0).
  const colliders = [];
  const effectiveColliders = colliderDefs.length > 0 ? colliderDefs : [{ kind: "box", target: "auto", name: `${meta.model}_bounds` }];
  for (const cd of effectiveColliders) {
    let bx0, by0, bz0, bx1, by1, bz1;
    if (cd.target === "auto") {
      bx0 = ks.aabb_min_x[0]; by0 = ks.aabb_min_y[0]; bz0 = ks.aabb_min_z[0];
      bx1 = ks.aabb_max_x[0]; by1 = ks.aabb_max_y[0]; bz1 = ks.aabb_max_z[0];
    } else {
      const pid = partIds.get(cd.target);
      if (pid === undefined) throw new Error(`Collider '${cd.name}' references unknown part '${cd.target}'`);
      bx0 = parts.min_x[pid]; by0 = parts.min_y[pid]; bz0 = parts.min_z[pid];
      bx1 = parts.max_x[pid]; by1 = parts.max_y[pid]; bz1 = parts.max_z[pid];
    }
    // Engine Y-up grounded: ex in [bx0, bx1], ey in [bz0 - minZ, bz1 - minZ], ez in [-by1, -by0]
    const cx = (bx0 + bx1) * 0.5;
    const cy = (bz0 + bz1) * 0.5 - minZ;
    const cz = -(by0 + by1) * 0.5;
    const hx = Math.max(0.001, (bx1 - bx0) * 0.5);
    const hy = Math.max(0.001, (bz1 - bz0) * 0.5);
    const hz = Math.max(0.001, (by1 - by0) * 0.5);
    if (cd.kind === "box") {
      colliders.push({
        name: cd.name,
        kind: "box",
        center: [Number(cx.toFixed(5)), Number(cy.toFixed(5)), Number(cz.toFixed(5))],
        halfExtents: [Number(hx.toFixed(5)), Number(hy.toFixed(5)), Number(hz.toFixed(5))],
      });
    } else if (cd.kind === "sphere") {
      colliders.push({
        name: cd.name,
        kind: "sphere",
        center: [Number(cx.toFixed(5)), Number(cy.toFixed(5)), Number(cz.toFixed(5))],
        radius: Number(Math.hypot(hx, hy, hz).toFixed(5)),
      });
    } else if (cd.kind === "capsule") {
      const radius = Math.max(hx, hz);
      const halfHeight = Math.max(0.001, hy - radius);
      colliders.push({
        name: cd.name,
        kind: "capsule",
        center: [Number(cx.toFixed(5)), Number(cy.toFixed(5)), Number(cz.toFixed(5))],
        radius: Number(radius.toFixed(5)),
        halfHeight: Number(halfHeight.toFixed(5)),
      });
    }
  }

  // Enrich part list with per-part AABBs and materials.
  const enrichedParts = report.part_list.map((p) => {
    const i = p.index;
    return {
      ...p,
      primitive: partMeta[i]?.primitive ?? "custom",
      material: partMeta[i]?.material ?? "unknown",
      grounded: partMeta[i]?.grounded ?? false,
      aabb_cad: {
        min: [Number(parts.min_x[i].toFixed(5)), Number(parts.min_y[i].toFixed(5)), Number(parts.min_z[i].toFixed(5))],
        max: [Number(parts.max_x[i].toFixed(5)), Number(parts.max_y[i].toFixed(5)), Number(parts.max_z[i].toFixed(5))],
      },
    };
  });

  // Mate graph for inspect()
  const mateGraph = pendingMates.map((m) => ({
    parent: m.parentName,
    parentTag: SEMANTIC_TAGS[m.parentTag]?.name ?? String(m.parentTag),
    child: m.childName,
    childTag: SEMANTIC_TAGS[m.selfTag]?.name ?? String(m.selfTag),
    offset: m.offset,
    rot: m.rot,
  }));

  return {
    meta,
    params,
    resolvedParams,
    partNames,
    minZ,
    report: {
      ...report,
      part_list: enrichedParts,
    },
    semanticTags: computeSemanticTagCounts(prog),
    sockets,
    colliders,
    mateGraph,
    sceneCfg: {
      unit: meta.unit,
      unitScale: meta.unit === "mm" ? 1000.0 : 1.0,
      views: defaultViewsForUnit(meta.unit),
    },
  };
}
