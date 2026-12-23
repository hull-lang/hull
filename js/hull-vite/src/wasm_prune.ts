/**
 * Build-time usage analysis and `.hull?wasm` bundle pruning for `@hull-lang/vite`.
 *
 * Uses an inverted whitelist over Rollup/Rolldown ESTree ASTs across every non-hull
 * module in a `vite build` graph: `.actions`/`.exports` references are considered static
 * ONLY in direct static property access or non-rest static destructuring. Every other
 * context, alias re-assignment, escape, `wasmUrl`/`WASM_BYTES`/`WASM_MODULE` import,
 * dynamic program indexing, `eval`, or public entry export fails open.
 */

export type HullKeepExportsSpec =
  | readonly string[]
  | Readonly<Record<string, readonly string[]>>;

export function isKeepList(spec: HullKeepExportsSpec): spec is readonly string[] {
  return Array.isArray(spec);
}

export interface HullTreeShakeWasmOptions {
  /**
   * Explicit Wasm export names to retain (overrides automatic action usage inference).
   * - `readonly string[]`: intersected with each `.hull?wasm` module's exports; fails closed
   *   if any listed export name matches zero modules in the build.
   * - `Record<string, readonly string[]>`: per-module export allowlist keyed by path or
   *   path suffix (e.g. `{ "sim.hull": ["step"], "other.hull": ["tick"] }`).
   */
  readonly keep?: HullKeepExportsSpec;
  /** Strip embedded SIMD128 kernel payload when unused, or force with boolean. */
  readonly stripSimd?: boolean;
  /** Strip `HULL_LAYOUT.tables[T].columns` reflection metadata from `program.js`. */
  readonly stripColumns?: boolean;
}

export type HullTreeShakeWasmConfig = boolean | HullTreeShakeWasmOptions;

export interface ProgramBridgeMeta {
  readonly buildHash: string | null;
  readonly simdB64: string;
  readonly knownExports: readonly string[];
}

export interface BundleUsageState {
  usesSimd: boolean;
  hasDynamicActions: boolean;
  readonly referencedNames: Set<string>;
}

export function createBundleUsageState(): BundleUsageState {
  return {
    usesSimd: false,
    hasDynamicActions: false,
    referencedNames: new Set<string>(),
  };
}

export interface NormalizedTreeShakeConfig {
  readonly enabled: boolean;
  readonly keep: HullKeepExportsSpec | undefined;
  readonly stripSimd: boolean | undefined;
  readonly stripColumns: boolean;
  readonly hasExplicitFlags: boolean;
}

export function normalizeTreeShakeConfig(
  cfg: HullTreeShakeWasmConfig | undefined,
): NormalizedTreeShakeConfig {
  if (cfg === false) {
    return {
      enabled: false,
      keep: undefined,
      stripSimd: false,
      stripColumns: false,
      hasExplicitFlags: false,
    };
  }
  if (cfg === undefined || cfg === true) {
    return {
      enabled: true,
      keep: undefined,
      stripSimd: undefined,
      stripColumns: false,
      hasExplicitFlags: false,
    };
  }
  if (cfg.keep !== undefined) {
    if (isKeepList(cfg.keep)) {
      if (cfg.keep.length === 0 || cfg.keep.some((s) => s.trim().length === 0)) {
        throw new Error(
          "[hull-vite] `shakeWasm.keep` must be a non-empty list of export names (use `shakeWasm: true` for automatic mode).",
        );
      }
    } else {
      const entries = Object.entries(cfg.keep);
      if (entries.length === 0) {
        throw new Error(
          "[hull-vite] `shakeWasm.keep` map must contain at least one module entry.",
        );
      }
      for (const [modKey, names] of entries) {
        if (
          modKey.trim().length === 0 ||
          names.length === 0 ||
          names.some((s) => s.trim().length === 0)
        ) {
          throw new Error(
            `[hull-vite] \`shakeWasm.keep[${JSON.stringify(modKey)}]\` must be a non-empty list of export names.`,
          );
        }
      }
    }
  }
  return {
    enabled: true,
    keep: cfg.keep,
    stripSimd: cfg.stripSimd,
    stripColumns: cfg.stripColumns === true,
    hasExplicitFlags:
      cfg.keep !== undefined || cfg.stripSimd === true || cfg.stripColumns === true,
  };
}

const BUILD_HASH_RE = /\bbuildHash:\s*"([0-9a-f]{16})"/;
const SIMD_B64_RE = /^const _simdB64 = "([^"]*)";/m;
const ACTIONS_BLOCK_RE = /\bconst actions = \{\r?\n([\s\S]*?)\r?\n  \};/;
const ACTION_KEY_RE = /^\s+([A-Za-z_][A-Za-z0-9_]*):/gm;

export function parseProgramBridgeMeta(jsSrc: string): ProgramBridgeMeta {
  const hashMatch = BUILD_HASH_RE.exec(jsSrc);
  const simdMatch = SIMD_B64_RE.exec(jsSrc);
  const blockMatch = ACTIONS_BLOCK_RE.exec(jsSrc);
  const knownExports: string[] = [];
  if (blockMatch && blockMatch[1]) {
    ACTION_KEY_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = ACTION_KEY_RE.exec(blockMatch[1])) !== null) {
      if (m[1]) knownExports.push(m[1]);
    }
  }
  return {
    buildHash: hashMatch?.[1] ?? null,
    simdB64: simdMatch?.[1] ?? "",
    knownExports,
  };
}

interface AstNode {
  readonly type: string;
  readonly [key: string]: unknown;
}

interface AncestorFrame {
  readonly node: AstNode;
  readonly key: string;
}

function isAstNode(value: unknown): value is AstNode {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value) &&
    "type" in value &&
    typeof value.type === "string"
  );
}

function readStringLiteral(node: unknown): string | null {
  if (!isAstNode(node)) return null;
  if (node.type === "Literal" && typeof node.value === "string") return node.value;
  if (
    node.type === "TemplateLiteral" &&
    Array.isArray(node.expressions) &&
    node.expressions.length === 0 &&
    Array.isArray(node.quasis) &&
    node.quasis.length === 1 &&
    isAstNode(node.quasis[0]) &&
    typeof node.quasis[0].value === "object" &&
    node.quasis[0].value !== null &&
    "cooked" in node.quasis[0].value &&
    typeof node.quasis[0].value.cooked === "string"
  ) {
    return node.quasis[0].value.cooked;
  }
  return null;
}

function readStaticPropName(propNode: unknown, computed: boolean): string | null {
  if (!isAstNode(propNode)) return null;
  if (!computed && propNode.type === "Identifier" && typeof propNode.name === "string") {
    return propNode.name;
  }
  if (computed) return readStringLiteral(propNode);
  return null;
}

function unwrapChain(node: unknown): AstNode | null {
  if (!isAstNode(node)) return null;
  if (node.type === "ChainExpression") return unwrapChain(node.expression);
  return node;
}

function isDirectActionsMember(node: unknown): boolean {
  const n = unwrapChain(node);
  if (!n || n.type !== "MemberExpression") return false;
  const propName = readStaticPropName(n.property, n.computed === true);
  return propName === "actions" || propName === "exports";
}

function isStaticNonRestObjectPattern(pattern: AstNode, state: BundleUsageState): boolean {
  if (pattern.type !== "ObjectPattern" || !Array.isArray(pattern.properties)) return false;
  for (const prop of pattern.properties) {
    if (!isAstNode(prop)) return false;
    if (prop.type === "RestElement") return false;
    if (prop.type !== "Property") return false;
    const keyName = readStaticPropName(prop.key, prop.computed === true);
    if (keyName === null) return false;
    state.referencedNames.add(keyName);
    if (keyName === "simd") state.usesSimd = true;
  }
  return true;
}

function isCreateProgramCall(
  node: unknown,
  createProgramFns: ReadonlySet<string>,
  hullNamespaces: ReadonlySet<string>,
): boolean {
  let n = unwrapChain(node);
  if (n && n.type === "AwaitExpression") n = unwrapChain(n.argument);
  if (!n || n.type !== "CallExpression") return false;
  const callee = unwrapChain(n.callee);
  if (!callee) return false;
  if (callee.type === "Identifier" && typeof callee.name === "string") {
    return createProgramFns.has(callee.name);
  }
  if (callee.type === "MemberExpression") {
    const prop = readStaticPropName(callee.property, callee.computed === true);
    if (
      prop === "createProgram" ||
      prop === "createProgramFromBytes" ||
      prop === "createProgramStreaming"
    ) {
      const obj = unwrapChain(callee.object);
      if (
        obj &&
        obj.type === "Identifier" &&
        typeof obj.name === "string" &&
        hullNamespaces.has(obj.name)
      ) {
        return true;
      }
      return true;
    }
  }
  return false;
}

function walkAst(
  node: AstNode,
  ancestors: AncestorFrame[],
  visit: (node: AstNode, ancestors: readonly AncestorFrame[]) => void,
): void {
  visit(node, ancestors);
  for (const [k, v] of Object.entries(node)) {
    if (k === "type" || k === "start" || k === "end" || k === "loc" || k === "range") continue;
    if (isAstNode(v)) {
      ancestors.push({ node, key: k });
      walkAst(v, ancestors, visit);
      ancestors.pop();
    } else if (Array.isArray(v)) {
      for (const item of v) {
        if (isAstNode(item)) {
          ancestors.push({ node, key: k });
          walkAst(item, ancestors, visit);
          ancestors.pop();
        }
      }
    }
  }
}

function isExportedVariableDeclarator(ancestors: readonly AncestorFrame[]): boolean {
  // Expected chain: ExportNamedDeclaration -> VariableDeclaration -> VariableDeclarator
  for (let i = ancestors.length - 1; i >= 0; i--) {
    const frame = ancestors[i];
    if (!frame) continue;
    if (frame.node.type === "VariableDeclaration") {
      const above = i > 0 ? ancestors[i - 1] : undefined;
      return above?.node.type === "ExportNamedDeclaration";
    }
  }
  return false;
}

function isInsideExportedFunction(ancestors: readonly AncestorFrame[]): boolean {
  for (let i = ancestors.length - 1; i >= 0; i--) {
    const frame = ancestors[i];
    if (!frame) continue;
    if (
      frame.node.type === "ExportNamedDeclaration" ||
      frame.node.type === "ExportDefaultDeclaration"
    ) {
      return true;
    }
  }
  return false;
}

function isIdentifierDeclarationOrKey(node: AstNode, ancestors: readonly AncestorFrame[]): boolean {
  const parentFrame = ancestors[ancestors.length - 1];
  if (!parentFrame) return false;
  const { node: parent, key } = parentFrame;
  if (parent.type === "MemberExpression" && key === "property" && parent.computed !== true) {
    return true;
  }
  if (parent.type === "Property" && key === "key" && parent.computed !== true) {
    return true;
  }
  if (parent.type === "MethodDefinition" && key === "key" && parent.computed !== true) {
    return true;
  }
  if (parent.type === "PropertyDefinition" && key === "key" && parent.computed !== true) {
    return true;
  }
  if (
    (parent.type === "ImportSpecifier" ||
      parent.type === "ImportDefaultSpecifier" ||
      parent.type === "ImportNamespaceSpecifier") &&
    (key === "imported" || key === "local")
  ) {
    return true;
  }
  if (parent.type === "ExportSpecifier" && key === "exported") {
    return true;
  }
  if (parent.type === "LabeledStatement" && key === "label") {
    return true;
  }
  if ((parent.type === "BreakStatement" || parent.type === "ContinueStatement") && key === "label") {
    return true;
  }
  if (parent.type === "FunctionDeclaration" && key === "id") {
    return true;
  }
  if (parent.type === "ClassDeclaration" && key === "id") {
    return true;
  }
  return node.type === "Identifier" && parent.type === "VariableDeclarator" && key === "id";
}

function isSafeActionsPosition(
  isDirectMember: boolean,
  ancestors: readonly AncestorFrame[],
  state: BundleUsageState,
): boolean {
  let idx = ancestors.length - 1;
  while (idx >= 0 && ancestors[idx]?.node.type === "ChainExpression") {
    idx -= 1;
  }
  if (idx < 0) return false;
  const frame = ancestors[idx];
  if (!frame) return false;
  const { node: parent, key } = frame;

  // Safe case 1: static member access (`prog.actions.step` or `prog.actions["step"]`)
  if (parent.type === "MemberExpression" && key === "object") {
    return readStaticPropName(parent.property, parent.computed === true) !== null;
  }

  // Safe case 2: non-exported local variable binding from direct `.actions`/`.exports`
  // (`const a = prog.actions` or `const { step } = prog.actions` with no rest element)
  if (parent.type === "VariableDeclarator" && key === "init") {
    if (!isDirectMember) return false; // `const b = a` (alias of alias) fails open
    if (isExportedVariableDeclarator(ancestors.slice(0, idx))) return false;
    if (!isAstNode(parent.id)) return false;
    if (parent.id.type === "Identifier") return true;
    if (parent.id.type === "ObjectPattern") {
      return isStaticNonRestObjectPattern(parent.id, state);
    }
    return false;
  }

  // Every other AST context (return, arrow body, conditional, logical fallback, array,
  // object literal, class field, default param, call arg, `in`, for-in, spread, export)
  // fails open.
  return false;
}

function isSafeProgramPosition(
  isDirectCall: boolean,
  ancestors: readonly AncestorFrame[],
  state: BundleUsageState,
): boolean {
  let idx = ancestors.length - 1;
  while (
    idx >= 0 &&
    (ancestors[idx]?.node.type === "ChainExpression" ||
      ancestors[idx]?.node.type === "AwaitExpression")
  ) {
    idx -= 1;
  }
  if (idx < 0) return false;
  const frame = ancestors[idx];
  if (!frame) return false;
  const { node: parent, key } = frame;

  // Safe case 1: static member access (`prog.actions`, `prog.tables`, `prog.dispose()`, etc.)
  if (parent.type === "MemberExpression" && key === "object") {
    return readStaticPropName(parent.property, parent.computed === true) !== null;
  }

  // Safe case 2: non-exported local variable binding from direct `createProgram*()` call
  if (parent.type === "VariableDeclarator" && key === "init") {
    if (!isDirectCall) return false; // `const p2 = prog` fails open
    if (isExportedVariableDeclarator(ancestors.slice(0, idx))) return false;
    if (!isAstNode(parent.id)) return false;
    if (parent.id.type === "Identifier") return true;
    if (parent.id.type === "ObjectPattern") {
      return isStaticNonRestObjectPattern(parent.id, state);
    }
    return false;
  }

  // Safe case 3: direct assignment of `createProgram*()` call into a local identifier
  if (parent.type === "AssignmentExpression" && key === "right") {
    return isDirectCall && isAstNode(parent.left) && parent.left.type === "Identifier";
  }

  // Every other context (`Object.values(prog)`, `call(prog, ...)`, `return { prog }`,
  // `return createProgramStreaming()`, `prog[k]`, `[prog]`, etc.) fails open.
  return false;
}

const FAIL_OPEN_HULL_IMPORTS: ReadonlySet<string> = new Set([
  "wasmUrl",
  "WASM_BYTES",
  "WASM_MODULE",
]);

function isHullWasmSpecifier(spec: string | null): boolean {
  if (spec === null) return false;
  const qIdx = spec.indexOf("?");
  if (qIdx < 0) return false;
  if (!spec.slice(0, qIdx).endsWith(".hull")) return false;
  return new URLSearchParams(spec.slice(qIdx + 1)).has("wasm");
}

/**
 * Walks a parsed ESTree Program AST for a non-hull JS module and updates `state`.
 * Fails open on any dynamic indexing, unwhitelisted `.actions`/`.exports` context,
 * direct `wasmUrl`/`WASM_BYTES`/`WASM_MODULE` import, `eval`/`new Function`, or
 * entry-level program escape.
 */
export function analyzeModuleAst(
  ast: unknown,
  state: BundleUsageState,
  opts?: { readonly isEntry?: boolean },
): void {
  if (!isAstNode(ast)) {
    state.hasDynamicActions = true;
    state.usesSimd = true;
    return;
  }

  const isEntry = opts?.isEntry === true;
  const actionAliases = new Set<string>();
  const actionDeclNodes = new Set<AstNode>();
  const handledActionPatterns = new Set<AstNode>();
  const programVars = new Set<string>();
  const programDeclNodes = new Set<AstNode>();
  const hullNamespaces = new Set<string>();
  const createProgramFns = new Set<string>([
    "createProgram",
    "createProgramFromBytes",
    "createProgramStreaming",
  ]);

  // Pass 1: collect imports, exports, program variables, and local `.actions`/`.exports` aliases.
  walkAst(ast, [], (node, ancestors) => {
    switch (node.type) {
      case "ImportDeclaration": {
        const src = readStringLiteral(node.source);
        const isHullWasm = isHullWasmSpecifier(src);
        if (!isHullWasm || !Array.isArray(node.specifiers)) break;
        for (const spec of node.specifiers) {
          if (!isAstNode(spec)) continue;
          if (spec.type === "ImportSpecifier" && isAstNode(spec.imported) && isAstNode(spec.local)) {
            const imported = readStaticPropName(spec.imported, false);
            const local = typeof spec.local.name === "string" ? spec.local.name : null;
            if (imported === "SIMD_WASM_BYTES") state.usesSimd = true;
            if (imported !== null && FAIL_OPEN_HULL_IMPORTS.has(imported)) {
              state.hasDynamicActions = true;
              state.usesSimd = true;
            }
            if (
              local !== null &&
              (imported === "createProgram" ||
                imported === "createProgramFromBytes" ||
                imported === "createProgramStreaming")
            ) {
              createProgramFns.add(local);
            }
          } else if (spec.type === "ImportNamespaceSpecifier" && isAstNode(spec.local)) {
            if (typeof spec.local.name === "string") hullNamespaces.add(spec.local.name);
          }
        }
        break;
      }
      case "ExportAllDeclaration":
      case "ExportNamedDeclaration": {
        const src = readStringLiteral(node.source);
        if (isHullWasmSpecifier(src)) {
          state.hasDynamicActions = true;
          state.usesSimd = true;
        }
        break;
      }
      case "VariableDeclarator": {
        const id = node.id;
        const init = node.init;
        if (!isAstNode(id)) break;
        const exported = isExportedVariableDeclarator(ancestors);
        if (isCreateProgramCall(init, createProgramFns, hullNamespaces)) {
          if (id.type === "Identifier" && typeof id.name === "string") {
            programVars.add(id.name);
            programDeclNodes.add(id);
            if (exported) {
              state.hasDynamicActions = true;
              state.usesSimd = true;
            }
          } else if (id.type === "ObjectPattern") {
            if (exported) {
              state.hasDynamicActions = true;
              state.usesSimd = true;
            }
            if (!isStaticNonRestObjectPattern(id, state)) {
              state.hasDynamicActions = true;
              state.usesSimd = true;
            }
          }
        }
        if (isDirectActionsMember(init) && id.type === "Identifier" && typeof id.name === "string") {
          if (!exported) {
            actionAliases.add(id.name);
            actionDeclNodes.add(id);
          } else {
            state.hasDynamicActions = true;
          }
        }
        if (id.type === "ObjectPattern" && Array.isArray(id.properties)) {
          handledActionPatterns.add(id);
          for (const prop of id.properties) {
            if (!isAstNode(prop) || prop.type !== "Property") continue;
            const keyName = readStaticPropName(prop.key, prop.computed === true);
            if (keyName === "actions" || keyName === "exports") {
              const val = prop.value;
              if (isAstNode(val) && val.type === "Identifier" && typeof val.name === "string") {
                if (exported) {
                  state.hasDynamicActions = true;
                } else {
                  actionAliases.add(val.name);
                  actionDeclNodes.add(val);
                }
              } else if (isAstNode(val) && val.type === "ObjectPattern") {
                if (exported || !isStaticNonRestObjectPattern(val, state)) {
                  state.hasDynamicActions = true;
                }
              } else {
                state.hasDynamicActions = true;
              }
            }
          }
        }
        break;
      }
      case "AssignmentExpression": {
        if (
          isCreateProgramCall(node.right, createProgramFns, hullNamespaces) &&
          isAstNode(node.left) &&
          node.left.type === "Identifier" &&
          typeof node.left.name === "string"
        ) {
          programVars.add(node.left.name);
          programDeclNodes.add(node.left);
        }
        break;
      }
      default:
        break;
    }
  });

  // Pass 2: collect static property names and apply inverted fail-open checks.
  walkAst(ast, [], (node, ancestors) => {
    switch (node.type) {
      case "Identifier": {
        if (node.name === "SIMD_WASM_BYTES") state.usesSimd = true;
        if (
          actionDeclNodes.has(node) ||
          programDeclNodes.has(node) ||
          isIdentifierDeclarationOrKey(node, ancestors)
        ) {
          break;
        }
        if (typeof node.name === "string" && actionAliases.has(node.name)) {
          if (!isSafeActionsPosition(false, ancestors, state)) {
            state.hasDynamicActions = true;
          }
        }
        if (typeof node.name === "string" && programVars.has(node.name)) {
          if (!isSafeProgramPosition(false, ancestors, state)) {
            state.hasDynamicActions = true;
            state.usesSimd = true;
          }
        }
        if (
          isEntry &&
          typeof node.name === "string" &&
          programVars.has(node.name) &&
          isInsideExportedFunction(ancestors)
        ) {
          const parentFrame = ancestors[ancestors.length - 1];
          if (
            parentFrame &&
            (parentFrame.node.type === "ReturnStatement" ||
              (parentFrame.node.type === "ArrowFunctionExpression" &&
                parentFrame.key === "body") ||
              parentFrame.node.type === "ExportDefaultDeclaration" ||
              parentFrame.node.type === "ExportSpecifier")
          ) {
            state.hasDynamicActions = true;
            state.usesSimd = true;
          }
        }
        break;
      }
      case "MemberExpression": {
        const computed = node.computed === true;
        const propName = readStaticPropName(node.property, computed);
        if (propName !== null) {
          state.referencedNames.add(propName);
          if (propName === "simd" || propName === "SIMD_WASM_BYTES") state.usesSimd = true;
          if (FAIL_OPEN_HULL_IMPORTS.has(propName)) {
            state.hasDynamicActions = true;
            state.usesSimd = true;
          }
        } else if (computed) {
          const obj = unwrapChain(node.object);
          const isProgOrNs =
            (obj !== null &&
              obj.type === "Identifier" &&
              typeof obj.name === "string" &&
              (programVars.has(obj.name) || hullNamespaces.has(obj.name))) ||
            isCreateProgramCall(obj, createProgramFns, hullNamespaces);
          if (isProgOrNs) {
            state.hasDynamicActions = true;
            state.usesSimd = true;
          }
        }
        if (propName === "actions" || propName === "exports") {
          if (!isSafeActionsPosition(true, ancestors, state)) {
            state.hasDynamicActions = true;
          }
        }
        break;
      }
      case "ObjectPattern": {
        const isUnhandledPattern = !handledActionPatterns.has(node);
        if (Array.isArray(node.properties)) {
          for (const prop of node.properties) {
            if (!isAstNode(prop) || prop.type !== "Property") continue;
            const keyName = readStaticPropName(prop.key, prop.computed === true);
            if (keyName !== null) {
              state.referencedNames.add(keyName);
              if (keyName === "simd" || keyName === "SIMD_WASM_BYTES") state.usesSimd = true;
              if (FAIL_OPEN_HULL_IMPORTS.has(keyName)) {
                state.hasDynamicActions = true;
                state.usesSimd = true;
              }
              if (isUnhandledPattern && (keyName === "actions" || keyName === "exports")) {
                state.hasDynamicActions = true;
              }
            }
          }
        }
        break;
      }
      case "CallExpression": {
        if (
          isAstNode(node.callee) &&
          node.callee.type === "Identifier" &&
          node.callee.name === "eval"
        ) {
          state.hasDynamicActions = true;
          state.usesSimd = true;
        }
        if (isCreateProgramCall(node, createProgramFns, hullNamespaces)) {
          if (!isSafeProgramPosition(true, ancestors, state)) {
            state.hasDynamicActions = true;
            state.usesSimd = true;
          }
        }
        break;
      }
      case "NewExpression": {
        if (
          isAstNode(node.callee) &&
          node.callee.type === "Identifier" &&
          node.callee.name === "Function"
        ) {
          state.hasDynamicActions = true;
          state.usesSimd = true;
        }
        break;
      }
      default:
        break;
    }
  });
}

/**
 * Replaces an exact quoted string literal (`"..."`, `'...'`, or `` `...` ``) in JS source.
 */
export function replaceQuotedLiteral(code: string, target: string, replacement: string): string {
  if (target.length === 0) return code;
  return code
    .replaceAll(`"${target}"`, `"${replacement}"`)
    .replaceAll(`'${target}'`, `'${replacement}'`)
    .replaceAll(`\`${target}\``, `\`${replacement}\``);
}

export const HULL_PUBLIC_ENTRY_EXPORTS: ReadonlySet<string> = new Set([
  "createProgram",
  "createProgramFromBytes",
  "createProgramStreaming",
  "WASM_BYTES",
  "WASM_MODULE",
  "SIMD_WASM_BYTES",
  "wasmUrl",
]);
