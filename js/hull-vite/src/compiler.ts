import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  accessSync,
  chmodSync,
  constants,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { basename, delimiter, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const HULL_VERSION_RE = /^v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/;

export interface PackageMetadata {
  readonly version: string;
  readonly hullVersion: string;
}

export function readPackageMetadata(pkgDir: string = resolve(__dirname, "..")): PackageMetadata {
  const pkgPath = resolve(pkgDir, "package.json");
  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(pkgPath, "utf8"));
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to read @hull-lang/vite package.json at ${pkgPath}: ${detail}`);
  }
  if (typeof raw !== "object" || raw === null) {
    throw new Error(`Invalid package.json at ${pkgPath}: expected a JSON object.`);
  }
  if (!("version" in raw) || typeof raw.version !== "string" || raw.version.trim().length === 0) {
    throw new Error(`Invalid package.json at ${pkgPath}: missing non-empty string "version".`);
  }
  if (
    !("hullVersion" in raw) ||
    typeof raw.hullVersion !== "string" ||
    raw.hullVersion.trim().length === 0
  ) {
    throw new Error(`Invalid package.json at ${pkgPath}: missing non-empty string "hullVersion".`);
  }
  return {
    version: raw.version.trim(),
    hullVersion: normalizeHullVersion(raw.hullVersion.trim()),
  };
}

export function normalizeHullVersion(rawVersion: string): string {
  if (!HULL_VERSION_RE.test(rawVersion)) {
    throw new Error(
      `Invalid HULL_VERSION "${rawVersion}". Expected semver matching /^v?\\d+\\.\\d+\\.\\d+(?:-[0-9A-Za-z.-]+)?$/.`,
    );
  }
  const normalized = rawVersion.startsWith("v") ? rawVersion.slice(1) : rawVersion;
  if (normalized.includes("..")) {
    throw new Error(`Invalid HULL_VERSION "${rawVersion}": path traversal segments are forbidden.`);
  }
  return normalized;
}

const PACKAGE_META = readPackageMetadata();

function isExecutableFile(filePath: string): boolean {
  try {
    if (!statSync(filePath).isFile()) return false;
    accessSync(filePath, constants.X_OK);
    return true;
  } catch {
    return false;
  }
}

function isRosettaTranslated(): boolean {
  try {
    const out = execFileSync("sysctl", ["-n", "sysctl.proc_translated"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "ignore"],
    }).trim();
    return out === "1";
  } catch {
    return false;
  }
}

function resolveReleaseTarget(platform: NodeJS.Platform, arch: string): string {
  if (platform === "darwin" && arch === "arm64") return "aarch64-macos";
  if (platform === "darwin" && arch === "x64" && isRosettaTranslated()) return "aarch64-macos";
  if (platform === "linux" && arch === "x64") return "x86_64-linux";
  if (platform === "linux" && arch === "arm64") return "aarch64-linux";
  throw new Error(
    `Unsupported platform for automatic \`hull\` binary download: ${platform}/${arch}. ` +
      `Supported targets: darwin/arm64 (aarch64-macos, incl. Rosetta), linux/x64 (x86_64-linux), linux/arm64 (aarch64-linux). ` +
      `Build from source with Zig 0.16 or set HULL_BIN.`,
  );
}

function parseExpectedSha256(sumsText: string, archiveName: string): string | null {
  for (const rawLine of sumsText.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (line.length === 0 || line.startsWith("#")) continue;
    const match = /^([0-9a-fA-F]{64})\s+\*?(.+)$/.exec(line);
    if (!match) continue;
    const hex = match[1];
    const fileCol = match[2]?.trim();
    if (hex && fileCol === archiveName) {
      return hex.toLowerCase();
    }
  }
  return null;
}

function validateArchiveEntries(archivePath: string, archiveName: string): void {
  const listing = execFileSync("tar", ["-tzf", archivePath], {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "pipe"],
  });
  const entries = listing
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (entries.length !== 1) {
    throw new Error(
      `Refusing to extract ${archiveName}: expected exactly 1 member ("hull"), found ${entries.length}.`,
    );
  }
  const entry = entries[0] ?? "";
  if (
    entry.startsWith("/") ||
    entry.includes("..") ||
    (entry !== "hull" && entry !== "./hull")
  ) {
    throw new Error(
      `Refusing to extract ${archiveName}: unexpected archive entry ${JSON.stringify(entry)} (expected "hull").`,
    );
  }
}

export function validateReleaseBaseUrl(
  rawUrl: string,
  allowLoopbackHttp: boolean = false,
): string {
  if (rawUrl.length === 0 || /\s/.test(rawUrl) || rawUrl.startsWith("-")) {
    throw new Error(
      `Invalid HULL_RELEASE_BASE_URL ${JSON.stringify(rawUrl)}: must be an https:// URL with no whitespace or leading "-".`,
    );
  }
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error(
      `Invalid HULL_RELEASE_BASE_URL ${JSON.stringify(rawUrl)}: must be a valid https:// URL.`,
    );
  }
  const isHttps = parsed.protocol === "https:";
  const isAllowedLoopbackHttp =
    allowLoopbackHttp &&
    parsed.protocol === "http:" &&
    (parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost" || parsed.hostname === "[::1]");
  if (!isHttps && !isAllowedLoopbackHttp) {
    throw new Error(
      `Invalid HULL_RELEASE_BASE_URL ${JSON.stringify(rawUrl)}: only https:// URLs are permitted.`,
    );
  }
  let end = rawUrl.length;
  while (end > 0 && rawUrl.charCodeAt(end - 1) === 47) {
    end -= 1;
  }
  return rawUrl.slice(0, end);
}

function isInstalledPackageDir(dirPath: string = __dirname): boolean {
  const resolved = resolve(dirPath);
  return resolved.includes("/node_modules/") || resolved.includes("\\node_modules\\");
}

function downloadVerifiedHullBin(
  version: string,
  cachedBin: string,
  allowLoopbackHttp: boolean = false,
): string {
  const target = resolveReleaseTarget(process.platform, process.arch);
  const archiveName = `hull-${target}.tar.gz`;
  const rawBaseUrl =
    process.env.HULL_RELEASE_BASE_URL ??
    `https://github.com/hull-lang/hull/releases/download/v${version}`;
  const baseUrl = validateReleaseBaseUrl(rawBaseUrl, allowLoopbackHttp);
  const curlProtoArgs =
    allowLoopbackHttp && baseUrl.startsWith("http://")
      ? ["--proto", "=http"]
      : ["--proto", "=https", "--tlsv1.2"];

  const binDir = dirname(cachedBin);
  mkdirSync(binDir, { recursive: true });
  const tmpDir = mkdtempSync(join(binDir, ".hull-dl-"));

  try {
    const archivePath = join(tmpDir, archiveName);
    const sumsPath = join(tmpDir, "SHA256SUMS.txt");

    execFileSync(
      "curl",
      ["-fsSL", ...curlProtoArgs, "-o", archivePath, "--", `${baseUrl}/${archiveName}`],
      {
        stdio: ["ignore", "pipe", "pipe"],
      },
    );
    execFileSync(
      "curl",
      ["-fsSL", ...curlProtoArgs, "-o", sumsPath, "--", `${baseUrl}/SHA256SUMS.txt`],
      {
        stdio: ["ignore", "pipe", "pipe"],
      },
    );

    const sumsText = readFileSync(sumsPath, "utf8");
    const expectedHex = parseExpectedSha256(sumsText, archiveName);
    if (!expectedHex) {
      throw new Error(
        `Failed to verify ${archiveName}: SHA256SUMS.txt at ${baseUrl}/SHA256SUMS.txt does not contain an entry for ${archiveName}.`,
      );
    }

    const actualHex = createHash("sha256")
      .update(readFileSync(archivePath))
      .digest("hex")
      .toLowerCase();
    if (actualHex !== expectedHex) {
      throw new Error(
        `SHA-256 verification failed for ${archiveName}: expected ${expectedHex}, got ${actualHex}.`,
      );
    }

    validateArchiveEntries(archivePath, archiveName);

    execFileSync(
      "tar",
      ["--no-same-owner", "--no-same-permissions", "-xzf", archivePath, "-C", tmpDir],
      {
        stdio: ["ignore", "pipe", "pipe"],
      },
    );

    const extractedBin = join(tmpDir, "hull");
    let extractedStat;
    try {
      extractedStat = lstatSync(extractedBin);
    } catch {
      throw new Error(`Downloaded archive ${archiveName} did not contain a \`hull\` binary.`);
    }
    if (!extractedStat.isFile()) {
      throw new Error(
        `Refusing to install ${archiveName}: extracted \`hull\` entry is not a regular file (symlinks and special files are rejected).`,
      );
    }

    chmodSync(extractedBin, 0o755);
    renameSync(extractedBin, cachedBin);
    return cachedBin;
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

export type HullQueryTarget = "wasm" | "canvas" | "sim" | "structs" | "compute" | "render";

export interface ParsedHullId {
  readonly filePath: string;
  readonly target: HullQueryTarget;
}

export interface CompiledHullResult {
  readonly target: HullQueryTarget;
  readonly outDir: string;
  readonly cacheKey: string;
  readonly jsPath: string;
  readonly dtsPath: string | null;
  readonly wasmPath: string | null;
  readonly wgslPath: string | null;
  readonly wgslStructsPath: string | null;
  readonly wgslComputePath: string | null;
  readonly wgslRenderPath: string | null;
  readonly deps: readonly string[];
  readonly warnings: readonly string[];
}

export function parseHullImportId(id: string): ParsedHullId | null {
  const qIdx = id.indexOf("?");
  if (qIdx < 0) return null;
  const filePath = id.slice(0, qIdx);
  if (!filePath.endsWith(".hull")) return null;
  const rawQuery = id.slice(qIdx + 1);
  const params = new URLSearchParams(rawQuery);
  if (params.has("wasm")) return { filePath, target: "wasm" };
  if (params.has("canvas")) return { filePath, target: "canvas" };
  if (params.has("gpu")) {
    throw new Error(
      `[hull-vite] \`.hull?gpu\` was renamed to \`.hull?canvas\` (in ${id}). Update the import query to \`?canvas\`.`,
    );
  }
  if (params.has("sim")) return { filePath, target: "sim" };
  if (params.has("structs")) return { filePath, target: "structs" };
  if (params.has("compute")) return { filePath, target: "compute" };
  if (params.has("render")) return { filePath, target: "render" };
  return null;
}

export interface ResolveHullBinOptions {
  readonly moduleDir?: string;
  readonly allowLoopbackHttp?: boolean;
}

export function resolveHullBin(
  root: string,
  explicit?: string,
  options?: ResolveHullBinOptions,
): string {
  if (explicit !== undefined) {
    const resolvedExplicit = resolve(explicit);
    if (explicit.length === 0 || !isExecutableFile(resolvedExplicit)) {
      throw new Error(
        `Configured hullBin is not an executable regular file: ${JSON.stringify(explicit)} (resolved: ${resolvedExplicit}).`,
      );
    }
    return resolvedExplicit;
  }

  const envBin = process.env.HULL_BIN;
  if (envBin !== undefined && envBin.length > 0) {
    const resolvedEnv = resolve(envBin);
    if (!isExecutableFile(resolvedEnv)) {
      throw new Error(
        `HULL_BIN is not an executable regular file: ${JSON.stringify(envBin)} (resolved: ${resolvedEnv}).`,
      );
    }
    return resolvedEnv;
  }

  // Only walk CWD/ancestors for local Zig builds when running from a source checkout
  // (never when installed inside node_modules, to prevent untrusted-repo binary hijacking).
  if (!isInstalledPackageDir(options?.moduleDir ?? __dirname)) {
    let cur = resolve(root);
    for (let depth = 0; depth <= 6; depth++) {
      const monorepoCandidate = resolve(cur, "zig-out", "bin", "hull");
      if (isExecutableFile(monorepoCandidate)) return monorepoCandidate;
      const siblingCandidate = resolve(cur, "hull", "zig-out", "bin", "hull");
      if (isExecutableFile(siblingCandidate)) return siblingCandidate;
      const parent = dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
  }

  // Fallback to `hull` on PATH
  const pathEnv = process.env.PATH ?? "";
  for (const dir of pathEnv.split(delimiter)) {
    if (!dir) continue;
    const candidate = resolve(dir, "hull");
    if (isExecutableFile(candidate)) return candidate;
  }

  // Cached release binary
  const version =
    process.env.HULL_VERSION && process.env.HULL_VERSION.length > 0
      ? normalizeHullVersion(process.env.HULL_VERSION)
      : PACKAGE_META.hullVersion;
  const cacheDir =
    process.env.HULL_CACHE_DIR && process.env.HULL_CACHE_DIR.length > 0
      ? resolve(process.env.HULL_CACHE_DIR)
      : resolve(homedir(), ".cache", "hull");
  const cachedBin = resolve(cacheDir, "bin", version, "hull");
  if (isExecutableFile(cachedBin)) return cachedBin;

  if (process.env.HULL_NO_DOWNLOAD !== "1") {
    return downloadVerifiedHullBin(version, cachedBin, options?.allowLoopbackHttp ?? false);
  }

  throw new Error(
    "Could not locate `hull` compiler binary (HULL_NO_DOWNLOAD=1). Set HULL_BIN, pass `hull({ hullBin })`, install via `curl -fsSL https://hull-lang.org/install.sh | sh`, or build `hull` (`zig build -Doptimize=ReleaseFast`).",
  );
}

const USE_RE = /^\s*use\s+"([^"]+)"/gm;
const PACKAGES_BLOCK_RE = /\bpackages\s*\{([^}]*)\}/;
const PACKAGE_ENTRY_RE = /"([^"]+)"\s*:\s*"([^"]+)"/g;

interface NearestHullConfig {
  readonly configPath: string | null;
  readonly packages: ReadonlyMap<string, string>;
}

function loadNearestHullConfig(startDir: string, stopRoot?: string): NearestHullConfig {
  const packages = new Map<string, string>();
  let configPath: string | null = null;
  let cur = resolve(startDir);
  const absRoot = stopRoot !== undefined ? resolve(stopRoot) : null;
  while (true) {
    const cfgPath = join(cur, ".config.hull");
    if (existsSync(cfgPath)) {
      configPath = cfgPath;
      try {
        const text = readFileSync(cfgPath, "utf8");
        const block = PACKAGES_BLOCK_RE.exec(text);
        if (block && block[1]) {
          PACKAGE_ENTRY_RE.lastIndex = 0;
          let m: RegExpExecArray | null;
          while ((m = PACKAGE_ENTRY_RE.exec(block[1])) !== null) {
            const pkgName = m[1];
            const pkgRel = m[2];
            if (pkgName && pkgRel) {
              packages.set(pkgName, resolve(cur, pkgRel));
            }
          }
        }
      } catch {
        // Ignore unreadable optional .config.hull
      }
      break;
    }
    if (absRoot !== null && cur === absRoot) break;
    const parent = dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return { configPath, packages };
}

export function splitPackageSpec(spec: string): { readonly pkg: string; readonly sub: string | null } {
  if (spec.startsWith("@")) {
    const first = spec.indexOf("/");
    if (first < 0 || first + 1 >= spec.length) return { pkg: spec, sub: null };
    const second = spec.indexOf("/", first + 1);
    if (second < 0) return { pkg: spec, sub: null };
    return { pkg: spec.slice(0, second), sub: spec.slice(second + 1) };
  }
  const slash = spec.indexOf("/");
  if (slash < 0) return { pkg: spec, sub: null };
  return { pkg: spec.slice(0, slash), sub: spec.slice(slash + 1) };
}

export function resolveHullSpecPath(
  spec: string,
  baseDir: string,
  stopRoot?: string,
): { readonly absPath: string; readonly configPath: string | null } {
  if (spec.startsWith(".") || spec.startsWith("/")) {
    return { absPath: resolve(baseDir, spec), configPath: null };
  }
  const { configPath, packages } = loadNearestHullConfig(baseDir, stopRoot);
  const { pkg, sub } = splitPackageSpec(spec);
  const pkgRoot = packages.get(pkg);
  if (pkgRoot !== undefined) {
    const rel = sub && sub.length > 0 ? sub : "index.hull";
    return { absPath: resolve(pkgRoot, rel), configPath };
  }
  return { absPath: resolve(baseDir, spec), configPath };
}

function matchExportTarget(exportsField: unknown, subKey: string): string | null {
  if (typeof exportsField === "string") {
    return subKey === "." ? exportsField : null;
  }
  if (typeof exportsField !== "object" || exportsField === null || Array.isArray(exportsField)) {
    return null;
  }
  const entries = Object.entries(exportsField);
  for (const [k, v] of entries) {
    if (k === subKey) {
      if (typeof v === "string") return v;
      if (typeof v === "object" && v !== null && !Array.isArray(v)) {
        const rec: Record<string, unknown> = Object.fromEntries(Object.entries(v));
        const picked = rec.default ?? rec.import ?? rec.types;
        if (typeof picked === "string") return picked;
      }
    }
  }
  for (const [k, v] of entries) {
    const star = k.indexOf("*");
    if (star < 0) continue;
    const prefix = k.slice(0, star);
    const suffix = k.slice(star + 1);
    if (!subKey.startsWith(prefix) || !subKey.endsWith(suffix)) continue;
    const matched = subKey.slice(prefix.length, subKey.length - suffix.length);
    const target =
      typeof v === "string"
        ? v
        : typeof v === "object" && v !== null && !Array.isArray(v)
          ? (() => {
              const rec: Record<string, unknown> = Object.fromEntries(Object.entries(v));
              const picked = rec.default ?? rec.import ?? rec.types;
              return typeof picked === "string" ? picked : null;
            })()
          : null;
    if (target !== null) return target.replaceAll("*", matched);
  }
  return null;
}

export function resolveBarePackageFile(spec: string, fromDir: string): string | null {
  if (spec.startsWith(".") || spec.startsWith("/")) return null;
  const { pkg, sub } = splitPackageSpec(spec);
  if (!sub || sub.length === 0) return null;
  const segs = pkg.split("/");
  let cur = resolve(fromDir);
  for (let depth = 0; depth <= 6; depth++) {
    const pkgDir = join(cur, "node_modules", ...segs);
    const pkgJsonPath = join(pkgDir, "package.json");
    if (existsSync(pkgJsonPath)) {
      try {
        const parsed: unknown = JSON.parse(readFileSync(pkgJsonPath, "utf8"));
        if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
          const rec: Record<string, unknown> = Object.fromEntries(Object.entries(parsed));
          const mapped = matchExportTarget(rec.exports, `./${sub}`);
          if (mapped !== null) {
            const candidate = resolve(pkgDir, mapped);
            if (existsSync(candidate)) return candidate;
          }
        }
      } catch {
        // Fall through to direct subpath check
      }
      const direct = resolve(pkgDir, sub);
      if (existsSync(direct)) return direct;
      return null;
    }
    const parent = dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return null;
}

function tryRealpath(p: string): string {
  try {
    return realpathSync(p);
  } catch {
    return resolve(p);
  }
}

function isPathWithin(child: string, parent: string): boolean {
  const c = resolve(child);
  const p = resolve(parent);
  if (c === p) return true;
  const prefix = p.endsWith("/") ? p : `${p}/`;
  return c.startsWith(prefix);
}

function hasNodeModulesSegment(absChild: string, absParent: string): boolean {
  if (!isPathWithin(absChild, absParent)) return false;
  const rel = absChild.slice(absParent.length).replace(/^\/+/, "");
  return rel.split("/").includes("node_modules");
}

function isPackageOwnedEntry(
  absEntry: string,
  absRoot: string,
  wsPackages: ReadonlyMap<string, string>,
): boolean {
  const realEntry = tryRealpath(absEntry);
  const realRoot = tryRealpath(absRoot);
  if (!isPathWithin(realEntry, realRoot)) return true;
  if (hasNodeModulesSegment(absEntry, absRoot) || hasNodeModulesSegment(realEntry, realRoot)) {
    return true;
  }
  for (const pkgRoot of wsPackages.values()) {
    if (isPathWithin(absEntry, pkgRoot) || isPathWithin(realEntry, tryRealpath(pkgRoot))) {
      return true;
    }
  }
  return false;
}

function resolveWorkspaceCapacitiesConfig(
  absEntry: string,
  absRoot: string,
  entryCfgPath: string | null,
): string | null {
  const wsCfg = loadNearestHullConfig(absRoot);
  const wsCfgPath = wsCfg.configPath;
  if (wsCfgPath === null) return null;
  if (entryCfgPath !== null && tryRealpath(entryCfgPath) === tryRealpath(wsCfgPath)) {
    return null;
  }
  if (!isPackageOwnedEntry(absEntry, absRoot, wsCfg.packages)) return null;
  return wsCfgPath;
}

export function collectUseDeps(entryFile: string, root?: string): readonly string[] {
  const absEntry = resolve(entryFile);
  const { configPath, packages } = loadNearestHullConfig(dirname(absEntry));
  const visited = new Set<string>();
  const stack: string[] = [absEntry];

  while (stack.length > 0) {
    const cur = stack.pop();
    if (!cur || visited.has(cur) || !existsSync(cur)) continue;
    visited.add(cur);

    const src = readFileSync(cur, "utf8");
    const baseDir = dirname(cur);
    let match: RegExpExecArray | null;
    USE_RE.lastIndex = 0;
    while ((match = USE_RE.exec(src)) !== null) {
      const spec = match[1];
      if (!spec) continue;
      let resolved: string | null = null;
      if (spec.startsWith(".")) {
        const withExt = spec.endsWith(".hull") ? spec : `${spec}.hull`;
        resolved = resolve(baseDir, withExt);
      } else {
        const { pkg: pkgName, sub: rawSub } = splitPackageSpec(spec);
        const pkgRoot = packages.get(pkgName);
        if (pkgRoot) {
          const sub = rawSub ?? "index";
          if (sub.length > 0) {
            const subWithExt = sub.endsWith(".hull") ? sub : `${sub}.hull`;
            resolved = resolve(pkgRoot, subWithExt);
          }
        } else {
          const withExt = spec.endsWith(".hull") ? spec : `${spec}.hull`;
          resolved = resolve(baseDir, withExt);
        }
      }
      if (resolved && existsSync(resolved) && !visited.has(resolved)) {
        stack.push(resolved);
      }
    }
  }

  const deps = Array.from(visited);
  if (configPath !== null && !visited.has(configPath)) {
    deps.push(configPath);
  }
  if (root !== undefined) {
    const wsCapCfg = resolveWorkspaceCapacitiesConfig(absEntry, resolve(root), configPath);
    if (wsCapCfg !== null && !visited.has(wsCapCfg) && !deps.includes(wsCapCfg)) {
      deps.push(wsCapCfg);
    }
  }
  return deps;
}

export interface CompileWasmOptions {
  readonly keepExports?: readonly string[];
  readonly noSimd?: boolean;
  readonly stripColumns?: boolean;
}

const buildPruneSupportCache = new Map<string, boolean>();

/**
 * Checks once per binary (keyed by path + mtime + size) whether `hull build --target=wasm`
 * supports `--keep=`, `--no-simd`, and `--strip-columns`.
 */
export function supportsBuildWasmPrune(hullBin: string): boolean {
  let cacheKey = hullBin;
  try {
    const st = statSync(hullBin);
    cacheKey = `${hullBin}\0${st.mtimeMs}:${st.size}`;
  } catch {
    return false;
  }
  const cached = buildPruneSupportCache.get(cacheKey);
  if (cached !== undefined) return cached;
  let supported = false;
  try {
    const help = execFileSync(hullBin, ["--help"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    supported =
      help.includes("--keep=") &&
      help.includes("--no-simd") &&
      help.includes("--strip-columns");
  } catch {
    supported = false;
  }
  buildPruneSupportCache.set(cacheKey, supported);
  return supported;
}

function hashDeps(
  deps: readonly string[],
  target: HullQueryTarget,
  hullBin: string,
  wasmOptions?: CompileWasmOptions,
): string {
  const h = createHash("sha256");
  h.update(target);
  h.update("\0" + hullBin);
  if (wasmOptions && target === "wasm") {
    if (wasmOptions.keepExports && wasmOptions.keepExports.length > 0) {
      h.update("\0keep=" + [...wasmOptions.keepExports].sort().join(","));
    }
    if (wasmOptions.noSimd) h.update("\0no-simd");
    if (wasmOptions.stripColumns) h.update("\0strip-columns");
  }
  if (existsSync(hullBin)) {
    const compiler = statSync(hullBin);
    h.update(`\0${compiler.mtimeMs}:${compiler.size}`);
  }
  for (const dep of deps) {
    h.update("\0" + dep + "\0");
    h.update(readFileSync(dep));
  }
  return h.digest("hex").slice(0, 12);
}

export function compileHullFile(opts: {
  readonly hullBin: string;
  readonly root: string;
  readonly entryFile: string;
  readonly target: HullQueryTarget;
  readonly check: boolean;
  readonly cacheRoot?: string;
  readonly wasmOptions?: CompileWasmOptions;
}): CompiledHullResult {
  const absEntry = resolve(opts.entryFile);
  const absRoot = resolve(opts.root);
  const deps = collectUseDeps(absEntry, absRoot);
  const entryCfgPath = loadNearestHullConfig(dirname(absEntry)).configPath;
  const wsCapCfg = resolveWorkspaceCapacitiesConfig(absEntry, absRoot, entryCfgPath);
  const capacitiesFromArg = wsCapCfg !== null ? `--capacities-from=${wsCapCfg}` : null;
  const stem = basename(absEntry, extname(absEntry));
  const pathHash = createHash("sha256").update(absEntry).digest("hex").slice(0, 8);
  const buildTarget =
    opts.target === "structs" || opts.target === "compute" || opts.target === "render"
      ? "wasm"
      : opts.target;
  const effectiveWasmOpts = opts.target === "wasm" ? opts.wasmOptions : undefined;
  const contentHash = hashDeps(deps, buildTarget, opts.hullBin, effectiveWasmOpts);
  const cacheBase = opts.cacheRoot ?? join(opts.root, ".hull-cache");
  const outDir = join(cacheBase, `${stem}-${pathHash}-${buildTarget}-${contentHash}`);

  const primaryJsFile =
    buildTarget === "wasm" ? "program.js" : buildTarget === "canvas" ? "canvas.js" : "sim.mjs";
  const primaryJsPath = join(outDir, primaryJsFile);
  const fallbackSimJsPath = buildTarget === "sim" ? join(outDir, "sim.js") : primaryJsPath;

  // `hull-vite types` can populate the artifact cache before a checked Vite build.
  // Only a successful check of these exact inputs can satisfy check: true.
  // Run `hull` from the project root so `.hull/cas/` stays at `<root>/.hull/cas/`
  // instead of polluting source directories like `src/.hull/cas/`.
  const cwd = opts.root;
  const checked = join(outDir, ".checked");
  let warnings: string[] = [];
  if (opts.check) {
    if (!existsSync(checked)) {
      const checkArgs = ["check", "--json", absEntry];
      if (capacitiesFromArg !== null) checkArgs.push(capacitiesFromArg);
      const rawCheck = execFileSync(opts.hullBin, checkArgs, {
        cwd,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      });
      warnings = parseHullCheckWarnings(rawCheck);
      mkdirSync(outDir, { recursive: true });
      writeFileSync(checked, JSON.stringify({ warnings }));
    } else {
      warnings = readCachedCheckWarnings(checked);
    }
  }

  if (!existsSync(primaryJsPath) && !existsSync(fallbackSimJsPath)) {
    mkdirSync(outDir, { recursive: true });
    const args = ["build", absEntry, `--target=${buildTarget}`];
    if (buildTarget === "wasm" || buildTarget === "canvas") {
      args.push("--format=esm");
    }
    if (capacitiesFromArg !== null) {
      args.push(capacitiesFromArg);
    }
    if (effectiveWasmOpts) {
      if (effectiveWasmOpts.keepExports && effectiveWasmOpts.keepExports.length > 0) {
        args.push(`--keep=${effectiveWasmOpts.keepExports.join(",")}`);
      }
      if (effectiveWasmOpts.noSimd) args.push("--no-simd");
      if (effectiveWasmOpts.stripColumns) args.push("--strip-columns");
    }
    args.push(`--out=${outDir}`);

    execFileSync(opts.hullBin, args, {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
  }

  const jsPath = existsSync(primaryJsPath) ? primaryJsPath : fallbackSimJsPath;

  let wgslPath: string | null = null;
  if (buildTarget === "canvas" && existsSync(outDir)) {
    for (const f of readdirSync(outDir)) {
      if (f.endsWith(".wgsl")) {
        wgslPath = join(outDir, f);
        break;
      }
    }
  }

  const dtsCandidate =
    buildTarget === "wasm"
      ? join(outDir, "program.d.ts")
      : buildTarget === "canvas"
        ? join(outDir, "canvas.d.ts")
        : join(outDir, "sim.d.ts");
  const wasmCandidate = join(outDir, "program.wasm");
  const structsCandidate = join(outDir, "structs.wgsl");
  const computeCandidate = join(outDir, "compute.wgsl");
  const renderCandidate = join(outDir, "render.wgsl");

  return {
    target: opts.target,
    outDir,
    cacheKey: `${stem}-${pathHash}-${contentHash}`,
    jsPath,
    dtsPath: existsSync(dtsCandidate) ? dtsCandidate : null,
    wasmPath: existsSync(wasmCandidate) ? wasmCandidate : null,
    wgslPath,
    wgslStructsPath: existsSync(structsCandidate) ? structsCandidate : null,
    wgslComputePath: existsSync(computeCandidate) ? computeCandidate : null,
    wgslRenderPath: existsSync(renderCandidate) ? renderCandidate : null,
    deps,
    warnings,
  };
}

function parseHullCheckWarnings(rawJson: string): string[] {
  const trimmed = rawJson.trim();
  if (trimmed.length === 0) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    return [];
  }
  if (!isJsonObject(parsed) || !Array.isArray(parsed.diagnostics)) return [];
  const defaultFile = typeof parsed.file === "string" ? parsed.file : "";
  const out: string[] = [];
  for (const item of parsed.diagnostics) {
    if (!isJsonObject(item)) continue;
    const code = typeof item.code === "string" ? item.code : "";
    const sev = typeof item.severity === "string" ? item.severity : "";
    if (sev !== "warning" && !code.startsWith("W_")) continue;
    const file = typeof item.file === "string" ? item.file : defaultFile;
    const line = typeof item.line === "number" ? item.line : 1;
    const col = typeof item.col === "number" ? item.col : 1;
    const message = typeof item.message === "string" ? item.message : "";
    const tip = typeof item.tip === "string" ? item.tip : "";
    out.push(
      tip.length > 0
        ? `[hull-vite] warning[${code}] ${file}:${line}:${col}: ${message}\n  tip: ${tip}`
        : `[hull-vite] warning[${code}] ${file}:${line}:${col}: ${message}`,
    );
  }
  return out;
}

function readCachedCheckWarnings(checkedPath: string): string[] {
  try {
    const raw = readFileSync(checkedPath, "utf8").trim();
    if (raw.length === 0) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!isJsonObject(parsed) || !Array.isArray(parsed.warnings)) return [];
    return parsed.warnings.filter((w): w is string => typeof w === "string");
  } catch {
    return [];
  }
}

function isJsonObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const GPU_TABLE_BLOCK_RE =
  /^\/\/ Table `(\w+)`: capacity=(\d+), gpuOnly, totalBytes=(\d+)\r?\nstruct \1Slab \{\r?\n([\s\S]*?)^\};?$/gm;
const GPU_COLUMN_RE =
  /^\s*(?:@align\(\d+\)\s+)?(?:@size\(\d+\)\s+)?(\w+):\s*[^\r\n]+?,\s*\/\/\s*relOffset:\s*(\d+),\s*absOffset:\s*\d+,\s*bytes:\s*(\d+)(?:,\s*elemSize:\s*(\d+),\s*len:\s*(\d+))?\s+—\s+/;

export interface HullGpuColumnMeta {
  readonly relOffset: number;
  readonly bytes: number;
  readonly elemSize: number;
  readonly len: number;
}

export interface HullGpuTableMeta {
  readonly capacity: number;
  readonly totalBytes: number;
  readonly gpuOnly: true;
  readonly byteLength: number;
  readonly columns: Readonly<Record<string, HullGpuColumnMeta>>;
}

function parseGpuTableColumns(body: string): Readonly<Record<string, HullGpuColumnMeta>> {
  const entries: Array<readonly [string, HullGpuColumnMeta]> = [];
  for (const line of body.split(/\r?\n/)) {
    const m = GPU_COLUMN_RE.exec(line);
    if (!m) continue;
    const colName = m[1];
    const relOffset = Number(m[2]);
    const bytes = Number(m[3]);
    if (!colName || colName === "_len" || colName === "_gen") continue;
    const elemSize = m[4] !== undefined ? Number(m[4]) : bytes;
    const len = m[5] !== undefined ? Number(m[5]) : 1;
    entries.push([colName, { relOffset, bytes, elemSize, len }]);
  }
  return Object.fromEntries(entries);
}

/**
 * Layouts of the `gpu hull` tables whose structs are in `wgsl`. They have the same shape as
 * `HULL_LAYOUT.tables` entries, so `createTableBuffers` accepts `{ tables: GPU_TABLES }`,
 * and every column exposes exact `{ relOffset, bytes, elemSize, len }` offsets.
 */
export function gpuTablesOf(wgsl: string): Readonly<Record<string, HullGpuTableMeta>> {
  return Object.fromEntries(
    Array.from(wgsl.matchAll(GPU_TABLE_BLOCK_RE), ([, name, capacity, totalBytes, body]) => [
      name,
      {
        capacity: Number(capacity),
        totalBytes: Number(totalBytes),
        gpuOnly: true,
        byteLength: Number(totalBytes),
        columns: parseGpuTableColumns(body ?? ""),
      },
    ]),
  );
}

/** `GPU_TABLES` export for a WGSL module, or an empty string if it has no `gpu hull` tables. */
export function gpuTablesJs(wgsl: string): string {
  const tables = Object.entries(gpuTablesOf(wgsl));
  if (tables.length === 0) return "";
  const entries = tables.map(([name, meta]) => {
    const colEntries = Object.entries(meta.columns)
      .map(([col, cm]) => `[${JSON.stringify(col)}]:Object.freeze(${JSON.stringify(cm)})`)
      .join(",");
    return `[${JSON.stringify(name)}]:Object.freeze({capacity:${meta.capacity},totalBytes:${meta.totalBytes},gpuOnly:true,byteLength:${meta.byteLength},columns:Object.freeze({${colEntries}})})`;
  });
  return `export const GPU_TABLES = Object.freeze({${entries.join(",")}});\n`;
}

/** TypeScript declaration that matches `gpuTablesJs`. */
export function gpuTablesDts(wgsl: string): string {
  const tables = Object.entries(gpuTablesOf(wgsl));
  if (tables.length === 0) return "";
  const lines = tables.map(([name, t]) => {
    const colLines = Object.entries(t.columns).map(
      ([col, cm]) =>
        `readonly ${JSON.stringify(col)}: { readonly relOffset: ${cm.relOffset}; readonly bytes: ${cm.bytes}; readonly elemSize: ${cm.elemSize}; readonly len: ${cm.len} }`,
    );
    const colsType = colLines.length > 0 ? `{ ${colLines.join("; ")} }` : "Record<string, never>";
    return `  readonly ${JSON.stringify(name)}: { readonly capacity: ${t.capacity}; readonly totalBytes: ${t.totalBytes}; readonly gpuOnly: true; readonly byteLength: ${t.byteLength}; readonly columns: ${colsType} };`;
  });
  return `\nexport const GPU_TABLES: {\n${lines.join("\n")}\n};`;
}
