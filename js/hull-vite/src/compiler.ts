import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { homedir } from "node:os";
import { basename, delimiter, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));

function readPackageVersion(): string {
  try {
    const pkgPath = resolve(__dirname, "..", "package.json");
    const raw: unknown = JSON.parse(readFileSync(pkgPath, "utf8"));
    if (
      typeof raw === "object" &&
      raw !== null &&
      "version" in raw &&
      typeof raw.version === "string" &&
      raw.version.length > 0
    ) {
      return raw.version;
    }
  } catch {
    // Fallback to default below when package.json cannot be read.
  }
  return "0.1.0";
}

const PACKAGE_VERSION = readPackageVersion();

function resolveReleaseTarget(platform: NodeJS.Platform, arch: string): string {
  if (platform === "darwin" && arch === "arm64") return "aarch64-macos";
  if (platform === "linux" && arch === "x64") return "x86_64-linux";
  if (platform === "linux" && arch === "arm64") return "aarch64-linux";
  throw new Error(
    `Unsupported platform for automatic \`hull\` binary download: ${platform}/${arch}. ` +
      `Supported targets: darwin/arm64 (aarch64-macos), linux/x64 (x86_64-linux), linux/arm64 (aarch64-linux). ` +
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

function downloadVerifiedHullBin(version: string, cachedBin: string): string {
  const target = resolveReleaseTarget(process.platform, process.arch);
  const archiveName = `hull-${target}.tar.gz`;
  const rawBaseUrl =
    process.env.HULL_RELEASE_BASE_URL ??
    `https://github.com/hull-lang/hull/releases/download/v${version}`;
  const baseUrl = rawBaseUrl.replace(/\/+$/, "");

  const binDir = dirname(cachedBin);
  mkdirSync(binDir, { recursive: true });
  const tmpDir = mkdtempSync(join(binDir, ".hull-dl-"));

  try {
    const archivePath = join(tmpDir, archiveName);
    const sumsPath = join(tmpDir, "SHA256SUMS.txt");

    execFileSync("curl", ["-fsSL", "-o", archivePath, `${baseUrl}/${archiveName}`], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    execFileSync("curl", ["-fsSL", "-o", sumsPath, `${baseUrl}/SHA256SUMS.txt`], {
      stdio: ["ignore", "pipe", "pipe"],
    });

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

    execFileSync("tar", ["-xzf", archivePath, "-C", tmpDir], {
      stdio: ["ignore", "pipe", "pipe"],
    });

    const extractedBin = join(tmpDir, "hull");
    if (!existsSync(extractedBin)) {
      throw new Error(`Downloaded archive ${archiveName} did not contain a \`hull\` binary.`);
    }

    chmodSync(extractedBin, 0o755);
    renameSync(extractedBin, cachedBin);
    return cachedBin;
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}

export type HullQueryTarget = "wasm" | "gpu" | "sim" | "structs";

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
  readonly deps: readonly string[];
}

export function parseHullImportId(id: string): ParsedHullId | null {
  const qIdx = id.indexOf("?");
  if (qIdx < 0) return null;
  const filePath = id.slice(0, qIdx);
  if (!filePath.endsWith(".hull")) return null;
  const rawQuery = id.slice(qIdx + 1);
  const params = new URLSearchParams(rawQuery);
  if (params.has("wasm")) return { filePath, target: "wasm" };
  if (params.has("gpu")) return { filePath, target: "gpu" };
  if (params.has("sim")) return { filePath, target: "sim" };
  if (params.has("structs")) return { filePath, target: "structs" };
  return null;
}

export function resolveHullBin(root: string, explicit?: string): string {
  if (explicit && existsSync(explicit)) return resolve(explicit);
  const envBin = process.env.HULL_BIN;
  if (envBin && existsSync(envBin)) return resolve(envBin);

  // Walk up up to 6 levels checking both monorepo (`zig-out/bin/hull`) and sibling (`hull/zig-out/bin/hull`)
  let cur = resolve(root);
  for (let depth = 0; depth <= 6; depth++) {
    const monorepoCandidate = join(cur, "zig-out", "bin", "hull");
    if (existsSync(monorepoCandidate)) return monorepoCandidate;
    const siblingCandidate = join(cur, "hull", "zig-out", "bin", "hull");
    if (existsSync(siblingCandidate)) return siblingCandidate;
    const parent = dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }

  // Fallback to `hull` on PATH
  const pathEnv = process.env.PATH ?? "";
  for (const dir of pathEnv.split(delimiter)) {
    if (!dir) continue;
    const candidate = join(dir, "hull");
    if (existsSync(candidate)) return candidate;
  }

  // Cached release binary
  const version =
    process.env.HULL_VERSION && process.env.HULL_VERSION.length > 0
      ? process.env.HULL_VERSION
      : PACKAGE_VERSION;
  const cacheDir =
    process.env.HULL_CACHE_DIR && process.env.HULL_CACHE_DIR.length > 0
      ? process.env.HULL_CACHE_DIR
      : join(homedir(), ".cache", "hull");
  const cachedBin = join(cacheDir, "bin", version, "hull");
  if (existsSync(cachedBin)) return cachedBin;

  if (process.env.HULL_NO_DOWNLOAD !== "1") {
    return downloadVerifiedHullBin(version, cachedBin);
  }

  throw new Error(
    "Could not locate `hull` compiler binary (HULL_NO_DOWNLOAD=1). Set HULL_BIN, pass `hull({ hullBin })`, install via `curl -fsSL https://hull-lang.org/install.sh | sh`, or build `hull` (`zig build -Doptimize=ReleaseFast`).",
  );
}

const USE_RE = /^\s*use\s+"([^"]+)"/gm;

export function collectUseDeps(entryFile: string): readonly string[] {
  const visited = new Set<string>();
  const stack: string[] = [resolve(entryFile)];

  while (stack.length > 0) {
    const cur = stack.pop();
    if (!cur || visited.has(cur) || !existsSync(cur)) continue;
    visited.add(cur);

    const src = readFileSync(cur, "utf8");
    const baseDir = dirname(cur);
    let match: RegExpExecArray | null;
    USE_RE.lastIndex = 0;
    while ((match = USE_RE.exec(src)) !== null) {
      const rel = match[1];
      if (!rel || !rel.startsWith(".")) continue;
      const withExt = rel.endsWith(".hull") ? rel : `${rel}.hull`;
      const resolved = resolve(baseDir, withExt);
      if (existsSync(resolved) && !visited.has(resolved)) {
        stack.push(resolved);
      }
    }
  }

  return Array.from(visited);
}

function hashDeps(deps: readonly string[], target: HullQueryTarget, hullBin: string): string {
  const h = createHash("sha256");
  h.update(target);
  h.update("\0" + hullBin);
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
}): CompiledHullResult {
  const absEntry = resolve(opts.entryFile);
  const deps = collectUseDeps(absEntry);
  const stem = basename(absEntry, extname(absEntry));
  const pathHash = createHash("sha256").update(absEntry).digest("hex").slice(0, 8);
  const buildTarget = opts.target === "structs" ? "wasm" : opts.target;
  const contentHash = hashDeps(deps, buildTarget, opts.hullBin);
  const cacheBase = opts.cacheRoot ?? join(opts.root, ".hull-cache");
  const outDir = join(cacheBase, `${stem}-${pathHash}-${buildTarget}-${contentHash}`);

  const primaryJsFile =
    buildTarget === "wasm" ? "program.js" : buildTarget === "gpu" ? "gpu.js" : "sim.mjs";
  const primaryJsPath = join(outDir, primaryJsFile);
  const fallbackSimJsPath = buildTarget === "sim" ? join(outDir, "sim.js") : primaryJsPath;

  // `hull-vite types` can populate the artifact cache before a checked Vite build.
  // Only a successful check of these exact inputs can satisfy check: true.
  const cwd = dirname(absEntry);
  const checked = join(outDir, ".checked");
  if (opts.check && !existsSync(checked)) {
    execFileSync(opts.hullBin, ["check", absEntry], {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    mkdirSync(outDir, { recursive: true });
    writeFileSync(checked, "");
  }

  if (!existsSync(primaryJsPath) && !existsSync(fallbackSimJsPath)) {
    mkdirSync(outDir, { recursive: true });
    const args = ["build", absEntry, `--target=${buildTarget}`];
    if (buildTarget === "wasm" || buildTarget === "gpu") {
      args.push("--format=esm");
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
  if (buildTarget === "gpu" && existsSync(outDir)) {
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
      : buildTarget === "gpu"
        ? join(outDir, "gpu.d.ts")
        : join(outDir, "sim.d.ts");
  const wasmCandidate = join(outDir, "program.wasm");
  const structsCandidate = join(outDir, "structs.wgsl");

  return {
    target: opts.target,
    outDir,
    cacheKey: `${stem}-${pathHash}-${contentHash}`,
    jsPath,
    dtsPath: existsSync(dtsCandidate) ? dtsCandidate : null,
    wasmPath: existsSync(wasmCandidate) ? wasmCandidate : null,
    wgslPath,
    wgslStructsPath: existsSync(structsCandidate) ? structsCandidate : null,
    deps,
  };
}
