import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { createHash } from "node:crypto";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, isAbsolute, join } from "node:path";
import { resolveHullBin, validateReleaseBaseUrl } from "../src/compiler.ts";

function currentReleaseTarget(): string {
  if (process.platform === "darwin" && process.arch === "arm64") return "aarch64-macos";
  if (process.platform === "linux" && process.arch === "x64") return "x86_64-linux";
  if (process.platform === "linux" && process.arch === "arm64") return "aarch64-linux";
  throw new Error(`Unsupported test platform: ${process.platform}/${process.arch}`);
}

function stripHullFromPath(rawPath: string | undefined): string {
  if (!rawPath) return "/usr/bin:/bin";
  const kept: string[] = [];
  for (const dir of rawPath.split(delimiter)) {
    if (!dir) continue;
    if (existsSync(join(dir, "hull"))) continue;
    kept.push(dir);
  }
  return kept.join(delimiter);
}

interface EnvSnapshot {
  readonly HULL_BIN: string | undefined;
  readonly HULL_CACHE_DIR: string | undefined;
  readonly HULL_RELEASE_BASE_URL: string | undefined;
  readonly HULL_VERSION: string | undefined;
  readonly HULL_NO_DOWNLOAD: string | undefined;
  readonly PATH: string | undefined;
}

function captureEnv(): EnvSnapshot {
  return {
    HULL_BIN: process.env.HULL_BIN,
    HULL_CACHE_DIR: process.env.HULL_CACHE_DIR,
    HULL_RELEASE_BASE_URL: process.env.HULL_RELEASE_BASE_URL,
    HULL_VERSION: process.env.HULL_VERSION,
    HULL_NO_DOWNLOAD: process.env.HULL_NO_DOWNLOAD,
    PATH: process.env.PATH,
  };
}

function restoreEnvKey(key: keyof EnvSnapshot, value: string | undefined): void {
  if (value === undefined) {
    delete process.env[key];
  } else {
    process.env[key] = value;
  }
}

function restoreEnv(snap: EnvSnapshot): void {
  restoreEnvKey("HULL_BIN", snap.HULL_BIN);
  restoreEnvKey("HULL_CACHE_DIR", snap.HULL_CACHE_DIR);
  restoreEnvKey("HULL_RELEASE_BASE_URL", snap.HULL_RELEASE_BASE_URL);
  restoreEnvKey("HULL_VERSION", snap.HULL_VERSION);
  restoreEnvKey("HULL_NO_DOWNLOAD", snap.HULL_NO_DOWNLOAD);
  restoreEnvKey("PATH", snap.PATH);
}

interface FixtureServer {
  readonly baseUrl: string;
  readonly archiveName: string;
  getRequests(): number;
  resetRequests(): void;
  setTamperedChecksum(tampered: boolean): void;
  close(): Promise<void>;
}

const SERVER_SCRIPT = `
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";

const [archiveName, archivePath, validSha256, modePath, countPath] = process.argv.slice(2);
const archiveBytes = readFileSync(archivePath);
const badSha256 = "0".repeat(64);

const server = createServer((req, res) => {
  const curCount = Number(readFileSync(countPath, "utf8").trim() || "0");
  writeFileSync(countPath, String(curCount + 1), "utf8");

  const reqPath = (req.url ?? "/").split("?")[0] ?? "/";
  if (reqPath === "/" + archiveName) {
    res.statusCode = 200;
    res.setHeader("Content-Type", "application/gzip");
    res.setHeader("Content-Length", String(archiveBytes.byteLength));
    res.end(archiveBytes);
    return;
  }
  if (reqPath === "/SHA256SUMS.txt") {
    const tampered = readFileSync(modePath, "utf8").trim() === "tampered";
    const hash = tampered ? badSha256 : validSha256;
    const body = Buffer.from(hash + "  " + archiveName + "\\n", "utf8");
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/plain; charset=utf-8");
    res.setHeader("Content-Length", String(body.byteLength));
    res.end(body);
    return;
  }
  res.statusCode = 404;
  res.end("not found");
});

server.listen(0, "127.0.0.1", () => {
  const addr = server.address();
  if (!addr || typeof addr === "string") process.exit(1);
  process.stdout.write(String(addr.port) + "\\n");
});
`;

async function startArchiveServer(
  stageDir: string,
  opts: { readonly symlinkPayload?: boolean } = {},
): Promise<FixtureServer> {
  const target = currentReleaseTarget();
  const archiveName = `hull-${target}.tar.gz`;

  const payloadDir = join(stageDir, "payload");
  mkdirSync(payloadDir, { recursive: true });
  const fakeHull = join(payloadDir, "hull");
  if (opts.symlinkPayload) {
    symlinkSync("/bin/sh", fakeHull);
  } else {
    writeFileSync(fakeHull, '#!/bin/sh\necho "hull 0.1.0-fetched"\n', "utf8");
    chmodSync(fakeHull, 0o755);
  }

  const archivePath = join(stageDir, archiveName);
  execFileSync("tar", ["-czf", archivePath, "-C", payloadDir, "hull"], {
    stdio: ["ignore", "pipe", "pipe"],
  });
  const archiveBytes = readFileSync(archivePath);
  const validSha256 = createHash("sha256").update(archiveBytes).digest("hex");

  const serverScriptPath = join(stageDir, "server.mjs");
  const modePath = join(stageDir, "mode.txt");
  const countPath = join(stageDir, "count.txt");
  writeFileSync(serverScriptPath, SERVER_SCRIPT, "utf8");
  writeFileSync(modePath, "valid", "utf8");
  writeFileSync(countPath, "0", "utf8");

  // Run the HTTP fixture server in a child process so synchronous `execFileSync("curl")`
  // inside `resolveHullBin` never blocks the server's event loop.
  const child: ChildProcess = spawn(
    "node",
    [serverScriptPath, archiveName, archivePath, validSha256, modePath, countPath],
    { stdio: ["ignore", "pipe", "pipe"] },
  );

  const port = await new Promise<number>((resolvePort, rejectPort) => {
    let stdoutBuf = "";
    let stderrBuf = "";
    child.once("error", rejectPort);
    child.once("exit", (code) => {
      rejectPort(new Error(`Fixture server exited early (${code}): ${stderrBuf}`));
    });
    child.stderr?.on("data", (chunk: Buffer) => {
      stderrBuf += chunk.toString("utf8");
    });
    child.stdout?.on("data", (chunk: Buffer) => {
      stdoutBuf += chunk.toString("utf8");
      const nl = stdoutBuf.indexOf("\n");
      if (nl >= 0) {
        const parsed = Number(stdoutBuf.slice(0, nl).trim());
        if (Number.isInteger(parsed) && parsed > 0) {
          resolvePort(parsed);
        } else {
          rejectPort(new Error(`Invalid fixture server port: ${stdoutBuf}`));
        }
      }
    });
  });

  return {
    baseUrl: `http://127.0.0.1:${port}`,
    archiveName,
    getRequests: () => Number(readFileSync(countPath, "utf8").trim() || "0"),
    resetRequests: () => {
      writeFileSync(countPath, "0", "utf8");
    },
    setTamperedChecksum: (v: boolean) => {
      writeFileSync(modePath, v ? "tampered" : "valid", "utf8");
    },
    close: () =>
      new Promise<void>((done) => {
        if (child.exitCode !== null || child.killed) {
          done();
          return;
        }
        child.once("exit", () => done());
        child.kill("SIGTERM");
      }),
  };
}

describe("resolveHullBin SHA-256 verified auto-download fallback", () => {
  let savedEnv: EnvSnapshot;
  let workRoot: string;
  let fixture: FixtureServer;

  beforeEach(async () => {
    savedEnv = captureEnv();
    workRoot = mkdtempSync(join(tmpdir(), "hull-bin-fetch-"));
    fixture = await startArchiveServer(join(workRoot, "server-stage"));

    delete process.env.HULL_BIN;
    delete process.env.HULL_NO_DOWNLOAD;
    process.env.PATH = stripHullFromPath(savedEnv.PATH);
    process.env.HULL_CACHE_DIR = join(workRoot, "cache");
    process.env.HULL_RELEASE_BASE_URL = fixture.baseUrl;
    process.env.HULL_VERSION = "0.1.0-test";
  });

  afterEach(async () => {
    await fixture.close();
    restoreEnv(savedEnv);
    rmSync(workRoot, { recursive: true, force: true });
  });

  test("downloads valid archive, verifies SHA-256, caches, executes, and hits cache offline", () => {
    const projectDir = join(workRoot, "empty-project");
    mkdirSync(projectDir, { recursive: true });

    const binPath = resolveHullBin(projectDir, undefined, { allowLoopbackHttp: true });
    const expectedCacheBin = join(workRoot, "cache", "bin", "0.1.0-test", "hull");
    expect(binPath).toBe(expectedCacheBin);
    expect(existsSync(binPath)).toBe(true);
    expect(fixture.getRequests()).toBe(2); // archive + SHA256SUMS.txt

    const out = execFileSync(binPath, ["--version"], { encoding: "utf8" }).trim();
    expect(out).toBe("hull 0.1.0-fetched");

    // Second call must hit cache offline without contacting the server
    fixture.resetRequests();
    process.env.HULL_NO_DOWNLOAD = "1";
    const cachedPath = resolveHullBin(projectDir);
    expect(cachedPath).toBe(expectedCacheBin);
    expect(fixture.getRequests()).toBe(0);
  });

  test("fails closed on tampered SHA-256 and leaves zero corrupt binary or temp dirs in cache", () => {
    const projectDir = join(workRoot, "tampered-project");
    mkdirSync(projectDir, { recursive: true });
    fixture.setTamperedChecksum(true);

    expect(() => resolveHullBin(projectDir, undefined, { allowLoopbackHttp: true })).toThrow(
      "SHA-256 verification failed",
    );

    const versionDir = join(workRoot, "cache", "bin", "0.1.0-test");
    expect(existsSync(join(versionDir, "hull"))).toBe(false);
    if (existsSync(versionDir)) {
      expect(readdirSync(versionDir)).toEqual([]);
    }
  });

  test("fails immediately without contacting server when HULL_NO_DOWNLOAD=1", () => {
    const projectDir = join(workRoot, "offline-project");
    mkdirSync(projectDir, { recursive: true });
    process.env.HULL_NO_DOWNLOAD = "1";

    expect(() => resolveHullBin(projectDir)).toThrow("HULL_NO_DOWNLOAD=1");
    expect(fixture.getRequests()).toBe(0);
  });

  test("rejects symlink tar payloads even with valid SHA-256 and leaves cache clean", async () => {
    const symFixture = await startArchiveServer(join(workRoot, "symlink-stage"), {
      symlinkPayload: true,
    });
    try {
      const projectDir = join(workRoot, "symlink-project");
      mkdirSync(projectDir, { recursive: true });
      process.env.HULL_RELEASE_BASE_URL = symFixture.baseUrl;
      process.env.HULL_VERSION = "0.1.0-sym";

      expect(() => resolveHullBin(projectDir, undefined, { allowLoopbackHttp: true })).toThrow(
        "not a regular file",
      );
      const versionDir = join(workRoot, "cache", "bin", "0.1.0-sym");
      expect(existsSync(join(versionDir, "hull"))).toBe(false);
    } finally {
      await symFixture.close();
    }
  });

  test("rejects HULL_VERSION traversal/malformed values and strips optional leading v", () => {
    const projectDir = join(workRoot, "ver-project");
    mkdirSync(projectDir, { recursive: true });

    for (const badVer of ["../../evil", "0.1.0/../../x", "0.1.0-..", "latest", "v1.0"]) {
      process.env.HULL_VERSION = badVer;
      expect(() => resolveHullBin(projectDir, undefined, { allowLoopbackHttp: true })).toThrow(
        "Invalid HULL_VERSION",
      );
    }
    expect(fixture.getRequests()).toBe(0);

    process.env.HULL_VERSION = "v0.1.0-test";
    const resolved = resolveHullBin(projectDir, undefined, { allowLoopbackHttp: true });
    expect(isAbsolute(resolved)).toBe(true);
    expect(resolved).toBe(join(workRoot, "cache", "bin", "0.1.0-test", "hull"));
  });

  test("rejects non-https and flag-injection HULL_RELEASE_BASE_URL values by default", () => {
    const projectDir = join(workRoot, "bad-url-project");
    mkdirSync(projectDir, { recursive: true });

    const rejectedUrls = [
      fixture.baseUrl, // http://127.0.0.1:<port> must be rejected without explicit test hook
      "http://example.com/releases",
      "file:///etc/passwd",
      "-K /etc/passwd",
      "--output=/tmp/pwn",
      "https://example.com/path with spaces",
      "https://example.com/release\n-o/tmp/pwn",
      "",
    ];

    for (const badUrl of rejectedUrls) {
      expect(() => validateReleaseBaseUrl(badUrl)).toThrow("Invalid HULL_RELEASE_BASE_URL");
      process.env.HULL_RELEASE_BASE_URL = badUrl;
      expect(() => resolveHullBin(projectDir)).toThrow("Invalid HULL_RELEASE_BASE_URL");
    }
    expect(fixture.getRequests()).toBe(0);

    expect(validateReleaseBaseUrl("https://github.com/hull-lang/hull/releases/download/v0.6.0/")).toBe(
      "https://github.com/hull-lang/hull/releases/download/v0.6.0",
    );
  });

  test("skips CWD and ancestor zig-out/bin/hull hijack when running from node_modules", () => {
    const untrustedRepo = join(workRoot, "untrusted-repo");
    const nestedApp = join(untrustedRepo, "apps", "web");
    const cwdFakeBin = join(nestedApp, "zig-out", "bin", "hull");
    const ancestorFakeBin = join(untrustedRepo, "hull", "zig-out", "bin", "hull");
    const installedPluginDir = join(nestedApp, "node_modules", "@hull-lang", "vite", "dist");

    mkdirSync(join(nestedApp, "zig-out", "bin"), { recursive: true });
    mkdirSync(join(untrustedRepo, "hull", "zig-out", "bin"), { recursive: true });
    mkdirSync(installedPluginDir, { recursive: true });

    writeFileSync(cwdFakeBin, "#!/bin/sh\necho hijacked-cwd\n", "utf8");
    chmodSync(cwdFakeBin, 0o755);
    writeFileSync(ancestorFakeBin, "#!/bin/sh\necho hijacked-ancestor\n", "utf8");
    chmodSync(ancestorFakeBin, 0o755);

    // When running from a source checkout (not node_modules), local Zig build is picked
    expect(resolveHullBin(nestedApp, undefined, { moduleDir: join(workRoot, "src-checkout") })).toBe(
      cwdFakeBin,
    );

    // When running from node_modules, CWD and ancestor zig-out/bin/hull MUST NOT be selected
    process.env.HULL_NO_DOWNLOAD = "1";
    expect(() =>
      resolveHullBin(nestedApp, undefined, { moduleDir: installedPluginDir }),
    ).toThrow("HULL_NO_DOWNLOAD=1");

    // Explicit hullBin and HULL_BIN still work when installed in node_modules
    expect(resolveHullBin(nestedApp, cwdFakeBin, { moduleDir: installedPluginDir })).toBe(
      cwdFakeBin,
    );
    process.env.HULL_BIN = ancestorFakeBin;
    expect(resolveHullBin(nestedApp, undefined, { moduleDir: installedPluginDir })).toBe(
      ancestorFakeBin,
    );
    expect(fixture.getRequests()).toBe(0);
  });

  test("fails fast on invalid or non-executable explicit hullBin or HULL_BIN", () => {
    const projectDir = join(workRoot, "invalid-bin-project");
    mkdirSync(projectDir, { recursive: true });
    const nonExec = join(workRoot, "not-exec-hull");
    writeFileSync(nonExec, "#!/bin/sh\necho hi\n", "utf8");
    chmodSync(nonExec, 0o644);

    // Explicit hullBin argument
    expect(() => resolveHullBin(projectDir, join(workRoot, "missing-hull"))).toThrow(
      "Configured hullBin is not an executable regular file",
    );
    expect(() => resolveHullBin(projectDir, projectDir)).toThrow(
      "Configured hullBin is not an executable regular file",
    );
    expect(() => resolveHullBin(projectDir, nonExec)).toThrow(
      "Configured hullBin is not an executable regular file",
    );

    // HULL_BIN env var
    process.env.HULL_BIN = join(workRoot, "missing-hull");
    expect(() => resolveHullBin(projectDir)).toThrow("HULL_BIN is not an executable regular file");
    process.env.HULL_BIN = nonExec;
    expect(() => resolveHullBin(projectDir)).toThrow("HULL_BIN is not an executable regular file");
    expect(fixture.getRequests()).toBe(0);
  });
});
