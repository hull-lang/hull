import { describe, expect, test } from "bun:test";
import { execFileSync, spawnSync } from "node:child_process";
import {
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { runCli, formatCliHelp } from "../src/cli.ts";
import { compileHullFile, readPackageMetadata, resolveHullBin } from "../src/compiler.ts";
import { generateHullTypes } from "../src/dts.ts";
import { HULL_TEMPLATES, isHullTemplateName, scaffoldHullViteSite } from "../src/init.ts";
import { processWgslFile } from "../src/wgsl.ts";

const PLUGIN_DIR = resolve(import.meta.dir, "..");
const REPO_ROOT = resolve(PLUGIN_DIR, "..", "..");
const TEMPLATES_ROOT = join(REPO_ROOT, "templates");
const HULL_BIN = resolveHullBin(PLUGIN_DIR);

function walkFiles(dir: string, out: string[] = []): string[] {
  if (!existsSync(dir)) return out;
  for (const name of readdirSync(dir)) {
    if (
      name === "node_modules" ||
      name === "dist" ||
      name === ".cloudflare" ||
      name.startsWith(".hull")
    ) {
      continue;
    }
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) {
      walkFiles(full, out);
    } else if (st.isFile()) {
      out.push(full);
    }
  }
  return out;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function runChecked(
  cmd: string,
  args: readonly string[],
  cwd: string,
  env: NodeJS.ProcessEnv,
): void {
  const res = spawnSync(cmd, args, { cwd, env, encoding: "utf8" });
  if (res.status !== 0) {
    throw new Error(
      `Command failed (${res.status}): ${cmd} ${args.join(" ")}\n--- stdout ---\n${res.stdout}\n--- stderr ---\n${res.stderr}`,
    );
  }
}

describe("@hull-lang/vite starter templates", () => {
  test("template metadata, CLI help, and unknown template fail-closed guards", async () => {
    expect(HULL_TEMPLATES).toEqual(["minimal", "compute-vfx", "3d-scene"]);
    expect(isHullTemplateName("minimal")).toBe(true);
    expect(isHullTemplateName("compute-vfx")).toBe(true);
    expect(isHullTemplateName("3d-scene")).toBe(true);
    expect(isHullTemplateName("nope")).toBe(false);
    expect(formatCliHelp()).toContain("--template=minimal|compute-vfx|3d-scene");

    // Verify source templates use published semver matching js/hull-vite and zero forbidden shortcuts
    const pkgMeta = readPackageMetadata(PLUGIN_DIR);
    const expectedRange = `^${pkgMeta.version}`;
    for (const template of HULL_TEMPLATES) {
      const tmplDir = join(TEMPLATES_ROOT, template);
      expect(existsSync(join(tmplDir, ".config.hull"))).toBe(true);
      expect(existsSync(join(tmplDir, "AGENTS.md"))).toBe(true);
      const packagedDir = join(PLUGIN_DIR, "templates", template);
      if (existsSync(packagedDir)) {
        expect(existsSync(join(packagedDir, ".config.hull"))).toBe(true);
        expect(existsSync(join(packagedDir, "AGENTS.md"))).toBe(true);
      }
      const pkgRaw: unknown = JSON.parse(readFileSync(join(tmplDir, "package.json"), "utf8"));
      expect(isRecord(pkgRaw)).toBe(true);
      if (isRecord(pkgRaw)) {
        const deps = isRecord(pkgRaw.dependencies) ? pkgRaw.dependencies : {};
        const devDeps = isRecord(pkgRaw.devDependencies) ? pkgRaw.devDependencies : {};
        expect(deps["@hull-lang/sdk"]).toBe(expectedRange);
        expect(devDeps["@hull-lang/vite"]).toBe(expectedRange);
      }

      const viteCfg = readFileSync(join(tmplDir, "vite.config.ts"), "utf8");
      expect(viteCfg).toContain("hull({ check: true })");

      for (const file of walkFiles(tmplDir)) {
        const text = readFileSync(file, "utf8");
        expect(text).not.toContain("/Users/");
        if (file.endsWith(".ts") || file.endsWith(".tsx")) {
          expect(text).not.toMatch(/\bas\s+(?:any|unknown|never)\b/);
          expect(text).not.toContain("@ts-ignore");
          expect(text).not.toMatch(/\w+![.[\]),;]/);
        }
      }
    }

    const workRoot = mkdtempSync(join(tmpdir(), "hull-vite-bad-tmpl-"));
    try {
      const badDir = join(workRoot, "bad-app");
      const badOpts = JSON.parse(
        JSON.stringify({ targetDir: badDir, pluginDir: PLUGIN_DIR, template: "nope" }),
      );
      expect(() => scaffoldHullViteSite(badOpts)).toThrow('Unknown Hull template "nope"');
      expect(existsSync(badDir)).toBe(false);

      const cliCode1 = await runCli(["init", badDir, "--template=nope"], PLUGIN_DIR);
      expect(cliCode1).toBe(1);
      expect(existsSync(badDir)).toBe(false);

      const cliCode2 = await runCli(["init", badDir, "-t", "nope"], PLUGIN_DIR);
      expect(cliCode2).toBe(1);
      expect(existsSync(badDir)).toBe(false);

      const cliCode3 = await runCli(["init", badDir, "--template"], PLUGIN_DIR);
      expect(cliCode3).toBe(1);
      expect(existsSync(badDir)).toBe(false);

      // Verify CLI init with valid --template and --name rewrites app identity cleanly
      const goodDir = join(workRoot, "custom-vfx");
      const okCode = await runCli(
        ["init", goodDir, "--template=compute-vfx", "--name=nebula-demo"],
        PLUGIN_DIR,
      );
      expect(okCode).toBe(0);
      expect(readFileSync(join(goodDir, "vite.config.ts"), "utf8")).toContain('"nebula-demo"');
      expect(readFileSync(join(goodDir, "index.html"), "utf8")).toContain("nebula-demo");
      expect(readFileSync(join(goodDir, "worker", "index.ts"), "utf8")).toContain('"nebula-demo"');
      expect(readFileSync(join(goodDir, "src", "App.tsx"), "utf8")).not.toContain("hull-compute-vfx");
      expect(existsSync(join(goodDir, ".config.hull"))).toBe(true);
      expect(readFileSync(join(goodDir, ".config.hull"), "utf8")).toContain("max_file_lines: 500");
      expect(existsSync(join(goodDir, "AGENTS.md"))).toBe(true);
      const agentsMd = readFileSync(join(goodDir, "AGENTS.md"), "utf8");
      expect(agentsMd).toContain("npx skills add hull-lang/skills");
      expect(agentsMd).toContain("hull guide");
    } finally {
      rmSync(workRoot, { recursive: true, force: true });
    }
  });

  test(
    "all 3 templates pass hull fmt --check, hull check --budget, hull check --wgsl, hull-vite types, tsc --noEmit, and vite build",
    () => {
      const workRoot = mkdtempSync(join(tmpdir(), "hull-vite-templates-e2e-"));
      const sharedNodeModulesHolder = join(workRoot, "minimal");
      try {
        for (const template of HULL_TEMPLATES) {
          const targetDir = join(workRoot, template);
          const workerName = `test-${template}`;
          const res = scaffoldHullViteSite({
            targetDir,
            workerName,
            template,
            pluginDir: PLUGIN_DIR,
          });
          expect(res.template).toBe(template);
          expect(res.workerName).toBe(workerName);
          expect(existsSync(join(targetDir, ".config.hull"))).toBe(true);
          expect(existsSync(join(targetDir, "AGENTS.md"))).toBe(true);

          const srcFiles = walkFiles(join(targetDir, "src"));
          const hullFiles = srcFiles.filter((f) => f.endsWith(".hull"));
          const wgslFiles = srcFiles.filter((f) => f.endsWith(".wgsl"));
          expect(hullFiles.length).toBeGreaterThan(0);

          // 1. Every .hull file passes `hull fmt --check` and `hull check --budget`
          for (const hullFile of hullFiles) {
            execFileSync(HULL_BIN, ["fmt", "--check", hullFile], {
              cwd: targetDir,
              stdio: "pipe",
            });
            execFileSync(HULL_BIN, ["check", "--budget", hullFile], {
              cwd: targetDir,
              stdio: "pipe",
            });
          }

          // 2. Every .wgsl file passes `hull check --wgsl --json` (0 errors, 0 perf warnings)
          //    both standalone and after `@hull-structs` expansion
          for (const wgslFile of wgslFiles) {
            const rawJson = execFileSync(HULL_BIN, ["check", "--wgsl", "--json", wgslFile], {
              cwd: targetDir,
              encoding: "utf8",
              stdio: ["ignore", "pipe", "pipe"],
            });
            const parsed: unknown = JSON.parse(rawJson);
            expect(isRecord(parsed)).toBe(true);
            if (isRecord(parsed)) {
              expect(parsed.ok).toBe(true);
              expect(Array.isArray(parsed.diagnostics) ? parsed.diagnostics : []).toEqual([]);
            }

            const expanded = processWgslFile({
              hullBin: HULL_BIN,
              root: targetDir,
              wgslFile,
              checkHull: true,
            });
            expect(expanded.warnings ?? []).toEqual([]);
          }

          // 3. compute-vfx emitted compute.wgsl passes `hull check --wgsl --json` with 0 diagnostics
          if (template === "compute-vfx") {
            const compiled = compileHullFile({
              hullBin: HULL_BIN,
              root: targetDir,
              entryFile: join(targetDir, "src", "field.hull"),
              target: "compute",
              check: true,
            });
            expect(compiled.wgslComputePath).not.toBeNull();
            if (compiled.wgslComputePath) {
              const rawJson = execFileSync(
                HULL_BIN,
                ["check", "--wgsl", "--json", compiled.wgslComputePath],
                {
                  cwd: targetDir,
                  encoding: "utf8",
                  stdio: ["ignore", "pipe", "pipe"],
                },
              );
              const parsed: unknown = JSON.parse(rawJson);
              expect(isRecord(parsed)).toBe(true);
              if (isRecord(parsed)) {
                expect(parsed.ok).toBe(true);
                expect(Array.isArray(parsed.diagnostics) ? parsed.diagnostics : []).toEqual([]);
                const spaces = Array.isArray(parsed.tune_spaces) ? parsed.tune_spaces : [];
                const stepSpace = spaces.find(
                  (s) => isRecord(s) && s.entryPoint === "step_particles",
                );
                expect(isRecord(stepSpace)).toBe(true);
                if (isRecord(stepSpace)) {
                  expect(stepSpace.bitExact).toBe(true);
                  expect(stepSpace.vec4EntryPoint).toBe("step_particles_vec4");
                }
              }
            }
          }

          // 4. Generate strict zero-any `.hull-types/hull-modules.d.ts`
          const dtsRes = generateHullTypes({
            root: targetDir,
            hullBin: HULL_BIN,
            check: true,
          });
          expect(dtsRes.count).toBeGreaterThan(0);
          const dtsText = readFileSync(dtsRes.outFile, "utf8").replace(/\/\/.*$/gm, "");
          expect(dtsText).not.toMatch(/\bany\b/);

          // 5. Install once into the first sibling template and share `node_modules` across siblings
          //    (identical deps + identical relative `file:` paths to workspace packages)
          if (targetDir === sharedNodeModulesHolder) {
            execFileSync("bun", ["install"], { cwd: targetDir, stdio: "pipe" });
          } else {
            symlinkSync(
              join(sharedNodeModulesHolder, "node_modules"),
              join(targetDir, "node_modules"),
              "dir",
            );
          }

          // 6. Run `tsc --noEmit --skipLibCheck false` and `vite build`
          const env = { ...process.env, HULL_BIN, HULL_NO_DOWNLOAD: "1" };
          runChecked(
            join(targetDir, "node_modules", ".bin", "tsc"),
            ["--noEmit", "--skipLibCheck", "false"],
            targetDir,
            env,
          );
          runChecked(join(targetDir, "node_modules", ".bin", "vite"), ["build"], targetDir, env);

          // 7. Verify production output contains `dist/public/index.html` and hashed `.wasm` asset
          const distPublic = join(targetDir, "dist", "public");
          expect(existsSync(join(distPublic, "index.html"))).toBe(true);
          const assetsDir = join(distPublic, "assets");
          expect(existsSync(assetsDir)).toBe(true);
          const assetFiles = readdirSync(assetsDir);
          expect(assetFiles.some((f) => f.endsWith(".wasm"))).toBe(true);
          expect(assetFiles.some((f) => f.endsWith(".js"))).toBe(true);
          expect(
            existsSync(join(targetDir, ".cloudflare/output/v1/workers/default/worker.config.json")),
          ).toBe(true);
        }
      } finally {
        rmSync(workRoot, { recursive: true, force: true });
      }
    },
    { timeout: 30_000 },
  );

  test("compileHullFile surfaces W_FILE_TOO_LARGE warnings on cold and cached runs and honors lint.max_file_lines: 0", () => {
    const workRoot = mkdtempSync(join(tmpdir(), "hull-vite-warn-"));
    try {
      const entry = join(workRoot, "big.hull");
      const lines = ["hull Big {", "  x: u32", "}", "pub action inc() effects pure {", "  Big.x += 1", "}"];
      while (lines.length < 520) lines.push("// pad");
      writeFileSync(entry, `${lines.join("\n")}\n`, "utf8");

      const cold = compileHullFile({ hullBin: HULL_BIN, root: workRoot, entryFile: entry, target: "wasm", check: true });
      expect(cold.warnings.length).toBe(1);
      expect(cold.warnings[0]).toContain("W_FILE_TOO_LARGE");

      const cached = compileHullFile({ hullBin: HULL_BIN, root: workRoot, entryFile: entry, target: "wasm", check: true });
      expect(cached.warnings).toEqual(cold.warnings);

      writeFileSync(join(workRoot, ".config.hull"), "config {\n  lint { max_file_lines: 0 }\n}\n", "utf8");
      const disabled = compileHullFile({ hullBin: HULL_BIN, root: workRoot, entryFile: entry, target: "wasm", check: true });
      expect(disabled.warnings).toEqual([]);
    } finally {
      rmSync(workRoot, { recursive: true, force: true });
    }
  });
});
