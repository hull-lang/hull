import {
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, isAbsolute, join, relative, resolve } from "node:path";
import { readPackageMetadata } from "./compiler";

export const HULL_TEMPLATES = ["minimal", "compute-vfx", "3d-scene"] as const;
export type HullTemplateName = (typeof HULL_TEMPLATES)[number];

export function isHullTemplateName(value: string): value is HullTemplateName {
  return (HULL_TEMPLATES as readonly string[]).includes(value);
}

export interface ScaffoldOptions {
  readonly targetDir: string;
  readonly workerName?: string;
  readonly template?: HullTemplateName;
  readonly pluginDir: string;
}

interface TemplateEntry {
  readonly relPath: string;
  readonly srcPath: string;
  readonly dstPath: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sanitizeWorkerName(raw: string): string {
  return (
    raw
      .toLowerCase()
      .replace(/[^a-z0-9-]+/g, "-")
      .replace(/^-+|-+$/g, "") || "hull-app"
  );
}

function resolveLocalPackageSpec(realDir: string, pkgDir: string): string {
  const realPkgDir = realpathSync(resolve(pkgDir));
  const relPkg = relative(realDir, realPkgDir).replaceAll("\\", "/");
  if (isAbsolute(relPkg)) {
    return `file:${realPkgDir}`;
  }
  return `file:${relPkg.startsWith(".") ? relPkg : `./${relPkg}`}`;
}

function lstatOrNull(filePath: string) {
  try {
    return lstatSync(filePath);
  } catch (err) {
    if (
      typeof err === "object" &&
      err !== null &&
      "code" in err &&
      err.code === "ENOENT"
    ) {
      return null;
    }
    throw err;
  }
}

function preflightDirsAndFiles(dir: string, subdirs: readonly string[], files: readonly string[]): void {
  for (const d of [dir, ...subdirs]) {
    const st = lstatOrNull(d);
    if (!st) continue;
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to scaffold into symlink directory: ${d}`);
    }
    if (!st.isDirectory()) {
      throw new Error(`Refusing to overwrite non-directory path: ${d}`);
    }
  }
  for (const f of files) {
    const st = lstatOrNull(f);
    if (st) {
      throw new Error(`Refusing to overwrite existing path: ${f}`);
    }
  }
}

function shouldSkipTemplateEntry(name: string): boolean {
  return (
    name === "node_modules" ||
    name === "dist" ||
    name === ".cloudflare" ||
    name === ".DS_Store" ||
    name === ".npmrc" ||
    name === ".env" ||
    name.startsWith(".env.") ||
    name.endsWith(".pem") ||
    name.endsWith(".key") ||
    name.startsWith(".hull")
  );
}

function resolveTemplateDir(
  resolvedPluginDir: string,
  template: HullTemplateName,
  isInstalledPackage: boolean,
): string {
  const packagedDir = join(resolvedPluginDir, "templates", template);
  const monorepoDir = resolve(resolvedPluginDir, "..", "..", "templates", template);
  const candidates = isInstalledPackage ? [packagedDir, monorepoDir] : [monorepoDir, packagedDir];

  for (const candidate of candidates) {
    const st = lstatOrNull(candidate);
    if (st?.isDirectory()) return candidate;
  }

  throw new Error(
    `Hull template "${template}" directory not found (checked ${candidates.join(" and ")})`,
  );
}

function collectTemplateEntries(
  templateRoot: string,
  targetRoot: string,
  relDir: string,
  subdirs: string[],
  files: TemplateEntry[],
): void {
  const curDir = relDir.length > 0 ? join(templateRoot, relDir) : templateRoot;
  const names = readdirSync(curDir).sort((a, b) => a.localeCompare(b));
  for (const name of names) {
    if (shouldSkipTemplateEntry(name)) continue;
    const outName = name === "_gitignore" ? ".gitignore" : name;
    const relPath = relDir.length > 0 ? join(relDir, name) : name;
    const dstRelPath = relDir.length > 0 ? join(relDir, outName) : outName;
    const srcPath = join(templateRoot, relPath);
    const dstPath = join(targetRoot, dstRelPath);
    const st = lstatSync(srcPath);
    if (st.isSymbolicLink()) {
      throw new Error(`Refusing to copy symlink from template: ${srcPath}`);
    }
    if (st.isDirectory()) {
      subdirs.push(dstPath);
      collectTemplateEntries(templateRoot, targetRoot, relPath, subdirs, files);
    } else if (st.isFile()) {
      files.push({ relPath, srcPath, dstPath });
    }
  }
}

function rewritePackageJson(
  rawText: string,
  opts: {
    readonly workerName: string;
    readonly sdkSpec: string;
    readonly pluginSpec: string;
    readonly hasLocalSdk: boolean;
  },
): { readonly content: string; readonly defaultAppName: string | null } {
  const parsed: unknown = JSON.parse(rawText);
  if (!isRecord(parsed)) {
    throw new Error("Template package.json must be a JSON object");
  }
  const defaultAppName =
    typeof parsed.name === "string" && parsed.name.trim().length > 0 ? parsed.name.trim() : null;

  const nextDeps: Record<string, unknown> = isRecord(parsed.dependencies)
    ? { ...parsed.dependencies }
    : {};
  nextDeps["@hull-lang/sdk"] = opts.sdkSpec;

  const nextDevDeps: Record<string, unknown> = isRecord(parsed.devDependencies)
    ? { ...parsed.devDependencies }
    : {};
  nextDevDeps["@hull-lang/vite"] = opts.pluginSpec;

  const nextPkg: Record<string, unknown> = {
    ...parsed,
    name: opts.workerName,
    dependencies: nextDeps,
    devDependencies: nextDevDeps,
  };

  if (opts.hasLocalSdk) {
    const existingOverrides = isRecord(parsed.overrides) ? parsed.overrides : {};
    nextPkg.overrides = {
      ...existingOverrides,
      "@hull-lang/sdk": opts.sdkSpec,
    };
  }

  return {
    content: `${JSON.stringify(nextPkg, null, 2)}\n`,
    defaultAppName,
  };
}

function renderTemplateText(
  rawText: string,
  workerName: string,
  defaultAppName: string | null,
): string {
  let out = rawText.replaceAll("{{APP_NAME}}", workerName);
  if (defaultAppName !== null && defaultAppName !== workerName) {
    out = out.replaceAll(defaultAppName, workerName);
  }
  return out;
}

export function scaffoldHullViteSite(opts: ScaffoldOptions): {
  readonly dir: string;
  readonly workerName: string;
  readonly template: HullTemplateName;
} {
  const rawTemplate: string = opts.template ?? "minimal";
  if (!isHullTemplateName(rawTemplate)) {
    throw new Error(
      `Unknown Hull template "${rawTemplate}". Valid templates: ${HULL_TEMPLATES.join(", ")}`,
    );
  }
  const template: HullTemplateName = rawTemplate;

  const dir = resolve(opts.targetDir);
  const resolvedPluginDir = resolve(opts.pluginDir);
  const isInstalledPackage =
    resolvedPluginDir.includes("/node_modules/") || resolvedPluginDir.includes("\\node_modules\\");
  const templateDir = resolveTemplateDir(resolvedPluginDir, template, isInstalledPackage);

  const targetSubdirs: string[] = [];
  const entries: TemplateEntry[] = [];
  collectTemplateEntries(templateDir, dir, "", targetSubdirs, entries);

  const pkgEntry = entries.find((e) => e.relPath === "package.json");
  if (!pkgEntry) {
    throw new Error(`Hull template "${template}" is missing package.json at ${templateDir}`);
  }

  preflightDirsAndFiles(
    dir,
    targetSubdirs,
    entries.map((e) => e.dstPath),
  );

  const workerName = sanitizeWorkerName(opts.workerName ?? basename(dir));
  mkdirSync(dir, { recursive: true });
  for (const subdir of targetSubdirs) {
    mkdirSync(subdir, { recursive: true });
  }

  const realDir = realpathSync(dir);
  const pkgMeta = readPackageMetadata(resolvedPluginDir);
  const versionRange = `^${pkgMeta.version}`;
  let pluginSpec: string;
  let sdkSpec: string;
  let hasLocalSdk = false;
  if (isInstalledPackage) {
    pluginSpec = versionRange;
    sdkSpec = versionRange;
  } else {
    pluginSpec = resolveLocalPackageSpec(realDir, resolvedPluginDir);
    const siblingSdkDir = resolve(resolvedPluginDir, "..", "hull-sdk");
    if (existsSync(join(siblingSdkDir, "package.json"))) {
      sdkSpec = resolveLocalPackageSpec(realDir, siblingSdkDir);
      hasLocalSdk = true;
    } else {
      sdkSpec = versionRange;
    }
  }

  const rawPkgText = readFileSync(pkgEntry.srcPath, "utf8");
  const { content: pkgContent, defaultAppName } = rewritePackageJson(rawPkgText, {
    workerName,
    sdkSpec,
    pluginSpec,
    hasLocalSdk,
  });

  const writeExclusive = (filePath: string, content: string): void => {
    mkdirSync(dirname(filePath), { recursive: true });
    writeFileSync(filePath, content, { encoding: "utf8", flag: "wx" });
  };

  for (const entry of entries) {
    if (entry.relPath === "package.json") {
      writeExclusive(entry.dstPath, pkgContent);
      continue;
    }
    const raw = readFileSync(entry.srcPath, "utf8");
    writeExclusive(entry.dstPath, renderTemplateText(raw, workerName, defaultAppName));
  }

  return { dir, workerName, template };
}
