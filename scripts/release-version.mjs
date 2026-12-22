#!/usr/bin/env node
// Single-source-of-truth version checker & bumper for the hull monorepo.
// Usage:
//   node scripts/release-version.mjs --check <X.Y.Z>
//   node scripts/release-version.mjs --bump <X.Y.Z>

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SEMVER_RE = /^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?$/;

const CLI_MAIN = "packages/hull-cli/src/main.zig";
const SDK_PKG = "js/hull-sdk/package.json";
const VITE_PKG = "js/hull-vite/package.json";
const TEMPLATE_PKGS = [
  "templates/minimal/package.json",
  "templates/compute-vfx/package.json",
  "templates/3d-scene/package.json",
];

function read(rel) {
  return fs.readFileSync(path.join(ROOT, rel), "utf8");
}

function write(rel, content) {
  fs.writeFileSync(path.join(ROOT, rel), content, "utf8");
}

function readJson(rel) {
  return JSON.parse(read(rel));
}

function writeJson(rel, obj) {
  write(rel, `${JSON.stringify(obj, null, 2)}\n`);
}

function checkVersion(expected) {
  const errors = [];

  const mainZig = read(CLI_MAIN);
  const versionLine = `try stdout.writeAll("hull ${expected}\\n");`;
  const bannerLine = `\\\\hull ${expected} — `;
  if (!mainZig.includes(versionLine)) {
    errors.push(`${CLI_MAIN}: missing \`${versionLine}\``);
  }
  if (!mainZig.includes(bannerLine)) {
    errors.push(`${CLI_MAIN}: missing help banner starting with \`${bannerLine}\``);
  }

  const sdk = readJson(SDK_PKG);
  if (sdk.version !== expected) {
    errors.push(`${SDK_PKG}: version=${sdk.version} !== ${expected}`);
  }

  const vite = readJson(VITE_PKG);
  if (vite.version !== expected) {
    errors.push(`${VITE_PKG}: version=${vite.version} !== ${expected}`);
  }
  if (vite.hullVersion !== expected) {
    errors.push(`${VITE_PKG}: hullVersion=${vite.hullVersion} !== ${expected}`);
  }

  const expectedRange = `^${expected}`;
  for (const rel of TEMPLATE_PKGS) {
    const pkg = readJson(rel);
    const sdkDep = pkg.dependencies?.["@hull-lang/sdk"];
    const viteDep = pkg.devDependencies?.["@hull-lang/vite"];
    if (sdkDep !== expectedRange) {
      errors.push(`${rel}: dependencies["@hull-lang/sdk"]=${sdkDep} !== ${expectedRange}`);
    }
    if (viteDep !== expectedRange) {
      errors.push(`${rel}: devDependencies["@hull-lang/vite"]=${viteDep} !== ${expectedRange}`);
    }
  }

  if (errors.length > 0) {
    console.error(`Version check failed for ${expected}:`);
    for (const err of errors) console.error(`  - ${err}`);
    process.exit(1);
  }

  console.log(
    `Verified version ${expected} across ${CLI_MAIN}, ${SDK_PKG}, ${VITE_PKG}, and ${TEMPLATE_PKGS.length} templates.`,
  );
}

function bumpVersion(next) {
  let mainZig = read(CLI_MAIN);
  const nextMainZig = mainZig
    .replace(
      /try stdout\.writeAll\("hull [^"]+\\n"\);/,
      `try stdout.writeAll("hull ${next}\\n");`,
    )
    .replace(
      /\\\\hull [^\s]+ — /,
      `\\\\hull ${next} — `,
    );
  if (nextMainZig === mainZig && !mainZig.includes(`hull ${next}\\n`)) {
    throw new Error(`Failed to locate version strings in ${CLI_MAIN}`);
  }
  write(CLI_MAIN, nextMainZig);

  const sdk = readJson(SDK_PKG);
  sdk.version = next;
  writeJson(SDK_PKG, sdk);

  const vite = readJson(VITE_PKG);
  vite.version = next;
  vite.hullVersion = next;
  writeJson(VITE_PKG, vite);

  const nextRange = `^${next}`;
  for (const rel of TEMPLATE_PKGS) {
    const pkg = readJson(rel);
    if (pkg.dependencies?.["@hull-lang/sdk"]) pkg.dependencies["@hull-lang/sdk"] = nextRange;
    if (pkg.devDependencies?.["@hull-lang/vite"]) pkg.devDependencies["@hull-lang/vite"] = nextRange;
    writeJson(rel, pkg);
  }

  checkVersion(next);
}

const [mode, rawVersion] = process.argv.slice(2);
if ((mode !== "--check" && mode !== "--bump") || !rawVersion) {
  console.error("Usage: node scripts/release-version.mjs <--check|--bump> <X.Y.Z>");
  process.exit(2);
}

const version = rawVersion.startsWith("v") ? rawVersion.slice(1) : rawVersion;
if (!SEMVER_RE.test(version)) {
  console.error(`Invalid semver version: "${rawVersion}" (expected X.Y.Z or X.Y.Z-pre.N)`);
  process.exit(2);
}

if (mode === "--check") checkVersion(version);
else bumpVersion(version);
