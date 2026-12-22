#!/usr/bin/env node
// Deterministic GitHub Release notes generator for hull-lang/hull.
// Combines:
//   1. Optional curated highlights from docs/releases/<tag>.md (if checked in)
//   2. GitHub's native PR-based release notes (.github/release.yml) when available
//   3. Conventional-commit fallback if no PRs were listed between prev_tag..tag
//   4. Install commands, npm versions, archive sizes, and SHA-256 checksums
//
// Usage:
//   node scripts/build-release-notes.mjs --tag v0.4.0 --dist dist --out dist/RELEASE_NOTES.md

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i];
    const v = argv[i + 1];
    if (!k?.startsWith("--") || !v) {
      throw new Error(`Invalid argument pair: ${k ?? ""} ${v ?? ""}`);
    }
    out[k.slice(2)] = v;
  }
  if (!out.tag || !out.out) {
    throw new Error("Usage: node scripts/build-release-notes.mjs --tag vX.Y.Z [--dist dist] --out path.md");
  }
  return out;
}

function git(args, allowFail = false) {
  try {
    return execFileSync("git", args, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();
  } catch (err) {
    if (allowFail) return "";
    throw err;
  }
}

function findPreviousTag(tag) {
  const tags = git(["tag", "--list", "v*", "--sort=-v:refname"], true)
    .split("\n")
    .map((t) => t.trim())
    .filter(Boolean);
  const idx = tags.indexOf(tag);
  if (idx >= 0 && idx + 1 < tags.length) return tags[idx + 1];
  return tags.find((t) => t !== tag) ?? "";
}

async function fetchGithubGeneratedNotes(repo, tag, prevTag) {
  const token = process.env.GITHUB_TOKEN || process.env.GH_TOKEN;
  if (!token || !repo) return "";
  const payload = { tag_name: tag };
  if (prevTag) payload.previous_tag_name = prevTag;
  const res = await fetch(`https://api.github.com/repos/${repo}/releases/generate-notes`, {
    method: "POST",
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: `Bearer ${token}`,
      "X-GitHub-Api-Version": "2022-11-28",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return "";
  const data = await res.json();
  return typeof data?.body === "string" ? data.body.trim() : "";
}

const COMMIT_GROUPS = [
  { key: "breaking", title: "Breaking Changes", match: (s) => /^[a-z]+(\([^)]+\))?!:/.test(s) },
  { key: "feat", title: "Features", match: (s) => /^feat(\([^)]+\))?:/.test(s) },
  { key: "perf", title: "Performance", match: (s) => /^perf(\([^)]+\))?:/.test(s) },
  { key: "fix", title: "Bug Fixes", match: (s) => /^fix(\([^)]+\))?:/.test(s) },
  { key: "security", title: "Security", match: (s) => /^security(\([^)]+\))?:/.test(s) },
  { key: "docs", title: "Documentation", match: (s) => /^docs(\([^)]+\))?:/.test(s) },
  { key: "other", title: "Other Changes", match: () => true },
];

function buildCommitNotes(repo, tag, prevTag) {
  const range = prevTag ? `${prevTag}..${tag}` : tag;
  const raw = git(["log", "--no-merges", "--format=%H%x1f%h%x1f%s", range], true);
  if (!raw) return "";

  const buckets = new Map(COMMIT_GROUPS.map((g) => [g.key, []]));
  for (const line of raw.split("\n")) {
    const [full, short, subject] = line.split("\x1f");
    if (!full || !subject) continue;
    if (/^chore\(release\):/i.test(subject)) continue;
    const group = COMMIT_GROUPS.find((g) => g.match(subject)) ?? COMMIT_GROUPS[COMMIT_GROUPS.length - 1];
    const clean = subject.replace(/^[a-z]+(\([^)]+\))?!?:\s*/, "");
    const link = repo ? `[\`${short}\`](https://github.com/${repo}/commit/${full})` : `\`${short}\``;
    buckets.get(group.key).push(`- ${clean} (${link})`);
  }

  const sections = [];
  for (const g of COMMIT_GROUPS) {
    const items = buckets.get(g.key);
    if (items.length > 0) sections.push(`### ${g.title}\n\n${items.join("\n")}`);
  }
  if (prevTag && repo) {
    sections.push(`**Full Changelog**: https://github.com/${repo}/compare/${prevTag}...${tag}`);
  }
  return sections.join("\n\n");
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function buildArtifactsSection(tag, distDir) {
  const version = tag.replace(/^v/, "");
  const lines = [
    "## Install",
    "",
    "```sh",
    "curl -fsSL https://hull-lang.org/install.sh | sh",
    `# npm: @hull-lang/sdk@${version}  @hull-lang/vite@${version}`,
    "```",
  ];

  if (distDir && fs.existsSync(distDir)) {
    const sumsPath = path.join(distDir, "SHA256SUMS.txt");
    if (fs.existsSync(sumsPath)) {
      const entries = fs
        .readFileSync(sumsPath, "utf8")
        .trim()
        .split("\n")
        .filter(Boolean)
        .map((line) => {
          const [sha, file] = line.trim().split(/\s+/);
          const full = path.join(distDir, file);
          const size = fs.existsSync(full) ? formatBytes(fs.statSync(full).size) : "—";
          return `| \`${file}\` | ${size} | \`${sha}\` |`;
        });
      if (entries.length > 0) {
        lines.push(
          "",
          "## Binaries & Checksums",
          "",
          "| Archive | Size | SHA-256 |",
          "| :--- | ---: | :--- |",
          ...entries,
        );
      }
    }
  }

  return lines.join("\n");
}

const args = parseArgs(process.argv.slice(2));
const repo = process.env.GITHUB_REPOSITORY || "hull-lang/hull";
const prevTag = findPreviousTag(args.tag);

const parts = [];

const curatedPath = path.join("docs", "releases", `${args.tag}.md`);
if (fs.existsSync(curatedPath)) {
  const curated = fs.readFileSync(curatedPath, "utf8").trim();
  if (curated) parts.push(curated);
}

const ghNotes = await fetchGithubGeneratedNotes(repo, args.tag, prevTag);
const hasPrBullets = /^[\*\-]\s+/m.test(ghNotes);
if (hasPrBullets) {
  parts.push(ghNotes);
} else {
  const commitNotes = buildCommitNotes(repo, args.tag, prevTag);
  if (commitNotes) parts.push(`## What's Changed\n\n${commitNotes}`);
  else if (ghNotes) parts.push(ghNotes);
}

parts.push(buildArtifactsSection(args.tag, args.dist));

const finalBody = `${parts.filter(Boolean).join("\n\n")}\n`;
fs.mkdirSync(path.dirname(args.out), { recursive: true });
fs.writeFileSync(args.out, finalBody, "utf8");
console.log(`Generated release notes for ${args.tag} (${finalBody.length} bytes) -> ${args.out}`);
