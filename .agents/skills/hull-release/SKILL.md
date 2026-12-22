---
name: hull-release
description: Deterministic maintainer procedure for preparing PRs, bumping versions, verifying security/hygiene gates, cutting tags, and publishing hull-lang/hull releases with automatic release notes. Use whenever preparing a release, updating version numbers, or troubleshooting release CI.
---

# Hull Release Skill (Maintainer)

Follow this fail-closed runbook for every `hull-lang/hull` release. Canonical reference: [docs/RELEASING.md](../../../docs/RELEASING.md).

## Hard Rules (Never Violate)

1. **PRs first, squash-merge only.** Never push directly to `main`. Every change (including version bumps) lands via a branch + Pull Request with green `Build & Test (ubuntu-latest)` CI, then squash-merges into `main`.
2. **Never tag unmerged commits.** Only tag a commit already on `origin/main` after CI is green. `.github/workflows/release.yml` enforces `git merge-base --is-ancestor HEAD origin/main`.
3. **Never move or delete a published tag.** Once a GitHub Release or npm tarball exists for `vX.Y.Z`, ship fixes in a new PR and cut `vX.Y.(Z+1)`.
4. **Never publish from a local machine.** Do not run `npm publish` or `gh release create` locally; all artifacts and Sigstore provenance come exclusively from `.github/workflows/release.yml`.
5. **Explicit user confirmation required** before merging a PR, pushing a release tag, or modifying repository rulesets.

## Step 1 — Pre-Release Audit

Before cutting a release branch:
- Confirm all intended PRs are merged into `origin/main` and carry accurate Conventional Commit titles + category labels (`enhancement`, `performance`, `bug`, `security`, `documentation`, `breaking`) so [.github/release.yml](../../../.github/release.yml) categorizes them cleanly.
- Check for leaked private paths, credentials, or untracked artifacts:
  ```sh
  git status --short
  git grep -n "/Users/" -- packages/ js/ libs/ templates/ scripts/ .github/ docs/ || true
  ```
- Confirm `main` CI is green:
  ```sh
  gh run list --repo hull-lang/hull --branch main --workflow ci.yml --limit 3
  ```

## Step 2 — Version Bump & Optional Release Notes PR

1. Create a release branch from `origin/main`:
   ```sh
   git fetch origin main
   git checkout -b release/vX.Y.Z origin/main
   ```
2. Bump all 6 lockstep version locations with the single-source-of-truth script (never edit them by hand):
   ```sh
   bun run release:bump X.Y.Z
   ```
3. Optional: for minor/milestone releases, add concise curated highlights in `docs/releases/vX.Y.Z.md` (grounded strictly in verified benchmarks/PRs). [scripts/build-release-notes.mjs](../../../scripts/build-release-notes.mjs) prepends it to the auto-generated PR changelog and appends install commands + archive sizes + `SHA256SUMS.txt`.
4. Run full local verification:
   ```sh
   bun run release:check X.Y.Z
   bun run test:all
   zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl
   zig build -Doptimize=ReleaseFast
   ```
   Also dry-run the release-notes generator locally if desired:
   ```sh
   node scripts/build-release-notes.mjs --tag vX.Y.Z --out /tmp/preview-release-notes.md
   ```
5. Commit with `chore(release): vX.Y.Z`, push the branch, and open a PR labeled `release`:
   ```sh
   gh pr create --title "chore(release): vX.Y.Z" --label release --body "Bump hull CLI, @hull-lang/sdk, @hull-lang/vite, and templates to X.Y.Z."
   ```
6. Wait for `Build & Test (ubuntu-latest)` to pass, then squash-merge the PR into `main`.

## Step 3 — Tag & Verify Publication

1. Pull the squash-merged `main` commit and push an annotated tag:
   ```sh
   git checkout main && git pull --ff-only origin main
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```
   - Use `-rc.N` / `-beta.N` suffix for prereleases (automatically marked GitHub prerelease + npm `@next` tag).
2. Watch the Release workflow to completion:
   ```sh
   RUN_ID=$(gh run list --repo hull-lang/hull --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')
   gh run watch --repo hull-lang/hull --exit-status "$RUN_ID"
   ```
3. Verify all live surfaces before reporting done:
   - GitHub Release exists with 3 archives (`hull-aarch64-macos.tar.gz`, `hull-x86_64-linux.tar.gz`, `hull-aarch64-linux.tar.gz`), `SHA256SUMS.txt`, and populated release notes (`gh release view vX.Y.Z --repo hull-lang/hull`).
   - npm packages published with provenance (`npm view @hull-lang/sdk@X.Y.Z version` and `npm view @hull-lang/vite@X.Y.Z version`; allow 1–2 min for npm async provenance queue).
   - State **Verified** vs **Not verified** explicitly.

## Failure Recovery

- **If `verify` fails before `release`:** nothing was published. Fix via a normal PR to `main` and cut a new patch tag (or wait for explicit maintainer approval if an unpublished tag must be cleaned up).
- **If `publish-npm` fails after `release`:** `release.yml` supports `workflow_dispatch` with `tag: vX.Y.Z` and skips any package already published on npm. Never re-tag; re-run `workflow_dispatch` on the existing tag once the npm issue is resolved.
