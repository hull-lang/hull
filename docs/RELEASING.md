# Releasing Hull

Hull ships in lockstep across the Zig compiler binary (`hull`), npm packages (`@hull-lang/sdk`, `@hull-lang/vite`), and starter templates (`templates/{minimal,compute-vfx,3d-scene}`).

All changes land on `main` through **Pull Requests with squash merges** after CI (`Build & Test (ubuntu-latest)`) passes. Direct pushes to `main` and modifications to published `v*` tags are blocked by repository rulesets.

## Versioning Policy

Hull is pre-1.0 (`0.x.y`):
- **Minor (`0.X.0`):** new language/compiler features, new SDK/Vite primitives, or intentional pre-1.0 breaking changes.
- **Patch (`0.X.Y`):** bug fixes, CI/platform parity fixes, doc/template fixes, or security patches.
- **Prerelease (`0.X.Y-rc.1`):** publishes as a GitHub prerelease and npm `@next` dist-tag (never overwrites `@latest`).

## PR & Commit Conventions (Feeds Automatic Release Notes)

GitHub Release notes are generated automatically from merged PRs via [.github/release.yml](../.github/release.yml) and [scripts/build-release-notes.mjs](../scripts/build-release-notes.mjs):

1. Use Conventional Commit prefixes on PR titles (which become squash commit subjects):
   - `feat(scope): ...`
   - `fix(scope): ...`
   - `perf(scope): ...`
   - `security(scope): ...`
   - `docs(scope): ...`
   - `chore(scope): ...` (use `chore(release): vX.Y.Z` for version-bump PRs)
2. Apply one category label to every PR before merging:
   - `enhancement` → **Features**
   - `performance` → **Performance**
   - `bug` → **Bug Fixes**
   - `security` → **Security**
   - `documentation` → **Documentation**
   - `breaking` → **Breaking Changes**
   - `release` or `ignore-for-release` → excluded from release notes
3. For major or milestone releases, you may optionally commit curated highlights in `docs/releases/vX.Y.Z.md` in the release PR. `build-release-notes.mjs` prepends it above the generated PR changelog and appends install commands, archive sizes, and `SHA256SUMS.txt`.

## Deterministic Release Procedure

1. **Ensure all feature/fix PRs are merged into `main` and green on CI.**
   Do not bundle unreviewed feature code into a version-bump commit if avoidable; prefer landing features via labeled PRs first so automatic release notes capture each item cleanly.

2. **Cut a release branch from up-to-date `main`:**
   ```sh
   git fetch origin main
   git checkout -b release/vX.Y.Z origin/main
   ```

3. **Bump all 6 version files in lockstep:**
   ```sh
   bun run release:bump X.Y.Z
   ```
   This atomically updates and verifies:
   - `packages/hull-cli/src/main.zig` (`hull X.Y.Z` version + help banner)
   - `js/hull-sdk/package.json` (`version`)
   - `js/hull-vite/package.json` (`version` + `hullVersion`)
   - `templates/{minimal,compute-vfx,3d-scene}/package.json` (`@hull-lang/sdk` & `@hull-lang/vite` ranges `^X.Y.Z`)

4. **Optional curated notes:** write concise highlights in `docs/releases/vX.Y.Z.md` (plain technical English, real measured numbers only — never fabricate benchmarks).

5. **Run the full local preflight on the bumped tree:**
   ```sh
   bun run release:check X.Y.Z
   bun run test:all
   zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl
   zig build -Doptimize=ReleaseFast
   ```

6. **Open the release PR and wait for `Build & Test (ubuntu-latest)` to pass:**
   - Title: `chore(release): vX.Y.Z`
   - Label: `release`
   - Squash-merge into `main` once CI is green.

7. **Tag the merged `main` commit and push the tag:**
   ```sh
   git fetch origin main
   git checkout main && git pull --ff-only origin main
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```

8. **Watch the Release workflow and verify published outputs:**
   ```sh
   gh run watch --repo hull-lang/hull --exit-status
   gh release view vX.Y.Z --repo hull-lang/hull
   npm view @hull-lang/sdk@X.Y.Z version
   npm view @hull-lang/vite@X.Y.Z version
   ```

## Security & Supply-Chain Invariants

- **Never publish from a developer laptop.** All GitHub Releases and npm publishes run exclusively in `.github/workflows/release.yml` on GitHub-hosted runners with Sigstore `--provenance`.
- **Main-only tagging.** `release.yml` fails closed if the tagged commit is not an ancestor of `origin/main`.
- **No workspace/home path leaks.** `release.yml` scans every cross-compiled `hull` binary for `${GITHUB_WORKSPACE}` and `${HOME}` strings before packaging.
- **Tarball hygiene.** `release.yml` verifies zero `workspace:*` dependencies, zero `.env`/`.npmrc`/key files, valid `#!/usr/bin/env node` CLI shebang, and preserved `templates/*/_gitignore` before `npm publish`.
- **Immutable tags.** Once `vX.Y.Z` is published to GitHub Releases or npm, **never delete or force-move the tag**. Fix forward in a PR and cut `vX.Y.(Z+1)`.
- **Minimal token permissions.** `release.yml` defaults to `contents: read`; only `release` grants `contents: write`, and only `publish-npm` grants `id-token: write` (OIDC provenance) + `secrets.NPM_TOKEN`.
