# Hull — Agent Instructions

**[Hull](https://hull-lang.org)** is a deterministic Struct-of-Arrays (SoA) engine language, single-binary Zig 0.16 compiler, and verified WebGPU toolchain (`hull`) targeting Wasm 2.0/SIMD128 (`program.wasm`/`program.js`/`program.d.ts`/`structs.wgsl` with built-in zero-copy `prog.simd`), WebGPU/Metal (`canvas.js`/`canvas.d.ts`/`mountHullGpu`/`createHullHost`), direct ARM64 Mach-O & Linux x86-64 ELF64, and deterministic multiplayer simulations (`--target=sim`). Keep this repository self-contained.

Install `hull` via `curl -fsSL https://hull-lang.org/install.sh | sh` (or let `@hull-lang/vite` auto-fetch the SHA-256-verified release binary into `~/.cache/hull/bin/<version>/hull`), and install portable skills via `npx skills add hull-lang/skills`.

## Monorepo & 3-Repo Ecosystem

- **`hull-lang/hull` (this monorepo):**
  - `packages/` — Zig 0.16 compiler & toolchain (24 packages).
  - `js/hull-sdk` (`@hull-lang/sdk`) — Zero-dep WebGPU & host runtime (`createGpuContext`, `createGpuGraph`, `createViewportHost`, `createShaderBindGroup`, `createRenderBindGroup`, Solid 2 `/solid`, React `/react`).
  - `js/hull-vite` (`@hull-lang/vite` & `hull-vite` CLI) — Node-compatible CLI, Vite 8 plugin, `.hull?wasm|canvas|sim|structs|compute|render`, `.wgsl` `ENTRY_BINDINGS` reflection, automatic SHA-256-verified `hull` binary fetch, and 120 Hz Retina perf gate.
  - `libs/hull-3d`, `libs/hull-physics`, `libs/hull-charts` — 100% pure `.hull` user-space libraries.
- **`hull-lang/skills`** — Portable agent skills (`npx skills add hull-lang/skills`).
- **`hull-lang/hull-site`** — `hull-lang.org` landing page, interactive demos, installer, and visual `/docs`.
- Run the full monorepo check with `bun run test:all` (`test:zig`, `build:js`, `typecheck:js`, `test:js`, `test:libs`).

## Stage-0 Toolchain (Zig 0.16, Zero External Dependencies)

- `hull` is written in **Zig 0.16** with **zero third-party Zig packages** (stdlib only: `std.MultiArrayList`, `std.heap.ArenaAllocator`, `std.crypto.hash.Blake3`, `std.Io`, `std.testing.fuzz`).
- Strict multi-package DAG under `packages/`: all 17 pure Layer 1 compiler/runtime packages (`hull-syntax`, `hull-ir`, `hull-fmt`, `hull-verify`, `hull-prover`, `hull-vqa`, `hull-sim`, `hull-emit-web`, `hull-emit-gpu`, `hull-emit-native`, `hull-emit-wasm`, `hull-emit-rust`, `hull-emit-arm64`, `hull-emit-x64`, `hull-emit-sim`, `hull-lock`, `hull-wasm-vm`) CANNOT import `hull-sys` (enforced at compile time by `build.zig`). Layer 2 shells (`hull-dev`, `hull-lsp`, `hull-headless`, `hull-cli`) route all OS/filesystem/network I/O through `packages/hull-sys/src/root.zig`.
- Read [docs/zig-0.16-guide.md](docs/zig-0.16-guide.md) before writing Zig code. Route all OS/filesystem I/O through `packages/hull-sys/src/root.zig`.
- Verification commands: `zig build test` (all tested packages, zero leaks under `std.testing.allocator`) or per-package `zig build test-syntax`, `zig build test-ir`, `zig build test-verify`, `zig build test-prover`, `zig build test-vqa`, `zig build test-wasm-vm`, `zig build test-emit-wasm`, `zig build test-emit-rust`, `zig build test-emit-gpu`, `zig build test-emit-sim`, `zig build test-cli`. Rebuild the binary with `zig build -Doptimize=ReleaseFast` after edits.
- **Built-in Wasm 2.0 + SIMD128 VM (`hull-wasm-vm` & `hull run`):** Zero-dependency register-based Wasm 2.0 + native-vector SIMD128 VM wired into `hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--no-reset] [--dump=<offset:len> --out=<file>] [--hash] [--json]` for sub-10 ms headless execution with zero JS runtime overhead and bit-exact V8 parity.
- **Layer-1 Static WGSL Verifier & Fragment Perf Analyzer (`hull-emit-gpu`):** `wgsl_check.zig`, `wgsl_bindings.zig`, `wgsl_layout.zig`, and `wgsl_perf.zig` run offline in `<5 ms` via `hull check --wgsl --json <file.wgsl|dir>`. They enforce balanced delimiters, entry points, §15.3 reserved words, §13.3 per-entry-point duplicate bindings, Core resource limits (`<= 8` storage buffers, `<= 4` storage textures, `<= 12` uniforms), `read_write` storage texture formats (`r32uint`/`r32sint`/`r32float` only), `derivative_uniformity`, `var<uniform>` alignment, and fragment perf budgets (`W_WGSL_FRAG_TAP_BUDGET` `<= 16` unconditional / `<= 28` total taps, `W_WGSL_FRAG_LOOP_MAT_MUL`, `W_WGSL_FRAG_LOOP_SAMPLE` `<= 4` unconditional loop taps or implicit-derivative samples in loops), plus emit `entry_point_list`, `binding_list`, `entry_point_bindings` (consumed by `@hull-lang/vite` as `ENTRY_BINDINGS` for `createShaderBindGroup` / `createRenderBindGroup`), `struct_list`, and `frag_costs` JSON reflection.
- **Wasm Program Bridge, Built-in `prog.simd` & Telemetry (`hull-emit-wasm`):** `wasm_prog_bridge.zig` + `wasm_prog_dts.zig` emit `HULL_LAYOUT`, `SIMD_WASM_BYTES`, zero-copy `prog.simd` (`HullSimdKernels` bound to `prog.memory`, lazily instantiated and nulled on `prog.dispose()`), and `prog.createFixedLoop({ hz, maxSubsteps, idleFps, targetMs, targetFps, step, render, onBudgetViolation })` with zero-allocation rolling 120-frame timing buffers, `getPerfStats()`, and `resetPerfStats()`.

## Core Project Invariants

1. **Human readability, explicitness, systems over conventions.** Follow the locked syntax and compiler-memory laws in [.agents/skills/hull-dev/SKILL.md](.agents/skills/hull-dev/SKILL.md): LL(1) prefix-dispatched grammar, zero `<...>` generics (`Handle(T)`, `[N]T`, `?T`), explicit `{ ... }` braces, no `;`, `and`/`or`/`not`, zero ternaries/exceptions/barrels, 80-col breathing room, `@shared fn` pure Wasm+WGSL math, and canonical alphabetization of unordered sets.
2. **Zero external runtime dependencies + Tier-1 typed host interop.** Emitted Wasm, WebGPU, Metal, native, and `--target=sim` artifacts ship zero npm or framework dependencies. `--target=wasm` emits strict zero-`any` `program.d.ts`, `structs.wgsl` (`// @hull-structs`), built-in `prog.simd`, `createProgramStreaming`, and idempotent `dispose()`; `--target=canvas` (`--format=esm`) emits strict zero-`any` `canvas.d.ts` and `mountHullGpu` / `createHullHost` with zero observer, listener, rAF, `VideoFrame`, or GPU buffer leaks.
3. **Domain-neutral, transport-agnostic engine core.** Never hardcode application-specific domain logic, external product names, cloud CRUD/deploy layers, or single-company workflows into the language spec, compiler IR, examples, or benchmarks. Keep `--target=sim` strictly transport-agnostic.
4. **One binary, one parse, shared `hull-ir`, zero config drift.** Formatting (`hull fmt`), linting, `packages/hull-ir/` dependency analysis, `preventer`, `telltale`, `@budget`, inline `test`/`fuzz`/`bench`, `hull dev`, `hull lsp`, and codegen share one 5-byte SoA token stream, 8-byte flat postorder parse tree, and `InternPool`. Every command supports `--json` with structured diagnostics and byte-span fixes. No style configuration knobs.
5. **Compile-time effects, zero runtime effect handlers.** `hitch` and `spec` exist in the source IR and verifier only. They compile away to static state machines, direct host calls, and flat dirty bitmasks — never heap-allocated runtime continuations or observer graphs.
6. **Closed-world flat memory with generational identity and built-in eviction.** All state lowers to compile-time-bounded SoA linear memory (`hull Name[Cap, reject | ring | lru | drop_newest]`, `Arena(N, ring)`, static `index`, $O(1)$ `derived`, fixed `@window` pools) with generational `Handle(T)` and explicit `order: [Cap]u16`. Web and Native targets share the exact same byte layout.
7. **Pure daemon-ready core + lock-free CAS.** Back proof certificates and compiled blobs with lock-free atomic `rename` + `mmap` in `.hull/cas/`. `hull dev` and `hull lsp` retain 1 live revision arena and stat-verify files on every request. Never introduce SQLite or file locks on the hot path.
8. **In-process decidable verification (`<5 ms` budget).** `preventer` and `hull-prover` run in-process (zero external SMT process startup) alongside taint flow, dimensional units, `machine` reachability, design-token enforcement, and `@budget` checks.
9. **Three orthogonal oracles.** Every compiler pass and emitter must be verified across: (a) the `<5 ms` SoA simulator, (b) a naive reference AST evaluator + cold-vs-incremental bit-exactness checks, and (c) real browser and native boundary runs covering geometry, BiDi, focus/IME, and GPU output. Retain negative mutation tests proving each oracle catches injected defects.
10. **Strict Compiler vs. User-Space Boundary.** `hull` owns only language and runtime primitives: `theme`/`style`/`match`/`@budget`, generic `spring(k, d, m)`, `machine` + generic DOM/A11y primitives (`focus_trap`, `dismiss_layer`, `roving_focus`, `popup_anchor`), generic `@canvas Canvas` marks (`Path`, `Rect`, `Segment`, `Circle`, `Arc`, `MediaQuad`), `ComputePass`/`ShaderPass`/`@embed`, and generic pointer hit-test events. Never add widget markup/CSS/JS into `hull-emit-web`, and never add chart, physics, or CAD heuristics into `hull-emit-gpu` or `hull-emit-wasm`. `hull-3d`, `hull-physics`, and `hull-charts` stay 100% pure `.hull` user-space packages; when a user-space package hits a compiler gap, add the missing generic primitive to `hull`.

## Engineering Discipline

- Read live files in full before proposing or editing. Never reason from stale context.
- Simple over clever, flat over nested, explicit over implicit, easy to delete.
- **Strict file modularity (`< 450` lines per `.zig` file):** Split cohesive passes, IR builders, verifiers, and emitters before approaching 400 lines.
- Clean hard cuts: no backwards-compatibility shims or aliases while pre-1.0.
- No shortcuts: never weaken assertions, skip failing tests, or bypass bounds/taint/temporal/budget verification.
- Never invent arbitrary timeouts or silent fallbacks. Fail fast with structured diagnostics (`error[E_*]` + span + fix hint).
- Run shell commands plainly — no `mktemp`/temp-redirect/`rm -f` chains.
- State **Verified** (exact commands run) vs **Not verified** explicitly on every task.

## Branch, PR & Release Discipline

- **`main` is protected:** never push directly to `main`. Land every change via a feature branch + Pull Request with a Conventional Commit title (`feat`, `fix`, `perf`, `security`, `docs`, `chore`), an appropriate release category label (`enhancement`, `performance`, `bug`, `security`, `documentation`, `breaking`, `release`), passing `Build & Test (ubuntu-latest)` CI, and **squash merge**.
- **Deterministic releases:** read [docs/RELEASING.md](docs/RELEASING.md) and [.agents/skills/hull-release/SKILL.md](.agents/skills/hull-release/SKILL.md) before cutting any release. Always use `bun run release:bump X.Y.Z` + `bun run release:check X.Y.Z` so `packages/hull-cli/src/main.zig`, `js/hull-sdk/package.json`, `js/hull-vite/package.json`, and `templates/*/package.json` stay in lockstep.
- **Supply-chain security:** never publish binaries or npm packages locally; never tag unmerged commits; never delete or force-move a published `v*` tag (fix forward via PR + patch release). Release notes are generated automatically from merged PRs (`.github/release.yml`), optional `docs/releases/vX.Y.Z.md` highlights, and `SHA256SUMS.txt` via `scripts/build-release-notes.mjs`.

## Canonical Docs

- [docs/README.md](docs/README.md) — Repository documentation index.
- [docs/RELEASING.md](docs/RELEASING.md) — PR workflow, lockstep versioning, security gates, and automated release runbook.
- [docs/zig-0.16-guide.md](docs/zig-0.16-guide.md) — Verified Zig 0.16 stdlib idioms.
- [README.md](README.md) — Project overview, 3-repo ecosystem, CLI surface, and benchmarks.
- [.agents/skills/hull-dev/SKILL.md](.agents/skills/hull-dev/SKILL.md) — Portable Hull + Solid 2 + Vite 8 (`@hull-lang/vite`, `@hull-lang/sdk`, `prog.simd`, `@shared fn`) authoring skill.
- [.agents/skills/hull-verify-gpu/SKILL.md](.agents/skills/hull-verify-gpu/SKILL.md) — Portable 3-tier verification, `hull vqa`, and Retina 120 Hz perf gate skill.
- [.agents/skills/hull-release/SKILL.md](.agents/skills/hull-release/SKILL.md) — Maintainer release runbook and supply-chain security checklist.
