# Config, Layers & Capacities (`hull guide config`)

Place `.config.hull` at your workspace or package root. Every `hull` command discovers the nearest ancestor `.config.hull`.

```hull config
config {
  packages {
    "@hull-lang/engine": "./node_modules/@hull-lang/engine"
  }
  layers {
    layer content { dir: "content", allow: ["@hull-lang/engine", "self"], data_only: true }
    layer sim { dir: "sim", allow: ["@hull-lang/engine", "content", "self"], deny_libs: ["hull-3d"] }
  }
  lint {
    max_file_lines: 500
  }
  capacities {
    Transforms: 8192
    Colliders: 8192
    VfxParticles: 16384
  }
}
```

## `packages`
- Maps bare or scoped package names (`"hull-engine"`, `"@hull-lang/engine"`) to paths relative to `.config.hull`.
- Imported in `.hull` via `use "@hull-lang/engine/core/slab.hull"` and in `.wgsl` via `// @hull-structs "@hull-lang/engine/core/slab.hull"`.
- `@hull-lang/vite` auto-discovers direct & transitive `.hull`-bearing dependencies and adds them to `optimizeDeps.exclude` and SSR `noExternal`.

## `layers` (Compile-Time Architecture DAG)
Enforced fail-closed across `hull check`, `hull build`, `hull check --wgsl`, and `hull lsp`:
- `allow`: sibling layer names, `"self"` (same directory subtree), and configured package names (`"@scope/pkg"` — package name, not subpath prefixes).
- `deny_libs`: rejects workspace or package prefixes/subpaths with `E_LAYER_DENY_LIB`.
- `data_only: true`: restricts files in that layer to `use`, `hull`, `enum`, and pure literal `populate_defs*` actions (no control flow or host effects).

## `capacities` (Compile-Time Table Overrides)
Scale `hull`, `gpu hull`, and `@ephemeral hull` capacities per workspace without forking shared libraries:
- Rewrites matching `hull Name[Cap]` headers and `[Cap]` column lengths with exact line preservation across `check`, `build`, `run`, `audit`, `test`, `render`, and `dev`.
- Tables absent from a compilation unit are ignored cleanly.
- Rejects overriding `uniform hull != 1` or `ring` tables to non-power-of-2 capacities (`E_CONFIG_CAPACITY`), and disables `--fix` while overrides are active.
- **Precedence:** `--capacities-from=<.config.hull>` merges only `capacities` on top of the nearest config (higher precedence) while preserving its `layers` and `packages`. `@hull-lang/vite` automatically passes `--capacities-from` for package-owned entries (`node_modules/` or external configured `packages`).

## `lint`
- `max_file_lines`: default `500` — emits non-blocking `W_FILE_TOO_LARGE` per `.hull` module (counts each module separately across `use` imports; skips `node_modules/`).
- Set `max_file_lines: 0` to disable `W_FILE_TOO_LARGE` independently; top-level `strict_lint: false` disables all Pass 17 lints including `W_FILE_TOO_LARGE`.

## `tune`
- `enabled`: default `true` — set `false` to disable CPU `@tune` runtime globals/dispatch, GPU `@tune @compute` WGSL specialization (`_hull_items_*`, `_hull_body_*`, `<fn>_items`, `<fn>_vec4`, `@hull-tune-meta`, `@hull-lang/vite` `TUNE_SPACES`), and `hull run --tune`.
- `budget_ms`: default `400` (`1..30000`) — time budget in milliseconds for `hull run --tune`. `capacities` overrides run before `@tune` tile clamping and GPU `vec: 4` eligibility checks.

## Lockfiles (`hull lock`)
`hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>` records content-addressed BLAKE3 module hashes and verifies reproducible builds in CI.
