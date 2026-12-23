# CLI Subcommands & Flags (`hull guide cli`)

`--json` is supported by `fmt`, `check`, `audit`, `test`, `run`, `shake`, `vqa`, and `guide`. `--debug` (pass waterfall & allocator stats) and `--trace=<file.json>` (Chrome Trace / Perfetto) work across compiler commands.

## Subcommand Catalog

- `hull fmt [--check|--write] <file.hull...>`
  Canonical formatter (zero config knobs; 80-col layout, sorted unordered sets).
- `hull check [--budget] [--layout] [--wgsl] [--rust-out=<path>] [--capacities-from=<.config.hull>] [--json] [--fix] <file.hull...|path.wgsl|dir>`
  Parse, IR, `preventer`, `hull-prover`, `@budget`, `.config.hull` `[layers]`, or offline `<5 ms` static WGSL verifier + fragment perf analyzer.
- `hull audit [--json] [--fix] [--seal=pure|ui|charts|full] <file.hull...>`
  Strict release/sealability audit (taint, determinism, capability sealing).
- `hull test [--headless] [--parallel] [--json] <file.hull...>`
  Runs inline `test` blocks in-process (or headless browser); `fuzz` and `bench` blocks are parsed but not executed yet.
- `hull render <file.hull> [--svg[=<out.svg>]] [--a11y-json] [--dark] [--width=1280] [--height=800]`
  Renders declarative UI/canvas views to deterministic SVG and accessibility trees.
- `hull build <file.hull> [--out=<dir>] [--format=app|esm] [--target=web|canvas|canvas-media|native|wasm|arm64|x64|sim|rust] [--keep=<fn1,fn2,...>] [--no-simd] [--strip-columns] [--capacities-from=<.config.hull>]`
  Emits zero-dep Wasm/JS/TS/WGSL, `@canvas` bundles, native ARM64/x64/Rust, or `--target=sim` rollback codecs.
- `hull run <file.hull|file.wasm> [--call=<fn>[(args)][*N]]... [--repeat=<N>] [--bench=<N>] [--tune] [--no-reset] [--memory-pages=<N>] [--dump=<offset:len> --out=<file>] [--hash[=<offset:len>]] [--rollback-check=<reset:step:ticks:depth>] [--reset-leak-check=<reset:step>] [--capacities-from=<.config.hull>] [--json]`
  Built-in zero-dep Wasm 2.0 + SIMD128 register VM (`<10 ms` headless execution, bit-exact V8 parity; `--tune` sweeps CPU `@tune` `(tile, unroll)` configs against an untuned baseline with Blake3+FNV-1a bit-exactness verification).
- `hull shake <in.wasm> --keep=<fn1,fn2,...> --out=<out.wasm> [--dts=<out.d.ts>] [--trace-call=<fn(args)>...] [--strip-custom] [--json]`
  Standalone Wasm 2.0/SIMD128 binary tree-shaker (static + VM trace-guided `call_indirect` stubbing + parity verification + strict `.d.ts`).
- `hull lock [--check] [--seal=pure|ui|charts|full] [--pkg=<name>] [--out=hull.lock] <file.hull...>`
  Writes or verifies content-addressed BLAKE3 module lockfiles.
- `hull dev <file.hull> [--port=4173] [--host=127.0.0.1]`
  Stat-verified live dev server with 1 live revision arena and `.hull/cas/`.
- `hull verify <file.hull...>`
  Runs cross-oracle simulator + reference AST + incremental bit-exactness verification.
- `hull vqa [--json] [--expect-motion] [--keyframes] [--min-ssim=<f>] [--max-frozen-ssim=<f>] [--max-flicker=<f>] [--max-aliasing=<f>] [--max-seam-step=<r>] [--max-tiling=<c>] [--min-region-variance=<x,y,w,h:v>] [--sheet-max-width=<px>] [--raw=<w>x<h>] [--soa=<rects.json>] [--contact-sheet=<out.png>] [--heatmap=<out.png>] <frame0.png> [frame1.png ...]`
  Offline deterministic visual QA metrics, contact sheets, and diff heatmaps.
- `hull lsp`
  Language server over stdio sharing the exact parser, formatter, and `.config.hull` verifier.
- `hull trace diff <baseline.json> <current.json>`
  Compares compiler trace waterfalls between two runs.
- `hull guide [overview|list|<topic>] [--json]`
  Offline, version-locked, compile-checked reference cards embedded directly in the `hull` binary.
