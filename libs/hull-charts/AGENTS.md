# `hull-charts` — Agent Instructions

100% pure `.hull` SDF anti-aliased WebGPU charting library (16 modules sharing 1 `GPUDevice` with live light/dark themes, zero DOM layout thrashing, zero `.zig` files), capability-sealed to `--seal=charts` (`["dom", "gpu", "pure"]`, `860,964 B` total SoA hull budget in `hull.lock`).

## Architecture

- **`tokens.hull`:** Shared `ChartTheme` light/dark palette and reusable chart styles (`0 B` hull memory, `["pure"]`).
- **15 Chart Modules:** `line_chart`, `area_chart`, `bar_chart`, `stacked_bar_chart`, `scatter_chart`, `bubble_chart`, `candlestick_chart`, `heatmap_chart`, `radial_chart`, `gauge_chart`, `sparkline`, `treemap_chart`, `funnel_chart`, `waterfall_chart`, `radar_chart` — built strictly on `@canvas Canvas` generic marks (`Path`, `Rect`, `Segment`, `Circle`, `Arc`).
- **Supply-Chain Seal (`hull.lock`):** Pins BLAKE3 hashes, per-module `hull_bytes`, and `["dom", "gpu", "pure"]` capabilities.

## Rules

- **100% pure `.hull` user-space package (zero `.zig` files):** Never add chart-specific heuristics, class names, or formatters into `hull-lang/hull`.
- **Strict capability seal (`--seal=charts`):** Modules may use only `dom`, `gpu`, and `pure` capabilities — zero network, storage, or sidecar JS/CSS dependencies.
- **Single-device composability:** Every chart view shares the host's single `GPUDevice`, supports light/dark theme switching via `ChartTheme`, and mounts/disposes cleanly via `.hull?canvas` / `createHullHost`.
- **Keep `hull.lock` and formatting in sync:** Run `hull fmt --write` and re-seal `hull.lock` whenever any `.hull` file changes.

## Verification

```sh
hull fmt --check *.hull
for f in *.hull; do hull check --layout "$f" || exit 1; done
hull lock --check --pkg=hull-charts --seal=charts --out=hull.lock *.hull
```
