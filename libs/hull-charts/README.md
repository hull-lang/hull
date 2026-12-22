![hull-charts](docs/assets/banner.png)

# `hull-charts`

> [!WARNING]
> **Early beta — very unstable.** Hull is under active, rapid development. Chart modules, `.hull` syntax, and GPU mark APIs will change or break without notice. This repository is **not accepting external contributors or pull requests** yet.

Pure `.hull` SDF anti-aliased WebGPU charting library (**16 modules** sharing a single `GPUDevice`, zero DOM layout thrashing, zero `.zig` files). Built strictly on generic `@canvas Canvas` marks (`Path`, `Rect`, `Segment`, `Circle`, `Arc`) with live semantic light/dark theming and BLAKE3 capability-sealed supply-chain verification (`--seal=charts`, `["dom", "gpu", "pure"]`, `860,964 B` total SoA hull budget).

```sh
hull fmt --check *.hull
for f in *.hull; do hull check --layout "$f" || exit 1; done
hull lock --check --pkg=hull-charts --seal=charts --out=hull.lock *.hull
```

Part of the **[Hull](https://hull-lang.org)** ecosystem (`npx skills add hull-lang/skills`). Strictly enforces the Layer-1 compiler boundary: zero chart-specific heuristics inside `hull-lang/hull`.

## Modules (16)

| Module | Views | SoA Tables | GPU Marks | Hull Bytes |
| :--- | :--- | :--- | :--- | ---: |
| `tokens.hull` | — (`ChartTheme` + styles) | — | — | `0 B` |
| `line_chart.hull` | `LineChart`, `AreaChart`, `MultiSeriesChart`, `StreamingWaveformChart` | `LineSeries[1024, ring]`, `WaveformSamples[65536, ring]` | `Path`, `Segment` | `798,752 B` |
| `area_chart.hull` | `AreaChart` | `StackedAreaSeries[1024, ring]` | `Path`, `Segment` | `20,496 B` |
| `bar_chart.hull` | `BarChart`, `StackedBarChart`, `GroupedBarChart`, `HorizontalBarChart` | `BarSeries[128]` | `Rect`, `Segment` | `1,164 B` |
| `stacked_bar_chart.hull` | `StackedBarChart` | `StackedBins[64]` | `Rect`, `Segment` | `1,292 B` |
| `scatter_chart.hull` | `ScatterChart`, `BubbleChart` | `ScatterPoints[512]` | `Circle`, `Segment` | `8,716 B` |
| `bubble_chart.hull` | `BubbleChart` | `BubblePoints[512]` | `Circle`, `Segment` | `8,716 B` |
| `candlestick_chart.hull` | `CandlestickChart` | `OhlcBars[256]` | `Segment`, `Rect` | `5,132 B` |
| `heatmap_chart.hull` | `HeatmapChart` | `HeatCells[512]` | `Rect` | `4,108 B` |
| `radial_chart.hull` | `DonutChart`, `RadialGauge` | `RadialSlices[32]` | `Arc`, `Segment`, `Circle` | `268 B` |
| `gauge_chart.hull` | `GaugeChart` | `GaugeMetric[1]` | `Arc`, `Segment` | `32 B` |
| `sparkline.hull` | `Sparkline` | `SparkSeries[256, ring]` | `Path` | `2,064 B` |
| `treemap_chart.hull` | `TreemapChart` | `TreemapTiles[128]` | `Rect` | `3,340 B` |
| `funnel_chart.hull` | `FunnelChart` | `FunnelStages[32]` | `Rect`, `Segment` | `1,420 B` |
| `waterfall_chart.hull` | `WaterfallChart` | `WaterfallSteps[64]` | `Rect`, `Segment` | `2,892 B` |
| `radar_chart.hull` | `RadarChart` | `RadarAxes[64]` | `Segment`, `Path`, `Circle` | `2,572 B` |

## Usage

### From `.hull` Modules

Map `"hull-charts"` in `.config.hull` and import chart modules directly:

```hull
use "hull-charts/tokens"
use "hull-charts/line_chart"
use "hull-charts/area_chart"
use "hull-charts/bar_chart"
use "hull-charts/candlestick_chart"
use "hull-charts/heatmap_chart"
```

### From Solid 2 / React / Vite (`@hull-lang/vite`)

Import any chart module via a relative path with `?canvas` and mount it onto a canvas sharing one `GPUDevice` (`.config.hull` package names apply to `.hull` `use` imports; Vite `?canvas` imports resolve relative to the importing file):

```ts
import { createHullHost } from "../libs/hull-charts/line_chart.hull?canvas";

const host = createHullHost(canvasEl, { dark: true });
// On unmount:
host.dispose();
```

## Verification

```sh
hull fmt --check *.hull
for f in *.hull; do hull check --layout "$f" || exit 1; done
hull lock --check --pkg=hull-charts --seal=charts --out=hull.lock *.hull
```

## License

MIT — see [LICENSE](LICENSE).
