#!/bin/sh
set -eu

export HULL_BIN="${HULL_BIN:-$(cd "$(dirname "$0")/.." && pwd)/zig-out/bin/hull}"

echo "[test-libs] hull-3d"
(
  cd libs/hull-3d
  "$HULL_BIN" test src/primitives.hull src/verify.hull examples/vessel.hull examples/bracket.hull
  node test.mjs
)

echo "[test-libs] hull-physics"
(
  cd libs/hull-physics
  node test.mjs
)

echo "[test-libs] hull-charts"
(
  cd libs/hull-charts
  "$HULL_BIN" fmt --check ./*.hull
  for f in ./*.hull; do
    "$HULL_BIN" check --layout "$f" || exit 1
  done
  "$HULL_BIN" lock --check --pkg=hull-charts --seal=charts --out=hull.lock ./*.hull
)

echo "[test-libs] hull-nn"
(
  cd libs/hull-nn
  "$HULL_BIN" fmt --check src/nn.hull
  node test.mjs
)

echo "[test-libs] hull-ntc"
(
  cd libs/hull-ntc
  "$HULL_BIN" fmt --check src/ntc_train_math.hull src/ntc_train.hull src/ntc_eval.hull
  node test.mjs
)
