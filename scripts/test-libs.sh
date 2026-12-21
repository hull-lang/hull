#!/bin/sh
set -eu

HULL_BIN="${HULL_BIN:-$PWD/zig-out/bin/hull}"

echo "[test-libs] hull-3d"
(
  cd libs/hull-3d
  "$HULL_BIN" build src/kernel.hull --target=wasm --out=dist/wasm
  node test.mjs
)

echo "[test-libs] hull-physics"
(
  cd libs/hull-physics
  "$HULL_BIN" build src/solver.hull --target=wasm --out=dist/wasm
  node test.mjs
)

echo "[test-libs] hull-charts"
(
  cd libs/hull-charts
  "$HULL_BIN" fmt --check *.hull
  "$HULL_BIN" lock --check --pkg=hull-charts --seal=charts --out=hull.lock *.hull
)
