#!/usr/bin/env bash
# Run with pixi run --locked bash scripts/check_metal_dlpack.sh on Apple silicon.
set -euo pipefail
cd "$(dirname "$0")/.."
out=build/metal-dlpack
mkdir -p "$out"
unset DATAFRAME_ACCEL_DEVICE DATAFRAME_ACCEL_MEMORY_LIMIT
xcrun clang -fobjc-arc -Wall -Wextra -Werror -isystem "$CONDA_PREFIX/include" \
    -framework Foundation -framework Metal tests/tooling/metal_dlpack.m -o "$out/consumer"
# An optional package directory verifies the release modules in isolation.
modules=$(cd "${1:-.}" && pwd)
cp examples/metal_dlpack.mojo "$out/producer.mojo"
(
    cd "$out"
    mojo build --target-accelerator=metal:1 -I "$modules" --emit shared-lib \
        producer.mojo -o producer.dylib
)
"$out/consumer" "$out/producer.dylib" verify
DATAFRAME_ACCEL_DEVICE=1 "$out/consumer" "$out/producer.dylib" reject
DATAFRAME_ACCEL_MEMORY_LIMIT=23 "$out/consumer" "$out/producer.dylib" reject
mojo build --target-accelerator=unknown -I providers/cpu -I . --emit shared-lib \
    examples/metal_dlpack.mojo -o "$out/cpu.dylib"
"$out/consumer" "$out/cpu.dylib" reject
