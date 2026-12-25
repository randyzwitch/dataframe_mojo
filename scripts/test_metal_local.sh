#!/usr/bin/env bash
# Every Metal contract on this Mac's GPU, as the retired `native-metal` CI job
# meant to run them. GitHub's hosted macOS runners cannot: their virtual GPU
# gives Metal buffers no GPU address, which MAX's device context needs, so
# Metal changes are validated here, on Apple silicon, before a pull request.
#
# usage: scripts/test_metal_local.sh [contract-runner arguments]
#        scripts/test_metal_local.sh --receipt OUTPUT
# For example: --compiler /absolute/path/to/mojo-wrapper
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == --receipt ]]; then
  shift
  exec pixi run --locked python scripts/metal_validation_receipt.py "$@"
fi
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "Metal contracts need an Apple silicon Mac." >&2
  exit 1
fi
mkdir -p build/contract-tests

echo "== CPU-only build of the Mojo GPU provider"
pixi run --locked mojo build --target-accelerator=unknown -I . \
  tests/tooling/mojo_gpu_cpu_compile.mojo -o build/contract-tests/mojo-gpu-cpu-compile
build/contract-tests/mojo-gpu-cpu-compile

echo "== Metal device"
pixi run --locked mojo build -I . tests/tooling/metal_available.mojo \
  -o build/contract-tests/metal-available
capability="$(build/contract-tests/metal-available)"
if [[ "$capability" != available ]]; then
  echo "No Metal device for Mojo (see the probe's reasons above)." >&2
  exit 1
fi

# Device correctness checks are contracts marked `# requires: metal` (run
# below). These two steps stay programs because they need an independent
# oracle: exact Fraction division writes the fixtures the device must match.
echo "== Exact Fraction division oracle and actual-device Float32 division"
pixi run --locked python scripts/check_metal_numeric_accuracy.py \
  --output build/contract-tests/metal-division-oracle
pixi run --locked mojo build -O3 -I . scripts/check_metal_float_division_device.mojo \
  -o build/contract-tests/metal-float-division-device
build/contract-tests/metal-float-division-device \
  build/contract-tests/metal-division-oracle/fixtures.csv

echo "== Exact rational oracle for binary64 arithmetic on Metal"
pixi run --locked python scripts/check_metal_binary64.py build/contract-tests/binary64.csv
pixi run --locked mojo build -O2 -j 1 --target-accelerator=metal:1 -I . \
  scripts/check_metal_binary64.mojo -o build/contract-tests/metal-binary64
build/contract-tests/metal-binary64 build/contract-tests/binary64.csv

echo "== Parquet reader (the file-source contracts read Parquet)"
pixi run --locked prepare-native

# Every contract group with a module that needs the device, found from the
# `# requires:` markers so a new group cannot be left out. (macOS ships
# bash 3.2: no mapfile, and empty arrays trip `set -u`.)
groups="$(grep -rlE '^# requires: (metal|mojo_gpu)' tests \
  | xargs grep -h '^# contract-group:' | awk '{print $3}' | sort -u | tr '\n' ' ')"
failed=""

echo "== Metal contracts on the device: $groups"
# Use the freshly built bridge even if the shell or Pixi prefix has another.
# shellcheck disable=SC2086 # one argument per group
DATAFRAME_PARQUET_LIBRARY="$PWD/build/dfparquet/libdfparquet.dylib" \
  pixi run --locked test --areas execution public --contracts $groups \
    --capabilities metal mojo_gpu "$@" || failed="$failed contracts"

echo "== Apple silicon example with automatic placement and forced Metal"
pixi run --locked python scripts/native_build.py build -I . \
  examples/apple_metal.mojo -o build/contract-tests/apple-metal-example &&
  DATAFRAME_HANDOFF_CALIBRATION="" build/contract-tests/apple-metal-example 196613 &&
  DATAFRAME_HANDOFF_CALIBRATION="" build/contract-tests/apple-metal-example --csv examples/sales.csv amount ||
  failed="$failed apple-metal-example"

echo "== Calibration contracts and strict public profiles using identified packages"
pixi run --locked python scripts/check_packaged_metal.py || failed="$failed package-placement"

echo "== Metal suite tooling checks"
for task in test-metal-suite-checks; do
  pixi run --locked -e gpu "$task" || failed="$failed $task"
done
if [[ -n "$failed" ]]; then
  echo "Failed:$failed" >&2
  exit 1
fi
echo "All Metal contracts passed."
