#!/usr/bin/env bash
# Run the diagnostics and answer serialization probes as native programs,
# just like the report workers. Reuse the contracts' compiled engine.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/answer-probe
output=$(mktemp -d build/answer-probe/run.XXXXXXXX)
export DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX="$output/answer"
for probe in suite_diagnostics answer_exports; do
  binary="build/answer-probe/$probe"
  python scripts/native_build.py build -I . -I benchmarks/metal \
    "benchmarks/tools/tests/mojo_cpu_metal_${probe}_probe.mojo" \
    -o "$binary"
  "$binary"
done
