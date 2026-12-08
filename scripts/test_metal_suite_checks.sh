#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Mojo’s JIT can segfault during teardown after a probe has printed PASS.
# Build the probes as standalone executables so the task requires a clean exit.
mkdir -p build
probe_dir=$(mktemp -d "$PWD/build/metal-suite-checks.XXXXXXXX")
trap 'rm -rf -- "$probe_dir"' EXIT
export DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX="${DATAFRAME_BENCH_ANSWER_EXPORT_PREFIX:-$probe_dir/answer}"

for probe in mojo_cpu_metal_suite_diagnostics_probe mojo_cpu_metal_answer_exports_probe; do
    mojo build -O3 -j 1 -I . -I benchmarks \
        "benchmarks/tools/tests/$probe.mojo" -o "$probe_dir/$probe"
    "$probe_dir/$probe"
done
