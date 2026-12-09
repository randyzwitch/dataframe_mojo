#!/usr/bin/env bash
# Primary suite: independent dataframe contracts.
set -euo pipefail
cd "$(dirname "$0")/.."

# Run the harness as a small native program. A JIT-hosted harness keeps
# its compiler resident while a child builds a cold engine archive.
mkdir -p build
runner_dir=$(mktemp -d build/contract-runner.XXXXXXXX)
trap 'rm -rf -- "$runner_dir"' EXIT
mojo build -j 1 -I . tests/runner.mojo -o "$runner_dir/runner"
"$runner_dir/runner" "$@"
