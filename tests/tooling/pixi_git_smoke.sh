#!/usr/bin/env bash
# Install a candidate Git revision in a fresh Pixi consumer workspace, then
# compile and run every example against the installed package.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "usage: $0 <git-url> <git-rev>" >&2
    exit 2
fi

root="$(cd "$(dirname "$0")/../.." && pwd)"
case "$(uname -s):$(uname -m)" in
    Linux:x86_64) platform=linux-64 ;;
    Darwin:arm64) platform=osx-arm64 ;;
    *) echo "unsupported smoke test platform" >&2; exit 2 ;;
esac

mojo_pin="$(awk '
    /^\[/ { in_dependencies = ($0 == "[dependencies]") }
    in_dependencies && /^mojo = / { print; exit }
' "$root/pixi.toml")"
if [[ -z "$mojo_pin" ]]; then
    echo "missing development Mojo pin in pixi.toml" >&2
    exit 1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# read_csv.mojo opens examples/sales.csv relative to the working directory.
mkdir "$work/examples"
cp "$root"/examples/*.mojo "$root/examples/sales.csv" "$work/examples/"
cd "$work"

cat > pixi.toml <<EOF
[workspace]
name = "dataframe-git-consumer"
channels = [
    "https://conda.modular.com/max-nightly",
    "https://conda.modular.com/max",
    "conda-forge",
    "https://prefix.dev/pixi-build-backends",
]
platforms = ["$platform"]
preview = ["pixi-build"]
requires-pixi = "==0.84.2"

[dependencies]
$mojo_pin
EOF

pixi add --manifest-path pixi.toml --git "$1" --rev "$2" dataframe_mojo
output="$(pixi run --manifest-path pixi.toml --locked --clean-env --executable /bin/bash -e -c '
    # Mojo can invoke the system linker and SDK tools during compilation.
    export PATH="$PATH:/usr/bin:/bin"
    packages="$CONDA_PREFIX/lib/mojo"
    for module in dataframe dataframe_provider; do
        if [[ ! -s "$packages/$module.mojoc" ]]; then
            echo "missing installed module $module.mojoc" >&2
            exit 1
        fi
    done
    if [[ "$1" == osx-arm64 ]]; then
        if [[ ! -s "$packages/dataframe_metal.mojoc" ]]; then
            echo "missing installed Metal module on Apple arm64" >&2
            exit 1
        fi
    elif [[ -e "$packages/dataframe_metal.mojoc" ]]; then
        echo "unexpected installed Metal module on Linux" >&2
        exit 1
    fi
    mkdir -p bin
    for example in examples/*.mojo; do
        name="$(basename "$example" .mojo)"
        mojo build "$example" -o "bin/$name" >&2
    done
    for example in examples/*.mojo; do
        name="$(basename "$example" .mojo)"
        if [[ "$name" == sales ]]; then
            bin/sales
        else
            bin/"$name" >&2
        fi
    done
' -- "$platform")"
echo "$output"
if [[ "$output" != $'east 90.0\nwest 180.0' ]]; then
    echo "unexpected Pixi Git consumer sales.mojo result" >&2
    exit 1
fi
