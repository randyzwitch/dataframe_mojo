#!/usr/bin/env bash
# Install a candidate Git revision in a fresh Pixi consumer workspace, then
# compile and run portable examples against the installed package.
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
# The examples open examples/*.csv relative to the working directory.
mkdir "$work/examples"
# Hardware checks run separately in scripts/test_metal_local.sh.
for example in "$root"/examples/*.mojo; do
    case "$(basename "$example")" in
        apple_metal.mojo|metal_api_profile.mojo) continue ;;
        # The Metal module only ships in the Apple silicon package.
        metal_dlpack.mojo) [[ "$platform" == osx-arm64 ]] || continue ;;
    esac
    cp "$example" "$work/examples/"
done
cp "$root"/examples/*.csv "$work/examples/"
cd "$work"

cp "$root"/tests/fixtures/compressed_csv/core.csv* "$work/examples/"
cat > "$work/examples/native_io.mojo" <<'MOJO'
from dataframe import read_csv, read_ipc, read_parquet, write_ipc, write_parquet
from std.testing import assert_true


def main() raises:
    var frame = read_csv("examples/core.csv")
    assert_true(read_csv("examples/core.csv.gz").equals(frame))
    assert_true(read_csv("examples/core.csv.zst").equals(frame))
    write_parquet(frame, "roundtrip.parquet")
    assert_true(read_parquet("roundtrip.parquet").equals(frame))
    write_ipc(frame, "roundtrip.arrow", compression="zstd")
    assert_true(read_ipc("roundtrip.arrow").equals(frame))
MOJO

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
    unset DATAFRAME_PARQUET_LIBRARY
    packages="$CONDA_PREFIX/lib/mojo"
    native="$CONDA_PREFIX/lib/libdfparquet"
    if [[ "$1" == osx-arm64 ]]; then
        native="$native.dylib"
    else
        native="$native.so"
    fi
    if [[ ! -s "$native" ]]; then
        echo "missing installed native I/O library $native" >&2
        exit 1
    fi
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
        # DLPack examples are C entry points, not executable programs.
        if [[ "$name" == dlpack || "$name" == metal_dlpack ]]; then
            library="bin/$name.${native##*.}"
            if [[ "$name" == metal_dlpack ]]; then
                mojo build --target-accelerator=metal:1 --emit shared-lib "$example" -o "$library" >&2
            else
                mojo build --emit shared-lib "$example" -o "$library" >&2
            fi
            test -s "$library"
        else
            mojo build "$example" -o "bin/$name" >&2
        fi
    done
    for example in examples/*.mojo; do
        name="$(basename "$example" .mojo)"
        if [[ "$name" == dlpack || "$name" == metal_dlpack ]]; then
            continue
        elif [[ "$name" == sales ]]; then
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
