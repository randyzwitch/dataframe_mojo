#!/bin/bash
# Build our C ABI wrapper against conda-forge's Arrow C++ libraries.
# Arrow does not install its IPC format headers. Use the unmodified headers
# (including its matching FlatBuffers headers) from its official release.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-} == --fetch-only ]]; then
  OUT=${2:?Provide an output directory for the verified Arrow archive}
  SRC=
else
  PREFIX=${PREFIX:-${CONDA_PREFIX:?Install Arrow in a Conda environment first}}
  OUT=${1:-$PREFIX/lib}
  SRC=${2:-}
fi
ARROW_VERSION=26.0.1
ARROW_SHA256=1dd1b6701d9de58a4ed82b107539682f46ef6b9e22747e18e03204125c05a987
mkdir -p "$OUT"
if [[ -z "$SRC" ]]; then
  WORK=$OUT/headers
  SRC=$WORK/apache-arrow-$ARROW_VERSION/cpp
  ARCHIVE=$WORK/apache-arrow-$ARROW_VERSION.tar.gz
  mkdir -p "$WORK"
  if [[ ! -f "$ARCHIVE" ]]; then
    # Both upstream locations publish the same signed release tarball.
    # Prefer the project release asset to avoid loading the archive server.
    RELEASE=apache-arrow-$ARROW_VERSION
    if ! curl -fsSL --connect-timeout 20 --retry 2 --retry-all-errors \
      "https://github.com/apache/arrow/releases/download/$RELEASE/$RELEASE.tar.gz" -o "$ARCHIVE.tmp"; then
      curl -fsSL --connect-timeout 20 --retry 2 --retry-all-errors \
        "https://archive.apache.org/dist/arrow/arrow-$ARROW_VERSION/$RELEASE.tar.gz" -o "$ARCHIVE.tmp"
    fi
    printf '%s  %s\n' "$ARROW_SHA256" "$ARCHIVE.tmp" | shasum -a 256 -c
    mv "$ARCHIVE.tmp" "$ARCHIVE"
  else
    printf '%s  %s\n' "$ARROW_SHA256" "$ARCHIVE" | shasum -a 256 -c
  fi
  if [[ ${1:-} == --fetch-only ]]; then
    exit 0
  fi
  if [[ ! -f "$SRC/src/generated/File_generated.h" ]]; then
    tar xzf "$ARCHIVE" -C "$WORK" \
      "apache-arrow-$ARROW_VERSION/cpp/src/generated" \
      "apache-arrow-$ARROW_VERSION/cpp/src/arrow/ipc/metadata_internal.h" \
      "apache-arrow-$ARROW_VERSION/cpp/thirdparty/flatbuffers/include"
  fi
fi
case "$(uname -s)" in
  Darwin)
    LIB=$OUT/libdfparquet.dylib
    LINK_FLAGS=(-dynamiclib -Wl,-install_name,@rpath/libdfparquet.dylib
                -Wl,-exported_symbols_list,"$HERE/dfparquet.sym"
                -Wl,-rpath,@loader_path)
    ;;
  Linux)
    LIB=$OUT/libdfparquet.so
    LINK_FLAGS=(-shared -Wl,--version-script="$HERE/dfparquet.map"
                '-Wl,-rpath,$ORIGIN')
    ;;
  *) echo "Unsupported platform: $(uname -s)" >&2; exit 1;;
esac
# Development keeps the wrapper outside the environment. Package builds use
# the origin-relative search path above so the result is relocatable.
STAMP=
if [[ "$OUT" != "$PREFIX/lib" ]]; then
  LINK_FLAGS+=(-Wl,-rpath,"$PREFIX/lib")
  # Many tasks run this script first, so skip the compile when nothing it
  # reads has changed: the sources, the locked Arrow version, the environment
  # and the compiler settings. Pixi's own task cache is not used for this,
  # because it walks the whole checkout and stops at any symlink cycle, and
  # the file tests leave one under build/.
  STAMP=$OUT/.dfparquet-inputs
  KEY=$({
    cat "$HERE/build.sh" "$HERE"/*.cc "$HERE/dfparquet.map" "$HERE/dfparquet.sym"
    cat "$HERE/../../pixi.lock" 2>/dev/null || true
    printf '%s\n' "$PREFIX" "$SRC" "${CXX:-c++}" "${CPPFLAGS:-}" \
      "${CXXFLAGS:-}" "${LDFLAGS:-}"
  } | shasum -a 256 | cut -d' ' -f1)
  if [[ -f "$LIB" && -f "$STAMP" && "$(cat "$STAMP")" == "$KEY" ]]; then
    exit 0
  fi
fi
${CXX:-c++} ${CPPFLAGS:-} ${CXXFLAGS:-} -O2 -std=c++20 -fPIC "${LINK_FLAGS[@]}" \
  -I"$PREFIX/include" -idirafter "$SRC/src" \
  -I"$SRC/thirdparty/flatbuffers/include" \
  "$HERE/dfparquet.cc" "$HERE/dfipc.cc" "$HERE/dfcsv.cc" \
  -o "$LIB.tmp" -L"$PREFIX/lib" ${LDFLAGS:-} -lparquet -larrow
mv "$LIB.tmp" "$LIB"
if [[ -n "$STAMP" ]]; then
  printf '%s\n' "$KEY" > "$STAMP"
fi
