#!/bin/bash
# Build libdfparquet.so / .dylib: static Arrow C++ (Parquet and IPC I/O,
# bundled codecs, mimalloc) behind a small C ABI and the system runtimes.
#
#   ARROW_VERSION=26.0.1 bash native/dfparquet/build.sh [OUT_DIR]
#
# Needs cmake >= 3.25, ninja, a C++20 compiler and network access for the
# Arrow source tarball and its bundled dependencies. Takes about a minute on
# 48 cores; the result is ~15 MB.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ARROW_VERSION=${ARROW_VERSION:-26.0.1}
OUT=${1:-$HERE/out}
WORK=${DFPARQUET_WORK:-$OUT/work}
SRC=$WORK/arrow-apache-arrow-$ARROW_VERSION/cpp
BUILD=$WORK/arrow-build-$ARROW_VERSION
mkdir -p "$OUT" "$WORK"

if [ ! -d "$SRC" ]; then
  curl -sSL -o "$WORK/arrow.tar.gz" \
    "https://github.com/apache/arrow/archive/refs/tags/apache-arrow-$ARROW_VERSION.tar.gz"
  tar xzf "$WORK/arrow.tar.gz" -C "$WORK"
fi

# Thrift uses Boost.Locale headers, but the minimal Parquet reader does not
# need its optional ICU backend. Auto-detection can find SDK ICU libraries
# without usable headers on macOS, and adds an unbundled dependency.
# Thrift also probes Java even with WITH_JAVA=OFF. Skip that unused probe:
# an installed but unusable JVM can otherwise hang CMake at java -version.
cmake -S "$SRC" -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
  -DARROW_BUILD_SHARED=OFF -DARROW_BUILD_STATIC=ON \
  -DARROW_PARQUET=ON \
  -DARROW_WITH_SNAPPY=ON -DARROW_WITH_ZSTD=ON -DARROW_WITH_LZ4=ON -DARROW_WITH_ZLIB=ON \
  -DARROW_WITH_BROTLI=OFF -DARROW_WITH_BZ2=OFF \
  -DARROW_DEPENDENCY_SOURCE=BUNDLED -DARROW_DEPENDENCY_USE_SHARED=OFF \
  -DBOOST_LOCALE_ENABLE_ICU=OFF -DCMAKE_DISABLE_FIND_PACKAGE_Java=ON \
  -DARROW_MIMALLOC=ON -DARROW_JEMALLOC=OFF \
  -DARROW_FILESYSTEM=OFF -DARROW_S3=OFF -DARROW_GCS=OFF -DARROW_AZURE=OFF -DARROW_HDFS=OFF \
  -DARROW_JSON=OFF -DARROW_CSV=OFF -DARROW_IPC=ON -DARROW_DATASET=OFF -DARROW_ACERO=OFF \
  -DARROW_FLIGHT=OFF -DARROW_GANDIVA=OFF -DARROW_SUBSTRAIT=OFF -DARROW_ORC=OFF \
  -DARROW_WITH_OPENTELEMETRY=OFF -DARROW_WITH_RE2=OFF -DARROW_WITH_UTF8PROC=OFF \
  -DARROW_BUILD_TESTS=OFF -DARROW_BUILD_BENCHMARKS=OFF -DARROW_BUILD_INTEGRATION=OFF \
  -DARROW_BUILD_UTILITIES=OFF -DPARQUET_REQUIRE_ENCRYPTION=OFF -DPARQUET_BUILD_EXECUTABLES=OFF \
  -DARROW_USE_CCACHE=OFF
cmake --build "$BUILD" -j "${JOBS:-$(getconf _NPROCESSORS_ONLN)}"

# Apple ld resolves archive references without GNU ld's --start/end-group.
# Keep the library mode, export controls and strip options platform-specific.
case "$(uname -s)" in
  Darwin)
    LIB=$OUT/libdfparquet.dylib
    LINK_FLAGS=(-dynamiclib -Wl,-install_name,@rpath/libdfparquet.dylib
                -Wl,-exported_symbols_list,"$HERE/dfparquet.sym")
    ARCHIVES=(-lparquet -larrow -larrow_bundled_dependencies)
    SYSTEM_LIBS=(-lpthread)
    STRIP_FLAGS=(-x)
    ;;
  Linux)
    LIB=$OUT/libdfparquet.so
    LINK_FLAGS=(-shared -Wl,--version-script="$HERE/dfparquet.map"
                -Wl,--exclude-libs,ALL -static-libstdc++ -static-libgcc)
    ARCHIVES=(-Wl,--start-group -lparquet -larrow
              -larrow_bundled_dependencies -Wl,--end-group)
    SYSTEM_LIBS=(-lpthread -ldl)
    STRIP_FLAGS=(--strip-unneeded)
    ;;
  *) echo "Unsupported platform: $(uname -s)" >&2; exit 1;;
esac
${CXX:-c++} -O2 -std=c++20 -fPIC "${LINK_FLAGS[@]}" \
  -I"$SRC/src" -I"$BUILD/src" -I"$SRC/thirdparty/flatbuffers/include" \
  "$HERE/dfparquet.cc" "$HERE/dfipc.cc" "$HERE/dfcsv.cc" -o "$LIB" \
  -L"$BUILD/release" "${ARCHIVES[@]}" "${SYSTEM_LIBS[@]}"
strip "${STRIP_FLAGS[@]}" "$LIB"
ls -la "$LIB"
