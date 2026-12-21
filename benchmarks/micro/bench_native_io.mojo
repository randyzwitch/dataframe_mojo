"""Native Parquet and IPC file roundtrips, with separate read/write timings."""
# Build this same source against each revision being compared:
# pixi run --locked mojo build -O3 -I . benchmarks/micro/bench_native_io.mojo -o /tmp/bench_native_io
# On Apple Silicon, build the v0.5.0 baseline native library with:
# pixi run -e native build-dfparquet
# Build this branch's native library with:
# pixi run --locked prepare-native
# Run each binary against its corresponding library in a fresh process and
# on the same local filesystem, using a private directory for output files:
# work=$(mktemp -d)
# DATAFRAME_PARQUET_LIBRARY="$PWD/build/dfparquet/libdfparquet.dylib" /tmp/bench_native_io "$work" 1000000 7
# Use libdfparquet.so on Linux. Keep row count, repetition count, compression,
# batch size, machine and environment consistent between revisions. Compare
# median elapsed_ns by format and operation across the reported repetitions.
# One discarded warmup per format precedes measured runs. Reads immediately
# follow writes and may use the OS page cache. Write timings include file
# close, with ordinary filesystem buffering. Input generation, file size
# inspection and full roundtrip validation are outside the timed operations.
from std.os import getenv
from std.os.path import exists
from std.sys import argv
from std.time import monotonic
from dataframe import (
    Column,
    DataFrame,
    Series,
    read_ipc,
    read_parquet,
    write_ipc,
    write_parquet,
)


def _source(rows: Int) raises -> DataFrame:
    # Fixed seed and integer arithmetic give identical inputs on both hosts.
    var state = UInt64(20261220)
    var ids = List[Int64](capacity=rows)
    var counts = List[Int32](capacity=rows)
    var values = List[Float64](capacity=rows)
    var flags = List[Bool](capacity=rows)
    var labels = List[String](capacity=rows)
    var valid = List[Bool](capacity=rows)
    for i in range(rows):
        state = (state * 1664525 + 1013904223) % 4294967296
        ids.append(Int64(i))
        counts.append(Int32(Int(state % 20001) - 10000))
        values.append(Float64(state % 100000) / 8.0)
        flags.append(state % 5 < 2)
        labels.append("café-group-" + String(state % 1009))
        valid.append(i % 11 != 0)
    return DataFrame(
        [
            Series("id", Column[Int64](ids^)),
            Series("count", Column[Int32](counts^, valid)),
            Series("value", Column[Float64](values^, valid)),
            Series("active", Column[Bool](flags^, valid)),
            Series("label", Column[String](labels^, valid)),
        ]
    )


def _bench(
    source: DataFrame, path: String, format: String, repetitions: Int
) raises:
    for rep in range(repetitions + 1):
        var start = monotonic()
        if format == "parquet":
            write_parquet(
                source, path, compression="zstd", row_group_size=65536
            )
        else:
            write_ipc(
                source, path, compression="uncompressed", batch_size=65536
            )
        var write_ns = monotonic() - start
        start = monotonic()
        var restored = read_parquet(path) if format == "parquet" else read_ipc(
            path
        )
        var read_ns = monotonic() - start
        if not restored.equals(source):
            raise Error(
                "Roundtrip mismatch for "
                + format
                + " repetition "
                + String(rep)
            )
        var bytes: Int
        with open(path, "r") as file:
            bytes = Int(file.seek(0, 2))
        if rep > 0:
            print(
                format, "write", rep, source.height(), bytes, write_ns, sep=","
            )
            print(format, "read", rep, source.height(), bytes, read_ns, sep=",")


def main() raises:
    var args = argv()
    if len(args) != 4:
        raise Error("usage: bench_native_io OUTPUT_DIRECTORY ROWS REPETITIONS")
    var root = String(args[1])
    var rows = Int(String(args[2]))
    var repetitions = Int(String(args[3]))
    if rows <= 0 or repetitions <= 0:
        raise Error("rows and repetitions must be positive")
    var library = getenv("DATAFRAME_PARQUET_LIBRARY")
    if library == "" or not exists(library):
        raise Error("Set DATAFRAME_PARQUET_LIBRARY to the native library path")
    var parquet = root + "/native-io.parquet"
    var ipc = root + "/native-io.arrow"
    if exists(parquet) or exists(ipc):
        raise Error("Use a fresh output directory for each run")
    var source = _source(rows)
    print("format,operation,repetition,rows,file_bytes,elapsed_ns")
    _bench(source, parquet, "parquet", repetitions)
    _bench(source, ipc, "ipc", repetitions)
