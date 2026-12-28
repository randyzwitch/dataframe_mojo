"""Time a projected page over an already resident filtered snapshot."""
from std.time import perf_counter_ns
from std.testing import assert_true
from dataframe import DataFrame, Column, Series, col
from dataframe_metal.resident import ResidentFrame


def measure(stride: Int, offset: Int, limit: Int) raises:
    var n = 524_801
    var flags = List[Int32](capacity=n)
    var values = List[Int64](capacity=n)
    var valid = List[Bool](capacity=n)
    var wanted = List[Int]()
    var matches = 0
    for row in range(n):
        flags.append(Int32(row % stride))
        values.append(Int64(row * 13 - 5))
        valid.append(row % 19 != 7)
        if row % stride == 0:
            if matches >= offset and (limit < 0 or len(wanted) < limit):
                wanted.append(row)
            matches += 1
    var source = DataFrame(
        [
            Series("tag", Column[Int32](flags^)),
            Series("value", Column[Int64](values^, valid)),
        ]
    )
    var expected = DataFrame([source.column("value")]).take(wanted)
    var table = ResidentFrame(source, map_input=False)
    var view = table.filter(col("tag") == 0)
    var initial = table.memory_info().live_reserved
    for rep in range(7):
        var before = table.transfers()
        var start = Int(perf_counter_ns())
        var page = view.collect(columns=["value"], offset=offset, limit=limit)
        var elapsed = Int(perf_counter_ns()) - start
        var after = table.transfers()
        assert_true(page.equals(expected))
        assert_true(table.memory_info().live_reserved == initial)
        if rep:
            print(
                "stride",
                stride,
                "offset",
                offset,
                "limit",
                limit,
                "returned",
                page.height(),
                "ns",
                elapsed,
                "uploaded",
                after[0] - before[0],
                "downloaded",
                after[1] - before[1],
                "launches",
                after[2] - before[2],
                "waits",
                after[3] - before[3],
                "peak",
                table.memory_info().peak_reserved,
            )


def main() raises:
    measure(2, 200000, 128)
    measure(128, 2800, 128)
    measure(128, 0, -1)
    measure(2, 0, -1)
    measure(1, 0, -1)
