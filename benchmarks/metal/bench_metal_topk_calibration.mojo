"""Capture mixed-key bounded sort costs from the public query's placement cut."""

from std.memory import bitcast
from dataframe import BoolColumn, Column, DataFrame, Series, StringColumn
from dataframe.planning.model import SORT
from dataframe_metal.calibration_capture import capture
from metal_calibration_cases import (
    audit_auto,
    capture_case,
    piece_end,
    placement_unit,
)

comptime OFFSET = 19
comptime LIMIT = 1537
comptime LABELS = 23


def label(index: Int) -> String:
    return String("market-") + String(index)


def sort_primary(row: Int) -> Int64:
    return Int64((row * 17) % 97 - 48) * (Int64(1) << 37) + 7


def float_class(row: Int) -> Int:
    return (row * 13 // 5) % 5


def sort_float(row: Int) -> Float64:
    var c = float_class(row)
    if c == 0:
        return -3.0
    if c == 1:
        return bitcast[DType.float64](UInt64(row % 2) << 63)
    if c == 2:
        return 1.0
    if c == 3:
        return bitcast[DType.float64](UInt64(0x3FF0_0000_0000_0001))
    return 4.0


def sort_flag(row: Int) -> Bool:
    return row % 7 < 3


def sort_frame(
    n: Int, fragmented: Bool, nullable: Bool, seed: Int
) raises -> DataFrame:
    var names: List[String] = ["i", "f", "b", "ticket", "text"]
    var result = List[Series]()
    for field in range(len(names)):
        var blocks = (3 + field % 2) if fragmented else 1
        var start = 0
        var chunks = List[Series]()
        for page in range(blocks):
            var end = piece_end(n, page, blocks, field)
            var prefix = 1 + (page + field) % 7
            var integers = List[Int64]()
            var floats = List[Float64]()
            var flags = List[Bool]()
            var texts = List[String]()
            var valid = List[Bool]()
            for pos in range(prefix + end - start):
                var row = max(0, start + pos - prefix)
                var key_row = row + seed
                if field == 0:
                    integers.append(sort_primary(key_row))
                    valid.append(key_row % 53 != 0)
                elif field == 1:
                    floats.append(sort_float(key_row))
                    valid.append(key_row % 47 != 0)
                elif field == 2:
                    flags.append(sort_flag(key_row))
                    valid.append(key_row % 61 != 0)
                elif field == 3:
                    integers.append(Int64(row))
                    valid.append(True)
                else:
                    texts.append(label(row % LABELS))
                    valid.append(row % 13 != 0)
            var col: Series
            if field == 1:
                col = Series(
                    names[field],
                    Column[Float64](floats^, valid) if nullable else Column[
                        Float64
                    ](floats^),
                )
            elif field == 2:
                col = Series(
                    names[field],
                    BoolColumn(flags, valid) if nullable else BoolColumn(flags),
                )
            elif field == 4:
                col = Series(
                    names[field],
                    StringColumn(texts, valid) if nullable else StringColumn(
                        texts
                    ),
                )
            else:
                col = Series(
                    names[field],
                    Column[Int64](integers^, valid) if nullable else Column[
                        Int64
                    ](integers^),
                )
            chunks.append(col.slice(prefix, end - start))
            start = end
        var series = Series._from_chunks(chunks)
        if series.n_chunks() != blocks:
            raise Error("Sort fixture lost independent owners")
        result.append(series^)
    return DataFrame(result^)


def sort_bucket(row: Int, nullable: Bool) -> Int:
    # Encounter order within each equal three-key bucket is the stable tiebreaker.
    var a = 97 if nullable and row % 53 == 0 else 96 - (17 * row) % 97
    var f = 0 if nullable and row % 47 == 0 else 1 + float_class(row)
    var b = 2 if nullable and row % 61 == 0 else Int(sort_flag(row))
    return (a * 6 + f) * 3 + b


def sort_prefix(n: Int, nullable: Bool, seed: Int) -> List[Int]:
    var offsets = List[Int](length=98 * 6 * 3, fill=0)
    for row in range(n):
        offsets[sort_bucket(row + seed, nullable)] += 1
    var pos = 0
    for i in range(len(offsets)):
        var count = offsets[i]
        offsets[i] = pos
        pos += count
    var tickets = List[Int](length=OFFSET + LIMIT, fill=0)
    for row in range(n):
        var slot = sort_bucket(row + seed, nullable)
        if offsets[slot] < len(tickets):
            tickets[offsets[slot]] = row
        offsets[slot] += 1
    return tickets^


def main() raises:
    var geometry = capture_case(OFFSET + LIMIT, 1)
    var seed = 211 if geometry.audit else 0
    var frame = sort_frame(
        geometry.rows, geometry.chunks > 1, geometry.nullable, seed
    )
    var query = (
        frame.lazy()
        .sort(
            ["i", "f", "b"],
            descending=[True, False, False],
            nulls_last=[True, False, True],
            maintain_order=True,
        )
        .slice(OFFSET, LIMIT)
    )
    var region = placement_unit(query, SORT)
    ref nodes = region._plan._nodes
    if nodes[len(nodes) - 1].sort_limit() != OFFSET + LIMIT:
        raise Error("Platform calibration requires the bounded sort prefix")
    var expected = frame.take(
        sort_prefix(geometry.rows, geometry.nullable, seed)
    )
    if geometry.audit:
        audit_auto(
            query, region, expected.slice(OFFSET, LIMIT), geometry.repetitions
        )
    else:
        print(
            capture(region, expected, geometry.repetitions, geometry.chunks > 1)
        )
