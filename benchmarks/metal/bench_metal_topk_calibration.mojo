"""Capture mixed-key and filtered single-key ranking costs from the public query's placement cut."""

from std.memory import bitcast
from dataframe import BoolColumn, Column, DataFrame, Series, StringColumn, col
from dataframe.planning.model import SORT
from dataframe_metal.calibration_capture import capture
from dataframe_metal.topk_plan import plan_topk
from metal_calibration_cases import (
    CaptureCase,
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


comptime WINNERS = 32
comptime CLASSES = 251


def _filtered_score(row: Int) -> Int:
    return (row * 73) % CLASSES


def _filtered_frame(
    n: Int, chunks: Int, nullable: Bool, seed: Int
) raises -> DataFrame:
    var scores = List[Series]()
    var buckets = List[Series]()
    var tickets = List[Series]()
    # Stagger column boundaries. Construct each chunk separately so the
    # storage cannot be coalesced into one contiguous owner.
    for part in range(chunks):
        var first = 0 if part == 0 else piece_end(n, part - 1, chunks, 0)
        var stop = piece_end(n, part, chunks, 0)
        var values = List[Float64]()
        var valid = List[Bool]()
        for i in range(first, stop):
            var row = i + seed
            values.append(Float64(_filtered_score(row) - 125) * 0.125)
            valid.append(row % 37 != 0)
        scores.append(
            Series(
                "score",
                Column[Float64](values^, valid) if nullable else Column[
                    Float64
                ](values^),
            )
        )
        first = 0 if part == 0 else piece_end(n, part - 1, chunks, 1)
        stop = piece_end(n, part, chunks, 1)
        var groups = List[Int32]()
        var present = List[Bool]()
        for i in range(first, stop):
            var row = i + seed
            groups.append(Int32(row % 16))
            present.append(row % 53 != 0)
        buckets.append(
            Series(
                "bucket",
                Column[Int32](groups^, present) if nullable else Column[Int32](
                    groups^
                ),
            )
        )
        first = 0 if part == 0 else piece_end(n, part - 1, chunks, 2)
        stop = piece_end(n, part, chunks, 2)
        var ids = List[Int64]()
        for i in range(first, stop):
            ids.append(Int64(i))
        tickets.append(Series("id", Column[Int64](ids^)))
    var result = DataFrame(
        [
            Series._from_chunks(scores),
            Series._from_chunks(buckets),
            Series._from_chunks(tickets),
        ]
    )
    for field in result._columns:
        if field.n_chunks() != chunks:
            raise Error("Filtered Top-K fixture lost chunk boundaries")
    return result^


def _filtered_winners(
    n: Int, cutoff: Int, nullable: Bool, seed: Int
) -> List[Int]:
    # Independent counting sort. Skip missing predicates, put missing scores
    # last and retain encounter order within each score, including ties at K.
    var starts = List[Int](length=CLASSES + 1, fill=0)
    var winners = List[Int]()
    for pass_index in range(2):
        if pass_index:
            var total = 0
            for i in range(len(starts)):
                var size = starts[i]
                starts[i] = total
                total += size
            winners = List[Int](length=min(total, WINNERS), fill=0)
        for i in range(n):
            var row = i + seed
            if row % 16 >= cutoff or (nullable and row % 53 == 0):
                continue
            var slot = (
                CLASSES if nullable
                and row % 37 == 0 else CLASSES - 1 - _filtered_score(row)
            )
            if pass_index and starts[slot] < len(winners):
                winners[starts[slot]] = i
            starts[slot] += 1
    return winners^


def _run_filtered(geometry: CaptureCase, seed: Int) raises:
    var cutoff = 1 if geometry.mode == 1 else 9 if geometry.mode == 2 else 15
    var frame = _filtered_frame(
        geometry.rows, geometry.chunks, geometry.nullable, seed
    )
    var query = (
        frame.lazy()
        .filter(col("bucket") < cutoff)
        .sort("score", descending=True, nulls_last=True, maintain_order=True)
        .head(WINNERS)
    )
    var region = placement_unit(query, SORT)
    var checked = plan_topk(region)
    if (
        not checked
        or not checked.value().selection
        or checked.value().limit != WINNERS
    ):
        raise Error(
            "Calibration requires a retained filter and bounded ranking"
        )
    var expected = frame.take(
        _filtered_winners(geometry.rows, cutoff, geometry.nullable, seed)
    )
    if geometry.audit:
        audit_auto(query, region, expected, geometry.repetitions)
    else:
        print(
            capture(region, expected, geometry.repetitions, geometry.chunks > 1)
        )


def main() raises:
    var geometry = capture_case(OFFSET + LIMIT, 4)
    var seed = 211 if geometry.audit else 0
    if geometry.mode:
        _run_filtered(geometry, seed)
        return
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
