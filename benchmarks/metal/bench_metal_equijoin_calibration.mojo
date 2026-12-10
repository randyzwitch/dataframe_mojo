"""Capture equijoin costs while the build table and match fanout stay fixed."""

from dataframe import Column, DataFrame, Series
from dataframe.planning.model import JOIN
from dataframe_metal.calibration_capture import capture
from metal_calibration_cases import (
    audit_auto,
    capture_case,
    piece_end,
    placement_unit,
)

# Placement keys include the exact build-table size. A fixed build table
# lets the fit measure changing probe work within the same key.
comptime BUILD_ROWS = 4096


def group_for(row: Int, domain: Int, seed: Int) -> Int:
    return ((row + seed) * 17 + 3) % domain


def valid_probe(row: Int, nullable: Bool, seed: Int) -> Bool:
    return not nullable or (row + seed) % 127 != 0


def join_input(
    rows: Int,
    fanout: Int,
    build: Bool,
    fragmented: Bool,
    nullable: Bool,
    seed: Int,
) raises -> DataFrame:
    var columns = List[Series]()
    for field in range(2):
        var count = 3 + field if fragmented else 1
        var parts = List[Series]()
        var start = 0
        for part in range(count):
            var end = piece_end(rows, part, count, field + Int(build))
            var prefix = 1 + (part + field + Int(build)) % 7
            var values = List[Int32](capacity=end - start + prefix)
            var valid = List[Bool]()
            for pos in range(end - start + prefix):
                var row = max(0, start + pos - prefix)
                if field:
                    values.append(Int32(row))
                elif build:
                    values.append(Int32(row // fanout))
                else:
                    values.append(
                        Int32(group_for(row, BUILD_ROWS // fanout, seed))
                    )
                    if nullable:
                        valid.append(valid_probe(row, nullable, seed))
            var name = "k" if not field else ("r" if build else "l")
            var col = Column[Int32](values^, valid) if valid else Column[Int32](
                values^
            )
            parts.append(Series(name, col^).slice(prefix, end - start))
            start = end
        var series = Series._from_chunks(parts)
        if series.n_chunks() != count:
            raise Error("Equijoin fixture lost independent column owners")
        columns.append(series^)
    return DataFrame(columns^)


def reference(
    left: DataFrame, rows: Int, fanout: Int, nullable: Bool, seed: Int
) raises -> DataFrame:
    var tickets = List[Int]()
    var matches = List[Int32]()
    for row in range(rows):
        if not valid_probe(row, nullable, seed):
            continue
        var group = group_for(row, BUILD_ROWS // fanout, seed)
        for duplicate in range(fanout):
            tickets.append(row)
            matches.append(Int32(group * fanout + duplicate))
    return left.take(tickets).with_column(Series("r", Column[Int32](matches^)))


def main() raises:
    var geometry = capture_case(BUILD_ROWS + 1, 2)
    var fanout = 1 if geometry.mode == 0 else 8
    var seed = 43 if geometry.audit else 29
    var fragmented = geometry.chunks > 1
    var left = join_input(
        geometry.rows, fanout, False, fragmented, geometry.nullable, seed
    )
    var right = join_input(BUILD_ROWS, fanout, True, fragmented, False, seed)
    var query = left.lazy().join(right.lazy(), on=["k"], how="inner")
    var region = placement_unit(query, JOIN)
    var expected = reference(
        left, geometry.rows, fanout, geometry.nullable, seed
    )
    var keys: List[String] = ["l", "r"]
    if geometry.audit:
        audit_auto(query, region, expected, geometry.repetitions, keys)
        return
    print(
        capture(
            region,
            expected,
            geometry.repetitions,
            fragmented,
            unordered_group_keys=keys,
        )
    )
