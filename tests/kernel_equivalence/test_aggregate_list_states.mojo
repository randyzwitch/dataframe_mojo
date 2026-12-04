"""The aggregate table's list states against a scalar model of each group:
implode, mode, max_by and min_by, through the eager group-by and a
pipeline's grouped sink after a filter, on tables that clear (eight
workers) and on one worker. Expressions the table has no state for (a
filtered sum, a sorted head) are evaluated over the groups the table
finds, each group's rows coming out of it as an implode of row numbers."""
# contract-group: reduce.grouped
# contract-group: kernel.reduce
from std.testing import assert_equal, assert_true

from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    lit,
)
from tests.support.group_strategy_reference import (
    ScopedEnvironment,
    StrategyTrace,
)


def group_of(row: Int, groups: Int) -> Int:
    return (row * 7919) % groups


def valid(row: Int) -> Bool:
    return row % 7 != 5


def value(row: Int) -> Int64:
    return Int64((row * 104729) % 5) - 2


def frame(rows: Int, groups: Int) raises -> DataFrame:
    var k = List[Int64]()
    var x = List[Int64]()
    var xv = List[Bool]()
    var r = List[Int64]()
    for row in range(rows):
        k.append(Int64(group_of(row, groups)) * 1_000_003)
        x.append(value(row))
        xv.append(valid(row))
        r.append(Int64(row))
    return DataFrame(
        [
            Series("k", Column[Int64](k^)),
            Series("x", Column[Int64](x^, xv)),
            Series("r", Column[Int64](r^)),
        ]
    )


def group_rows(rows: Int, groups: Int, start: Int) -> List[List[Int]]:
    var out = List[List[Int]](length=groups, fill=List[Int]())
    for row in range(start, rows):
        out[group_of(row, groups)].append(row)
    return out^


def key_group(result: DataFrame, i: Int) raises -> Int:
    return Int(result.column("k").int64().value(i).value() // 1_000_003)


def check_lists(
    result: DataFrame, rows: Int, groups: Int, start: Int = 0
) raises:
    var model = group_rows(rows, groups, start)
    var present = 0
    for g in range(groups):
        if len(model[g]) > 0:
            present += 1
    assert_equal(result.height(), present)
    var lists = result.column("xs").rechunk().list_column()
    var child = lists.child().rechunk()
    var modes = result.column("m").rechunk().list_column()
    var mode_child = modes.child().rechunk()
    for i in range(result.height()):
        var g = key_group(result, i)
        ref want = model[g]
        assert_equal(lists._end(i) - lists._start(i), len(want))
        var counts = List[Int](length=6, fill=0)
        for e in range(len(want)):
            var row = want[e]
            var at = lists._start(i) + e
            assert_equal(child.int64().is_valid(at), valid(row))
            if valid(row):
                assert_equal(child.int64().value(at), value(row))
                counts[Int(value(row)) + 2] += 1
            else:
                counts[5] += 1
        var best = 0
        for c in counts:
            best = max(best, c)
        var expected = List[Int64]()
        for v in range(5):
            if counts[v] == best:
                expected.append(Int64(v - 2))
        var nulls = 1 if counts[5] == best else 0
        assert_equal(modes._end(i) - modes._start(i), len(expected) + nulls)
        for e in range(len(expected)):
            assert_equal(
                mode_child.int64().value(modes._start(i) + e).value(),
                expected[e],
            )


def list_reductions() -> List[Expr]:
    return [col("x").implode().alias("xs"), col("x").mode().alias("m")]


def eager_lists(threads: Int, rows: Int, groups: Int) raises:
    var workers = ScopedEnvironment("DATAFRAME_THREADS", String(threads))
    var trace = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    for ordered in [False, True]:
        var observed = StrategyTrace()
        var result = (
            frame(rows, groups)
            .group_by(["k"], maintain_order=ordered)
            .agg(list_reductions())
        )
        assert_true(
            "dataframe-path: pipeline.group_table\n" in observed.text(),
            "implode and mode did not reach the aggregate table",
        )
        _ = observed^
        check_lists(result, rows, groups)
        if ordered:
            for i in range(result.height()):
                assert_equal(key_group(result, i), group_of(i, groups))
    _ = trace^
    _ = workers^


def test_eager_list_states_with_tables_that_clear() raises:
    eager_lists(8, 120_000, 9_000)


def test_eager_list_states_on_one_worker() raises:
    eager_lists(1, 20_000, 700)


def test_pipeline_list_states_after_a_filter() raises:
    var workers = ScopedEnvironment("DATAFRAME_THREADS", "8")
    var trace = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var rows = 120_000
    var groups = 9_000
    var start = 1_234
    var observed = StrategyTrace()
    var actual = (
        frame(rows, groups)
        .lazy()
        .filter(col("r") >= lit(Int64(start)))
        .group_by(["k"])
        .agg(list_reductions())
        .collect()
    )
    assert_true(
        "dataframe-path: pipeline.group_table\n" in observed.text(),
        "list states did not reach the aggregate table sink",
    )
    _ = observed^
    check_lists(actual, rows, groups, start)
    _ = trace^
    _ = workers^


def picking_reductions() -> List[Expr]:
    return [
        col("r").max_by("x").alias("top"),
        col("r").min_by("x").alias("low"),
    ]


def check_pick(result: DataFrame, name: String, i: Int, row: Int) raises:
    var got = result.item(i, name)
    if row < 0:
        assert_true(got.is_null(), name)
    else:
        assert_equal(got.int64(), Int64(row), name)


def check_picks(
    result: DataFrame, rows: Int, groups: Int, start: Int = 0
) raises:
    """max_by and min_by take the first row of the group's largest
    (smallest) valid value, null when the group has none."""
    var model = group_rows(rows, groups, start)
    for i in range(result.height()):
        var g = key_group(result, i)
        ref want = model[g]
        var top = -1
        var low = -1
        for row in want:
            if not valid(row):
                continue
            if top < 0 or value(row) > value(top):
                top = row
            if low < 0 or value(row) < value(low):
                low = row
        check_pick(result, "top", i, top)
        check_pick(result, "low", i, low)


def picked_states(threads: Int, rows: Int, groups: Int) raises:
    var workers = ScopedEnvironment("DATAFRAME_THREADS", String(threads))
    var trace = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    for ordered in [False, True]:
        var observed = StrategyTrace()
        var result = (
            frame(rows, groups)
            .group_by(["k"], maintain_order=ordered)
            .agg(picking_reductions())
        )
        var text = observed.text()
        _ = observed^
        assert_true("dataframe-path: pipeline.group_table\n" in text)
        assert_true("group_by.row_lists" not in text)
        check_picks(result, rows, groups)
    var start = 1_234
    var lazy = (
        frame(rows, groups)
        .lazy()
        .filter(col("r") >= lit(Int64(start)))
        .group_by(["k"])
        .agg(picking_reductions())
        .collect()
    )
    check_picks(lazy, rows, groups, start)
    _ = trace^
    _ = workers^


def test_picks_with_tables_that_clear() raises:
    picked_states(8, 120_000, 9_000)


def test_picks_on_one_worker() raises:
    picked_states(1, 20_000, 700)


def row_list_expressions() -> List[Expr]:
    return [
        col("x").filter(col("x") > lit(Int64(0))).sum().alias("pos"),
        col("r").sort(descending=True).head(2).alias("top"),
    ]


def check_row_lists(
    result: DataFrame, rows: Int, groups: Int, start: Int = 0
) raises:
    var model = group_rows(rows, groups, start)
    var tops = result.column("top").rechunk().list_column()
    var child = tops.child().rechunk()
    for i in range(result.height()):
        var g = key_group(result, i)
        ref want = model[g]
        var total = Int64(0)
        for row in want:
            if valid(row) and value(row) > 0:
                total += value(row)
        assert_equal(result.column("pos").int64().value(i).value(), total)
        var n = min(2, len(want))
        assert_equal(tops._end(i) - tops._start(i), n)
        for e in range(n):
            assert_equal(
                child.int64().value(tops._start(i) + e).value(),
                Int64(want[len(want) - 1 - e]),
            )


def test_expressions_without_states_over_the_tables_groups() raises:
    var workers = ScopedEnvironment("DATAFRAME_THREADS", "8")
    var trace = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var rows = 6_000
    var groups = 300
    for ordered in [False, True]:
        var observed = StrategyTrace()
        var eager = (
            frame(rows, groups)
            .group_by(["k"], maintain_order=ordered)
            .agg(row_list_expressions())
        )
        assert_true(
            "dataframe-path: group_by.row_lists\n" in observed.text(),
            "the groups' rows did not come from the aggregate table",
        )
        _ = observed^
        assert_equal(eager.height(), groups)
        check_row_lists(eager, rows, groups)
        if ordered:
            for i in range(eager.height()):
                assert_equal(key_group(eager, i), group_of(i, groups))
    var start = 77
    var lazy = (
        frame(rows, groups)
        .lazy()
        .filter(col("r") >= lit(Int64(start)))
        .group_by(["k"])
        .agg(row_list_expressions())
        .collect()
    )
    check_row_lists(lazy, rows, groups, start)
    _ = trace^
    _ = workers^


def test_expressions_without_states_over_no_rows() raises:
    var empty = frame(0, 1)
    var result = empty.group_by(["k"]).agg(row_list_expressions())
    assert_equal(result.height(), 0)
    assert_equal(result.width(), 3)


def counted_states(workers: Int, rows: Int, groups: Int) raises:
    """Value counts and sketched distinct counts, against a count of the
    groups' rows by value and against each group's rows sketched alone.
    Group 0 holds a third of the rows, so some sketches list few registers
    and some hold them all."""
    var threads = ScopedEnvironment("DATAFRAME_THREADS", String(workers))
    var trace = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var k = List[Int64](capacity=rows)
    var x = List[Int64](capacity=rows)
    var xv = List[Bool](capacity=rows)
    var s = List[String](capacity=rows)
    var w = List[Int64](capacity=rows)
    for row in range(rows):
        k.append(Int64(0 if row % 3 == 0 else group_of(row, groups)))
        x.append(value(row))
        xv.append(valid(row))
        s.append("a value past twelve bytes " + String(value(row)))
        w.append(Int64(row * 31 % 5_000))
    var input = DataFrame(
        [
            Series("k", Column[Int64](k^)),
            Series("x", Column[Int64](x^, xv)),
            Series("s", Column[String](s^)),
            Series("w", Column[Int64](w^)),
        ]
    )
    var observed = StrategyTrace()
    var result = (
        input.group_by(["k"])
        .agg(
            [
                col("x").value_counts(sort=True).alias("c"),
                col("s").value_counts().alias("t"),
                col("x").cast(DataType.FLOAT64).value_counts().alias("f"),
                col("w").approx_n_unique().alias("n"),
            ]
        )
        .sort("k")
    )
    assert_true(
        "dataframe-path: group_by.row_lists\n" not in observed.text(),
        "the states were not kept in the aggregate table",
    )
    _ = observed^
    var tally = List[List[Int]]()
    for _ in range(groups):
        # Five values, then nulls.
        tally.append(List[Int](length=6, fill=0))
    for row in range(rows):
        var g = 0 if row % 3 == 0 else group_of(row, groups)
        tally[g][Int(value(row)) + 2 if valid(row) else 5] += 1
    var columns: List[String] = ["c", "f"]
    for i in range(result.height()):
        var g = Int(result.column("k").int64().value(i).value())
        for name in columns:
            var lists = result.column(name).rechunk().list_column()
            var fields = lists.child().rechunk().struct_column()
            var values = fields.field(0).cast(DataType.INT64).int64()
            var counts = fields.field(1).cast(DataType.INT64).int64()
            var seen = 0
            for e in range(lists._start(i), lists._end(i)):
                var found = values.value(e)
                var at = Int(found.value()) + 2 if found else 5
                assert_equal(Int(counts.value(e).value()), tally[g][at])
                seen += 1
                if name == "c" and e > lists._start(i):
                    assert_true(
                        counts.value(e).value() <= counts.value(e - 1).value()
                    )
            var distinct = 0
            for count in tally[g]:
                distinct += Int(count > 0)
            assert_equal(seen, distinct)
        if i % 97 == 0:
            var alone = input.filter(col("k") == lit(Int64(g))).select_exprs(
                [col("w").approx_n_unique().alias("n")]
            )
            assert_true(
                result.column("n")
                .slice(i, 1)
                .rechunk()
                .equals(alone.column("n").rechunk())
            )
    var texts = result.column("t").rechunk().list_column()
    var child = texts.child().rechunk().struct_column()
    for i in range(result.height()):
        var total = Int64(0)
        for e in range(texts._start(i), texts._end(i)):
            total += (
                child.field(1).cast(DataType.INT64).int64().value(e).value()
            )
            if e > texts._start(i):
                assert_true(
                    child.field(0).string()._get(e - 1)
                    < child.field(0).string()._get(e)
                )
        var want = 0
        for count in tally[Int(result.column("k").int64().value(i).value())]:
            want += count
        assert_equal(total, Int64(want))
    _ = trace^
    _ = threads^


def test_counted_states_with_tables_that_clear() raises:
    counted_states(8, 60_000, 2_000)


def test_counted_states_on_one_worker() raises:
    counted_states(1, 9_000, 300)
