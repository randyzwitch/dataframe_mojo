"""Upsampling: grid rows, group keys, calendar steps, order checks, and the
lazy form."""
# contract-group: table.sets_reshape
# contract-group: expr.temporal
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, col, Schema
from dataframe.storage.string import StringColumn
from tests.support.coverage_generators import chunk_layout

# 2024-01-01 as days since 1970-01-01.
comptime JAN1 = 19723


def dates(name: String, days: List[Int64]) raises -> Series:
    return Series(name, Column[Int64](days.copy())).with_dtype(DataType.DATE)


def readings() raises -> DataFrame:
    return DataFrame(
        [
            dates("t", [JAN1, JAN1 + 3, JAN1 + 4]),
            Series("g", StringColumn(["a", "a", "b"])),
            Series("v", Column[Int64]([1, 2, 3])),
        ]
    )


def assert_days(frame: DataFrame, expected: List[Int64]) raises:
    var t = frame.column("t")
    assert_equal(t.dtype(), DataType.DATE)
    assert_equal(len(t), len(expected))
    for r in range(len(expected)):
        assert_equal(t.get(r).to_physical(), expected[r])


def assert_ints(
    frame: DataFrame, name: String, expected: List[Int64], valid: List[Bool]
) raises:
    var column = frame.column(name)
    assert_equal(len(column), len(expected))
    for r in range(len(expected)):
        if valid[r]:
            assert_equal(column.get(r).int64(), expected[r], name)
        else:
            assert_true(column.get(r).is_null(), name)


def test_upsample_fills_the_grid() raises:
    for layout in range(2):
        var frame = chunk_layout(readings()) if layout == 1 else readings()
        var actual = frame.upsample("t", every="1d")
        assert_equal(actual.columns(), ["t", "g", "v"])
        assert_days(actual, [JAN1, JAN1 + 1, JAN1 + 2, JAN1 + 3, JAN1 + 4])
        assert_ints(
            actual,
            "v",
            [1, 0, 0, 2, 3],
            [True, False, False, True, True],
        )
        assert_true(actual.item(1, "g").is_null())
        assert_equal(actual.item(4, "g").string(), "b")
        var grouped = frame.upsample("t", every="1d", group_by="g")
        assert_days(grouped, [JAN1, JAN1 + 1, JAN1 + 2, JAN1 + 3, JAN1 + 4])
        for r in range(4):
            assert_equal(grouped.item(r, "g").string(), "a")
        assert_equal(grouped.item(4, "g").string(), "b")
        assert_ints(
            grouped,
            "v",
            [1, 0, 0, 2, 3],
            [True, False, False, True, True],
        )
        var filled = grouped.with_columns([col("v").forward_fill()])
        assert_ints(
            filled, "v", [1, 1, 1, 2, 3], [True, True, True, True, True]
        )


def test_upsample_steps_and_rows() raises:
    # Calendar months count from the first date: month ends do not drift.
    var months = DataFrame(
        [
            dates("t", [JAN1 + 30, JAN1 + 120]),
            Series("v", Column[Int64]([1, 2])),
        ]
    ).upsample("t", every="1mo")
    assert_days(months, [JAN1 + 30, JAN1 + 59, JAN1 + 90, JAN1 + 120])
    # Several rows at one time are all kept; leading nulls are left out.
    var repeated = DataFrame(
        [
            Series(
                "t",
                Column[Int64](
                    [0, JAN1, JAN1, JAN1 + 2], [False, True, True, True]
                ),
            ).with_dtype(DataType.DATE),
            Series("v", Column[Int64]([0, 1, 2, 3])),
        ]
    ).upsample("t", every="1d")
    assert_days(repeated, [JAN1, JAN1, JAN1 + 1, JAN1 + 2])
    assert_ints(repeated, "v", [1, 2, 0, 3], [True, True, False, True])
    # A row off the grid is left out.
    var hour = Int64(3600) * 1000000
    var stamps = DataFrame(
        [
            Series("t", Column[Int64]([0, 2 * hour + hour // 2])).with_dtype(
                DataType.datetime("us")
            ),
            Series("v", Column[Int64]([1, 2])),
        ]
    ).upsample("t", every="1h")
    assert_equal(stamps.height(), 3)
    assert_equal(stamps.item(2, "t").to_physical(), 2 * hour)
    assert_ints(stamps, "v", [1, 0, 0], [True, False, False])
    # Integer time columns step in index units.
    var steps = DataFrame(
        [
            Series("t", Column[Int32]([1, 3, 6])),
            Series("v", Column[Int64]([1, 2, 3])),
        ]
    ).upsample("t", every="2i")
    assert_equal(steps.column("t").dtype(), DataType.INT32)
    for r in range(3):
        assert_equal(steps.item(r, "t").int32(), Int32(2 * r + 1))
    assert_ints(steps, "v", [1, 2, 0], [True, True, False])


def test_upsample_time_zone_steps_fixed_hours() raises:
    # 2024-03-10 00:00 EST to 05:00 EDT: the clocks skip 02:00, so five
    # instants an hour apart.
    var start = (Int64(19792) * 86400 + 5 * 3600) * 1000000
    var hour = Int64(3600) * 1000000
    var frame = DataFrame(
        [
            Series("t", Column[Int64]([start, start + 4 * hour])).with_dtype(
                DataType.datetime("us", "America/New_York")
            ),
            Series("v", Column[Int64]([1, 2])),
        ]
    ).upsample("t", every="1h")
    assert_equal(frame.height(), 5)
    for r in range(5):
        assert_equal(frame.item(r, "t").to_physical(), start + Int64(r) * hour)


def test_upsample_groups_sorted_within_each() raises:
    # Sorted within each group, not overall; groups in first appearance.
    var frame = DataFrame(
        [
            dates("t", [JAN1 + 2, JAN1, JAN1 + 4]),
            Series("g", StringColumn(["a", "b", "a"])),
            Series("v", Column[Int64]([1, 2, 3])),
        ]
    )
    var actual = frame.upsample(
        "t", every="1d", group_by=["g"], maintain_order=True
    )
    assert_days(actual, [JAN1 + 2, JAN1 + 3, JAN1 + 4, JAN1])
    assert_ints(actual, "v", [1, 0, 3, 2], [True, False, True, True])
    assert_equal(actual.item(1, "g").string(), "a")
    assert_equal(actual.item(3, "g").string(), "b")
    # Many rows and groups: group r % 40 holds every other day.
    var n = 80000
    var days = List[Int64](capacity=n)
    var keys = List[Int64](capacity=n)
    var values = List[Int64](capacity=n)
    for i in range(n):
        days.append(JAN1 + Int64(2 * (i // 40)))
        keys.append(Int64(i % 40))
        values.append(Int64(i))
    var many = DataFrame(
        [
            dates("t", days),
            Series("k", Column[Int64](keys^)),
            Series("v", Column[Int64](values^)),
        ]
    )
    var per_group = n // 40
    var up = many.upsample("t", every="1d", group_by="k")
    assert_equal(up.height(), 40 * (2 * per_group - 1))
    var span = 2 * per_group - 1
    for g in range(0, 40, 7):
        for j in range(0, span, 37):
            var r = g * span + j
            assert_equal(up.item(r, "k").int64(), Int64(g))
            assert_equal(up.item(r, "t").to_physical(), JAN1 + Int64(j))
            if j % 2 == 0:
                assert_equal(up.item(r, "v").int64(), Int64((j // 2) * 40 + g))
            else:
                assert_true(up.item(r, "v").is_null())


def test_upsample_errors() raises:
    var frame = readings()
    with assert_raises(contains="sorted"):
        _ = DataFrame(
            [dates("t", [JAN1 + 2, JAN1]), Series("v", Column[Int64]([1, 2]))]
        ).upsample("t", every="1d")
    with assert_raises(contains="sorted"):
        _ = DataFrame(
            [
                Series(
                    "t", Column[Int64]([JAN1, 0, JAN1 + 2], [True, False, True])
                ).with_dtype(DataType.DATE)
            ]
        ).upsample("t", every="1d")
    with assert_raises(contains="all null"):
        _ = DataFrame(
            [Series("t", Column[Int64]([0], [False])).with_dtype(DataType.DATE)]
        ).upsample("t", every="1d")
    with assert_raises(contains="time column"):
        _ = DataFrame([Series("t", Column[Int16]([1, 2]))]).upsample(
            "t", every="1i"
        )
    with assert_raises(contains="index units"):
        _ = DataFrame([Series("t", Column[Int64]([1, 2]))]).upsample(
            "t", every="1d"
        )
    with assert_raises(contains="unknown interval unit"):
        _ = frame.upsample("t", every="1i")
    with assert_raises(contains="whole days"):
        _ = frame.upsample("t", every="12h")
    with assert_raises(contains="positive"):
        _ = frame.upsample("t", every="-1d")
    with assert_raises(contains="group_by key"):
        _ = frame.upsample("t", every="1d", group_by=["t"])
    with assert_raises(contains="Unknown column"):
        _ = frame.upsample("t", every="1d", group_by=["missing"])
    # Without groups the time column comes first; with groups the order
    # is kept.
    var later = frame.select(["v", "t", "g"])
    assert_equal(later.upsample("t", every="1d").columns(), ["t", "v", "g"])
    assert_equal(
        later.upsample("t", every="1d", group_by="g").columns(),
        ["v", "t", "g"],
    )
    var empty = frame.clear().upsample("t", every="1d")
    assert_equal(empty.columns(), ["t", "g", "v"])
    assert_equal(empty.height(), 0)


def test_upsample_lazy() raises:
    var frame = readings()
    var eager = frame.upsample("t", every="1d", group_by="g").with_columns(
        [col("v").forward_fill()]
    )
    var plan = (
        frame.lazy()
        .upsample("t", every="1d", group_by="g")
        .with_columns([col("v").forward_fill()])
    )
    assert_equal(
        plan.collect_schema(),
        Schema({"t": "date", "g": "string", "v": "int64"}),
    )
    assert_true("UPSAMPLE t every 1d by g" in plan.explain())
    var lazy = plan.collect()
    assert_equal(lazy.columns(), eager.columns())
    assert_equal(lazy.height(), eager.height())
    for r in range(eager.height()):
        for name in eager.columns():
            assert_equal(lazy.item(r, name), eager.item(r, name))
    # Only `v` is wanted above: the time and key columns are still read.
    var values = frame.lazy().upsample("t", every="1d").select(["v"]).collect()
    assert_ints(values, "v", [1, 0, 0, 2, 3], [True, False, False, True, True])
    # A filter above it stays above it.
    var kept = (
        frame.lazy()
        .upsample("t", every="1d")
        .filter(col("v").is_null())
        .collect()
    )
    assert_days(kept, [JAN1 + 1, JAN1 + 2])
    with assert_raises(contains="whole days"):
        _ = frame.lazy().upsample("t", every="6h")
