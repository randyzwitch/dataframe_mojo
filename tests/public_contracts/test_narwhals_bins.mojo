"""Narwhals names, last part (#1700): bin_intervals, hist and rolling_map
on Expr and Series, eager and lazy, with Polars' answers."""
# contract-group: api.narwhals
# contract-group: expr.udf
from std.utils.numerics import inf, nan, nextafter
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
)
from dataframe.kernels.histogram import output_counts
from tests.support.coverage_compare import assert_frame
from tests.support.lifecycle_jobs import WorkerSetting


def _both(frame: DataFrame, exprs: List[Expr], expected: DataFrame) raises:
    assert_frame(frame.select_exprs(exprs), expected)
    assert_frame(frame.lazy().select_exprs(exprs).collect(), expected)


def _values() raises -> DataFrame:
    var missing = nan[DType.float64]()
    var big = inf[DType.float64]()
    return DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [0.0, 1.0, 1.5, 2.0, 3.0, 0.0, missing, big, -big],
                    [True, True, True, True, True, False, True, True, True],
                ),
            )
        ]
    )


def _numbers(
    name: String, values: List[UInt32], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[UInt32](values.copy(), valid.copy()))


def test_bin_intervals_numbers_and_labels() raises:
    var frame = _values()
    var valid: List[Bool] = [
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    # Polars: x.bin_intervals([1, 2], labels=False) -> [0, 1, 1, 2, 2, null,
    # 2, 2, 0]; right_closed=True -> [0, 0, 1, 1, 2, null, 2, 2, 0];
    # intervals [] -> every value in bin 0.
    _both(
        frame,
        [col("x").bin_intervals([1.0, 2.0], labels=False)],
        DataFrame([_numbers("x", [0, 1, 1, 2, 2, 0, 2, 2, 0], valid)]),
    )
    _both(
        frame,
        [col("x").bin_intervals([1.0, 2.0], labels=False, right_closed=True)],
        DataFrame([_numbers("x", [0, 0, 1, 1, 2, 0, 2, 2, 0], valid)]),
    )
    _both(
        frame,
        [col("x").bin_intervals(List[Float64](), labels=False)],
        DataFrame([_numbers("x", [0, 0, 0, 0, 0, 0, 0, 0, 0], valid)]),
    )
    # Labels give an Enum in label order: lo mid mid hi hi null hi hi lo.
    var labels: List[String] = ["lo", "mid", "hi"]
    var label_type = DataType.enum(labels)
    var named = Series(
        "x",
        Column[String](
            ["lo", "mid", "mid", "hi", "hi", "", "hi", "hi", "lo"],
            valid.copy(),
        ),
    ).cast(label_type)
    _both(
        frame,
        [col("x").bin_intervals([1.0, 2.0], labels=labels)],
        DataFrame([named.copy()]),
    )
    var series = frame.column("x").bin_intervals([1.0, 2.0], labels=labels)
    assert_true(series.dtype() == label_type)
    assert_frame(DataFrame([series^]), DataFrame([named^]))
    assert_frame(
        DataFrame([frame.column("x").bin_intervals([1.0, 2.0], labels=False)]),
        DataFrame([_numbers("x", [0, 1, 1, 2, 2, 0, 2, 2, 0], valid)]),
    )


def test_bin_intervals_integers_and_errors() raises:
    var ints = DataFrame(
        [
            Series(
                "i",
                Column[Int32]([0, 1, 2, 3, 0], [True, True, True, True, False]),
            )
        ]
    )
    var valid: List[Bool] = [True, True, True, True, False]
    # Polars: Int32 [0, 1, 2, 3, null] with [1.5, 2] -> [0, 0, 2, 2, null];
    # right-closed -> [0, 0, 1, 2, null].
    _both(
        ints,
        [col("i").bin_intervals([1.5, 2.0], labels=False)],
        DataFrame([_numbers("i", [0, 0, 2, 2, 0], valid)]),
    )
    _both(
        ints,
        [col("i").bin_intervals([1.5, 2.0], labels=False, right_closed=True)],
        DataFrame([_numbers("i", [0, 0, 1, 2, 0], valid)]),
    )
    var grouped = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2])),
            Series("x", Column[Float64]([0.5, 1.5, 2.5])),
        ]
    )
    var two: List[String] = ["a", "b"]
    var repeated: List[String] = ["a", "b", "a"]
    with assert_raises():
        _ = grouped.select_exprs(
            [col("x").bin_intervals([1.0, 2.0], labels=two)]
        )
    with assert_raises():
        _ = grouped.select_exprs(
            [col("x").bin_intervals([1.0, 2.0], labels=repeated)]
        )
    with assert_raises():
        _ = grouped.select_exprs(
            [col("x").bin_intervals([2.0, 1.0], labels=False)]
        )
    with assert_raises():
        _ = grouped.select_exprs(
            [col("x").bin_intervals([1.0, 2.0], labels=True)]
        )


def _hist_frame() raises -> DataFrame:
    var missing = nan[DType.float64]()
    return DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [1.0, 2.0, 2.5, 3.0, 0.0, missing, 0.0, 4.0],
                    [True, True, True, True, False, True, True, True],
                ),
            )
        ]
    )


def _hist_expected(
    breakpoints: List[Float64], counts: List[UInt32]
) raises -> DataFrame:
    return DataFrame(
        [
            Series("breakpoint", Column[Float64](breakpoints.copy())),
            Series("count", Column[UInt32](counts.copy())),
        ]
    )


def test_series_hist_matches_narwhals() raises:
    var x = _hist_frame().column("x")
    # Narwhals on Polars: hist(bins=[0, 1, 2, 3]) -> breakpoint [1, 2, 3],
    # count [2, 1, 2]; hist(bin_count=3) -> [1.333.., 2.666.., 4.0],
    # [2, 2, 2]; include_breakpoint=False keeps count only.
    assert_frame(
        x.hist([0.0, 1.0, 2.0, 3.0]), _hist_expected([1.0, 2.0, 3.0], [2, 1, 2])
    )
    assert_frame(
        x.hist(bin_count=3),
        _hist_expected([4.0 / 3.0, 2.0 * (4.0 / 3.0), 4.0], [2, 2, 2]),
    )
    assert_frame(
        x.hist(bin_count=3, include_breakpoint=False),
        DataFrame([Series("count", Column[UInt32]([2, 2, 2]))]),
    )
    # No bins: ten equal-width bins over [0, 4].
    var tens = x.hist()
    assert_equal(tens.height(), 10)
    assert_equal(
        tens.column("count").cast(DataType.INT64).sum().int64(), Int64(6)
    )
    # Polars: no values -> [0, 1] in two bins; one value v -> [v - 0.5,
    # v + 0.5]; fewer than two edges -> no bins.
    var empty = Series("x", Column[Float64](List[Float64]()))
    assert_frame(empty.hist(bin_count=2), _hist_expected([0.5, 1.0], [0, 0]))
    var nulls = Series("x", Column[Float64]([0.0, 0.0], [False, False]))
    assert_frame(nulls.hist(bin_count=2), _hist_expected([0.5, 1.0], [0, 0]))
    var single = Series("x", Column[Float64]([5.0, 5.0]))
    assert_frame(single.hist(bin_count=2), _hist_expected([5.0, 5.5], [2, 0]))
    # The fifth edge is exactly 1.0, and closes the bin below it.
    var exact = Series("x", Column[Float64]([-4993.0, 1.0, 1.0, 4995.0]))
    assert_frame(
        exact.hist(bin_count=10, include_breakpoint=False),
        DataFrame(
            [Series("count", Column[UInt32]([1, 0, 0, 0, 2, 0, 0, 0, 0, 1]))]
        ),
    )
    assert_equal(x.hist(List[Float64]()).height(), 0)
    assert_equal(x.hist([2.0]).height(), 0)
    assert_equal(x.hist(bin_count=0).height(), 0)
    with assert_raises():
        _ = x.hist([0.0, 2.0, 1.0])


def _ones(name: String, values: List[Float64]) raises -> Series:
    return Series(name, Column[Float64](values.copy()))


def test_uniform_hist_over_extreme_and_narrow_ranges() raises:
    # The range is wider than the largest Float64 (#1803).
    var wide = _ones("x", [-1e308, 0.0, 1e308])
    assert_frame(wide.hist(bin_count=2), _hist_expected([0.0, 1e308], [2, 1]))
    assert_frame(
        wide.hist(bin_count=4),
        _hist_expected([-5e307, 0.0, 5e307, 1e308], [1, 1, 0, 1]),
    )
    var largest = Float64.max_finite
    for bins in [1, 2, 3, 10, 1000]:
        var counted = _ones("x", [-largest, largest, 1.0]).hist(bin_count=bins)
        var edges = counted.column("breakpoint")
        assert_equal(edges.get(bins - 1).float64(), largest)
        for k in range(1, bins):
            assert_true(edges.get(k).float64() > edges.get(k - 1).float64())
        assert_equal(
            counted.column("count").cast(DataType.INT64).sum().int64(), Int64(3)
        )
    # Two neighbouring values leave no room for three edges between them.
    # Every value still falls in a bin, and equal edges hold none between.
    var one = Float64(1)
    var next = one + 2.220446049250313e-16
    var narrow = _ones("x", [one, next, one]).hist(bin_count=4)
    assert_equal(
        narrow.column("count").cast(DataType.INT64).sum().int64(), Int64(3)
    )
    for k in range(1, 4):
        assert_true(
            narrow.column("breakpoint").get(k).float64()
            >= narrow.column("breakpoint").get(k - 1).float64()
        )
    # The smallest positive values there are.
    var tiny = _ones("x", [0.0, 5e-324, 1e-323]).hist(bin_count=2)
    assert_frame(tiny, _hist_expected([5e-324, 1e-323], [2, 1]))


def test_uniform_hist_counts_finite_values_only() raises:
    var big = inf[DType.float64]()
    var missing = nan[DType.float64]()
    # The bins are those of [0, 1, 4] (#1791).
    var mixed: List[List[Float64]] = [
        [big, 0.0, 1.0, 4.0],
        [0.0, -big, 1.0, big, 4.0, missing],
    ]
    for values in mixed:
        var frame = DataFrame([_ones("x", values)])
        _both(
            frame,
            [col("x").hist(bin_count=2)],
            DataFrame([Series("x", Column[UInt32]([2, 1]))]),
        )
    var none: List[List[Float64]] = [[big], [-big, big], [missing, big]]
    for values in none:
        assert_frame(
            _ones("x", values).hist(bin_count=2),
            _hist_expected([0.5, 1.0], [0, 0]),
        )
    # Given edges can be infinite, and then count infinities.
    assert_frame(
        _ones("x", [big, 1.5, -big]).hist([1.0, 2.0, big]),
        _hist_expected([2.0, big], [1, 1]),
    )


def _reference_counts(
    values: List[Float64], valid: List[Bool], edges: List[Float64]
) -> List[UInt32]:
    """Each value compared with every bin, one at a time."""
    var counts = List[UInt32](length=len(edges) - 1, fill=0)
    for i in range(len(values)):
        if not valid[i]:
            continue
        for k in range(len(counts)):
            var above = (
                values[i] >= edges[0] if k == 0 else values[i] > edges[k]
            )
            if above and values[i] <= edges[k + 1]:
                counts[k] += 1
                break
    return counts^


def test_hist_matches_a_reference_at_and_beside_every_edge() raises:
    """Values on each edge and one representable step to either side, over
    several ranges and bin counts, in three chunkings."""
    var ranges: List[Tuple[Float64, Float64]] = [
        (0.0, 1.0),
        (-4993.0, 4995.0),
        (1e16, 1e16 + 64),
        (-1e-300, 3e-300),
        (-1.7e308, 1.7e308),
    ]
    for span in ranges:
        for bins in [1, 3, 7, 100]:
            var low = span[0]
            var high = span[1]
            var ends = _ones("x", [low, high]).hist(bin_count=bins)
            var edges: List[Float64] = [low]
            var values: List[Float64] = [low, high]
            for k in range(bins):
                var edge = ends.column("breakpoint").get(k).float64()
                edges.append(edge)
                for value in [
                    nextafter(edge, low),
                    edge,
                    nextafter(edge, high),
                ]:
                    values.append(value)
            var valid = List[Bool](length=len(values), fill=True)
            for with_nulls in [False, True]:
                if with_nulls:
                    values.append(low)
                    valid.append(False)
                var whole = Series(
                    "x", Column[Float64](values.copy(), valid.copy())
                )
                var expected = Series(
                    "count",
                    Column[UInt32](_reference_counts(values, valid, edges)),
                )
                var cut = len(values) // 3
                for part in [
                    whole.copy(),
                    Series._from_chunks(
                        [whole.slice(0, 1), whole.slice(1, len(values) - 1)]
                    ),
                    Series._from_chunks(
                        [
                            whole.slice(0, cut),
                            whole.slice(cut, 0),
                            whole.slice(cut, len(values) - cut),
                        ]
                    ),
                ]:
                    assert_frame(
                        part.hist(bin_count=bins, include_breakpoint=False),
                        DataFrame([expected.copy()]),
                    )


def test_hist_of_many_rows_is_the_same_for_any_worker_count() raises:
    """Enough rows for several blocks and workers, as Int32 and Float64."""
    var ints = List[Int32]()
    var valid = List[Bool]()
    var expected = List[UInt32](length=100, fill=0)
    for row in range(300_001):
        var value = (row * 7919) % 100
        ints.append(Int32(value))
        valid.append(row % 13 != 4)
        if row % 13 != 4:
            # Edges 0, 1, ... 99, 100: the first bin holds 0 and 1.
            expected[max(value - 1, 0)] += 1
    var edges = List[Float64]()
    for k in range(101):
        edges.append(Float64(k))
    var whole = Series("x", Column[Int32](ints^, valid))
    var answer = DataFrame([Series("count", Column[UInt32](expected^))])
    for column in [
        whole.copy(),
        whole.cast(DataType.FLOAT64),
        Series._from_chunks(
            [whole.slice(0, 70_000), whole.slice(70_000, 230_001)]
        ),
    ]:
        var first: Optional[DataFrame] = None
        for workers in [1, 2, 4]:
            var setting = WorkerSetting(workers)
            assert_frame(column.hist(edges, include_breakpoint=False), answer)
            var uniform = column.hist(bin_count=37)
            if first:
                assert_frame(uniform, first.value())
            else:
                first = uniform^
            _ = setting^


def test_hist_counts_past_uint32_raise() raises:
    var largest = UInt64(UInt32.max)
    assert_equal(output_counts([0, largest])[1], UInt32.max)
    with assert_raises(contains="4294967296 values"):
        _ = output_counts([1, largest + 1])


def test_expr_hist_selects_and_aggregates() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2])),
            Series("x", Column[Float64]([0.5, 1.5, 2.5])),
        ]
    )
    # Polars: select(x.hist([0, 1, 2, 3])) -> x: u32 [1, 1, 1].
    _both(
        frame,
        [col("x").hist([0.0, 1.0, 2.0, 3.0])],
        DataFrame([Series("x", Column[UInt32]([1, 1, 1]))]),
    )
    # Polars: hist(bin_count=2, include_breakpoint=True) -> {1.5, 2},
    # {2.5, 1}.
    var structs = frame.select_exprs(
        [col("x").hist(bin_count=2, include_breakpoint=True)]
    )
    var lazy = (
        frame.lazy()
        .select_exprs([col("x").hist(bin_count=2, include_breakpoint=True)])
        .collect()
    )
    for result in [structs.copy(), lazy^]:
        var fields = result.column("x").struct_column()
        assert_frame(
            DataFrame([fields.field(0), fields.field(1)]),
            _hist_expected([1.5, 2.5], [2, 1]),
        )
    # Polars: group_by("g").agg(x.hist([0, 1, 2, 3])) -> [1, 1, 0] and
    # [0, 0, 1].
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 1, 2, 2, 2])),
            Series("x", Column[UInt32]([1, 1, 0, 0, 0, 1])),
        ]
    )
    for grouped in [
        frame.group_by("g", maintain_order=True).agg(
            [col("x").hist([0.0, 1.0, 2.0, 3.0])]
        ),
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg([col("x").hist([0.0, 1.0, 2.0, 3.0])])
        .collect(),
    ]:
        assert_frame(grouped.explode("x"), expected)
    var text = DataFrame([Series("s", Column[String](["a"]))])
    with assert_raises():
        _ = text.select_exprs([col("s").hist(bin_count=2)])


def _window_sum(window: Series) raises -> AnyValue:
    return window.sum()


def _window_len(window: Series) raises -> AnyValue:
    return AnyValue(Int64(len(window)))


def _window_max(window: Series) raises -> AnyValue:
    return window.max()


def _floats(
    name: String, values: List[Float64], valid: List[Bool]
) raises -> Series:
    return Series(name, Column[Float64](values.copy(), valid.copy()))


def test_rolling_map_calls_the_function_per_window() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [1.0, 2.0, 0.0, 4.0, 5.0, 6.0],
                    [True, True, False, True, True, True],
                ),
            )
        ]
    )
    var none: List[Bool] = [False, False, False, False, False, True]
    # Polars: rolling_map(sum, 3) -> [null x 5, 15.0].
    _both(
        frame,
        [col("x").rolling_map(_window_sum, 3)],
        DataFrame([_floats("x", [0, 0, 0, 0, 0, 15.0], none)]),
    )
    # Polars: rolling_map(len, 3, min_samples=1) -> [1, 2, 3, 3, 3, 3] as
    # Float64 (nulls stay in the window).
    _both(
        frame,
        [col("x").rolling_map(_window_len, 3, min_samples=1)],
        DataFrame(
            [
                _floats(
                    "x",
                    [1, 2, 3, 3, 3, 3],
                    [True, True, True, True, True, True],
                )
            ]
        ),
    )
    # Polars: center=True -> [null x 4, 15.0, null].
    _both(
        frame,
        [col("x").rolling_map(_window_sum, 3, center=True)],
        DataFrame(
            [
                _floats(
                    "x",
                    [0, 0, 0, 0, 15.0, 0],
                    [False, False, False, False, True, False],
                )
            ]
        ),
    )
    # Polars: weights [10, 1] -> [null, 12, null, null, 45, 56].
    _both(
        frame,
        [col("x").rolling_map(_window_sum, 2, [10.0, 1.0])],
        DataFrame(
            [
                _floats(
                    "x",
                    [0, 12.0, 0, 0, 45.0, 56.0],
                    [False, True, False, False, True, True],
                )
            ]
        ),
    )
    # Polars: Int64 [1, 2, 3, 4] max over 2 -> [null, 2, 3, 4] as Int64.
    var ints = Series("i", Column[Int64]([1, 2, 3, 4]))
    assert_frame(
        DataFrame([ints.rolling_map(_window_max, 2)]),
        DataFrame(
            [
                Series(
                    "i", Column[Int64]([0, 2, 3, 4], [False, True, True, True])
                )
            ]
        ),
    )


def test_rolling_map_over_and_in_groups() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2, 2, 2])),
            Series("x", Column[Float64]([1.0, 2.0, 3.0, 4.0, 5.0])),
        ]
    )
    # Polars: rolling_map(sum, 2).over("g") -> [null, 3, null, 7, 9].
    _both(
        frame,
        [col("x").rolling_map(_window_sum, 2).over("g")],
        DataFrame(
            [
                _floats(
                    "x",
                    [0, 3.0, 0, 7.0, 9.0],
                    [False, True, False, True, True],
                )
            ]
        ),
    )
    # Polars: group_by("g").agg(rolling_map(sum, 2)) -> [null, 3] and
    # [null, 7, 9].
    var expected = DataFrame(
        [
            Series("g", Column[Int64]([1, 1, 2, 2, 2])),
            _floats(
                "x", [0, 3.0, 0, 7.0, 9.0], [False, True, False, True, True]
            ),
        ]
    )
    for grouped in [
        frame.group_by("g", maintain_order=True).agg(
            [col("x").rolling_map(_window_sum, 2)]
        ),
        frame.lazy()
        .group_by("g", maintain_order=True)
        .agg([col("x").rolling_map(_window_sum, 2)])
        .collect(),
    ]:
        assert_frame(grouped.explode("x"), expected)
