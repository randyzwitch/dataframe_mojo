"""Exact bounded Int32 rolling pair Metal projections."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import Column, DataFrame, Series, rolling_corr, rolling_cov
from dataframe_metal.row_pair_plan import plan_row_pair
from dataframe_metal.row_pair_reduce import execute_row_pair


# requires: metal
def test_metal_rolling_int32_pair_exact_moments_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 2, 3, 4, 5, 6, 7, 8],
                    [True, True, False, True, True, True, True, True],
                ),
            ),
            Series(
                "y",
                Column[Int32](
                    [2, 4, 6, 8, 10, 12, 14, 16],
                    [True, True, True, True, False, True, True, True],
                ),
            ),
        ]
    )
    var queries = [
        frame.lazy().select(
            rolling_cov("x", "y", window_size=4, min_samples=2, ddof=1).alias(
                "cov"
            )
        ),
        frame.lazy().select(
            rolling_corr("x", "y", window_size=4, min_samples=2).alias("corr")
        ),
    ]
    for query in queries:
        var plan = plan_row_pair(query)
        assert_true(Bool(plan))
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            var actual = execute_row_pair(query, mapped)[0].copy()
            var name = actual.columns()[0]
            for row in range(frame.height()):
                var want = expected.item(row, name)
                var got = actual.item(row, name)
                assert_true(want.is_null() == got.is_null())
                if not want.is_null():
                    var a = want.float64()
                    var b = got.float64()
                    if a == a:
                        assert_true(abs(a - b) < 1e-12 or a == b)
                    else:
                        assert_true(b != b)


# requires: metal
def test_metal_rolling_int32_pair_width_larger_than_input() raises:
    var wide_window = DataFrame(
        [
            Series("x", Column[Int32]([1, 2])),
            Series("y", Column[Int32]([2, 4])),
        ]
    )
    assert_true(
        Bool(
            plan_row_pair(
                wide_window.lazy().select(
                    rolling_corr("x", "y", window_size=1025).alias("corr")
                )
            )
        )
    )


# requires: metal
def test_metal_rolling_pair_signed_product_carries_and_budget() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var a = List[Int32](length=128, fill=Int32.max)
    var b = List[Int32](length=128, fill=Int32.min)
    a[0] -= 128
    b[0] += 128
    var frame = DataFrame(
        [Series("x", Column[Int32](a^)), Series("y", Column[Int32](b^))]
    )
    var cov = frame.lazy().select(
        rolling_cov("x", "y", window_size=128).alias("v")
    )
    cov._plan._device_memory_limit = 2048
    var v = execute_row_pair(cov, False)[0].copy()
    assert_true(v.item(126, "v").is_null())
    assert_true(v.item(127, "v").float64() == -128.0)
    var corr = frame.lazy().select(
        rolling_corr("x", "y", window_size=128).alias("r")
    )
    var r = execute_row_pair(corr, False)[0].copy()
    assert_true(r.item(127, "r").float64() == -1.0)


# requires: metal
def test_metal_thousand_pair_carries() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var a = List[Int32](length=1024, fill=Int32.max)
    var b = List[Int32](length=1024, fill=Int32.min)
    a[0] -= 1024
    b[0] += 1024
    var frame = DataFrame(
        [Series("x", Column[Int32](a^)), Series("y", Column[Int32](b^))]
    )
    var query = frame.lazy().select(
        rolling_cov("x", "y", window_size=1024).alias("v")
    )
    var got = execute_row_pair(query, False)[0].copy()
    assert_true(got.item(1022, "v").is_null())
    assert_true(got.item(1023, "v").float64() == -1024.0)
    assert_true(got.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_running_pair_across_tiles() raises:
    from tests.support.metal_outcomes import require_metal

    var rows = 19000
    var x = List[Int32](length=rows, fill=Int32.min)
    var y = List[Int32](length=rows, fill=Int32.min)
    var valid = List[Bool](length=rows, fill=True)
    for i in range(rows):
        if i % 2 != 0:
            y[i] = Int32.max
        if i % 3 != 0:
            x[i] = Int32.max
    valid[0] = False
    valid[18724] = False
    var frame = DataFrame(
        [
            Series("x", Column[Int32](x^, valid)),
            Series("y", Column[Int32](y^)),
        ]
    )
    for query in [
        frame.lazy().select(
            rolling_cov("x", "y", window_size=1025, min_samples=1024).alias("v")
        ),
        frame.lazy().select(
            rolling_corr("x", "y", window_size=2049, min_samples=2048).alias(
                "v"
            )
        ),
    ]:
        var direct = execute_row_pair(query, False)[0].copy()
        var expected = query.collect(engine="cpu")
        for row in [0, 1023, 1024, 2048, 18723, 18724, 18725, 18999]:
            var got = direct.item(row, "v")
            var want = expected.item(row, "v")
            assert_true(got.is_null() == want.is_null())
            if not want.is_null():
                var value = want.float64()
                assert_true(
                    abs(got.float64() - value)
                    <= 1e-10 * max(Float64(1), abs(value))
                )
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(direct))
        ref stats = routed[1]
        assert_true(
            stats.item(stats.height() - 1, "result_device").string() == "metal"
        )

        assert_true(stats.item(stats.height() - 1, "result_used").bool())
        assert_true(
            stats.item(stats.height() - 1, "gpu_completed_launches").int64() > 0
        )
