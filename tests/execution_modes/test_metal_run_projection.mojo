"""Native integer RLE projections preserve null equality across chunks."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import Column, DataFrame, LazyFrame, Series, col
from dataframe_metal.run_projection_plan import plan_run_projection
from dataframe_metal.run_projection_reduce import execute_run_projection


# requires: metal
def test_metal_integer_run_labels_and_rle_match_cpu_across_slices() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left = Series(
        "x", Column[Int32]([99, 1, 1, 0], [True, True, True, False])
    ).slice(1, 3)
    var right = Series(
        "x",
        Column[Int32]([0, 2, 2, 3, 3], [False, True, True, True, True]),
    )
    var source = Series._from_chunks([left^, right^])
    var frame = DataFrame([source.copy()])
    var queries: List[LazyFrame] = [
        frame.lazy().select_exprs([col("x").rle_id().alias("run")]),
        frame.lazy().select_exprs([col("x").rle().alias("runs")]),
        frame.lazy().with_columns([col("x").rle_id().alias("run")]),
    ]
    for query in queries:
        assert_true(Bool(plan_run_projection(query)))
        var expected = query.collect(engine="cpu")
        for mapped in [True, False]:
            assert_true(
                execute_run_projection(query, mapped)[0].equals(expected)
            )


# requires: metal
def test_metal_integer_run_labels_empty_input() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame([Series("x", Column[Int64](List[Int64]()))])
    var query = frame.lazy().select_exprs([col("x").rle_id().alias("run")])
    assert_true(Bool(plan_run_projection(query)))
    var actual = execute_run_projection(query)[0].copy()
    var expected = query.collect(engine="cpu")
    assert_true(actual.equals(expected))


# requires: metal
def test_metal_integer_runs_cross_tight_windows() raises:
    var values = List[Int64]()
    var bits = List[Bool]()
    var wanted = List[UInt32]()
    for i in range(97):
        values.append(Int64(i // 20))
        bits.append(i < 25 or i >= 55)
        wanted.append(
            UInt32(
                0 if i
                < 20 else 1 if i
                < 25 else 2 if i
                < 55 else 3 if i
                < 60 else 4 if i
                < 80 else 5
            )
        )
    var frame = DataFrame([Series("x", Column[Int64](values^, bits))])
    var query = frame.lazy().select(col("x").rle_id())
    query._plan._device_memory_limit = 384
    var expected = DataFrame([Series("x", Column[UInt32](wanted^))])
    assert_true(execute_run_projection(query)[0].equals(expected))
    assert_true(query.collect(engine="cpu").equals(expected))
