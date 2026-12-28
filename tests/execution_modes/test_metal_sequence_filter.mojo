"""Direct expression filters share row selection with surrounding filters."""
# contract-group: execution.backends
from std.testing import assert_true, assert_false
from std.memory import bitcast
from dataframe import DataFrame, Column, Series, StringColumn, col
from dataframe_metal.row_filter_plan import plan_row_filter
from dataframe_metal.row_filter_reduce import execute_row_filter
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_sequence_filter_preserves_null_payload_and_alias() raises:
    var frame = DataFrame(
        [
            Series(
                "name",
                StringColumn(
                    ["ignore", "one", "two", "three", "four", "five"],
                    [True, True, True, False, True, True],
                ),
            ),
            Series(
                "x",
                Column[Int32](
                    [0, 1, 2, 3, 4, 5], [True, True, True, True, False, True]
                ),
            ),
        ]
    ).slice(1, 5)
    var x = col("x")
    var query = frame.lazy().select(col("name").filter(x > 1).alias("out"))
    var expected = DataFrame(
        [Series("out", StringColumn(["two", "", "five"], [True, False, True]))]
    )
    assert_true(Bool(plan_row_filter(query, allow_page=True)))
    for mapped in [True, False]:
        assert_true(execute_row_filter(query, mapped)[0].equals(expected))
    var limited = (
        frame.lazy()
        .filter(x < 5)
        .select(col("name").filter(x > 1).alias("out"))
    )
    assert_true(
        execute_row_filter(limited, False)[0].equals(expected.slice(0, 2))
    )
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    assert_true(
        routed[1].item(routed[1].height() - 1, "result_device").string()
        == "metal"
    )
    assert_true(
        limited.collect(accelerator=require_metal()).equals(
            limited.collect(engine="cpu")
        )
    )


# requires: metal
def test_metal_sequence_filter_nan_and_null_are_distinct() raises:
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    [1, nan, nan, 4, 5], [True, True, False, True, False]
                ),
            )
        ]
    )
    var x = col("x")
    var keep_nulls = frame.lazy().select(x.drop_nans())
    var keep_nan = frame.lazy().select(x.drop_nulls())
    var clean = execute_row_filter(keep_nulls, False)[0].copy()
    var values = execute_row_filter(keep_nan, False)[0].copy()
    assert_true(
        clean.equals(
            DataFrame(
                [
                    Series(
                        "x",
                        Column[Float32](
                            [1, 0, 4, 0], [True, False, True, False]
                        ),
                    )
                ]
            )
        )
    )
    assert_true(values.height() == 3)
    assert_true(values.column("x").null_count() == 0)
    var check = values.item(1, "x").float32()
    assert_true(check != check)
    assert_true(clean.equals(keep_nulls.collect(engine="cpu")))
    var mixed = frame.lazy().select(x.drop_nans(), x.alias("original"))
    assert_false(Bool(plan_row_filter(mixed, allow_page=True)))
    var computed = frame.lazy().select((x + 1).filter(x > 1))
    assert_false(Bool(plan_row_filter(computed, allow_page=True)))
