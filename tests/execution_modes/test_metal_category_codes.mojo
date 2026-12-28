"""Native categorical and enum code comparisons execute on Metal."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Series,
    StringColumn,
    col,
    lit,
)
from dataframe.dtype import CategoricalDictionary
from dataframe_metal.category_codes import plan_category_code_compare
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_categorical_physical_code_comparison_preserves_slice_nulls_and_dictionary_codes() raises:
    var labels = CategoricalDictionary()
    labels.append("west")
    labels.append("east")
    var dtype = DataType.categorical(labels^)
    var codes = (
        Series(
            "c",
            Column[UInt32]([1, 0, 1, 0, 1], [True, False, True, True, True]),
        )
        .with_dtype(dtype)
        .slice(1, 4)
    )
    var frame = DataFrame([codes^])
    var query = frame.lazy().select(
        (col("c").cat().physical() == lit(Int64(1))).alias("is_east")
    )
    var plan = plan_category_code_compare(query)
    assert_true(Bool(plan))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(routed[0].item(0, "is_east").is_null())
    assert_true(routed[0].item(1, "is_east").bool())


# requires: metal
def test_metal_enum_physical_code_comparison_uses_declared_code_order() raises:
    _ = require_metal()
    var enum_type = DataType.enum(["large", "small"])
    var levels = Series(
        "size", StringColumn(["small", "large", "small", "large"])
    ).cast(enum_type)
    var frame = DataFrame([levels^])
    var query = frame.lazy().select(
        (col("size").cat().physical() == lit(Int64(0))).alias("code_zero")
    )
    var plan = plan_category_code_compare(query)
    assert_true(Bool(plan))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    assert_true(not routed[0].item(0, "code_zero").bool())
    assert_true(routed[0].item(1, "code_zero").bool())


# requires: metal
def test_metal_enum_wide_code_ordering_is_tiled() raises:
    from dataframe_metal.category_codes import execute_category_code_compare

    _ = require_metal()
    var names = List[String]()
    for i in range(260):
        names.append(String(i))
    var raw = Series("c", Column[UInt16]([0, 259, 100, 0, 1, 2])).with_dtype(
        DataType.enum(names)
    )
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 3), raw.slice(4, 2)])]
    )
    var expr = col("c").cat().physical()
    var query = frame.lazy().select((expr > lit(Int64(99))).alias("big"))
    query._plan._device_memory_limit = 24
    var result = execute_category_code_compare(query, False)
    for i in range(5):
        assert_true(result[0].item(i, "big").bool() == (i < 2))
    query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_category_code_compare(query, False)
