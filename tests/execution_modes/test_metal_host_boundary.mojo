"""Opaque Mojo callbacks and host-only layout changes under forced Metal."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    ListColumn,
    Series,
    col,
)
from tests.support.metal_outcomes import require_metal


def _first(frame: DataFrame) raises -> DataFrame:
    return frame.head(1)


def _shift(value: Int64) -> Int64:
    return value + 17


def _reverse(series: Series) raises -> Series:
    return series.reverse()


def _size(window: Series) raises -> AnyValue:
    return AnyValue(Int64(len(window)))


def _host(query: LazyFrame) raises:
    var expected = query.collect(engine="cpu")
    var profiled = query.profile(accelerator=require_metal())
    assert_true(profiled[0].equals(expected))
    ref report = profiled[1]
    assert_true(report.height() > 0)
    for i in range(report.height()):
        assert_true(report.item(i, "gpu_launches").int64() == 0)
        assert_true(report.item(i, "gpu_completed_launches").int64() == 0)
        if report.item(i, "result_used").bool():
            assert_true(report.item(i, "result_device").string() != "metal")


# requires: metal
def test_metal_opaque_callbacks_run_on_host() raises:
    var frame = DataFrame(
        [
            Series("g", Column[Int64]([2, 1, 2, 1])),
            Series("x", Column[Int64]([1, 2, 3, 4])),
        ]
    )
    var query = frame.lazy()
    var x = col("x")
    _host(query.select(x.map_elements(_shift)))
    _host(query.select(x.map_batches(_reverse, DataType.INT64)))
    _host(query.select(x.rolling_map(_size, 2, min_samples=1)))
    _host(query.map_batches(_first))
    _host(query.map_batches(_first, frame.schema()))
    _host(query.group_by(["g"], maintain_order=True).map_groups(_first))
    _host(
        query.group_by(["g"], maintain_order=True).map_groups(
            _first, frame.schema()
        )
    )


# requires: metal
def test_metal_host_layout_operations() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 2, 3, 4]))])
    var query = frame.lazy()
    _host(query.clear(2))
    _host(query.insert_column(0, Series("id", Column[Int32]([4, 3, 2, 1]))))
    _host(query.select(col("x").implode()))
    var children = Series("item", Column[Int32]([1, 2, 3, 4]))
    var lists = Series("values", ListColumn([0, 2, 4], children^))
    var arrays = DataFrame([lists.cast(DataType.array(DataType.INT32, 2))])
    _host(arrays.lazy().select(col("values").arr().to_list()))
    assert_true(query.describe().equals(frame.describe()))
