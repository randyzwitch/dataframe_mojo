"""Every supported physical Float32/Int32/Int64 prefix, with scalar oracles."""

# contract-group: execution.backends
from tests.support.metal_outcomes import require_metal
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Series
from dataframe.expr import COL, SUM, MIN, MAX, COUNT
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.composition_plan import Composition, ValueField
from dataframe_metal.composition_reduce import _scan
from dataframe_metal.accelerator.gpu.composed_reduce import META_WORDS
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.multi_plan import ReductionOutput
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from tests.support.metal_composed_fields import _field, _column, _finish


def _integer_value(row: Int, field: Int, wide: Bool) -> Int64:
    var magnitude = Int64(3 * field + row + 1)
    if wide:
        magnitude += Int64(1) << 40
    return magnitude if row % 2 == 0 else -magnitude


@no_inline
def check_prefix[
    arity: Int, floats: Int, narrow: Int, precise: Bool, fieldwise: Bool
]() raises:
    comptime assert floats + narrow <= arity
    for layout in range(3):
        var columns = List[Series]()
        var fields = List[ValueField]()
        var outputs = List[ReductionOutput]()
        var names = List[String]()
        var expected = List[Series]()
        var expected_sums = List[Int128]()
        var expected_counts = List[Int]()
        comptime for field in range(arity):
            var name = "v" + String(field)
            names.append(name.copy())
            var valid = List[Bool](length=9, fill=True)
            var total = Int128(0)
            var least = Int64.max
            var greatest = Int64.min
            var count = 0
            for row in range(9):
                valid[row] = row != 4 and (row + field) % 4 != 1
                if valid[row]:
                    var value = _integer_value(
                        row, field, field >= floats + narrow
                    )
                    total += Int128(value)
                    least = min(least, value)
                    greatest = max(greatest, value)
                    count += 1
            expected_sums.append(total)
            expected_counts.append(count)
            comptime if field < floats:
                var values = List[Float32]()
                for row in range(9):
                    values.append(Float32(_integer_value(row, field, False)))
                columns.append(
                    _column[DType.float32](
                        name, values, valid, layout, field + 2
                    )
                )
                fields.append(_field(name, DataType.FLOAT32, field, False))
                expected.append(
                    Series(name + "_sum", Column[Float32]([Float32(total)]))
                )
                expected.append(
                    Series(name + "_min", Column[Float32]([Float32(least)]))
                )
                expected.append(
                    Series(name + "_max", Column[Float32]([Float32(greatest)]))
                )
            elif field < floats + narrow:
                var values = List[Int32]()
                for row in range(9):
                    values.append(Int32(_integer_value(row, field, False)))
                columns.append(
                    _column[DType.int32](name, values, valid, layout, field + 2)
                )
                fields.append(_field(name, DataType.INT32, field, False))
                expected.append(
                    Series(name + "_sum", Column[Int32]([Int32(total)]))
                )
                expected.append(
                    Series(name + "_min", Column[Int32]([Int32(least)]))
                )
                expected.append(
                    Series(name + "_max", Column[Int32]([Int32(greatest)]))
                )
            else:
                var values = List[Int64]()
                for row in range(9):
                    values.append(_integer_value(row, field, True))
                columns.append(
                    _column[DType.int64](name, values, valid, layout, field + 2)
                )
                fields.append(_field(name, DataType.INT64, field, False))
                expected.append(
                    Series(name + "_sum", Column[Int64]([Int64(total)]))
                )
                expected.append(Series(name + "_min", Column[Int64]([least])))
                expected.append(
                    Series(name + "_max", Column[Int64]([greatest]))
                )
            expected.append(
                Series(name + "_count", Column[Int64]([Int64(count)]))
            )
            outputs.append(ReductionOutput(field, name + "_sum", SUM, 1))
            outputs.append(ReductionOutput(field, name + "_min", MIN, 0))
            outputs.append(ReductionOutput(field, name + "_max", MAX, 0))
            outputs.append(ReductionOutput(field, name + "_count", COUNT, 0))
        var frame = DataFrame(columns^)
        var bundle = Composition(
            FilterSum("v0", "sum", frame.column("v0").dtype()),
            fields^,
            outputs^,
            names^,
            precise,
        )
        var observed = ArcPointer(DeviceObservation())
        var scope = Scope(observation=observed)
        var timings = HandoffTimings()
        var result = _scan[
            precise,
            False,
            arity,
            floats,
            False,
            narrow,
            mixed=True,
            trees=fieldwise,
        ](bundle, frame, scope, True, timings)
        for field in range(arity):
            assert_equal(result.counts[field], expected_counts[field])
            if field < floats:
                assert_equal(
                    result.floating[field], Float64(expected_sums[field])
                )
            else:
                assert_equal(result.integers[field], expected_sums[field])
        var answer = _finish(bundle, result)
        var oracle = DataFrame(expected^)
        assert_equal(answer.dtypes(), oracle.dtypes())
        assert_equal(answer.columns(), oracle.columns())
        assert_true(answer.equals(oracle))
        var launches = arity + 1 if layout == 1 else 1
        assert_equal(observed[].launches.load(), Int64(launches))
        assert_equal(observed[].completed_launches.load(), Int64(launches))
        # Mapped values and validity are zero-copy. The scan still uploads
        # one descriptor per intersection, plus a header for a shared batch.
        var segments = 1 if layout == 0 else arity + 1
        var batch_words = 2 if layout == 2 else 0
        assert_equal(
            scope.transfers()[0], 8 * (segments * META_WORDS + batch_words)
        )
        assert_equal(scope.info()[0], 0)
        scope.mark_success()


def run_arity[arity: Int]() raises:
    var cases = 0
    comptime for floats in range(arity + 1):
        comptime for narrow in range(arity - floats + 1):
            check_prefix[arity, floats, narrow, False, False]()
            check_prefix[arity, floats, narrow, False, True]()
            cases += 6
            comptime if floats > 0:
                check_prefix[arity, floats, narrow, True, False]()
                check_prefix[arity, floats, narrow, True, True]()
                cases += 6
    assert_equal(cases, [0, 24, 54, 96, 150][arity])


# requires: metal
def test_metal_composed_prefixes_arity_1() raises:
    _ = require_metal()
    run_arity[1]()


# requires: metal
def test_metal_composed_prefixes_arity_2() raises:
    _ = require_metal()
    run_arity[2]()


# requires: metal
def test_metal_composed_prefixes_arity_3() raises:
    _ = require_metal()
    run_arity[3]()


# requires: metal
def test_metal_composed_prefixes_arity_4() raises:
    _ = require_metal()
    run_arity[4]()
