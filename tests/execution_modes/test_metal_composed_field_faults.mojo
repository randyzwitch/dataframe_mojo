"""Mixed exact moments and isolated field faults over original owners."""

# contract-group: execution.backends
from tests.support.metal_outcomes import require_metal
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import Column, DataFrame, DataType, Series, col, lit
from dataframe.expr import SUM, COUNT
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.composition_plan import Composition
from dataframe_metal.composition_reduce import _scan
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.multi_plan import ReductionOutput
from dataframe_metal.moment_finish import finish_variance
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from tests.support.metal_composed_fields import _field, _column, field


@no_inline
def moments[fieldwise: Bool](layout: Int) raises:
    var f = List[Float32]()
    var i = List[Int32]()
    var w = List[Int64]()
    var masks = List[List[Bool]]()
    var sums = List[Int128](length=3, fill=0)
    var squares = List[Int128](length=3, fill=0)
    var counts = List[Int](length=3, fill=0)
    for k in range(3):
        masks.append(List[Bool](length=9, fill=True))
    for row in range(9):
        var small = Int64(row - 4)
        f.append(Float32(small))
        i.append(Int32(small + 20))
        w.append((Int64(1) << 40) + small)
        for k in range(3):
            var value = Int128(small)
            if k == 1:
                value += 20
            elif k == 2:
                value += Int128(1) << 40
            masks[k][row] = (row + k) % 4 != 1
            if masks[k][row]:
                sums[k] += value
                squares[k] += value * value
                counts[k] += 1
    var frame = DataFrame(
        [
            _column[DType.float32]("f", f, masks[0], layout, 2),
            _column[DType.int32]("i", i, masks[1], layout, 4),
            _column[DType.int64]("w", w, masks[2], layout, 6),
        ]
    )
    var bundle = Composition(
        FilterSum("f", "sum", DataType.FLOAT32),
        [
            _field("f", DataType.FLOAT32, 0, True),
            _field("i", DataType.INT32, 1, False),
            _field("w", DataType.INT64, 2, False),
        ],
        [
            ReductionOutput(0, "f_sum", SUM, 1),
            ReductionOutput(1, "i_sum", SUM, 1),
            ReductionOutput(2, "w_sum", SUM, 1),
        ],
        ["f", "i", "w"],
        True,
    )
    var observed = ArcPointer(DeviceObservation())
    var scope = Scope(observation=observed)
    var timings = HandoffTimings()
    var scan = _scan[
        True, False, 3, 1, False, 1, mixed=True, trees=fieldwise, moments=True
    ](bundle, frame, scope, True, timings, moment_mask=7)
    for k in range(3):
        assert_equal(scan.counts[k], counts[k])
        if k == 0:
            assert_equal(scan.floating[k], Float64(sums[k]))
        else:
            assert_equal(scan.integers[k], sums[k])
        var total = List[Int128]()
        var squared = List[Int128]()
        for b in range(9 if k == 0 else 2):
            total.append(scan.moment_data[k][b])
        for b in range(18 if k == 0 else 4):
            squared.append(scan.moment_data[k][9 + b])
        assert_equal(scan.moment_data[k][27], Int128(0))
        for ddof in range(2):
            var actual = finish_variance(
                total, squared, counts[k], ddof, -149 if k == 0 else 0
            )
            assert_true(Bool(actual))
            # Exact scalar subtraction cancels the 2**40 offset before any
            # Float64 conversion. The remaining numerator fits 53 bits.
            var numerator = Int128(counts[k]) * squares[k] - sums[k] * sums[k]
            assert_true(numerator >= 0 and numerator < (Int128(1) << 53))
            var denominator = counts[k] * (counts[k] - ddof)
            var expected = Float64(numerator) / Float64(denominator)
            assert_equal(
                bitcast[DType.uint64](actual.value()),
                bitcast[DType.uint64](expected),
            )
    var commands = Int64(4 if layout == 1 else 1)
    assert_equal(observed[].launches.load(), commands)
    assert_equal(observed[].completed_launches.load(), commands)
    assert_equal(scope.info()[0], 0)
    scope.mark_success()


@no_inline
def fault(layout: Int, culprit: Int, masked: Bool) raises:
    var a = List[Int32]()
    var b = List[Int32]()
    var c = List[Int64]()
    var av = List[Bool](length=9, fill=True)
    var cv = List[Bool](length=9, fill=True)
    for row in range(9):
        a.append(Int32.min if row == 0 and culprit == 0 else Int32(row + 1))
        b.append(Int32(row + 11))
        c.append(
            Int64.min if row == 0
            and culprit == 2 else (Int64(1) << 40) + Int64(row)
        )
    if masked:
        if culprit == 0:
            av[0] = False
        else:
            cv[0] = False
    var frame = DataFrame(
        [
            _column[DType.int32]("i", a, av, layout, 2),
            _column[DType.int32](
                "j", b, List[Bool](length=9, fill=True), layout, 4
            ),
            _column[DType.int64]("w", c, cv, layout, 6),
        ]
    )
    var names: List[String] = ["i", "j", "w"]
    var bundle = Composition(
        FilterSum("i", "sum", DataType.INT32),
        [
            field(col("i").abs() + lit(Int32(1)), frame, names, False),
            field(col("j").abs() + lit(Int32(1)), frame, names, False),
            field(col("w").abs() + lit(Int64(1)), frame, names, False),
        ],
        [
            ReductionOutput(0, "a", SUM, 1),
            ReductionOutput(1, "b", SUM, 1),
            ReductionOutput(2, "c", SUM, 1),
        ],
        names^,
        False,
    )
    var observed = ArcPointer(DeviceObservation())
    var scope = Scope(observation=observed)
    var timings = HandoffTimings()
    if masked:
        var scan = _scan[
            False, False, 3, 0, False, 2, mixed=True, trees=True, cases=True
        ](bundle, frame, scope, True, timings)
        assert_equal(scan.integers[0], Int128(52 if culprit == 0 else 54))
        assert_equal(scan.integers[1], Int128(144))
        var wide = Int128(1) << 40
        assert_equal(
            scan.integers[2], 8 * wide + 44 if culprit == 2 else 9 * wide + 45
        )
        assert_equal(scan.counts[0], 8 if culprit == 0 else 9)
        assert_equal(scan.counts[1], 9)
        assert_equal(scan.counts[2], 8 if culprit == 2 else 9)
        scope.mark_success()
    else:
        with assert_raises(contains="integer arithmetic expression overflow"):
            _ = _scan[
                False, False, 3, 0, False, 2, mixed=True, trees=True, cases=True
            ](bundle, frame, scope, True, timings)
    var commands = Int64(4 if layout == 1 else 1)
    assert_equal(observed[].launches.load(), commands)
    assert_equal(observed[].completed_launches.load(), commands)
    assert_equal(scope.info()[0], 0)


# requires: metal
def test_metal_composed_moments_and_isolated_field_faults() raises:
    _ = require_metal()
    for layout in range(3):
        moments[False](layout)
        moments[True](layout)
        for culprit in [0, 2]:
            fault(layout, culprit, False)
            fault(layout, culprit, True)
