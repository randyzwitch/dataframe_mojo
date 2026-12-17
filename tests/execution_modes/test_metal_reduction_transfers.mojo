"""Reduction profiles include partial and metadata copies."""

# contract-group: execution.backends
from std.memory import ArcPointer
from std.utils.numerics import inf
from std.testing import assert_equal
from dataframe import Column, DataFrame, DataType, Series
from dataframe.execution_observation import DeviceObservation
from dataframe.expr import ADD
from dataframe_metal.arithmetic_plan import ArithmeticSum
from dataframe_metal.arithmetic_sum import _run as run_arithmetic
from dataframe_metal.multi_plan import ReductionBundle, ReductionField
from dataframe_metal.multi_reduce import _run as run_bundle
from dataframe_metal.composition_reduce import _scan
from dataframe_metal.accelerator.gpu.composed_reduce import META_WORDS
from dataframe_metal.composition_plan import Composition
from tests.support.metal_composed_fields import _field
from dataframe_metal.extrema_plan import ExtremaBundle
from dataframe_metal.extrema_reduce import _run as run_extrema
from dataframe_metal.accelerator.gpu.extrema_reduce import EXTREMA_WORDS
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings


# requires: metal
def test_metal_reduction_transfer_counts() raises:
    var frame = DataFrame([Series("x", Column[Float32]([1, 2, 3]))])
    var pred = FilterSum("x", "result", DataType.FLOAT32)
    var observed = ArcPointer(DeviceObservation())
    var scope = Scope(observation=observed)
    var timings = HandoffTimings()

    var arithmetic = ArithmeticSum(pred.copy(), "x", "x", ADD, 0, 0, 0)
    var sum = run_arithmetic(arithmetic, frame, scope, False, timings)
    assert_equal(sum[1], Float64(12))
    assert_equal(scope.transfers()[0], 12)
    assert_equal(scope.transfers()[1], 16)

    var bundle = ReductionBundle(
        pred.copy(), [ReductionField("x", DataType.FLOAT32, True)], [], True
    )
    var result = run_bundle[True, False, 1, 1](
        bundle, frame, scope, False, timings
    )
    assert_equal(result[1][0], Float64(6))
    # The compact mean copies the four-byte count, three bins and
    # six special-state words. These counters include both submissions.
    assert_equal(scope.transfers()[0], 24)
    assert_equal(scope.transfers()[1], 16 + 4 + 24 + 24)

    var extrema = ExtremaBundle(
        pred^, [ReductionField("x", DataType.FLOAT32, False)], []
    )
    var bounds = run_extrema[1](extrema, frame, scope, False, timings)
    assert_equal(bounds[2][0], 3)
    assert_equal(scope.transfers()[0], 36 + EXTREMA_WORDS * 8)
    assert_equal(scope.transfers()[1], 16 + 4 + 24 + 24 + 24)
    assert_equal(observed[].upload_bytes.load(), Int64(scope.transfers()[0]))
    assert_equal(observed[].download_bytes.load(), Int64(scope.transfers()[1]))
    assert_equal(observed[].completed_launches.load(), Int64(3))
    scope.mark_success()


# requires: metal
def test_metal_reduction_scratch_uses_only_requested_state() raises:
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("i", Column[Int64]([Int64(1) << 40, -7])),
                    Series("i", Column[Int64]([3])),
                ]
            ),
            Series("f", Column[Float32]([1, 2, 3])),
            Series("ignored", Column[Float32]([inf[DType.float32](), 4, 5])),
        ]
    )
    var pred = FilterSum("i", "result", DataType.INT64)
    var timings = HandoffTimings()

    var counts = ReductionBundle(
        pred.copy(), [ReductionField("i", DataType.INT64, False)], [], False
    )
    var count_scope = Scope()
    var counted = run_bundle[False, False, 1, 0](
        counts, frame, count_scope, True, timings
    )
    assert_equal(counted[2], [3])
    assert_equal(count_scope.transfers()[1], 8)
    assert_equal(count_scope.transfers()[2], 2)
    count_scope.mark_success()

    var precise = ReductionBundle(
        pred^,
        [
            ReductionField("f", DataType.FLOAT32, True),
            ReductionField("i", DataType.INT64, True),
            ReductionField("ignored", DataType.FLOAT32, False),
        ],
        [],
        True,
    )
    var precise_scope = Scope()
    var result = run_bundle[True, False, 3, 1](
        precise, frame, precise_scope, True, timings
    )
    assert_equal(result[0][1], (Int128(1) << 40) - 4)
    assert_equal(result[1][0], Float64(6))
    assert_equal(result[2], [3, 3, 3])
    # Each partial has three counts, two integer arrays of three words,
    # and bins and special state for the single summed Float32 field.
    assert_equal(precise_scope.transfers()[1], 2 * (12 + 48 + 24 + 24))
    assert_equal(precise_scope.transfers()[2], 2)
    precise_scope.mark_success()


# requires: metal
def test_metal_composed_transfer_counts() raises:
    var frame = DataFrame([Series("x", Column[Float32]([1, 2, 3]))])
    var bundle = Composition(
        FilterSum("x", "result", DataType.FLOAT32),
        [_field("x", DataType.FLOAT32, 0, True)],
        [],
        ["x"],
        True,
    )
    var timings = HandoffTimings()
    var scope = Scope()
    var result = _scan[True, False, 1, 1, True](
        bundle, frame, scope, False, timings
    )
    assert_equal(result.floating[0], Float64(6))
    assert_equal(scope.transfers()[0], 12 + 8 * META_WORDS)
    # Standard partials, three Int64 bins, six UInt32 special words and one
    # fault word.
    assert_equal(scope.transfers()[1], 28 + 24 + 24 + 4)
    scope.mark_success()
