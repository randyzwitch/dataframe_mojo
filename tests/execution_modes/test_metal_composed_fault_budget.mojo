"""A budget admitting all inputs must still cover added field fault storage."""

# contract-group: execution.backends
from tests.support.metal_outcomes import require_metal
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true, assert_raises
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.composition_reduce import _scan
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from tests.support.metal_composed_fields import _mixed, _frame, _field
from dataframe import Column, DataFrame, DataType, Series
from dataframe_metal.composition_plan import Composition
from dataframe_metal.filter_plan import FilterSum
from dataframe_metal.accelerator.gpu.erased_input import (
    numeric_views,
    NumericView,
)
from dataframe_metal.accelerator.gpu.typed_storage import NativeColumnAny


@no_inline
def measure_input_budget(frame: DataFrame) raises -> Int:
    var scope = Scope()
    var ctx = scope.context()
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var owners = List[NativeColumnAny]()
    var inputs = List[List[NumericView]]()
    for name in ["f", "i", "w", "p"]:
        inputs.append(numeric_views(frame, name, scope, False, empty, owners))
    scope.synchronize()
    var peak = scope.info()[1]
    _ = inputs^
    _ = owners^
    assert_equal(scope.info()[0], 0)
    scope.mark_success()
    return peak


# requires: metal
def test_metal_composed_fault_budget_declines_before_launch() raises:
    _ = require_metal()
    var frame = _frame(0, False)
    var bundle = _mixed()
    bundle.precise_float = False
    bundle.fields[0].needs_mean = False
    var timings = HandoffTimings()
    var native_scope = Scope()
    var native = _scan[False, False, 3, 1, False, 1, mixed=True](
        bundle, frame, native_scope, False, timings
    )
    assert_equal(native.floating[0], Float64(16))
    var input_budget = measure_input_budget(frame)
    assert_true(input_budget > 0)
    assert_equal(native_scope.info()[0], 0)
    native_scope.mark_success()

    var observed = ArcPointer(DeviceObservation())
    var field_scope = Scope(observation=observed)
    var fields = _scan[False, False, 3, 1, False, 1, mixed=True, trees=True](
        bundle, frame, field_scope, False, timings
    )
    assert_equal(fields.floating[0], native.floating[0])
    assert_equal(fields.integers, native.integers)
    assert_equal(fields.counts, native.counts)
    assert_true(field_scope.info()[1] > input_budget)
    assert_equal(field_scope.info()[0], 0)
    assert_equal(observed[].launches.load(), Int64(1))
    assert_equal(observed[].completed_launches.load(), Int64(1))
    field_scope.mark_success()

    var denied = ArcPointer(DeviceObservation())
    # Without tree-specific state, the base scratch still needs a budget.
    var base_limited = Scope(budget=input_budget)
    with assert_raises(contains="memory budget"):
        _ = _scan[False, False, 3, 1, False, 1, mixed=True](
            bundle, frame, base_limited, False, timings
        )
    assert_equal(base_limited.transfers()[2], 0)
    assert_equal(base_limited.info()[0], 0)

    var required = field_scope.info()[1]
    var limited = Scope(budget=required - 1, observation=denied)
    with assert_raises(contains="memory budget"):
        _ = _scan[False, False, 3, 1, False, 1, mixed=True, trees=True](
            bundle, frame, limited, False, timings
        )
    assert_equal(denied[].launches.load(), Int64(0))
    assert_equal(denied[].completed_launches.load(), Int64(0))
    assert_equal(limited.info()[0], 0)

    var exact = Scope(budget=required)
    var repeated = _scan[False, False, 3, 1, False, 1, mixed=True, trees=True](
        bundle, frame, exact, False, timings
    )
    assert_equal(repeated.floating, fields.floating)
    assert_equal(exact.transfers()[2], 1)
    assert_equal(exact.info()[0], 0)
    assert_equal(exact.info()[1], required)
    exact.mark_success()


# requires: metal
def test_metal_specialized_composed_scans_read_descriptor_offsets() raises:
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
    var fast = _scan[True, False, 1, 1, True](
        bundle, frame, scope, False, timings
    )
    assert_equal(fast.floating[0], Float64(6))
    assert_equal(fast.counts[0], 3)
    var mixed = _scan[True, False, 1, 1, False, mixed=True, native_mixed=True](
        bundle, frame, scope, False, timings
    )
    assert_equal(mixed.floating[0], Float64(6))
    assert_equal(mixed.counts[0], 3)
    assert_equal(scope.info()[0], 0)
    scope.mark_success()
