"""Packed floating extrema preserve the earliest zero across partial states."""
# contract-group: kernel.state_merge
from std.memory import Pointer, bitcast
from std.testing import assert_equal, assert_true
from std.utils.numerics import nan
from dataframe import DataType
from dataframe.aggregation.clustered import ClusteredAggrState, update_clustered
from dataframe.aggregation.function import (
    AggregateFunction,
    _K_MAX,
    _K_MIN,
    _ValueArena,
    _update_states,
    combine,
)
from dataframe.aggregation.ungrouped import _simple_update
from dataframe.vector.types import (
    SelectionVector,
    UnifiedVectorFormat,
    ValidityMask,
    physical_of,
)


def _packed_zero_partial[
    D: DType
](
    slots: List[AggregateFunction],
    negative: Bool,
    first: Int,
    sparse: Bool,
    mode: Int,
) raises -> List[UInt64]:
    var zero = Float64(-0.0 if negative else 0.0).cast[D]()
    var values: List[Scalar[D]] = [zero, nan[D]()]
    var selection = List[UInt32](length=11 if sparse else 1, fill=1)
    selection[len(selection) - 1] = 0
    var state = List[UInt64](length=6, fill=0)
    var address = Int(state.unsafe_ptr())
    var format = UnifiedVectorFormat(
        SelectionVector(Int(selection.unsafe_ptr())),
        Int(values.unsafe_ptr()),
        ValidityMask(),
        physical_of[D](),
    )
    if mode == 0:
        var rows: List[Int] = [address]
        var arena = _ValueArena()
        var positions: List[Int] = [0, 10] if sparse else [0]
        for start in positions:
            _update_states(
                slots,
                [format, format],
                start,
                1,
                rows.unsafe_ptr(),
                0,
                first,
                Pointer(to=arena),
                0,
                0,
            )
        _ = (rows^, arena^)
    elif mode == 1:
        var runs = ClusteredAggrState()
        runs.arena = [UInt32(0), 10] if sparse else [UInt32(0)]
        runs.n_runs = 1
        runs.rows = [address]
        runs.starts = [0]
        runs.counts = [len(runs.arena)]
        update_clustered(
            slots,
            [True, True],
            [format, format],
            runs,
            0,
            len(selection),
            first,
            0,
        )
    else:
        # The value vector was compacted by a filter. Its physical value
        # indices and the original logical positions are different.
        var compact: List[UInt32] = [1, 0] if sparse else [0]
        var kept: List[UInt32] = [0, 10] if sparse else [0]
        format.sel = SelectionVector(Int(compact.unsafe_ptr()))
        for slot in slots:
            assert_true(
                _simple_update(
                    slot,
                    format,
                    len(compact),
                    address + 8 * slot.offset,
                    first,
                    Int(kept.unsafe_ptr()),
                )
            )
        _ = (compact^, kept^)
    _ = (values^, selection^)
    return state^


def _check_packed_zero_ties[D: DType]() raises:
    var slots: List[AggregateFunction] = [
        AggregateFunction(_K_MIN, 0, True, DataType.FLOAT64, 0, False),
        AggregateFunction(_K_MAX, 3, True, DataType.FLOAT64, 0, False),
    ]
    assert_equal(slots[0].state_size(), 3)
    assert_equal(slots[1].state_size(), 3)
    var integer = AggregateFunction(_K_MIN, 0, False, DataType.INT64, 0, False)
    assert_equal(integer.state_size(), 2)
    # A has a NaN in row 0 and a zero in row 10. B has the other zero
    # in row 5, so ordering by the first row of a partial cannot settle it.
    for negative in [False, True]:
        var expected = bitcast[DType.uint64](Float64(-0.0 if negative else 0.0))
        for mode in range(3):
            for reverse in [False, True]:
                var a = _packed_zero_partial[D](
                    slots, not negative, 0, True, mode
                )
                var b = _packed_zero_partial[D](slots, negative, 5, False, mode)
                var into = Int(b.unsafe_ptr()) if reverse else Int(
                    a.unsafe_ptr()
                )
                var other = Int(a.unsafe_ptr()) if reverse else Int(
                    b.unsafe_ptr()
                )
                combine(slots, into, other)
                var result = b.copy() if reverse else a.copy()
                for slot in slots:
                    assert_equal(result[slot.offset], expected)
                    assert_equal(result[slot.offset + 1], UInt64(3))
                    assert_equal(result[slot.offset + 2], UInt64(5))
                _ = (a^, b^)


def test_packed_extrema_choose_earliest_zero_across_morsels() raises:
    _check_packed_zero_ties[DType.float32]()
    _check_packed_zero_ties[DType.float64]()
