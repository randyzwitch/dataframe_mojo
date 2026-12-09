"""Native dictionary encoding, equal ranges and duplicate row-pair emission."""
# contract-group: execution.backends

from std.testing import assert_equal
from dataframe_metal.accelerator.gpu.query_scope import Scope
from dataframe_metal.accelerator.gpu.equijoin import (
    encode_join_field,
    locate_join_ranges,
    emit_join_pairs,
)
from dataframe_metal.equijoin import JOIN_PAIRS_PER_THREAD
from dataframe_metal.ticket_sort import sort_tickets


# requires: metal
def test_metal_equijoin_pair_kernels() raises:
    var scope = Scope()
    var ctx = scope.context()
    var b: List[UInt32] = [0, 1, 0, 2, 2, 1, 1]
    var p: List[UInt32] = [0, 1, 2, 1, 0]
    var lookup: List[UInt64] = [10, 20, 10, 20, 30, 10]
    var validity: List[UInt8] = [63, 23]
    var bg = ctx.enqueue_create_buffer[DType.uint32](7)
    var pg = ctx.enqueue_create_buffer[DType.uint32](5)
    var lut = ctx.enqueue_create_buffer[DType.uint64](6)
    var bits = ctx.enqueue_create_buffer[DType.uint8](2)
    var bc = ctx.enqueue_create_buffer[DType.uint64](14)
    var pc = ctx.enqueue_create_buffer[DType.uint64](10)
    var fault = ctx.enqueue_create_buffer[DType.uint32](1)
    ctx.enqueue_copy(bg, b.unsafe_ptr())
    ctx.enqueue_copy(pg, p.unsafe_ptr())
    ctx.enqueue_copy(lut, lookup.unsafe_ptr())
    ctx.enqueue_copy(bits, validity.unsafe_ptr())
    ctx.enqueue_memset(fault, UInt32(0))
    ctx.enqueue_function[encode_join_field](
        bg.create_sub_buffer[DType.uint8](0, 28),
        bits,
        lut,
        UInt64(2),
        UInt32(3),
        UInt32(1),
        UInt32(7),
        UInt32(0),
        UInt32(7),
        UInt32(0),
        bc,
        fault,
        grid_dim=1,
        block_dim=256,
    )
    ctx.enqueue_function[encode_join_field](
        pg.create_sub_buffer[DType.uint8](0, 20),
        bits,
        lut,
        UInt64(2 + 8 * 4),
        UInt32(3),
        UInt32(4),
        UInt32(5),
        UInt32(0),
        UInt32(5),
        UInt32(0),
        pc,
        fault,
        grid_dim=1,
        block_dim=256,
    )
    var first = ctx.enqueue_create_buffer[DType.uint32](7)
    var second = ctx.enqueue_create_buffer[DType.uint32](7)
    var order = sort_tickets(ctx, scope, bc, 7, 2, 7, first, second)
    var starts = ctx.enqueue_create_buffer[DType.uint32](5)
    var counts = ctx.enqueue_create_buffer[DType.uint32](5)
    ctx.enqueue_function[locate_join_ranges](
        pc,
        bc,
        order,
        UInt32(5),
        UInt32(7),
        UInt32(1),
        starts,
        counts,
        grid_dim=1,
        block_dim=256,
    )
    var lengths = List[UInt32](length=5, fill=UInt32.max)
    var status = List[UInt32](length=1, fill=UInt32.max)
    ctx.enqueue_copy(lengths.unsafe_ptr(), counts)
    ctx.enqueue_copy(status.unsafe_ptr(), fault)
    scope.synchronize()
    var expected_lengths: List[UInt32] = [2, 0, 4, 0, 2]
    assert_equal(lengths, expected_lengths)
    assert_equal(status[0], UInt32(0))
    var ends: List[UInt32] = [2, 3, 7, 8, 10]
    ctx.enqueue_copy(counts, ends.unsafe_ptr())
    var a = ctx.enqueue_create_buffer[DType.uint32](10)
    var z = ctx.enqueue_create_buffer[DType.uint32](10)
    ctx.enqueue_function[emit_join_pairs[JOIN_PAIRS_PER_THREAD]](
        starts,
        counts,
        order,
        UInt32(5),
        UInt32(10),
        a,
        z,
        grid_dim=1,
        block_dim=256,
    )
    var actual_a = List[UInt32](length=10, fill=UInt32.max)
    var actual_b = List[UInt32](length=10, fill=UInt32.max)
    ctx.enqueue_copy(actual_a.unsafe_ptr(), a)
    ctx.enqueue_copy(actual_b.unsafe_ptr(), z)
    scope.synchronize()
    var expected_a: List[UInt32] = [0, 0, 1, 2, 2, 2, 2, 3, 4, 4]
    var expected_b: List[UInt32] = [
        1,
        5,
        UInt32.max,
        0,
        2,
        3,
        4,
        UInt32.max,
        1,
        5,
    ]
    assert_equal(actual_a, expected_a)
    assert_equal(actual_b, expected_b)
    scope.mark_success()


# requires: metal
def test_metal_equijoin_emitter_checks_null_ticket_against_raw_match_count() raises:
    from std.testing import assert_raises
    from dataframe_metal.equijoin import _emit

    var scope = Scope()
    var ctx = scope.context()
    var starts = ctx.enqueue_create_buffer[DType.uint32](1)
    var ends = ctx.enqueue_create_buffer[DType.uint32](1)
    var order = ctx.enqueue_create_buffer[DType.uint32](1)
    ctx.enqueue_memset(order, UInt32(0))
    for count in [UInt32(0), UInt32(1)]:
        # Inject an inconsistent range start. The emitter will return a
        # valid build ticket for no matches, or a null ticket for one match.
        ctx.enqueue_memset(starts, UInt32(0) if count == 0 else UInt32.max)
        var lengths: List[UInt32] = [count]
        with assert_raises(contains="Invalid null equijoin ticket"):
            _ = _emit(ctx, scope, starts, ends, order, lengths, 1, True)
        assert_equal(scope.info()[0], 0)
    scope.mark_success()
