"""Time a stable nullable sort from a prepared frame to gathered rows."""
from std.testing import assert_true
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, Series
from dataframe_metal.accelerator.gpu.query_scope import Scope, shared_service
from dataframe_metal.accelerator.gpu.reduction_inputs import HandoffTimings
from dataframe_metal.accelerator.gpu.typed_storage import _NativeReservation
from dataframe_metal.general_sort_plan import plan_general_sort
from dataframe_metal.general_sort_reduce import _SortInputs, _encode_field
from dataframe_metal.row_selection import gather_row_tickets
from dataframe_metal.ticket_sort import sort_tickets, ticket_capacity
from bench_ticket_shuffle import sort_tickets_shuffle


def fixture(n: Int) raises -> DataFrame:
    var key = List[Int64](capacity=n)
    var valid = List[Bool](capacity=n)
    var secondary = List[Int64](capacity=n)
    var payload = List[Int64](capacity=n)
    for i in range(n):
        key.append(Int64(i % 37 - 18 if i % 10 == 1 else 0))
        valid.append(i % 13 != 0)
        secondary.append(Int64((i * 97) % 41))
        payload.append(Int64(i))
    return DataFrame(
        [
            Series("key", Column[Int64](key^, valid^)),
            Series("secondary", Column[Int64](secondary^)),
            Series("row", Column[Int64](payload^)),
        ]
    )


def sort_frame(frame: DataFrame, shuffle: Bool, limit: Int) raises -> DataFrame:
    var query = frame.lazy().sort(
        ["key", "secondary"],
        descending=[False, True],
        nulls_last=[True, False],
        maintain_order=True,
    )
    query._plan._nodes[1].set_sort_limit(limit)
    var matched = plan_general_sort(query)
    var plan = matched.take()
    var scope = Scope(service=shared_service())
    var ctx = scope.context()
    var n = frame.height()
    var count = n * plan.planes
    var capacity = ticket_capacity(n, limit)
    var reservation = _NativeReservation(scope, 1 + 8 * (count + capacity))
    var codes = ctx.enqueue_create_buffer[DType.uint64](count)
    var first = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var second = ctx.enqueue_create_buffer[DType.uint32](capacity)
    var empty = ctx.enqueue_create_buffer[DType.uint8](1)
    var owners = _SortInputs()
    var times = HandoffTimings()
    var tickets = List[UInt32](length=limit, fill=UInt32.max)
    try:
        for field in plan.fields:
            # Both keys are Int64. Force uploads for both networks.
            _encode_field[DType.int64, DType.uint64](
                scope,
                ctx,
                frame.column(field.name),
                field,
                owners,
                codes,
                empty,
                False,
                times,
            )
        var result = first.copy()
        if shuffle:
            result = sort_tickets_shuffle(
                ctx, scope, codes, n, plan.planes, limit, first, second
            )
        else:
            result = sort_tickets[DType.uint64](
                ctx, scope, codes, n, plan.planes, limit, first, second
            )
        ctx.enqueue_copy(
            tickets.unsafe_ptr(),
            result.create_sub_buffer[DType.uint32](0, limit),
        )
        scope.synchronize()
        scope.record_download(4 * limit)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (owners^, codes^, first^, second^, empty^, reservation^, tickets^)
        raise error^
    _ = (owners^, codes^, first^, second^, empty^, reservation^)
    var gathered = gather_row_tickets(frame, tickets, ordered=False)
    scope.mark_success()
    return gathered^


def main() raises:
    var n = 262_147
    var frame = fixture(n)
    # The unique row payload exposes unstable ties even at the prefix cut.
    var expected = (
        frame.lazy()
        .sort(
            ["key", "secondary"],
            descending=[False, True],
            nulls_last=[True, False],
            maintain_order=True,
        )
        .collect(engine="cpu")
    )
    for limit in [n, 10]:
        var oracle = expected.slice(0, limit)
        # One warmup pair followed by six balanced pairs, serially.
        for rep in range(7):
            var shuffle_first = rep % 2 == 0
            var start = Int(perf_counter_ns())
            var a = sort_frame(frame, shuffle_first, limit)
            var first_ns = Int(perf_counter_ns()) - start
            start = Int(perf_counter_ns())
            var b = sort_frame(frame, not shuffle_first, limit)
            var second_ns = Int(perf_counter_ns()) - start
            assert_true(a.equals(b))
            assert_true(a.equals(oracle))
            assert_true(b.equals(oracle))
            if rep:
                print(
                    "rows",
                    n,
                    "limit",
                    limit,
                    "pair",
                    rep,
                    "shared_ns",
                    second_ns if shuffle_first else first_ns,
                    "shuffle_ns",
                    first_ns if shuffle_first else second_ns,
                )
