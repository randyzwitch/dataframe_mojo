"""Bit counts and literal masks on a native integer column."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.column import _copy_validity
from dataframe.promotion import promoted_operands
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.expr import (
    COL,
    LIT_INT,
    AND,
    OR,
    XOR,
    NOT,
    SHIFT_LEFT,
    SHIFT_RIGHT,
    BITWISE_AND,
    BITWISE_OR,
    BITWISE_XOR,
)
from std.sys import size_of
from .accelerator.gpu.integer_bits import (
    count_bits,
    transform_bits,
    reduce_bits,
    merge_bits,
    COUNTS,
)
from .accelerator.gpu.query_scope import Scope, shared_service, checked_mul
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings, _place
from .row_selection_layout import row_scan_frame

comptime WIDTHS: Array[DType, 8] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
]


@fieldwise_init
struct CountPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var op: Int
    var literal: Int64
    var transform: Bool
    var widen: Bool

    def reduces(self) -> Bool:
        return self.op in [BITWISE_AND, BITWISE_OR, BITWISE_XOR]


@no_inline
def plan_bit_counts(region: LazyFrame) raises -> Optional[CountPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expr = nodes[1].exprs[0]
    ref args = expr._nodes
    if len(args) != 2 and len(args) != 3:
        return None
    ref root = args[len(args) - 1]
    var op = root.op
    var column_index = 0
    var literal = Int64(0)
    if len(args) == 2:
        if root.left != 0 or (
            op not in [NOT, BITWISE_AND, BITWISE_OR, BITWISE_XOR]
            and op not in materialize[COUNTS]()
        ):
            return None
    else:
        if root.left != 0 or root.right != 1:
            return None
        if op == AND or op == OR or op == XOR:
            if args[0].op == LIT_INT:
                column_index = 1
        elif op != SHIFT_LEFT and op != SHIFT_RIGHT:
            return None
        ref number = args[1 - column_index]
        if number.op != LIT_INT or number.text2.byte_length():
            return None
        literal = number.integer
        if op == SHIFT_LEFT or op == SHIFT_RIGHT:
            if len(number.dtypes) or number.text.byte_length() or literal < 0:
                return None
    if args[column_index].op != COL:
        return None
    ref name = args[column_index].text
    var frame = row_scan_frame(region, 0)
    if name not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    var widen = False
    if op in [AND, OR, XOR]:
        ref mask = args[1 - column_index]
        if len(mask.dtypes):
            if not mask.dtypes[0] or mask.dtypes[0].value() != dtype:
                return None
        elif mask.text.byte_length():
            return None
        else:
            # lit(3) is typed Int64 even if its value fits Int8.
            # UInt64 combined with Int64 needs an unsupported Int128.
            var common = promoted_operands(dtype, DataType.INT64, False)
            if common:
                if common.value()[0] != DataType.INT64:
                    return None
                widen = True
    comptime for j in range(len(WIDTHS)):
        comptime D = WIDTHS[j]
        if dtype == DataType.of(D):
            for chunk in source.chunks():
                if not len(chunk):
                    continue
                if not chunk._data.isa[Column[Scalar[D]]]():
                    return None
                ref c = chunk._data[Column[Scalar[D]]]
                if c._data.repeats() or c._bits.repeats():
                    return None
            return CountPlan(
                name.copy(),
                expr._name.copy(),
                dtype,
                op,
                literal,
                op not in materialize[COUNTS](),
                widen,
            )
    return None


def _counts[
    D: DType, transform: Bool, widen: Bool = False
](
    scope: Scope,
    part: Series,
    plan: CountPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    var rows = len(part)
    var started = Int(perf_counter_ns())
    var ctx = scope.context()
    comptime O = DType.int64 if widen else (D if transform else DType.uint32)
    var bytes = checked_mul(rows, size_of[Scalar[O]]())
    var reservation = _NativeReservation(
        scope, 2 * bytes, owned=bytes, staging=bytes
    )
    var input = _place[D](scope, part, zero_copy)
    var output = ctx.enqueue_create_buffer[O](rows)
    var counts = List[Scalar[O]](length=rows, fill=0)
    times.upload_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    try:
        comptime if transform:
            ctx.enqueue_function[transform_bits[D, O]](
                input.values().create_sub_buffer[D](input.value_offset, rows),
                UInt32(rows),
                Int32(plan.op),
                plan.literal,
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            ctx.enqueue_function[count_bits[D]](
                input.values().create_sub_buffer[D](input.value_offset, rows),
                UInt32(rows),
                Int32(plan.op),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches()
        scope.enqueue_download(ctx, output, counts.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (reservation^, input^, output^, counts^)
        raise error^
    _ = (reservation^, input^, output^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    ref c = part._data[Column[Scalar[D]]]
    var bits = _copy_validity(c._bits[], c._offset, rows)
    var result = Series(
        plan.output, Column[Scalar[O]](values=counts^, bits=bits^)
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def _reduce[
    D: DType
](
    scope: Scope,
    source: Series,
    plan: CountPlan,
    zero_copy: Bool,
    mut times: HandoffTimings,
) raises -> Series:
    """Merge bounded device partials, skipping lanes with no valid input."""
    var ctx = scope.context()
    var result = Scalar[D](0)
    var found = False
    for part in source.chunks():
        var rows = len(part)
        if not rows:
            continue
        var started = Int(perf_counter_ns())
        var input = _place[D](scope, part, zero_copy)
        # At most 4096 values and presence bytes, even for a very long column.
        var lanes = min(4096, (rows + 7) // 8)
        var bytes = checked_mul(lanes, size_of[Scalar[D]]() + 1)
        var reservation = _NativeReservation(
            scope, 2 * bytes + 1, owned=bytes + 1, staging=bytes
        )
        var validity = input.validity()
        var bits = validity.take() if validity else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
        var output = ctx.enqueue_create_buffer[D](lanes)
        var states = ctx.enqueue_create_buffer[DType.uint8](lanes)
        var values = List[Scalar[D]](length=lanes, fill=0)
        var occupied = List[UInt8](length=lanes, fill=0)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[reduce_bits[D]](
                input.values().create_sub_buffer[D](input.value_offset, rows),
                bits,
                UInt64(input.validity_bit_offset),
                UInt32(input.has_validity()),
                UInt32(rows),
                Int32(plan.op),
                UInt32(lanes),
                output,
                states,
                grid_dim=(lanes + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, values.unsafe_ptr())
            scope.enqueue_download(ctx, states, occupied.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                reservation^,
                input^,
                bits^,
                output^,
                states^,
                values^,
                occupied^,
            )
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for j in range(lanes):
            if occupied[j]:
                result = merge_bits[D](
                    result, values[j], Int32(plan.op)
                ) if found else values[j]
                found = True
        _ = (reservation^, input^, bits^, output^, states^, values^, occupied^)
        times.finish_ns += Int(perf_counter_ns()) - started
    return Series(plan.output, Column[Scalar[D]]([result], [found]))


def execute_bit_counts(
    region: LazyFrame, plan: CountPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Bit counts require Metal")
    else:
        var source = row_scan_frame(region, 0).column(plan.source)
        if not len(source):
            return (
                DataFrame(
                    [
                        Series.full_null(
                            plan.output,
                            DataType.INT64 if plan.widen else (
                                plan.dtype if plan.transform else DataType.UINT32
                            ),
                            1 if plan.reduces() else 0,
                        )
                    ]
                ),
                HandoffTimings(),
            )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var parts = List[Series]()
        comptime for j in range(len(WIDTHS)):
            comptime D = WIDTHS[j]
            if plan.dtype == DataType.of(D):
                if plan.reduces():
                    var reduced = _reduce[D](
                        scope, source, plan, zero_copy, times
                    )
                    scope.mark_success()
                    return (DataFrame([reduced^]), times^)
                for part in source.chunks():
                    if len(part):
                        if plan.widen:
                            parts.append(
                                _counts[D, True, True](
                                    scope, part, plan, zero_copy, times
                                )
                            )
                        elif plan.transform:
                            parts.append(
                                _counts[D, True](
                                    scope, part, plan, zero_copy, times
                                )
                            )
                        else:
                            parts.append(
                                _counts[D, False](
                                    scope, part, plan, zero_copy, times
                                )
                            )
        var result = DataFrame([Series._from_chunks(parts)])
        scope.mark_success()
        return (result^, times^)
