"""Bounded direct row-wise concatenation of two raw UTF8 columns."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe.expr import CAST, COL, FILL_NULL, LIT_STRING, STR_CONCAT
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.concat_utf8 import concat_utf8
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .row_selection_layout import row_scan_frame

comptime MAX_CONCAT_ROWS = 1_000_000
comptime MAX_CONCAT_BYTES = 67_108_864
comptime MAX_CONCAT_SEPARATOR_BYTES = 1_048_576


@fieldwise_init
struct StringConcatPlan(Copyable, Movable):
    var left: String
    var right: String
    var output: String
    var separator: String
    var prefix_bytes: Int
    var suffix_bytes: Int
    var formatted: Bool
    var ignore_nulls: Bool
    var rows: Int
    var output_bytes: Int


def _raw_column(column: Series) raises -> Bool:
    if column.dtype() != DataType.STRING or column.n_chunks() != 1:
        return False
    for part in column.chunks():
        if not part._data.isa[StringColumn]():
            return False
        ref text = part._data[StringColumn]
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bits.repeats()
            or text._bytes.repeats()
        ):
            return False
    return True


def plan_string_concat(region: LazyFrame) raises -> Optional[StringConcatPlan]:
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
    ref expression = nodes[1].exprs[0]
    ref tree = expression._nodes
    if len(tree) < 3:
        return None
    var concat_index = len(tree) - 1
    var ignore_nulls = False
    if tree[concat_index].op == FILL_NULL:
        ref root = tree[concat_index]
        if (
            root.left < 0
            or root.right < 0
            or root.left >= len(tree)
            or root.right >= len(tree)
            or tree[root.left].op != STR_CONCAT
            or tree[root.right].op != LIT_STRING
            or tree[root.right].text.byte_length() != 0
        ):
            return None
        concat_index = root.left
        ignore_nulls = True
    ref concat = tree[concat_index]
    if (
        concat.op != STR_CONCAT
        or concat.left < 0
        or concat.right < 0
        or concat.left >= len(tree)
        or concat.right >= len(tree)
        or (not ignore_nulls and concat.integer != 0)
        or (ignore_nulls and concat.integer != 1)
    ):
        return None
    # format lowers to a left fold of literals and strict string casts.
    var left_index = concat.left
    var right_index = concat.right
    var prefix = String()
    var separator = concat.text.copy()
    var suffix = String()
    var formatted = tree[left_index].op != COL or tree[right_index].op != COL
    if formatted:
        if ignore_nulls or separator.byte_length() or len(tree) > 11:
            return None
        var terms = List[Int]()
        var index = concat_index
        while tree[index].op == STR_CONCAT:
            ref join = tree[index]
            if (
                join.integer != 0
                or join.text.byte_length() != 0
                or join.left < 0
                or join.left >= index
                or join.right < 0
                or join.right >= index
            ):
                return None
            terms.append(join.right)
            index = join.left
        terms.append(index)
        var columns = 0
        for i in range(len(terms)):
            ref term = tree[terms[len(terms) - i - 1]]
            if term.op == LIT_STRING:
                if columns == 0:
                    prefix += term.text
                elif columns == 1:
                    separator += term.text
                else:
                    suffix += term.text
            elif (
                term.op == CAST
                and term.integer == 1
                and term.text == DataType.STRING.name()
                and term.left >= 0
                and term.left < len(tree)
                and tree[term.left].op == COL
            ):
                if columns == 0:
                    left_index = term.left
                else:
                    right_index = term.left
                columns += 1
            else:
                return None
        if columns != 2:
            return None
    var frame = row_scan_frame(region, 0)
    var left_name = tree[left_index].text.copy()
    var right_name = tree[right_index].text.copy()
    if (
        left_name not in frame.columns()
        or right_name not in frame.columns()
        or frame.height() > MAX_CONCAT_ROWS
    ):
        return None
    var left = frame.column(left_name)
    var right = frame.column(right_name)
    var prefix_bytes = prefix.byte_length()
    var suffix_bytes = suffix.byte_length()
    separator = prefix + separator + suffix
    if separator.byte_length() > MAX_CONCAT_SEPARATOR_BYTES:
        return None
    # Placement probes a schema with no rows or byte buffers. Execution
    # checks the actual offsets, encodings and output bound on its next offer.
    if not frame.height():
        if left.dtype() != DataType.STRING or right.dtype() != DataType.STRING:
            return None
        return StringConcatPlan(
            left_name^,
            right_name^,
            expression._name.copy(),
            separator^,
            prefix_bytes,
            suffix_bytes,
            formatted,
            ignore_nulls,
            0,
            0,
        )
    if (
        len(left) != frame.height()
        or len(right) != frame.height()
        or not _raw_column(left)
        or not _raw_column(right)
    ):
        return None
    var delimiter = separator.as_bytes()
    var left_parts = left.chunks()
    var right_parts = right.chunks()
    ref a = left_parts[0]._data[StringColumn]
    ref b = right_parts[0]._data[StringColumn]
    var a_offsets = a.unsafe_offsets().unsafe_offset(a.validity_offset())
    var b_offsets = b.unsafe_offsets().unsafe_offset(b.validity_offset())
    var a_first = Int(a_offsets[])
    var a_last = Int(a_offsets[unsafe_offset=frame.height()])
    var b_first = Int(b_offsets[])
    var b_last = Int(b_offsets[unsafe_offset=frame.height()])
    if (
        a_first < 0
        or a_last < a_first
        or a_last > len(a._bytes)
        or b_first < 0
        or b_last < b_first
        or b_last > len(b._bytes)
        or a_last - a_first > MAX_CONCAT_BYTES
        or b_last - b_first > MAX_CONCAT_BYTES - (a_last - a_first)
    ):
        return None
    var output_bytes = 0
    for row in range(frame.height()):
        var left_valid = a._valid(row)
        var right_valid = b._valid(row)
        var size = 0
        if ignore_nulls:
            if left_valid:
                size += Int(
                    a_offsets[unsafe_offset=row + 1]
                    - a_offsets[unsafe_offset=row]
                )
            if right_valid:
                size += Int(
                    b_offsets[unsafe_offset=row + 1]
                    - b_offsets[unsafe_offset=row]
                )
            if left_valid and right_valid:
                size += len(delimiter)
        elif left_valid and right_valid:
            size = Int(
                a_offsets[unsafe_offset=row + 1] - a_offsets[unsafe_offset=row]
            )
            size += len(delimiter)
            size += Int(
                b_offsets[unsafe_offset=row + 1] - b_offsets[unsafe_offset=row]
            )
        if size < 0 or output_bytes > MAX_CONCAT_BYTES - size:
            return None
        output_bytes += size
    return StringConcatPlan(
        left_name^,
        right_name^,
        expression._name.copy(),
        separator^,
        prefix_bytes,
        suffix_bytes,
        formatted,
        ignore_nulls,
        frame.height(),
        output_bytes,
    )


def string_concat_key(plan: StringConcatPlan) -> String:
    return (
        (
            String("format_pair_utf8:v1:rows=") if plan.formatted else String(
                "string_concat_utf8:v1:rows="
            )
        )
        + String(plan.rows)
        + ":ignore_nulls="
        + String(Int(plan.ignore_nulls))
        + ":separator_bytes="
        + String(plan.separator.byte_length())
        + ":output_bytes="
        + String(plan.output_bytes)
    )


def execute_string_concat(
    region: LazyFrame, plan: StringConcatPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("String concatenation requires Metal")
    else:
        var frame = row_scan_frame(region, 0)
        if not frame.height():
            return (
                DataFrame([Series(plan.output, StringColumn([]))]),
                HandoffTimings(),
            )
        var left_series = frame.column(plan.left)
        var right_series = frame.column(plan.right)
        ref left = left_series._data[StringColumn]
        ref right = right_series._data[StringColumn]
        var left_offset = left.validity_offset()
        var right_offset = right.validity_offset()
        var left_source = left.unsafe_offsets().unsafe_offset(left_offset)
        var right_source = right.unsafe_offsets().unsafe_offset(right_offset)
        var left_first = Int(left_source[])
        var left_last = Int(left_source[unsafe_offset=plan.rows])
        var right_first = Int(right_source[])
        var right_last = Int(right_source[unsafe_offset=plan.rows])
        var left_bytes = left_last - left_first
        var right_bytes = right_last - right_first
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var left_validity = len(left._bits) > 0
        var right_validity = len(right._bits) > 0
        var left_bit_offset = left_offset % 8
        var right_bit_offset = right_offset % 8
        var left_bitmap_bytes = (
            left_bit_offset + plan.rows + 7
        ) // 8 if left_validity else 0
        var right_bitmap_bytes = (
            right_bit_offset + plan.rows + 7
        ) // 8 if right_validity else 0
        var left_starts = List[Int64](capacity=plan.rows + 1)
        var right_starts = List[Int64](capacity=plan.rows + 1)
        var ends = List[Int64](capacity=plan.rows + 1)
        var valid = List[Bool](length=plan.rows, fill=False)
        left_starts.append(0)
        right_starts.append(0)
        ends.append(0)
        var total = 0
        var any_null = False
        for row in range(plan.rows):
            var left_ok = left._valid(row)
            var right_ok = right._valid(row)
            var size = 0
            var is_valid = left_ok and right_ok
            if plan.ignore_nulls:
                is_valid = True
                if left_ok:
                    size += Int(
                        left_source[unsafe_offset=row + 1]
                        - left_source[unsafe_offset=row]
                    )
                if right_ok:
                    size += Int(
                        right_source[unsafe_offset=row + 1]
                        - right_source[unsafe_offset=row]
                    )
                if left_ok and right_ok:
                    size += plan.separator.byte_length()
            elif is_valid:
                size = Int(
                    left_source[unsafe_offset=row + 1]
                    - left_source[unsafe_offset=row]
                )
                size += plan.separator.byte_length()
                size += Int(
                    right_source[unsafe_offset=row + 1]
                    - right_source[unsafe_offset=row]
                )
            if size < 0 or total > plan.output_bytes - size:
                raise Error("Invalid string concatenation output size")
            total += size
            valid[row] = is_valid
            any_null = any_null or not is_valid
            left_starts.append(
                left_source[unsafe_offset=row + 1] - Int64(left_first)
            )
            right_starts.append(
                right_source[unsafe_offset=row + 1] - Int64(right_first)
            )
            ends.append(Int64(total))
        if total != plan.output_bytes:
            raise Error(
                "String concatenation output size changed after planning"
            )
        var separator = plan.separator.as_bytes()
        var separator_size = len(separator)
        var left_offsets_bytes = checked_mul(plan.rows + 1, 8)
        var right_offsets_bytes = left_offsets_bytes
        var output_size = max(1, total)
        var left_input_size = max(1, left_bytes)
        var right_input_size = max(1, right_bytes)
        var left_bits_size = max(1, left_bitmap_bytes)
        var right_bits_size = max(1, right_bitmap_bytes)
        var separator_buffer_size = max(1, separator_size)
        var owned = checked_add(
            checked_mul(left_offsets_bytes, 3),
            checked_add(
                left_input_size,
                checked_add(
                    right_input_size,
                    checked_add(
                        left_bits_size,
                        checked_add(
                            right_bits_size,
                            checked_add(separator_buffer_size, output_size),
                        ),
                    ),
                ),
            ),
        )
        var staging = checked_add(
            checked_add(output_size, checked_mul(left_offsets_bytes, 3)),
            plan.rows + (plan.rows + 7) // 8,
        )
        var reservation = _NativeReservation(
            scope,
            checked_add(owned, staging),
            owned=owned,
            staging=staging,
        )
        var left_starts_buffer = ctx.enqueue_create_buffer[DType.int64](
            plan.rows + 1
        )
        var right_starts_buffer = ctx.enqueue_create_buffer[DType.int64](
            plan.rows + 1
        )
        var output_starts_buffer = ctx.enqueue_create_buffer[DType.int64](
            plan.rows + 1
        )
        var left_data = ctx.enqueue_create_buffer[DType.uint8](left_input_size)
        var right_data = ctx.enqueue_create_buffer[DType.uint8](
            right_input_size
        )
        var left_bits = ctx.enqueue_create_buffer[DType.uint8](left_bits_size)
        var right_bits = ctx.enqueue_create_buffer[DType.uint8](right_bits_size)
        var separator_device = ctx.enqueue_create_buffer[DType.uint8](
            separator_buffer_size
        )
        var output_data = ctx.enqueue_create_buffer[DType.uint8](output_size)
        var host_bytes = List[UInt8](length=total, fill=0)
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_copy(left_starts_buffer, left_starts.unsafe_ptr())
            ctx.enqueue_copy(right_starts_buffer, right_starts.unsafe_ptr())
            ctx.enqueue_copy(output_starts_buffer, ends.unsafe_ptr())
            if left_bytes:
                ctx.enqueue_copy(
                    left_data, left.unsafe_bytes().unsafe_offset(left_first)
                )
            if right_bytes:
                ctx.enqueue_copy(
                    right_data, right.unsafe_bytes().unsafe_offset(right_first)
                )
            if left_bitmap_bytes:
                ctx.enqueue_copy(
                    left_bits,
                    left.unsafe_validity().unsafe_offset(left_offset // 8),
                )
            if right_bitmap_bytes:
                ctx.enqueue_copy(
                    right_bits,
                    right.unsafe_validity().unsafe_offset(right_offset // 8),
                )
            if separator_size:
                ctx.enqueue_copy(separator_device, separator.unsafe_ptr())
            scope.record_upload(
                left_offsets_bytes
                + right_offsets_bytes
                + left_offsets_bytes
                + left_bytes
                + right_bytes
                + left_bitmap_bytes
                + right_bitmap_bytes
                + separator_size
            )
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[concat_utf8](
                left_starts_buffer,
                left_data,
                left_bits,
                right_starts_buffer,
                right_data,
                right_bits,
                separator_device,
                output_starts_buffer,
                UInt32(plan.rows),
                UInt32(left_bit_offset),
                UInt32(right_bit_offset),
                UInt32(left_validity),
                UInt32(right_validity),
                UInt32(separator_size),
                UInt32(plan.prefix_bytes),
                UInt32(plan.suffix_bytes),
                UInt32(plan.ignore_nulls),
                Int64(left_bytes),
                Int64(right_bytes),
                Int64(total),
                output_data,
                grid_dim=(plan.rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            if total:
                scope.enqueue_download(
                    ctx, output_data, host_bytes.unsafe_ptr()
                )
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                left_starts_buffer^,
                right_starts_buffer^,
                output_starts_buffer^,
                left_data^,
                right_data^,
                left_bits^,
                right_bits^,
                separator_device^,
                output_data^,
                host_bytes^,
                left_starts^,
                right_starts^,
                ends^,
                valid^,
                separator^,
                reservation^,
            )
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var bits = List[UInt8]()
        if any_null:
            bits = List[UInt8](length=(plan.rows + 7) // 8, fill=0)
            for row in range(plan.rows):
                if valid[row]:
                    bits[row // 8] |= UInt8(1) << UInt8(row % 8)
        var result = DataFrame(
            [
                Series(
                    plan.output,
                    StringColumn(
                        bytes=host_bytes^,
                        offsets=ends^,
                        bits=bits^,
                        length=plan.rows,
                    ),
                )
            ]
        )
        _ = (
            left_starts_buffer^,
            right_starts_buffer^,
            output_starts_buffer^,
            left_data^,
            right_data^,
            left_bits^,
            right_bits^,
            separator_device^,
            output_data^,
            left_starts^,
            right_starts^,
            valid^,
            separator^,
            reservation^,
        )
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (result^, times^)
