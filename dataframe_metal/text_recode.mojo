"""Bounded literal UTF8 replace and replace_strict on Metal."""
from std.time import perf_counter_ns
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import (
    COL,
    LIT_INT,
    LIT_NULL,
    LIT_STRING,
    REPLACE,
    REPLACE_STRICT,
    Node,
    replace_literals,
)
from dataframe.storage.string import StringBuilder
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.text_recode import recode_match
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.faults import data_fault
from .row_selection_layout import row_scan_frame
from .text_windows import TextWindow, TEXT_CHAR_LENGTH_WINDOW, text_windows


@fieldwise_init
struct TextRecodePlan(Copyable, Movable):
    var source: String
    var output: String
    var keys: List[String]
    var key_valid: List[Bool]
    var values: List[String]
    var value_valid: List[Bool]
    var null_key: Int
    var strict: Bool
    var has_default: Bool
    var default: String
    var default_valid: Bool
    # For strict integer output the same Metal lookup produces the index
    # into this fixed-width codebook instead of the string list.
    var codes: List[Int64]
    var default_code: Int64


def _code_literal(node: Node) -> Bool:
    return (node.op == LIT_INT or node.op == LIT_NULL) and (
        not node.dtypes
        or (Bool(node.dtypes[0]) and node.dtypes[0].value() == DataType.INT64)
    )


def _string_literal(node: Node) -> Bool:
    return node.op == LIT_STRING or node.op == LIT_NULL


def plan_text_recode(region: LazyFrame) raises -> Optional[TextRecodePlan]:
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
    if len(tree) < 2 or tree[0].op != COL:
        return None
    ref root = tree[len(tree) - 1]
    if (root.op != REPLACE and root.op != REPLACE_STRICT) or root.left != 0:
        return None
    if (root.op == REPLACE and (root.right >= 0 or len(tree) != 2)) or (
        root.op == REPLACE_STRICT
        and (
            (root.right < 0 and len(tree) != 2)
            or (root.right >= 0 and (len(tree) != 3 or root.right != 1))
        )
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref source_name = tree[0].text
    if source_name not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    var source = frame.column(source_name)
    if source.dtype() != DataType.STRING:
        return None
    var old: List[Node]
    var new: List[Node]
    try:
        old = replace_literals(root.text)
        new = replace_literals(root.text2)
    except:
        return None
    if (
        len(old) == 0
        or len(old) > 256
        or (len(new) != len(old) and len(new) != 1)
    ):
        return None
    for item in old:
        if not _string_literal(item):
            return None
    var integer = False
    for item in new:
        integer = integer or item.op == LIT_INT
    if integer and root.op != REPLACE_STRICT:
        return None
    var dtype = DataType.INT64 if integer else DataType.STRING
    if root.dtypes and (not root.dtypes[0] or root.dtypes[0].value() != dtype):
        return None
    for item in new:
        if not (_code_literal(item) if integer else _string_literal(item)):
            return None
    var codes = List[Int64]()
    var default_code = Int64(0)
    var has_default = root.right >= 0
    var default = String()
    var default_valid = False
    if has_default:
        ref default_node = tree[root.right]
        if integer:
            if not _code_literal(default_node):
                return None
            default_valid = default_node.op == LIT_INT
            default_code = default_node.integer
        else:
            if not _string_literal(default_node):
                return None
            default_valid = default_node.op == LIT_STRING
            if default_valid:
                default = default_node.text.copy()
    var keys = List[String](capacity=len(old))
    var key_valid = List[Bool](length=len(old), fill=False)
    var values = List[String](capacity=len(old))
    var value_valid = List[Bool](capacity=len(old))
    var null_key = -1
    var total_bytes = 0
    var max_output = default.byte_length()
    for i in range(len(old)):
        var old_valid = old[i].op == LIT_STRING
        var key = old[i].text.copy() if old_valid else String()
        if old_valid:
            total_bytes = checked_add(total_bytes, key.byte_length())
        elif null_key >= 0:
            return None
        else:
            null_key = i
        for j in range(i):
            if old_valid and key_valid[j] and keys[j] == key:
                return None
        keys.append(key^)
        key_valid[i] = old_valid
        var new_index = min(i, len(new) - 1)
        if integer:
            codes.append(new[new_index].integer)
            value_valid.append(new[new_index].op == LIT_INT)
            continue
        var new_valid = new[new_index].op == LIT_STRING
        var value = new[new_index].text.copy() if new_valid else String()
        if new_valid:
            total_bytes = checked_add(total_bytes, value.byte_length())
            max_output = max(max_output, value.byte_length())
        values.append(value^)
        value_valid.append(new_valid)
    if total_bytes > 65536 or max_output > 4096:
        return None
    if has_default and default_valid:
        total_bytes = checked_add(total_bytes, default.byte_length())
    if total_bytes > 65536:
        return None
    for part in source.chunks():
        if not part._data.isa[StringColumn]():
            return None
        ref text = part._data[StringColumn]
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bytes.repeats()
            or text._bits.repeats()
        ):
            return None
    return TextRecodePlan(
        source_name.copy(),
        expression._name.copy(),
        keys^,
        key_valid^,
        values^,
        value_valid^,
        null_key,
        root.op == REPLACE_STRICT,
        has_default,
        default^,
        default_valid,
        codes^,
        default_code,
    )


def _map_window(
    scope: Scope,
    column: StringColumn,
    plan: TextRecodePlan,
    window: TextWindow,
    max_output: Int,
    mut times: HandoffTimings,
) raises -> Tuple[Series, Int, String]:
    var rows = window.rows
    var offset = column.validity_offset() + window.start
    var offsets = column.unsafe_offsets().unsafe_offset(offset)
    var first = Int(offsets[])
    var last = Int(offsets[unsafe_offset=rows])
    if first < 0 or last < first or last > len(column._bytes):
        raise Error("Invalid string offsets")
    var byte_count = last - first
    var bitmap = (offset % 8 + rows + 7) // 8 if len(column._bits) else 0
    var key_offsets = List[Int64](capacity=len(plan.keys) + 1)
    var key_bytes = List[UInt8]()
    key_offsets.append(0)
    for i in range(len(plan.keys)):
        if plan.key_valid[i]:
            key_bytes.extend(plan.keys[i].as_bytes())
        key_offsets.append(Int64(len(key_bytes)))
    var key_valid = List[UInt8](length=len(plan.keys), fill=0)
    for i in range(len(plan.keys)):
        key_valid[i] = UInt8(plan.key_valid[i])
    var key_offset_bytes = checked_mul(len(plan.keys) + 1, 8)
    var device_bytes = checked_mul(rows + 1, 8)
    device_bytes = checked_add(device_bytes, max(1, byte_count))
    device_bytes = checked_add(device_bytes, max(1, bitmap))
    device_bytes = checked_add(device_bytes, key_offset_bytes)
    device_bytes = checked_add(device_bytes, max(1, len(key_bytes)))
    device_bytes = checked_add(device_bytes, len(key_valid))
    device_bytes = checked_add(device_bytes, checked_mul(rows, 4))
    var output_bound = checked_add(byte_count, checked_mul(rows, max_output))
    var staging = checked_add(checked_mul(rows, 4), output_bound)
    staging = checked_add(
        staging, key_offset_bytes + len(key_bytes) + len(key_valid)
    )
    var reservation = _NativeReservation(
        scope,
        checked_add(device_bytes, staging),
        owned=device_bytes,
        staging=staging,
    )
    var ctx = scope.context()
    var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
    var source = ctx.enqueue_create_buffer[DType.uint8](max(1, byte_count))
    var validity = ctx.enqueue_create_buffer[DType.uint8](max(1, bitmap))
    var device_key_offsets = ctx.enqueue_create_buffer[DType.int64](
        len(key_offsets)
    )
    var device_keys = ctx.enqueue_create_buffer[DType.uint8](
        max(1, len(key_bytes))
    )
    var device_key_valid = ctx.enqueue_create_buffer[DType.uint8](
        len(key_valid)
    )
    var matched = ctx.enqueue_create_buffer[DType.int32](rows)
    var ids = List[Int32](length=rows, fill=-1)
    var started = Int(perf_counter_ns())
    try:
        ctx.enqueue_copy(starts, offsets)
        if byte_count:
            ctx.enqueue_copy(source, column.unsafe_bytes().unsafe_offset(first))
        if bitmap:
            ctx.enqueue_copy(
                validity, column.unsafe_validity().unsafe_offset(offset // 8)
            )
        ctx.enqueue_copy(device_key_offsets, key_offsets.unsafe_ptr())
        if len(key_bytes):
            ctx.enqueue_copy(device_keys, key_bytes.unsafe_ptr())
        ctx.enqueue_copy(device_key_valid, key_valid.unsafe_ptr())
        scope.record_upload(
            (rows + 1) * 8
            + byte_count
            + bitmap
            + key_offset_bytes
            + len(key_bytes)
            + len(key_valid)
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        ctx.enqueue_function[recode_match](
            starts,
            source,
            validity,
            UInt32(offset % 8),
            UInt32(Bool(bitmap)),
            UInt32(rows),
            Int64(byte_count),
            device_key_offsets,
            device_keys,
            device_key_valid,
            UInt32(len(plan.keys)),
            Int32(plan.null_key),
            matched,
            grid_dim=(rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
        scope.enqueue_download(ctx, matched, ids.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            starts^,
            source^,
            validity^,
            device_key_offsets^,
            device_keys^,
            device_key_valid^,
            matched^,
            ids^,
            key_offsets^,
            key_bytes^,
            key_valid^,
            reservation^,
        )
        raise error^
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var misses = 0
    var first_miss = String()
    var answer: Series
    if plan.codes:
        var values = List[Int64](length=rows, fill=0)
        var valid = List[Bool](length=rows, fill=False)
        for row in range(rows):
            var at = Int(ids[row])
            if at >= 0:
                values[row] = plan.codes[at]
                valid[row] = plan.value_valid[at]
            elif plan.has_default:
                values[row] = plan.default_code
                valid[row] = plan.default_valid
            elif at != -2:
                if not misses:
                    first_miss = String(column._get(window.start + row))
                misses += 1
        answer = Series(plan.output, Column[Int64](values^, valid))
    else:
        var builder = StringBuilder(rows, output_bound)
        for row in range(rows):
            var at = Int(ids[row])
            if at >= 0:
                if plan.value_valid[at]:
                    builder.append(plan.values[at])
                else:
                    builder.append_null()
            elif plan.strict and plan.has_default:
                if plan.default_valid:
                    builder.append(plan.default)
                else:
                    builder.append_null()
            elif ids[row] == -2:
                builder.append_null()
            elif plan.strict:
                misses += 1
                if misses == 1:
                    first_miss = String(column._get(window.start + row))
                builder.append(column._get(window.start + row))
            else:
                builder.append(column._get(window.start + row))
        answer = Series(plan.output, builder^.finish())
    times.finish_ns += Int(perf_counter_ns()) - started
    _ = (
        starts^,
        source^,
        validity^,
        device_key_offsets^,
        device_keys^,
        device_key_valid^,
        matched^,
        ids^,
        key_offsets^,
        key_bytes^,
        key_valid^,
        reservation^,
    )
    return (answer^, misses, first_miss^)


def execute_text_recode(
    region: LazyFrame, plan: TextRecodePlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("String mapping requires Metal")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        if not len(source):
            return (
                DataFrame(
                    [
                        Series.full_null(
                            plan.output,
                            DataType.INT64 if plan.codes else DataType.STRING,
                            0,
                        )
                    ]
                ),
                HandoffTimings(),
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var mapping_bytes = checked_mul(len(plan.keys) + 1, 8)
        for i in range(len(plan.keys)):
            if plan.key_valid[i]:
                mapping_bytes = checked_add(
                    mapping_bytes, plan.keys[i].byte_length()
                )
        mapping_bytes = checked_add(mapping_bytes, len(plan.keys))
        var info = scope.info()
        var available = max(0, info[2] - info[0]) if info[2] >= 0 else -1
        if available >= 0:
            available = max(0, available - 2 * mapping_bytes - 1)
        var max_output = 10 if plan.codes else plan.default.byte_length()
        for i in range(len(plan.values)):
            if plan.value_valid[i]:
                max_output = max(max_output, plan.values[i].byte_length())
        var windows = List[List[TextWindow]]()
        for part in source.chunks():
            windows.append(
                text_windows(
                    part._data[StringColumn],
                    available,
                    TEXT_CHAR_LENGTH_WINDOW,
                    max(1, max_output),
                )
            )
        var parts = List[Series]()
        var failures = 0
        var first_failure = String()
        var chunk = 0
        for part in source.chunks():
            ref text = part._data[StringColumn]
            for window in windows[chunk]:
                var mapped, misses, first_miss = _map_window(
                    scope, text, plan, window, max_output, times
                )
                parts.append(mapped^)
                if plan.strict and not plan.has_default and misses > 0:
                    if failures == 0:
                        first_failure = first_miss.copy()
                    failures += misses
            chunk += 1
        if failures > 0:
            raise data_fault(
                "incomplete mapping specified for replace_strict: no value for "
                + first_failure
                + "; pass a default to set unmapped values"
            )
        started = Int(perf_counter_ns())
        var result = Series._from_chunks(parts)
        scope.mark_success()
        times.finish_ns += Int(perf_counter_ns()) - started
        return (DataFrame([result^]), times^)
