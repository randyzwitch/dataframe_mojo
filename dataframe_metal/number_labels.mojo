"""Bounded Int32 replace_strict maps with UTF8 labels."""
from std.time import perf_counter_ns
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe.expr import (
    COL,
    LIT_INT,
    LIT_STRING,
    REPLACE_STRICT,
    literal_int128,
    replace_literals,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.storage.string import StringBuilder
from .accelerator.gpu.query_scope import Scope, checked_mul, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .replace_maps import ReplaceMapPlan, _run_window, MAX_MAP_ITEMS
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame

comptime MAX_NUMBER_LABEL_ROWS = 1_000_000
comptime MAX_LABEL_BYTES = 1_048_576
comptime MAX_NUMBER_LABEL_OUTPUT_BYTES = 67_108_864


@fieldwise_init
struct NumberLabelsPlan(Copyable, Movable):
    var source: String
    var output: String
    var old: List[Int32]
    var labels: List[String]
    var single_new: Bool
    var default: String
    var has_default: Bool
    var output_bytes: Int


def plan_number_labels(region: LazyFrame) raises -> Optional[NumberLabelsPlan]:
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
    if len(tree) < 2:
        return None
    ref node = tree[len(tree) - 1]
    if (
        node.op != REPLACE_STRICT
        or node.left != 0
        or tree[0].op != COL
        or node.text.byte_length() > 4096
        or node.text2.byte_length() > 4096
        or (len(node.dtypes) > 1)
        or (
            len(node.dtypes) == 1
            and (
                not node.dtypes[0] or node.dtypes[0].value() != DataType.STRING
            )
        )
    ):
        return None
    var has_default = node.right >= 0
    if (has_default and (len(tree) != 3 or node.right != 1)) or (
        not has_default and (len(tree) != 2 or node.right != -1)
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if (
        tree[0].text not in frame.columns()
        or frame.height() > MAX_NUMBER_LABEL_ROWS
        or frame.height() >= Int(UInt32.max)
    ):
        return None
    var source = frame.column(tree[0].text)
    if source.dtype() != DataType.INT32:
        return None
    for part in source.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    var old_nodes = replace_literals(node.text)
    var new_nodes = replace_literals(node.text2)
    if (
        len(old_nodes) == 0
        or len(old_nodes) > MAX_MAP_ITEMS
        or (len(new_nodes) != len(old_nodes) and len(new_nodes) != 1)
    ):
        return None
    var old = List[Int32](capacity=len(old_nodes))
    for entry in old_nodes:
        if entry.op != LIT_INT:
            return None
        var number = literal_int128(entry)
        if number < Int128(Int32.min) or number > Int128(Int32.max):
            return None
        var value = number.cast[DType.int32]()
        for prior in old:
            if prior == value:
                return None
        old.append(value)
    var labels = List[String](capacity=len(new_nodes) + Int(has_default))
    var label_bytes = 0
    for entry in new_nodes:
        if entry.op != LIT_STRING:
            return None
        var label = entry.text.copy()
        if label_bytes > MAX_LABEL_BYTES - label.byte_length():
            return None
        label_bytes += label.byte_length()
        labels.append(label^)
    var default = String()
    if has_default:
        ref fallback = tree[node.right]
        if fallback.op != LIT_STRING:
            return None
        default = fallback.text.copy()
        if label_bytes > MAX_LABEL_BYTES - default.byte_length():
            return None
        label_bytes += default.byte_length()
        labels.append(default.copy())
    var max_label = 0
    for label in labels:
        max_label = max(max_label, label.byte_length())
    if checked_mul(frame.height(), max_label) > MAX_NUMBER_LABEL_OUTPUT_BYTES:
        return None
    return NumberLabelsPlan(
        tree[0].text.copy(),
        expression._name.copy(),
        old^,
        labels^,
        len(new_nodes) == 1,
        default^,
        has_default,
        frame.height() * max_label,
    )


def number_labels_key(plan: NumberLabelsPlan) -> String:
    return (
        String("replace_strict_int32_utf8:v1:n=")
        + String(len(plan.old))
        + ":single="
        + String(Int(plan.single_new))
        + ":default="
        + String(Int(plan.has_default))
        + ":labels_bytes="
        + String(plan.output_bytes)
    )


def execute_number_labels(
    region: LazyFrame, plan: NumberLabelsPlan, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Int32 string replacement requires Metal")
    else:
        var frame = row_scan_frame(region, 0)
        var source = frame.column(plan.source)
        var rows = len(source)
        if rows == 0:
            return (
                DataFrame([Series(plan.output, StringColumn(List[String]()))]),
                HandoffTimings(),
            )
        var new = List[Int32](capacity=1 if plan.single_new else len(plan.old))
        var new_valid = List[Bool](
            length=1 if plan.single_new else len(plan.old), fill=True
        )
        for i in range(len(new_valid)):
            new.append(Int32(i))
        var old_valid = List[Bool](length=len(plan.old), fill=True)
        var default_code = Int32(0)
        if plan.has_default:
            default_code = Int32(len(plan.labels) - 1)
        var lookup = ReplaceMapPlan(
            plan.source.copy(),
            plan.output.copy(),
            True,
            plan.old.copy(),
            old_valid^,
            new^,
            new_valid^,
            plan.single_new,
            default_code,
            plan.has_default,
        )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var times = HandoffTimings()
        var started = Int(perf_counter_ns())
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        _ = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        var map_bytes = checked_mul(len(lookup.old) + len(lookup.new), 8)
        var originals = List[UInt32](length=len(lookup.old), fill=1)
        var replacements = List[UInt32](length=len(lookup.new), fill=1)
        var info = scope.info()
        var window = 65536
        if info[2] >= 0:
            window = min(
                window, max(1, (info[2] - info[0] - 2 * map_bytes - 1) // 22)
            )
        var code_parts = List[Series]()
        for part in source.chunks():
            for start in range(0, len(part), window):
                var piece = part.slice(start, min(window, len(part) - start))
                code_parts.append(
                    _run_window(
                        scope,
                        lookup,
                        piece,
                        originals,
                        replacements,
                        map_bytes,
                        zero_copy and info[2] < 0,
                        times,
                    )
                )
        var codes = Series._from_chunks(code_parts)
        var builder = StringBuilder(rows, plan.output_bytes)
        for row in range(rows):
            var code = codes.get(row)
            if code.is_null():
                if not plan.has_default:
                    raise Error(
                        "incomplete mapping specified for replace_strict: no value for "
                        + String(source.get(row))
                        + "; pass a default to set unmapped values"
                    )
                raise Error("replace_strict default did not produce a label")
            var index = Int(code.int32())
            if index < 0 or index >= len(plan.labels):
                raise Error("Invalid Metal string replacement label code")
            builder.append(plan.labels[index])
        var result = DataFrame([Series(plan.output, builder^.finish())])
        scope.mark_success()
        return (result^, times^)
