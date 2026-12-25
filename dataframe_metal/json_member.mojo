"""Bounded flat JSONPath selection on validated, unescaped records."""
from dataframe import DataFrame, Series, StringColumn, DataType, LazyFrame
from dataframe.expr import COL, STR_JSON_PATH
from dataframe.lazy import SELECT, SCAN_FRAME
from dataframe.json.reader import JsonReader, json_bytes
from dataframe.text.bytes import _Bytes
from dataframe.storage.string import StringBuilder
from .row_selection_layout import row_scan_frame
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.json_member import locate_member
from std.time import perf_counter_ns


@fieldwise_init
struct JsonMember(Copyable, Movable):
    var output: String
    var data: List[UInt8]
    var starts: List[Int32]


def _identifier(s: Span[UInt8, _]) -> Bool:
    if not len(s) or len(s) > 64:
        return False
    for i in range(len(s)):
        var c = s[i]
        if not (
            65 <= c <= 90
            or 97 <= c <= 122
            or c == 95
            or (i > 0 and 48 <= c <= 57)
        ):
            return False
    return True


def plan_json_member(region: LazyFrame) raises -> Optional[JsonMember]:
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
    ref tree = expr._nodes
    if (
        len(tree) != 2
        or tree[0].op != COL
        or tree[1].op != STR_JSON_PATH
        or tree[1].left != 0
    ):
        return None
    var path = tree[1].text.as_bytes()
    if (
        len(path) < 3
        or path[0] != 36
        or path[1] != 46
        or not _identifier(path[2:])
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() > 131072 or tree[0].text not in frame.columns():
        return None
    var source = frame.column(tree[0].text)
    if source.dtype() != DataType.STRING:
        return None
    # The device can scan quote boundaries directly only when every key is
    # unique and no string uses escapes. Let the CPU handle other JSON.
    var data = List[UInt8]()
    for i in range(2, len(path)):
        data.append(path[i])
    var starts = List[Int32]()
    starts.append(Int32(len(data)))
    var empty = String("")
    var reader = JsonReader(json_bytes(empty))
    for chunk in source.chunks():
        ref column = chunk._data[StringColumn]
        var rows = _Bytes(column)
        for i in range(len(column)):
            if column._valid(i):
                var s = rows.get(i)
                if len(s) > 4096 or len(data) + len(s) > 16777216:
                    return None
                for j in range(len(s)):
                    if s[j] == 92:
                        return None
                try:
                    reader.parse(s, max_depth=3, unique_keys=True)
                except:
                    return None
                if reader.nodes[0].kind != 123:
                    return None
                for j in range(1, len(reader.nodes)):
                    ref node = reader.nodes[j]
                    if node.key_start < 0 or not _identifier(
                        s[node.key_start + 1 : node.key_end - 1]
                    ):
                        return None
                    if node.kind != 34:
                        var first = node.start
                        if s[first] == 45:
                            first += 1
                        if (
                            first >= node.end
                            or node.end - first > 15
                            or (first != node.start and s[first] == 48)
                        ):
                            return None
                        for k in range(first, node.end):
                            if s[k] < 48 or s[k] > 57:
                                return None
                for j in range(len(s)):
                    data.append(s[j])
            starts.append(Int32(len(data)))
        _ = rows^
    return JsonMember(expr._name.copy(), data^, starts^)


def json_member_key(plan: JsonMember) -> String:
    return (
        String("json_member:v1:rows=")
        + String(len(plan.starts) - 1)
        + ":bytes="
        + String(len(plan.data))
    )


def execute_json_member(
    region: LazyFrame, plan: JsonMember
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("JSON member requires Metal")
    else:
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var times = HandoffTimings()
        var n = len(plan.starts) - 1
        if not n:
            return (
                DataFrame([Series(plan.output, StringColumn([]))]),
                HandoffTimings(),
            )
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        var started = Int(perf_counter_ns())
        var owned = len(plan.data) + 4 * (3 * n + 1)
        var reservation = _NativeReservation(
            scope, owned + 8 * n, owned=owned, staging=8 * n
        )
        var data = ctx.enqueue_create_buffer[DType.uint8](len(plan.data))
        var starts = ctx.enqueue_create_buffer[DType.int32](n + 1)
        var spans = ctx.enqueue_create_buffer[DType.int32](2 * n)
        var host = List[Int32](length=2 * n, fill=-1)
        try:
            ctx.enqueue_copy(data, plan.data.unsafe_ptr())
            ctx.enqueue_copy(starts, plan.starts.unsafe_ptr())
            scope.record_upload(len(plan.data) + 4 * (n + 1))
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[locate_member](
                data,
                starts,
                UInt32(n),
                spans,
                grid_dim=(n + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            scope.enqueue_download(ctx, spans, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (data^, starts^, spans^, host^, reservation^)
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var builder = StringBuilder(n, len(plan.data))
        for row in range(n):
            var start = Int(host[2 * row])
            var end = Int(host[2 * row + 1])
            if start < 0:
                builder.append_null()
                continue
            if (
                start < Int(plan.starts[row])
                or end < start
                or end > Int(plan.starts[row + 1])
            ):
                raise Error("Invalid JSON member span")
            for j in range(start, end):
                builder._bytes.append(plan.data[j])
            builder._offsets.append(Int64(len(builder._bytes)))
            builder._push_bit(True)
        _ = (data^, starts^, spans^, host^, reservation^)
        times.finish_ns += Int(perf_counter_ns()) - started
        scope.mark_success()
        return (DataFrame([Series(plan.output, builder^.finish())]), times^)
