"""Encode one or two Int32 fields in fixed 96-byte slots."""
from dataframe.storage.string import StringBuilder, StringColumn
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.nested import StructColumn
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.expr import COL, STRUCT_JSON_ENCODE
from .accelerator.gpu.json_records import _encode
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .row_selection_layout import row_scan_frame


def supports_json(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return False
    ref args = nodes[1].exprs[0]._nodes
    if (
        len(args) != 2
        or args[0].op != COL
        or args[1].op != STRUCT_JSON_ENCODE
        or args[1].left != 0
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if args[0].text not in frame.columns() or frame.height() >= Int(Int32.max):
        return False
    var source = frame.column(args[0].text)
    var dtype = source.dtype()
    if not dtype.is_struct() or len(source) > 1048576:
        return False
    var names = dtype.field_names()
    if len(names) < 1 or len(names) > 2:
        return False
    for j in range(len(names)):
        if (
            names[j].byte_length() > 32
            or dtype.field_dtype(j) != DataType.INT32
        ):
            return False
        for key in names[j].as_bytes():
            if key < 32 or key > 126 or key == 34 or key == 92:
                return False
    if not len(source):
        return True
    if not source._data.isa[StructColumn]():
        return False
    ref parent = source._data[StructColumn]
    for name in names:
        var child = parent.field(name)
        if (
            child.dtype() != DataType.INT32
            or not child._data.isa[Column[Int32]]()
        ):
            return False
        ref c = child._data[Column[Int32]]
        if c._data.repeats() or c._bits.repeats():
            return False
    return True


def execute_json(region: LazyFrame) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Struct extraction requires Metal")
    else:
        if not supports_json(region):
            raise Error("Unsupported Metal struct JSON projection")
        ref expr = region._plan._nodes[1].exprs[0]
        var source = row_scan_frame(region, 0).column(expr._nodes[0].text)
        if not len(source):
            return (
                DataFrame([Series(expr._name, StringColumn(List[String]()))]),
                HandoffTimings(),
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        ref parent = source._data[StructColumn]
        var names = parent.field_names()
        var rows = len(source)
        var count = 66 + rows * 5
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        var size = count * 4 + rows * 96
        var reservation = _NativeReservation(
            scope, 2 * size, owned=size, staging=size
        )
        var data = List[Int32](length=count, fill=0)
        var encoded = List[UInt8](length=rows * 96, fill=0)
        for i in range(rows):
            if parent._valid(i):
                data[66 + i * 5] = 1
        for j in range(len(names)):
            data[j] = Int32(names[j].byte_length())
            for k in range(names[j].byte_length()):
                data[2 + j * 32 + k] = Int32(names[j].as_bytes()[k])
            var child = parent.field(names[j])
            ref column = child._data[Column[Int32]]
            for i in range(rows):
                if column.is_valid(i):
                    data[67 + i * 5 + j * 2] = 1
                    data[68 + i * 5 + j * 2] = column._get(i)
        var inputs = ctx.enqueue_create_buffer[DType.int32](count)
        var output = ctx.enqueue_create_buffer[DType.uint8](rows * 96)
        try:
            scope.enqueue_upload(ctx, inputs, data.unsafe_ptr())
            ctx.enqueue_function[_encode](
                inputs,
                UInt32(rows),
                UInt32(len(names)),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, encoded.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (reservation^, inputs^, output^, data^, encoded^)
            raise error^
        _ = (reservation^, inputs^, output^, data^)
        var builder = StringBuilder(rows)
        for i in range(rows):
            var start = i * 96 + 1
            var end = start + Int(encoded[start - 1])
            if end > start + 95:
                raise Error("Invalid JSON record length")
            builder.append(String(unsafe_from_utf8=Span(encoded)[start:end]))
        var result = Series(expr._name, builder^.finish())
        scope.mark_success()
        return (DataFrame([result^]), HandoffTimings())
