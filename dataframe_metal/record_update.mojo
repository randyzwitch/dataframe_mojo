"""Replace a struct field with its checked Int32 sum on Metal."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.nested import StructColumn
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.expr import COL, STRUCT_FIELD, encode_name
from dataframe.expr import STRUCT_PACK, STRUCT_WITH_FIELDS, ADD, LIT_INT, SEP
from .accelerator.gpu.record_update import _increment
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .row_selection_layout import row_scan_frame


def supports_update(region: LazyFrame) raises -> Bool:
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
        len(args) != 6
        or args[2].op != LIT_INT
        or args[2].text != String(DType.int32)
        or args[3].op != ADD
        or args[3].left != 1
        or args[3].right != 2
        or args[4].op != STRUCT_PACK
        or args[4].left != 0
        or args[4].text2 != String("0") + SEP + "3"
        or args[5].op != STRUCT_WITH_FIELDS
        or args[5].left != 4
        or args[5].text != encode_name(args[1].text)
        or args[0].op != COL
        or args[1].op != STRUCT_FIELD
        or args[1].left != 0
    ):
        return False
    var frame = row_scan_frame(region, 0)
    if args[0].text not in frame.columns() or frame.height() > 1048576:
        return False
    var source = frame.column(args[0].text)
    if not len(source):
        var dtype = source.dtype()
        return (
            dtype.is_struct()
            and args[1].text in dtype.field_names()
            and dtype.field_dtype(dtype.field_index(args[1].text))
            == DataType.INT32
        )
    if not source._data.isa[StructColumn]():
        return False
    ref parent = source._data[StructColumn]
    if args[1].text not in parent.field_names():
        return False
    var child = parent.field(args[1].text)
    if child.dtype() != DataType.INT32 or not child._data.isa[Column[Int32]]():
        return False
    ref c = child._data[Column[Int32]]
    if c._data.repeats() or c._bits.repeats():
        return False
    for i in range(len(source)):
        if parent._valid(i) and c.is_valid(i):
            var total = Int64(c._get(i)) + args[2].integer
            if total < Int64(Int32.min) or total > Int64(Int32.max):
                return False
    return True


def execute_update(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Struct extraction requires Metal")
    else:
        ref expr = region._plan._nodes[1].exprs[0]
        var source = row_scan_frame(region, 0).column(expr._nodes[0].text)
        if not len(source):
            return (DataFrame([source.rename(expr._name)]), HandoffTimings())
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        ref parent = source._data[StructColumn]
        var child = parent.field(expr._nodes[1].text)
        ref column = child._data[Column[Int32]]
        var rows = len(source)
        var count = (rows + 7) // 8
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        var reservation = _NativeReservation(
            scope,
            8 * rows + 2 * count,
            owned=4 * rows,
            staging=4 * rows + 2 * count,
        )
        var values = List[Int32](length=rows, fill=0)
        var bits = List[UInt8](length=count, fill=0)
        var validity = List[UInt8](length=count, fill=0)
        for i in range(rows):
            if parent._valid(i):
                var bit = UInt8(1 << (i % 8))
                validity[i // 8] |= bit
                if column.is_valid(i):
                    bits[i // 8] |= bit
                    values[i] = column._get(i)
        var buffer = ctx.enqueue_create_buffer[DType.int32](rows)
        try:
            scope.enqueue_upload(ctx, buffer, values.unsafe_ptr())
            ctx.enqueue_function[_increment](
                buffer,
                UInt32(rows),
                Int32(expr._nodes[2].integer),
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, buffer, values.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (reservation^, buffer^, values^)
            raise error^
        _ = (reservation^, buffer^)
        var replacement = Series(
            child.name(), Column[Int32](values=values^, bits=bits^)
        )
        var fields = List[Series]()
        for i in range(parent.field_count()):
            var current = parent.field(i)
            if current.name() == child.name():
                fields.append(replacement.copy())
            else:
                fields.append(current^)
        var result = Series(expr._name, StructColumn(fields^, validity^))
        scope.mark_success()
        return (DataFrame([result^]), HandoffTimings())
