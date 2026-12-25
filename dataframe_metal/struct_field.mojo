"""Intersect struct and child validity for direct Int32 field projections."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.storage.nested import StructColumn
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.expr import COL, STRUCT_FIELD, STRUCT_UNNEST
from dataframe.selector_expansion import expand_all
from .accelerator.gpu.struct_field import _intersect
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .row_selection_layout import row_scan_frame


def supports_field(region: LazyFrame) raises -> Bool:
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
    if len(args) != 2 or args[0].op != COL or args[1].left != 0:
        return False
    if args[1].op != STRUCT_FIELD and args[1].op != STRUCT_UNNEST:
        return False
    var frame = row_scan_frame(region, 0)
    if args[0].text not in frame.columns() or frame.height() >= Int(Int32.max):
        return False
    var source = frame.column(args[0].text)
    if not source.dtype().is_struct():
        return False
    try:
        var fields = expand_all(nodes[1].exprs, frame._columns)
        for expr in fields:
            if not _supported_child(source, expr._nodes[1].text):
                return False
        return len(fields) > 0
    except:
        return False


def _supported_child(source: Series, name: String) raises -> Bool:
    if not len(source):
        var dtype = source.dtype()
        if not dtype.is_struct() or name not in dtype.field_names():
            return False
        return dtype.field_dtype(dtype.field_index(name)) == DataType.INT32
    if not source._data.isa[StructColumn]():
        return False
    ref parent = source._data[StructColumn]
    if name not in parent.field_names() or not parent.null_count():
        return False
    var child = parent.field(name)
    if child.dtype() != DataType.INT32 or not child._data.isa[Column[Int32]]():
        return False
    ref c = child._data[Column[Int32]]
    return not c._data.repeats() and not c._bits.repeats()


def execute_field(region: LazyFrame) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Struct extraction requires Metal")
    else:
        ref expr = region._plan._nodes[1].exprs[0]
        var frame = row_scan_frame(region, 0)
        var fields = expand_all(region._plan._nodes[1].exprs, frame._columns)
        var source = frame.column(expr._nodes[0].text)
        var results = List[Series]()
        if not len(source):
            for field in fields:
                results.append(Series.full_null(field._name, DataType.INT32, 0))
            return (DataFrame(results^), HandoffTimings())
        ref parent = source._data[StructColumn]
        var rows = len(source)
        var count = (rows + 7) // 8
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        for field in fields:
            var child = parent.field(field._nodes[1].text)
            ref column = child._data[Column[Int32]]
            var reservation = _NativeReservation(
                scope, 6 * count, owned=3 * count, staging=3 * count
            )
            var masks = List[UInt8](length=2 * count, fill=0)
            var bits = List[UInt8](length=count, fill=0)
            for i in range(rows):
                var bit = UInt8(1 << (i % 8))
                if parent._valid(i):
                    masks[i // 8] |= bit
                if column.is_valid(i):
                    masks[count + i // 8] |= bit
            var inputs = ctx.enqueue_create_buffer[DType.uint8](2 * count)
            var output = ctx.enqueue_create_buffer[DType.uint8](count)
            try:
                scope.enqueue_upload(ctx, inputs, masks.unsafe_ptr())
                ctx.enqueue_function[_intersect](
                    inputs,
                    UInt32(count),
                    output,
                    grid_dim=(count + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches()
                scope.enqueue_download(ctx, output, bits.unsafe_ptr())
                scope.synchronize()
            except error:
                try:
                    scope.synchronize()
                except:
                    pass
                _ = (reservation^, inputs^, output^, masks^, bits^)
                raise error^
            _ = (reservation^, inputs^, output^, masks^)
            var values = List[Int32](capacity=rows)
            for i in range(rows):
                values.append(
                    column._get(i) if column.is_valid(i) else Int32(0)
                )
            var result = Series(
                field._name, Column[Int32](values=values^, bits=bits^)
            )
            results.append(result^)
        var projected = DataFrame(results^)
        scope.mark_success()
        return (projected^, HandoffTimings())
