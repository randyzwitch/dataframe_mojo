"""Unweighted fixed-row windows on native integer columns."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    CUM_COUNT,
    CUM_SUM,
    CUM_MIN,
    CUM_MAX,
    ROLLING_SUM,
    ROLLING_MEAN,
    rolling_options,
)
from dataframe.lazy import SCAN_FRAME, SELECT, WITH_COLUMNS
from .accelerator.gpu.typed_storage import coalesced_native_chunks

comptime ROW_INTEGER_TYPES: Array[DType, 8] = [
    DType.int8,
    DType.int16,
    DType.int32,
    DType.int64,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
]


@fieldwise_init
struct RowWindow(Copyable, Movable):
    var source: String
    var name: String
    var field: Int  # -1 for direct passthrough
    var size: Int
    var needed: Int
    var center: Bool
    var mean: Bool
    var cumulative: Bool
    var reverse: Bool
    var count: Bool
    var extreme: Int  # 1 minimum, 2 maximum, 0 otherwise


@fieldwise_init
struct RowRolling(Copyable, Movable):
    var fields: List[String]
    var types: List[DataType]
    var outputs: List[RowWindow]
    var with_columns: Bool


def row_rolling_frame(region: LazyFrame) raises -> DataFrame:
    ref scan = region._plan._nodes[0]
    ref frame = region._plan._frames[scan.source_slot()]
    if scan.scan_projection():
        return frame.select(scan.scan_projection())
    return frame.copy()


def _native_input[D: DType](source: Series) raises -> Bool:
    for chunk in source.chunks():
        if len(chunk):
            if not chunk._data.isa[Column[Scalar[D]]]():
                return False
            ref data = chunk._data[Column[Scalar[D]]]
            # Wrapping a repeating value or validity buffer via its pointer
            # would first expand the entire logical owner on the host.
            if data._data.repeats() or data._bits.repeats():
                return False
    return True


def plan_row_rolling(region: LazyFrame) raises -> Optional[RowRolling]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.left != 0
        or root.kind not in [SELECT, WITH_COLUMNS]
    ):
        return None
    var frame = row_rolling_frame(region)
    if frame.height() > Int(Int32.max):
        return None
    var columns = frame.columns()
    var fields = List[String]()
    var types = List[DataType]()
    var outputs = List[RowWindow]()
    var names = List[String]()
    for expr in root.exprs:
        if len(expr._nodes) not in [1, 2] or expr._name in names:
            return None
        ref leaf = expr._nodes[0]
        if leaf.op != COL or leaf.text not in columns:
            return None
        names.append(expr._name.copy())
        if len(expr._nodes) == 1:
            outputs.append(
                RowWindow(
                    leaf.text.copy(),
                    expr._name.copy(),
                    -1,
                    0,
                    0,
                    False,
                    False,
                    False,
                    False,
                    False,
                    0,
                )
            )
            continue
        ref node = expr._nodes[1]
        var dtype = frame.column(leaf.text).dtype()
        var cumulative = node.op in [CUM_SUM, CUM_COUNT, CUM_MIN, CUM_MAX]
        if node.left != 0 or not dtype.is_integer() or dtype.bit_width() > 64:
            return None
        var extreme = (
            1 if node.op == CUM_MIN else 2 if node.op == CUM_MAX else 0
        )
        if extreme and (
            dtype not in [DataType.INT32, DataType.INT64]
            or len(root.exprs) != 1
        ):
            return None
        var center = False
        if cumulative:
            if node.min_count not in [0, 1]:
                return None
        else:
            if (
                node.op not in [ROLLING_SUM, ROLLING_MEAN]
                or node.integer < 1
                or node.integer > Int64(Int32.max)
                or node.floating < -1
                or node.floating > Float64(Int32.max)
                or Float64(Int(node.floating)) != node.floating
            ):
                return None
            var opts = rolling_options(node)
            if opts.weights:
                return None
            center = opts.center
        if leaf.text not in fields:
            var source = frame.column(leaf.text)
            comptime for k in range(len(ROW_INTEGER_TYPES)):
                comptime D = ROW_INTEGER_TYPES[k]
                if dtype == DataType.of(D) and not _native_input[D](source):
                    return None
            fields.append(leaf.text.copy())
            types.append(dtype)
        var size = Int(node.integer)
        outputs.append(
            RowWindow(
                leaf.text.copy(),
                expr._name.copy(),
                fields.index(leaf.text),
                size,
                size if node.floating < 0 else Int(node.floating),
                center,
                node.op == ROLLING_MEAN,
                cumulative,
                cumulative and node.min_count == 1,
                node.op == CUM_COUNT,
                extreme,
            )
        )
    if not fields:
        return None
    return RowRolling(fields^, types^, outputs^, root.kind == WITH_COLUMNS)


def row_rolling_key(plan: RowRolling) -> String:
    var key = String("fixed_row_rolling:v1:")
    key += "with" if plan.with_columns else "select"
    for dtype in plan.types:
        key += ":" + dtype.name()
    for o in plan.outputs:
        if o.field < 0:
            key += ":pass"
        elif o.cumulative:
            key += (
                ":f"
                + String(o.field)
                + (
                    ":min" if o.extreme
                    == 1 else ":max" if o.extreme
                    == 2 else (":count" if o.count else ":sum")
                )
                + (":reverse" if o.reverse else ":forward")
            )
        else:
            key += (
                ":f"
                + String(o.field)
                + ("m" if o.mean else "s")
                + String(o.size)
                + "/"
                + String(o.needed)
                + ("c" if o.center else "t")
            )
    return key


def row_rolling_layout_keys(
    region: LazyFrame, plan: RowRolling
) raises -> Tuple[String, String]:
    if region._plan._nodes[0].source_failure:
        return (String(), String())
    var frame = row_rolling_frame(region)
    var key = row_rolling_key(plan)
    var family = key.copy()
    for field in plan.fields:
        var s = frame.column(field)
        comptime for i in range(len(ROW_INTEGER_TYPES)):
            comptime D = ROW_INTEGER_TYPES[i]
            if s.dtype() == DataType.of(D):
                if not _native_input[D](s):
                    return (String(), String())
                var spans = coalesced_native_chunks[D](s)
                key += (
                    ":chunks="
                    + String(s.n_chunks())
                    + ":spans="
                    + String(len(spans))
                )
                var kinds = 0
                for chunk in spans:
                    var data = chunk.numeric[D]()
                    var bitmap = Int(len(data._bits[]) != 0)
                    kinds |= 1 << bitmap
                    key += (
                        "/"
                        + String((len(chunk) * 16 + len(s) // 2) // len(s))
                        + "."
                        + String(bitmap)
                        + "."
                        + String(data._offset % 8)
                    )
                family += (
                    ":chunks="
                    + String(s.n_chunks())
                    + ":spans="
                    + String(len(spans))
                    + ":bitmap="
                    + String(kinds)
                )
    # Passthrough keeps immutable Series handles. Output placement (replace
    # versus append), dtype and chunk topology describe the host assembly.
    var cols = frame.columns()
    var payload = String()
    if plan.with_columns:
        for name in cols:
            var s = frame.column(name)
            payload += ":" + s.dtype().name() + "/" + String(s.n_chunks())
    for o in plan.outputs:
        if o.field < 0:
            var s = frame.column(o.source)
            payload += ":p=" + s.dtype().name() + "/" + String(s.n_chunks())
        if plan.with_columns:
            payload += (
                ":replace" + String(cols.index(o.name)) if o.name
                in cols else ":append"
            )
    return (key + payload, family + payload)
