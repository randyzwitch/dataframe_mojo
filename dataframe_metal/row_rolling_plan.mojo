"""Unweighted fixed-row windows on native numeric columns."""
from dataframe import Column, DataFrame, DataType, LazyFrame, Series, col
from dataframe.planning.model import FILL_NULL_STRATEGY
from dataframe.kernels.bitmap_input import _validity_window
from dataframe.expr import (
    FORWARD_FILL,
    BACKWARD_FILL,
    COL,
    CUM_COUNT,
    CUM_SUM,
    CUM_MIN,
    CUM_MAX,
    ROLLING_SUM,
    ROLLING_MEAN,
    ROLLING_VAR,
    ROLLING_STD,
    rolling_options,
)
from dataframe.lazy import SCAN_FRAME, SELECT, WITH_COLUMNS
from .accelerator.gpu.typed_storage import coalesced_native_chunks

# Keep windows below the CPU tree's second level (16 x 16).
comptime MAX_FLOAT_ROWS = 255
comptime ROW_FLOAT_TYPES: Array[DType, 2] = [DType.float32, DType.float64]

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
    var moment: Bool
    var std: Bool
    var ddof: Int


@fieldwise_init
struct RowRolling(Copyable, Movable):
    var fields: List[String]
    var types: List[DataType]
    var outputs: List[RowWindow]
    var with_columns: Bool
    var fill: Bool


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


def plan_frame_mean(region: LazyFrame) raises -> Optional[String]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != FILL_NULL_STRATEGY
        or root.left != 0
        or root.text != "mean"
        or root.fill_limit() != -1
        or len(root.names) != 1
    ):
        return None
    var frame = row_rolling_frame(region)
    ref name = root.names[0]
    # Every prefix sum is exactly representable as Float64 at this bound.
    if name not in frame.columns() or frame.height() > 4_194_304:
        return None
    var source = frame.column(name)
    if source.dtype() != DataType.INT32 or not _native_input[DType.int32](
        source
    ):
        return None
    return name.copy()


def _plan_directional_fill(
    region: LazyFrame, frame: DataFrame
) raises -> Optional[RowRolling]:
    ref root = region._plan._nodes[1]
    var expressions = root.exprs.copy()
    if root.kind == FILL_NULL_STRATEGY:
        if root.text not in [String("forward"), "backward"]:
            return None
        # Use the same direct expressions for schema-only probes and
        # execution. A zero-row probe cannot tell which fields have nulls.
        var keys = root.names.copy() if root.names else frame.columns()
        for key in keys:
            var source = col(key)
            expressions.append(
                source.forward_fill(root.fill_limit()) if root.text
                == "forward" else source.backward_fill(root.fill_limit())
            )
    var fields = List[String]()
    var types = List[DataType]()
    var outputs = List[RowWindow]()
    var names = List[String]()
    for expression in expressions:
        ref nodes = expression._nodes
        if len(nodes) != 2 or nodes[0].op != COL or expression._name in names:
            return None
        ref name = nodes[0].text
        ref op = nodes[1]
        if (
            name not in frame.columns()
            or op.op not in [FORWARD_FILL, BACKWARD_FILL]
            or op.left != 0
            or op.right >= 0
            or op.extra >= 0
        ):
            return None
        var source = frame.column(name)
        if source.dtype().is_nested():
            return None
        # A repeating bitmap cannot be borrowed as a flat span.
        for chunk in source.chunks():
            if len(chunk) and _validity_window(chunk._data)[0].repeats():
                return None
        names.append(expression._name.copy())
        fields.append(name.copy())
        types.append(source.dtype())
        outputs.append(
            RowWindow(
                name.copy(),
                expression._name.copy(),
                len(fields) - 1,
                Int(op.integer),
                0,
                False,
                False,
                False,
                op.op == BACKWARD_FILL,
                False,
                0,
                False,
                False,
                0,
            )
        )
    if not outputs:
        return None
    return RowRolling(fields^, types^, outputs^, root.kind != SELECT, True)


def plan_row_rolling(region: LazyFrame) raises -> Optional[RowRolling]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.left != 0
        or root.kind not in [SELECT, WITH_COLUMNS, FILL_NULL_STRATEGY]
    ):
        return None
    var frame = row_rolling_frame(region)
    if frame.height() > Int(Int32.max):
        return None
    if root.kind == FILL_NULL_STRATEGY or (
        root.exprs
        and len(root.exprs[0]._nodes) == 2
        and root.exprs[0]._nodes[1].op in [FORWARD_FILL, BACKWARD_FILL]
    ):
        return _plan_directional_fill(region, frame)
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
                    False,
                    False,
                    0,
                )
            )
            continue
        ref node = expr._nodes[1]
        var dtype = frame.column(leaf.text).dtype()
        var cumulative = node.op in [CUM_SUM, CUM_COUNT, CUM_MIN, CUM_MAX]
        if node.left != 0:
            return None
        if dtype in [DataType.FLOAT32, DataType.FLOAT64]:
            if (
                node.op not in [ROLLING_MEAN, ROLLING_SUM]
                or node.integer > MAX_FLOAT_ROWS
            ):
                return None
        elif not dtype.is_integer() or dtype.bit_width() > 64:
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
                node.op
                not in [ROLLING_SUM, ROLLING_MEAN, ROLLING_VAR, ROLLING_STD]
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
        var moment = node.op == ROLLING_VAR or node.op == ROLLING_STD
        if moment and (
            dtype != DataType.INT32
            or node.integer > 128
            or root.kind != SELECT
            or len(root.exprs) != 1
            or node.min_count < 0
            or node.min_count > Int(Int32.max)
        ):
            return None
        if leaf.text not in fields:
            var source = frame.column(leaf.text)
            if moment and source.n_chunks() != 1:
                return None
            comptime for k in range(len(ROW_INTEGER_TYPES)):
                comptime D = ROW_INTEGER_TYPES[k]
                if dtype == DataType.of(D) and not _native_input[D](source):
                    return None
            comptime for k in range(len(ROW_FLOAT_TYPES)):
                comptime D = ROW_FLOAT_TYPES[k]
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
                moment,
                node.op == ROLLING_STD,
                Int(node.min_count),
            )
        )
    if not fields:
        return None
    return RowRolling(
        fields^, types^, outputs^, root.kind == WITH_COLUMNS, False
    )


def row_rolling_key(plan: RowRolling) -> String:
    var key = String("fixed_row_rolling:v1:")
    key += "with" if plan.with_columns else "select"
    for dtype in plan.types:
        key += ":" + dtype.name()
    for o in plan.outputs:
        if o.field < 0:
            key += ":pass"
        elif plan.fill:
            key += (
                ":backward_fill=" if o.reverse else ":forward_fill="
            ) + String(o.size)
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
        elif o.moment:
            key += (
                ":f"
                + String(o.field)
                + ("v" if not o.std else "d")
                + String(o.size)
                + "/"
                + String(o.needed)
                + "/ddof="
                + String(o.ddof)
                + ("c" if o.center else "t")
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
    if plan.fill or region._plan._nodes[0].source_failure:
        return (String(), String())
    var frame = row_rolling_frame(region)
    var key = row_rolling_key(plan)
    var family = key.copy()
    for field in plan.fields:
        var s = frame.column(field)
        # Float windows use staged binary64 arithmetic. Their cost depends
        # on window width and differs from the integer prefix scan.
        if s.dtype().is_float():
            return (String(), String())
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
