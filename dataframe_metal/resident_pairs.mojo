"""Exact paired statistics over owned resident Int32 columns."""
from std.math import nan, sqrt
from max.gpu.host import DeviceBuffer
from dataframe import DataFrame, Expr, Column, DataType, Series, LazyFrame
from dataframe.expr import CORR, COV, COL
from .accelerator.gpu.erased_input import NumericView, resident_view
from .accelerator.gpu.filter_sum import BLOCK_SIZE
from .accelerator.gpu.paired import PAIR_WORDS, pair_partials
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import _partials
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
)
from .row_filter_plan import plan_row_filter
from .row_filter_reduce import enqueue_filter_mask, FilterMask


# One device partial, its host copy and two placeholders.
comptime PAIR_MIN_BYTES = 5 + 16 * PAIR_WORDS


def _partials_on_device(
    scope: Scope,
    columns: Dict[String, NativeColumnAny],
    region: LazyFrame,
    x: NativeColumn[DType.int32],
    y: NativeColumn[DType.int32],
    selection: Optional[DeviceBuffer[DType.uint32]],
    packed: Bool,
) raises -> List[Int64]:
    comptime if not METAL_TARGET:
        raise Error("Resident paired statistics require Metal")
    else:
        var rows = x.length
        var filtered = len(region._plan._nodes) > 1
        var filter_plan = plan_row_filter(region)
        var length = (rows + 31) // 32 if packed else rows
        if (packed and not selection) or (
            selection and (filtered or len(selection.value()) != length)
        ):
            raise Error("Invalid resident pair selection")
        if filtered and not filter_plan:
            raise Error("Unsupported resident pair filter")
        if not rows:
            return List[Int64]()
        var groups = _partials(rows)
        var live, _, budget = scope.info()
        if budget >= 0:
            # The kernel strides by the actual grid size. Retain at least
            # one group so the reservation reports an insufficient budget.
            groups = min(
                groups, max(1, (budget - live - 5) // (16 * PAIR_WORDS))
            )
        var words = groups * PAIR_WORDS
        var bytes = words * 8
        var scratch = _NativeReservation(
            scope, 2 * bytes + 5, owned=bytes + 5, staging=bytes
        )
        var ctx = scope.context()
        var dummy = ctx.enqueue_create_buffer[DType.uint8](1)
        var flags = ctx.enqueue_create_buffer[DType.uint32](1)
        var device = ctx.enqueue_create_buffer[DType.int64](words)
        var host = List[Int64](unsafe_uninit_length=words)
        var xb = x.validity()
        var yb = y.validity()
        var inputs = List[NumericView]()
        var mask = Optional[FilterMask]()
        try:
            if filtered:
                ref plan = filter_plan.value()
                for name in plan.inputs:
                    inputs.append(resident_view(columns[name], dummy))
                mask = enqueue_filter_mask(
                    ctx, scope, plan, [inputs.copy()], dummy, rows
                )
            ctx.enqueue_function[pair_partials](
                x.values().create_sub_buffer[DType.int32](x.value_offset, rows),
                y.values().create_sub_buffer[DType.int32](y.value_offset, rows),
                xb.value() if xb else dummy,
                yb.value() if yb else dummy,
                selection.value() if selection else (
                    mask.value().flags if mask else flags
                ),
                device,
                UInt32(rows),
                UInt32(groups * BLOCK_SIZE),
                UInt32(Bool(xb))
                | (UInt32(Bool(yb)) << 1)
                | (UInt32(filtered or Bool(selection)) << 2)
                | (UInt32(packed) << 3),
                UInt32(x.validity_bit_offset),
                UInt32(y.validity_bit_offset),
                grid_dim=groups,
                block_dim=BLOCK_SIZE,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, device, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (dummy^, flags^, device^, inputs^, mask^, host^, scratch^)
            raise error^
        _ = (dummy^, flags^, device^, inputs^, mask^, scratch^)
        return host^


def paired_columns(exprs: List[Expr]) -> List[String]:
    """A nonempty list identifies the shared ordered pair, including self-pairs."""
    if not exprs:
        return List[String]()
    var names = List[String]()
    for expr in exprs:
        if len(expr._nodes) != 3:
            return List[String]()
        ref root = expr._nodes[2]
        if (
            expr._nodes[0].op != COL
            or expr._nodes[1].op != COL
            or root.left != 0
            or root.right != 1
            or not (
                (root.op == CORR and root.text == "pearson")
                or (root.op == COV and root.integer >= 0)
            )
            or expr._name in names
        ):
            return List[String]()
        names.append(expr._name.copy())
        for i in range(2):
            if expr._nodes[i].text != exprs[0]._nodes[i].text:
                return List[String]()
    return [exprs[0]._nodes[0].text.copy(), exprs[0]._nodes[1].text.copy()]


def group_pairs(
    expressions: List[Expr],
) raises -> Tuple[List[List[Expr]], List[Expr]]:
    """Group matching ordered pairs while preserving all other outputs."""
    var groups = List[List[Expr]]()
    var ordinary = List[Expr]()
    var names = Dict[String, Bool]()
    for expression in expressions:
        if not expression._nodes:
            raise Error("Empty resident expression")
        if expression._name in names:
            raise Error("Duplicate resident output name")
        names[expression._name] = True
        ref nodes = expression._nodes
        if nodes[len(nodes) - 1].op not in [CORR, COV]:
            ordinary.append(expression.copy())
            continue
        if len(nodes) != 3 or nodes[0].op != COL or nodes[1].op != COL:
            raise Error("Expected paired reductions on two columns")
        var group = 0
        while group < len(groups):
            ref pair = groups[group][0]._nodes
            if pair[0].text == nodes[0].text and pair[1].text == nodes[1].text:
                break
            group += 1
        if group == len(groups):
            groups.append(List[Expr]())
        groups[group].append(expression.copy())
    return (groups^, ordinary^)


def checked_pair(
    columns: Dict[String, NativeColumnAny], exprs: List[Expr]
) raises -> List[String]:
    var pair = paired_columns(exprs)
    if not pair:
        raise Error(
            "Expected named Pearson or covariance reductions on one pair"
        )
    for name in pair:
        if name not in columns or columns[name].logical != DataType.INT32:
            raise Error("Expected one pair of resident Int32 columns")
    return pair^


def resident_pairs(
    scope: Scope,
    columns: Dict[String, NativeColumnAny],
    region: LazyFrame,
    exprs: List[Expr],
    selection: Optional[DeviceBuffer[DType.uint32]] = None,
    *,
    packed: Bool = False,
) raises -> DataFrame:
    var pair = checked_pair(columns, exprs)
    var totals = List[Int128](length=PAIR_WORDS, fill=0)
    accumulate_pair(
        scope, columns, region, pair, selection, totals, packed=packed
    )
    return finish_pair(totals, exprs)


def accumulate_pair(
    scope: Scope,
    columns: Dict[String, NativeColumnAny],
    region: LazyFrame,
    pair: List[String],
    selection: Optional[DeviceBuffer[DType.uint32]],
    mut totals: List[Int128],
    *,
    start: Int = 0,
    length: Int = -1,
    packed: Bool = False,
) raises:
    """Accumulate uncentered sums so a window boundary cannot affect results."""
    var rows = columns[pair[0]].length if length < 0 else length
    var parts = _partials_on_device(
        scope,
        columns,
        region,
        columns[pair[0]]._storage[NativeColumn[DType.int32]].view(start, rows),
        columns[pair[1]]._storage[NativeColumn[DType.int32]].view(start, rows),
        selection,
        packed,
    )
    for at in range(0, len(parts), PAIR_WORDS):
        for i in range(PAIR_WORDS):
            totals[i] += Int128(parts[at + i])


def finish_pair(totals: List[Int128], exprs: List[Expr]) raises -> DataFrame:
    # With fewer than 2**31 rows the centered numerators require at most
    # 126 signed bits. Center exactly before converting to Float64.
    var n = totals[0]
    var xx = n * ((totals[3] << 32) + totals[4]) - totals[1] * totals[1]
    var yy = n * ((totals[5] << 32) + totals[6]) - totals[2] * totals[2]
    var xy = n * ((totals[7] << 32) + totals[8]) - totals[1] * totals[2]
    var r = nan[DType.float64]()
    if n > 1 and xx > 0 and yy > 0:
        r = xy.cast[DType.float64]() / sqrt(
            xx.cast[DType.float64]() * yy.cast[DType.float64]()
        )
    var outputs = List[Series]()
    for expr in exprs:
        ref root = expr._nodes[2]
        if root.op == CORR:
            outputs.append(Series(expr._name, Column[Float64]([r])))
        else:
            var divisor = n - Int128(root.integer)
            var cov = Float64(0)
            if divisor > 0:
                cov = (
                    xy.cast[DType.float64]()
                    / (n * divisor).cast[DType.float64]()
                )
            outputs.append(Series(expr._name, Column[Float64]([cov], [n > 0])))
    return DataFrame(outputs^)
