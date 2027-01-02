"""Direct length and validity reductions over snapshot column layouts."""
from std.memory import ArcPointer
from max.gpu.host import DeviceBuffer
from dataframe import Column, DataFrame, Expr, Series
from dataframe.expr import LEN, COUNT, NULL_COUNT, COL, CORR, COV
from .accelerator.gpu.filter_sum import BLOCK_SIZE
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import _partials
from .accelerator.gpu.resident_counts import count_resident_rows
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
)
from .group_key_format import KEY_TYPES
from .resident_text import ResidentText
from .filter_plan import supported_dtype


def direct_count(expr: Expr) -> Bool:
    ref nodes = expr._nodes
    return (
        len(nodes) == 2
        and nodes[0].op == COL
        and nodes[1].left == 0
        and nodes[1].op in [LEN, COUNT, NULL_COUNT]
    )


def separate_counts(
    schema: DataFrame, expressions: List[Expr], filtered: Bool
) raises -> Bool:
    # Keep small arithmetic bundles on the existing fused summary scan.
    var names = Dict[String, Bool]()
    var computed = 0
    var direct = False
    var nulls = False
    var required = False
    for expr in expressions:
        ref nodes = expr._nodes
        if not nodes or nodes[len(nodes) - 1].op in [CORR, COV]:
            continue
        if len(nodes) == 2 and nodes[0].op == COL:
            names[nodes[0].text] = True
        else:
            computed += 1
        if direct_count(expr):
            direct = True
            ref name = expr._nodes[0].text
            if name not in schema.columns():
                raise Error("Unknown resident count input")
            required |= expr._nodes[1].op == LEN or not supported_dtype(
                schema.column(name).dtype()
            )
            nulls |= expr._nodes[1].op == NULL_COUNT
    return required or (
        direct and len(names) + computed + Int(nulls and filtered) > 4
    )


def _validity(
    owner: NativeColumnAny,
) raises -> Optional[DeviceBuffer[DType.uint8]]:
    # Packed Boolean owners have UInt8 storage. Date, categorical and
    # decimal owners also carry the bitmap on their physical type.
    comptime for i in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[i]
        if owner._storage.isa[NativeColumn[D]]():
            return owner._storage[NativeColumn[D]].validity()
    raise Error("Unsupported resident validity storage")


# Two placeholders, one partial and its host copy.
comptime COUNT_MIN_BYTES = 5 + 2 * 8


def _counts(
    scope: Scope,
    rows: Int,
    selection: Optional[DeviceBuffer[DType.uint32]],
    bits: Optional[DeviceBuffer[DType.uint8]],
    offset: Int,
    directory: Optional[DeviceBuffer[DType.uint32]],
    packed: Bool,
) raises -> Tuple[Int, Int]:
    if not rows:
        return (0, 0)
    if not selection and not bits and not directory:
        return (rows, rows)
    if (
        (
            selection
            and len(selection.value())
            != ((rows + 31) // 32 if packed else rows)
        )
        or (packed and not selection)
        or (
            directory
            and (offset < 0 or len(directory.value()) <= offset + rows)
        )
        or (bits and (offset < 0 or offset + rows > 8 * len(bits.value())))
    ):
        raise Error("Invalid resident count bounds")
    var blocks = _partials(rows)
    var live, _, budget = scope.info()
    if budget >= 0:
        # Grid-stride iteration still covers all rows with fewer blocks.
        blocks = min(blocks, max(1, (budget - live - 5) // 16))
    var size = blocks * 8
    var charge = _NativeReservation(
        scope, 2 * size + 5, owned=size + 5, staging=size
    )
    var ctx = scope.context()
    var dummy = ctx.enqueue_create_buffer[DType.uint8](1)
    var words = ctx.enqueue_create_buffer[DType.uint32](1)
    var output = ctx.enqueue_create_buffer[DType.uint64](blocks)
    var host = List[UInt64](unsafe_uninit_length=blocks)
    try:
        ctx.enqueue_function[count_resident_rows](
            bits.value() if bits else dummy,
            directory.value() if directory else words,
            selection.value() if selection else words,
            UInt32(rows),
            UInt32(blocks * BLOCK_SIZE),
            UInt32(offset),
            UInt32(Bool(bits))
            | (UInt32(Bool(directory)) << 1)
            | (UInt32(Bool(selection)) << 2)
            | (UInt32(packed) << 3),
            output,
            grid_dim=blocks,
            block_dim=BLOCK_SIZE,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, host.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (dummy^, words^, output^, host^, charge^)
        raise error^
    var total = UInt64(0)
    for value in host:
        total += value
    _ = (dummy^, words^, output^, host^, charge^)
    var selected = Int(total >> 32)
    var valid = Int(UInt32(total))
    if selected > rows or valid > selected:
        raise Error("Invalid resident count result")
    return (selected, valid)


def resident_counts(
    scope: Scope,
    rows: Int,
    columns: Dict[String, NativeColumnAny],
    text: Dict[String, ArcPointer[ResidentText]],
    expressions: List[Expr],
    selection: Optional[DeviceBuffer[DType.uint32]],
    mut outputs: Dict[String, Series],
    *,
    packed: Bool,
) raises:
    var totals = Dict[String, Int]()
    _ = accumulate_counts(
        scope,
        rows,
        columns,
        text,
        expressions,
        selection,
        totals,
        packed=packed,
    )
    for name in totals:
        outputs[name] = Series(name, Column[Int64]([Int64(totals[name])]))


def accumulate_counts(
    scope: Scope,
    rows: Int,
    columns: Dict[String, NativeColumnAny],
    text: Dict[String, ArcPointer[ResidentText]],
    expressions: List[Expr],
    selection: Optional[DeviceBuffer[DType.uint32]],
    mut totals: Dict[String, Int],
    *,
    start: Int = 0,
    packed: Bool = False,
) raises -> Int:
    var selected = -1 if selection else rows
    var valid = Dict[String, Int]()
    # Reuse both counts across all aliases. A column with no validity
    # bitmap contributes the full selected length and needs no value scan.
    for expr in expressions:
        if not direct_count(expr) or expr._nodes[1].op == LEN:
            continue
        ref name = expr._nodes[0].text
        if name in valid or not rows:
            continue
        var directory = Optional[DeviceBuffer[DType.uint32]]()
        var bits = Optional[DeviceBuffer[DType.uint8]]()
        var offset = start
        if name in text:
            directory = text[name][].directory.copy()
        else:
            ref source = columns[name]
            bits = _validity(source)
            if not bits:
                continue
            offset += source.validity_bit_offset
        var counts = _counts(
            scope, rows, selection, bits, offset, directory, packed
        )
        selected = counts[0]
        valid[name] = counts[1]
    if selected < 0:
        selected = _counts(scope, rows, selection, None, 0, None, packed)[0]
    for expr in expressions:
        if not direct_count(expr):
            continue
        ref name = expr._nodes[0].text
        var op = expr._nodes[1].op
        var value = selected
        if op != LEN:
            value = valid[name] if name in valid else selected
            if op == NULL_COUNT:
                value = selected - value
        if expr._name in totals:
            totals[expr._name] += value
        else:
            totals[expr._name] = value
    return selected
