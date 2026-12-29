"""Direct Float64 summaries over a retained snapshot and a shared packed filter."""
from std.memory import ArcPointer
from max.gpu.host import DeviceBuffer
from dataframe import DataFrame, Expr, DataType
from dataframe.expr import COL
from .accelerator.gpu.double_reduce import (
    chain_partials,
    ROWS_PER_PARTIAL,
    PACKED_SELECTION,
)
from .accelerator.gpu.erased_input import NumericView, resident_view
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    NativeColumnAny,
    _NativeReservation,
)
from .double_reduce import (
    DoubleReductions,
    _State,
    field_mode,
    finish_double_reductions,
    plan_double_reductions,
)
from .resident_counts import direct_count
from .resident_plan import resident_region
from .resident_predicate import (
    ResidentMask,
    ResidentPredicate,
    enqueue_resident_mask,
)
from .resident_text import ResidentText


def resident_double_plan(
    schema: DataFrame, expressions: List[Expr]
) raises -> Optional[DoubleReductions]:
    # Keep count-only queries on the validity-only path, including mixed
    # payload types. Avoid binding a second query for unrelated expressions.
    for expr in expressions:
        if direct_count(expr):
            continue
        if len(expr._nodes) != 2 or expr._nodes[0].op != COL:
            return None
        ref name = expr._nodes[0].text
        if (
            name not in schema.columns()
            or schema.column(name).dtype() != DataType.FLOAT64
        ):
            return None
        return plan_double_reductions(
            resident_region(schema).select_exprs(expressions), resident=True
        )
    return None


def _reduce(
    scope: Scope,
    source: NativeColumn[DType.float64],
    dummy: DeviceBuffer[DType.uint8],
    keep: Optional[ResidentMask],
    mut state: _State,
) raises:
    var rows = source.length
    var parts = (rows + ROWS_PER_PARTIAL - 1) // ROWS_PER_PARTIAL
    var size = 8 * state.width * parts
    var hold = _NativeReservation(scope, 2 * size, owned=size, staging=size)
    var ctx = scope.context()
    var values = source.values().create_sub_buffer[DType.uint64](
        source.value_offset, rows
    )
    var validity = source.validity()
    var bits = validity.take() if validity else dummy.copy()
    var selected = keep.value().flags.create_sub_buffer[DType.uint8](
        0, 4 * ((rows + 31) // 32)
    ) if keep else dummy.copy()
    var words = List[UInt64](unsafe_uninit_length=parts * state.width)
    var output = ctx.enqueue_create_buffer[DType.uint64](len(words))
    try:
        ctx.enqueue_function[chain_partials](
            values,
            bits,
            dummy,
            selected,
            state.mode,
            PACKED_SELECTION if keep else UInt32(0),
            UInt32(source.has_validity()),
            UInt32(source.validity_bit_offset),
            UInt32(0),
            UInt32(rows),
            UInt32(parts),
            output,
            grid_dim=(parts + 127) // 128,
            block_dim=128,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, output, words.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (words^, output^, selected^, bits^, values^, hold^)
        raise error^
    state.merge(Span(words))
    _ = (output^, selected^, bits^, values^, hold^)


def resident_doubles(
    scope: Scope,
    columns: Dict[String, NativeColumnAny],
    text: Dict[String, ArcPointer[ResidentText]],
    rows: Int,
    plan: DoubleReductions,
    predicate: Optional[ResidentPredicate],
) raises -> DataFrame:
    var states = List[_State]()
    var widest = 0
    for i in range(len(plan.columns)):
        var state = _State(field_mode(plan.outputs, i))
        widest = max(widest, state.width)
        states.append(state^)
    if not rows:
        return finish_double_reductions(plan.outputs, states)
    # One mask per window stays live while the fields run sequentially.
    # Reserve room for both copies of the largest partial output. Keep
    # windows aligned to 128 rows where possible, even with a tight limit.
    var window = min(rows, 4194304)
    var live, _, budget = scope.info()
    if budget >= 0:
        var fixed = 1 + (predicate.value().metadata() if predicate else 0)
        var per_word = 4 * predicate.value().masks if predicate else 0
        var partial = 16 * widest
        _ = scope.check(fixed + per_word + partial)
        var remaining = budget - live - fixed
        var full = remaining // (partial + 4 * per_word)
        if full:
            window = min(window, min(full, 32768) * ROWS_PER_PARTIAL)
        else:
            window = min(window, 32 * ((remaining - partial) // per_word))
    var hold = _NativeReservation(scope, 1, owned=1)
    var ctx = scope.context()
    var dummy = ctx.enqueue_create_buffer[DType.uint8](1)
    for start in range(0, rows, window):
        var n = min(rows - start, window)
        var inputs = List[NumericView]()
        var mask = Optional[ResidentMask]()
        if predicate:
            ref filters = predicate.value()
            for name in filters.inputs:
                inputs.append(
                    resident_view(columns[name].view(start, n), dummy)
                )
            mask = enqueue_resident_mask[True](
                ctx, scope, filters, inputs, dummy, columns, text, start, n
            )
        try:
            for i in range(len(plan.columns)):
                ref owner = columns[plan.columns[i]]
                var part = owner._storage[NativeColumn[DType.float64]].view(
                    start, n
                )
                _reduce(scope, part, dummy, mask, states[i])
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (inputs^, mask^, dummy^, hold^)
            raise error^
        _ = (inputs^, mask^)
    _ = (dummy^, hold^)
    # A snapshot cannot replay a rounding-sensitive total on the CPU.
    # The same proof used by lazy execution rejects it before publication.
    return finish_double_reductions(plan.outputs, states)
