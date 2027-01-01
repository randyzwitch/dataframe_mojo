"""Direct Float64 summaries over a retained snapshot and a shared selection."""
from max.gpu.host import DeviceBuffer
from dataframe import DataFrame, Expr, DataType
from dataframe.expr import COL
from .accelerator.gpu.double_reduce import (
    chain_partials,
    ROWS_PER_PARTIAL,
    PACKED_SELECTION,
    WORD_SELECTION,
)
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
    summary_op,
)
from .resident_counts import direct_count
from .resident_plan import resident_region


def resident_double_plan(
    schema: DataFrame, expressions: List[Expr]
) raises -> Optional[DoubleReductions]:
    # Bind direct Float64 measures separately. A count on the same
    # field reuses its partials. All other counts can scan validity alone.
    var names = List[String]()
    for expr in expressions:
        if (
            direct_count(expr)
            or len(expr._nodes) != 2
            or expr._nodes[0].op != COL
        ):
            continue
        ref name = expr._nodes[0].text
        if (
            summary_op(expr._nodes[1].op)
            and name not in names
            and name in schema.columns()
            and schema.column(name).dtype() == DataType.FLOAT64
        ):
            names.append(name.copy())
    if not names:
        return None
    var measures = List[Expr]()
    var aliases = List[String]()
    for expr in expressions:
        if expr._name in aliases:
            raise Error("Duplicate resident output name")
        aliases.append(expr._name.copy())
        if (
            len(expr._nodes) == 2
            and expr._nodes[0].op == COL
            and expr._nodes[0].text in names
        ):
            measures.append(expr.copy())
    var plan = plan_double_reductions(
        resident_region(schema).select_exprs(measures), resident=True
    )
    if not plan:
        raise Error("Unsupported resident Float64 summary")
    return plan^


struct ResidentDoubleScan(Movable):
    var plan: DoubleReductions
    var states: List[_State]
    var widest: Int

    def __init__(out self, var plan: DoubleReductions):
        self.widest = 0
        self.states = List[_State]()
        for i in range(len(plan.columns)):
            var state = _State(field_mode(plan.outputs, i))
            self.widest = max(self.widest, state.width)
            self.states.append(state^)
        self.plan = plan^

    def owns(self, name: String) -> Bool:
        for output in self.plan.outputs:
            if output.name == name:
                return True
        return False

    def scratch(self, rows: Int) -> Int:
        # Device and host copies of one field's partials at a time.
        return (
            16
            * self.widest
            * ((rows + ROWS_PER_PARTIAL - 1) // ROWS_PER_PARTIAL)
        )

    def accumulate(
        mut self,
        scope: Scope,
        columns: Dict[String, NativeColumnAny],
        dummy: DeviceBuffer[DType.uint8],
        start: Int,
        rows: Int,
        flags: Optional[DeviceBuffer[DType.uint32]] = None,
        *,
        packed: Bool = False,
    ) raises:
        for i in range(len(self.plan.columns)):
            ref owner = columns[self.plan.columns[i]]
            var part = owner._storage[NativeColumn[DType.float64]].view(
                start, rows
            )
            _reduce(scope, part, dummy, flags, packed, self.states[i])

    def finish(self) raises -> DataFrame:
        return finish_double_reductions(self.plan.outputs, self.states)

    def unfiltered(
        mut self,
        scope: Scope,
        columns: Dict[String, NativeColumnAny],
        rows: Int,
    ) raises -> DataFrame:
        if not rows:
            return self.finish()
        var window = min(rows, 4194304)
        var live, _, budget = scope.info()
        if budget >= 0:
            var minimum = self.scratch(1)
            _ = scope.check(1 + minimum)
            window = min(
                window,
                min(32768, (budget - live - 1) // minimum) * ROWS_PER_PARTIAL,
            )
        var hold = _NativeReservation(scope, 1, owned=1)
        var dummy = scope.context().enqueue_create_buffer[DType.uint8](1)
        for start in range(0, rows, window):
            self.accumulate(
                scope, columns, dummy, start, min(rows - start, window)
            )
        _ = (dummy^, hold^)
        return self.finish()


def _reduce(
    scope: Scope,
    source: NativeColumn[DType.float64],
    dummy: DeviceBuffer[DType.uint8],
    keep: Optional[DeviceBuffer[DType.uint32]],
    packed: Bool,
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
    var words_needed = (rows + 31) // 32 if packed else rows
    if keep and len(keep.value()) != words_needed:
        raise Error("Invalid resident Float64 selection length")
    var selected = keep.value().create_sub_buffer[DType.uint8](
        0, 4 * words_needed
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
            (
                PACKED_SELECTION if packed else WORD_SELECTION
            ) if keep else UInt32(0),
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
