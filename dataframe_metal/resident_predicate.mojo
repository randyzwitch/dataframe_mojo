"""Compile snapshot predicates, sharing row masks with native selection."""
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.target import MetalContext as DeviceContext
from std.memory import ArcPointer
from dataframe import DataFrame, Expr
from dataframe.expr import AND, subtree
from .resident_plan import resident_region
from .accelerator.gpu.erased_input import NumericView
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.resident_predicate import resident_text_flags
from .resident_text import ResidentText
from .row_filter_plan import RowFilterPlan, plan_row_filter
from .row_filter_reduce import FilterMask, enqueue_filter_mask
from .utf8_literal_predicate import LiteralFilter, plan_utf8_filter
from .value_program_metadata import predicate_words


@fieldwise_init
struct ResidentPredicate(Movable):
    var numeric: Optional[RowFilterPlan]
    var text: List[LiteralFilter]
    var inputs: List[String]

    def metadata(self) -> Int:
        var size = 0
        if self.numeric:
            size = 8 * (2 + predicate_words(self.numeric.value().predicate))
        for spec in self.text:
            # Host and device copies of each word-aligned descriptor.
            size += 16 * max(1, (len(spec.literal) + 7) // 8)
        return size


def resident_predicate(
    schema: DataFrame, predicates: List[Expr]
) raises -> Optional[ResidentPredicate]:
    var region = resident_region(schema)
    for predicate in predicates:
        region = region.filter(predicate)
    var numeric = plan_row_filter(region)
    var text = List[LiteralFilter]()
    if numeric:
        var inputs = numeric.value().inputs.copy()
        return ResidentPredicate(numeric^, text^, inputs^)

    # Only split conjunctions at the top level. A row survives an AND
    # exactly when every child is true, including for nullable Booleans.
    # Leave OR and NOT subtrees intact for their respective planners.
    var numeric_region = resident_region(schema)
    var has_numeric = False
    var terms = 0
    for predicate in predicates:
        if not predicate._nodes:
            return None
        var pending = List[Int]()
        pending.append(len(predicate._nodes) - 1)
        while pending:
            var at = pending.pop()
            ref node = predicate._nodes[at]
            if node.op == AND:
                if (
                    node.left < 0
                    or node.left >= at
                    or node.right < 0
                    or node.right >= at
                    or len(pending) >= 16
                ):
                    return None
                pending.append(node.right)
                pending.append(node.left)
                continue
            terms += 1
            if terms > 16:
                return None
            var term = subtree(predicate, at)
            var spec = plan_utf8_filter(resident_region(schema).filter(term))
            if spec:
                text.append(spec.take())
            else:
                numeric_region = numeric_region.filter(term)
                has_numeric = True
    if not text:
        return None
    var inputs = List[String]()
    if has_numeric:
        numeric = plan_row_filter(numeric_region)
        if not numeric:
            return None
        inputs = numeric.value().inputs.copy()
    return ResidentPredicate(numeric^, text^, inputs^)


@fieldwise_init
struct ResidentMask(Movable):
    # Each stage owns its asynchronous upload. All share one flags buffer.
    var stages: List[FilterMask]
    var flags: DeviceBuffer[DType.uint32]


def _text_mask[
    packed: Bool, program: Bool
](
    ctx: DeviceContext,
    scope: Scope,
    spec: LiteralFilter,
    source: ResidentText,
    stages: List[FilterMask],
    start: Int,
    rows: Int,
) raises -> FilterMask:
    if start < 0 or rows <= 0 or start + rows > source.length:
        raise Error("Invalid resident text predicate window")
    var width = len(spec.literal)
    var count = max(1, (width + 7) // 8)
    var length = (rows + 31) // 32 if packed else rows
    var owned = count * 8 + (0 if stages else 4 * length)
    var reservation = _NativeReservation(
        scope, owned + 8 * count, owned=owned, staging=8 * count
    )
    var words = List[UInt64](length=count, fill=0)
    var bytes = words.unsafe_ptr().unsafe_bitcast[UInt8]()
    for i in range(width):
        bytes[unsafe_offset=i] = spec.literal[i]
    var descriptor = ctx.enqueue_create_buffer[DType.uint64](count)
    var flags = stages[0].flags.copy() if stages else ctx.enqueue_create_buffer[
        DType.uint32
    ](length)
    try:
        scope.enqueue_upload(ctx, descriptor, words.unsafe_ptr())
        ctx.enqueue_function[resident_text_flags[packed, program]](
            source.directory,
            source.payload,
            descriptor,
            UInt32(width),
            spec.options,
            UInt32(start),
            UInt32(rows),
            UInt32(len(source.payload)),
            UInt32(1 if stages else 0),
            flags,
            grid_dim=(rows + 63) // 64,
            block_dim=64,
        )
        scope.record_launches()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (words^, descriptor^, flags^, reservation^)
        raise error^
    return FilterMask(reservation^, words^, descriptor^, flags^)


def enqueue_resident_mask[
    packed: Bool = False
](
    ctx: DeviceContext,
    scope: Scope,
    plan: ResidentPredicate,
    inputs: List[NumericView],
    bits: DeviceBuffer[DType.uint8],
    text: Dict[String, ArcPointer[ResidentText]],
    start: Int,
    rows: Int,
) raises -> ResidentMask:
    var stages = List[FilterMask]()
    var length = (rows + 31) // 32 if packed else rows
    # Check the complete chain before submitting its first predicate.
    _ = scope.check(plan.metadata() + 4 * length)
    try:
        if plan.numeric:
            stages.append(
                enqueue_filter_mask[packed](
                    ctx,
                    scope,
                    plan.numeric.value(),
                    [inputs.copy()],
                    bits,
                    rows,
                )
            )
        for spec in plan.text:
            ref source = text[spec.column][]
            var next: FilterMask
            if spec.regex_program:
                next = _text_mask[packed, True](
                    ctx, scope, spec, source, stages, start, rows
                )
            else:
                next = _text_mask[packed, False](
                    ctx, scope, spec, source, stages, start, rows
                )
            stages.append(next^)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = stages^
        raise error^
    var flags = stages[0].flags.copy()
    return ResidentMask(stages^, flags^)
