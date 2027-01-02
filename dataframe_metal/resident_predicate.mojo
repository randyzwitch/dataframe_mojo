"""Compile snapshot predicates, sharing row masks with native selection."""
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.target import MetalContext as DeviceContext
from std.memory import ArcPointer
from dataframe import DataFrame, DataType, Expr
from dataframe.expr import (
    AND,
    OR,
    NOT,
    LIT_BOOL,
    subtree,
    COL,
    IS_NULL,
    IS_NOT_NULL,
    STR_MATCH_ROWS,
)
from .resident_plan import resident_region
from .accelerator.gpu.erased_input import NumericView, resident_view
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumnAny
from .resident_counts import _validity
from .accelerator.gpu.resident_predicate import (
    resident_text_flags,
    resident_pair_flags,
    resident_validity_flags,
    combine_resident_flags,
)
from .resident_text import ResidentText
from .row_filter_plan import RowFilterPlan, plan_row_filter
from .row_filter_reduce import FilterMask, enqueue_filter_mask
from .utf8_literal_predicate import LiteralFilter, plan_utf8_filter
from .value_program_metadata import predicate_words


@fieldwise_init
struct _NullTest(Copyable, Movable):
    var name: String
    var present: Bool


@fieldwise_init
struct _TextPair(Copyable, Movable):
    var source: String
    var pattern: String
    var options: UInt32


@fieldwise_init
struct ResidentPredicate(Movable):
    var numeric: Optional[RowFilterPlan]
    var text: List[LiteralFilter]
    var inputs: List[String]
    # The regular numeric and conjunction paths need just one mask.
    # More general expressions use postfix leaf references and AND/OR.
    var branches: List[RowFilterPlan]
    var code: List[Int]
    var masks: Int
    var validity: List[_NullTest]
    var pairs: List[_TextPair]

    def metadata(self) -> Int:
        var size = 0
        if self.numeric:
            size = 8 * (2 + predicate_words(self.numeric.value().predicate))
        for branch in self.branches:
            size += 8 * (2 + predicate_words(branch.predicate))
        for spec in self.text:
            # Host and device copies of each word-aligned descriptor.
            size += 16 * max(1, (len(spec.literal) + 7) // 8)
        return size


def _conjunction(
    schema: DataFrame, predicates: List[Expr]
) raises -> Optional[ResidentPredicate]:
    var region = resident_region(schema)
    for predicate in predicates:
        region = region.filter(predicate)
    var numeric = plan_row_filter(region)
    var text = List[LiteralFilter]()
    if numeric:
        var inputs = numeric.value().inputs.copy()
        return ResidentPredicate(
            numeric^,
            text^,
            inputs^,
            List[RowFilterPlan](),
            List[Int](),
            1,
            List[_NullTest](),
            List[_TextPair](),
        )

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
    return ResidentPredicate(
        numeric^,
        text^,
        inputs^,
        List[RowFilterPlan](),
        List[Int](),
        1,
        List[_NullTest](),
        List[_TextPair](),
    )


comptime MASK_AND = -1
comptime MASK_OR = -2
comptime NUMERIC_LEAF = -3
comptime VALIDITY_LEAF = -4
comptime PAIR_LEAF = -5


def resident_predicate(
    schema: DataFrame, predicates: List[Expr]
) raises -> Optional[ResidentPredicate]:
    var direct = _conjunction(schema, predicates)
    if direct:
        return direct^
    # Move NOT to leaves before producing true-row masks. In particular
    # NOT UNKNOWN is still UNKNOWN, not a match. The leaf planners know
    # which comparisons are nullable and which are null-safe.
    var text = List[LiteralFilter]()
    var branches = List[RowFilterPlan]()
    var validity = List[_NullTest]()
    var pairs = List[_TextPair]()
    var inputs = List[String]()
    var code = List[Int]()
    var depth = 0
    var maximum = 0
    var leaves = 0
    for predicate in predicates:
        if not predicate._nodes:
            return None
        var pending = List[Tuple[Int, Bool]]()
        pending.append((len(predicate._nodes) - 1, False))
        while pending:
            var at, inverted = pending.pop()
            if at < 0:
                code.append(at)
                depth -= 1
                continue
            ref node = predicate._nodes[at]
            if node.op == NOT:
                if node.left < 0 or node.left >= at:
                    return None
                pending.append((node.left, not inverted))
                continue
            if node.op == AND or node.op == OR:
                if (
                    node.left < 0
                    or node.right < 0
                    or node.left >= at
                    or node.right >= at
                    or len(pending) >= 32
                ):
                    return None
                var op = MASK_AND if (node.op == AND) != inverted else MASK_OR
                pending.append((op, False))
                pending.append((node.right, inverted))
                pending.append((node.left, inverted))
                continue
            leaves += 1
            if leaves > 16:
                return None
            if node.op == STR_MATCH_ROWS:
                if (
                    node.left < 0
                    or node.right < 0
                    or node.left >= at
                    or node.right >= at
                    or node.integer < 0
                    or node.integer > 2
                ):
                    return None
                ref source = predicate._nodes[node.left]
                ref pattern = predicate._nodes[node.right]
                if (
                    source.op != COL
                    or pattern.op != COL
                    or source.text not in schema.columns()
                    or pattern.text not in schema.columns()
                ):
                    return None
                if (
                    schema.column(source.text).dtype() != DataType.STRING
                    or schema.column(pattern.text).dtype() != DataType.STRING
                ):
                    return None
                pairs.append(
                    _TextPair(
                        source.text.copy(),
                        pattern.text.copy(),
                        UInt32(node.integer) | (UInt32(inverted) << 2),
                    )
                )
                code.append(PAIR_LEAF)
            elif node.op == IS_NULL or node.op == IS_NOT_NULL:
                if node.left < 0 or node.left >= at:
                    return None
                ref field = predicate._nodes[node.left]
                if field.op != COL or field.text not in schema.columns():
                    return None
                validity.append(
                    _NullTest(
                        field.text.copy(), (node.op == IS_NOT_NULL) != inverted
                    )
                )
                code.append(VALIDITY_LEAF)
            else:
                var term = subtree(predicate, at)
                if inverted:
                    if node.op == LIT_BOOL:
                        term._nodes[0].integer = Int64(node.integer == 0)
                    else:
                        term = ~term
                var region = resident_region(schema).filter(term)
                var spec = plan_utf8_filter(region)
                if spec:
                    code.append(len(text))
                    text.append(spec.take())
                else:
                    var numeric = plan_row_filter(region)
                    if not numeric:
                        return None
                    for name in numeric.value().inputs:
                        inputs.append(name.copy())
                    code.append(NUMERIC_LEAF)
                    branches.append(numeric.take())
            depth += 1
            maximum = max(maximum, depth)
        if depth == 2:
            # Chained filter calls intersect their completed expressions.
            code.append(MASK_AND)
            depth -= 1
    if (not text and not validity and not pairs) or depth != 1:
        return None
    return ResidentPredicate(
        None, text^, inputs^, branches^, code^, maximum, validity^, pairs^
    )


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
    target: Optional[DeviceBuffer[DType.uint32]],
    intersect: Bool,
    start: Int,
    rows: Int,
) raises -> FilterMask:
    if start < 0 or rows <= 0 or start + rows > source.length:
        raise Error("Invalid resident text predicate window")
    var width = len(spec.literal)
    var count = max(1, (width + 7) // 8)
    var length = (rows + 31) // 32 if packed else rows
    var owned = count * 8 + (0 if target else 4 * length)
    var reservation = _NativeReservation(
        scope, owned + 8 * count, owned=owned, staging=8 * count
    )
    var words = List[UInt64](length=count, fill=0)
    var bytes = words.unsafe_ptr().unsafe_bitcast[UInt8]()
    for i in range(width):
        bytes[unsafe_offset=i] = spec.literal[i]
    var descriptor = ctx.enqueue_create_buffer[DType.uint64](count)
    var flags = target.value().copy() if target else ctx.enqueue_create_buffer[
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
            UInt32(intersect),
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


def _validity_mask[
    packed: Bool
](
    ctx: DeviceContext,
    scope: Scope,
    test: _NullTest,
    columns: Dict[String, NativeColumnAny],
    text: Dict[String, ArcPointer[ResidentText]],
    bits: DeviceBuffer[DType.uint8],
    target: Optional[DeviceBuffer[DType.uint32]],
    start: Int,
    rows: Int,
) raises -> FilterMask:
    # Only the flags need storage. Inputs stay alive with the snapshot.
    if start < 0 or rows <= 0:
        raise Error("Invalid resident validity window")
    var length = (rows + 31) // 32 if packed else rows
    var owned = 0 if target else 4 * length
    var reservation = _NativeReservation(scope, owned, owned=owned)
    var flags = target.value().copy() if target else ctx.enqueue_create_buffer[
        DType.uint32
    ](length)
    if test.name in text:
        ref source = text[test.name][]
        if (
            start + rows > source.length
            or len(source.directory) <= start + rows
        ):
            raise Error("Invalid resident directory bounds")
        ctx.enqueue_function[resident_validity_flags[packed, DType.uint32]](
            source.directory,
            UInt32(start),
            UInt32(rows),
            UInt32(1),
            UInt32(test.present),
            flags,
            grid_dim=(rows + 63) // 64,
            block_dim=64,
        )
    else:
        ref owner = columns[test.name]
        var validity = _validity(owner)
        var offset = owner.validity_bit_offset + start
        if start + rows > owner.length or (
            validity
            and (
                offset < 0
                or offset > Int(UInt32.max) - (rows - 1)
                or offset + rows > 8 * len(validity.value())
            )
        ):
            raise Error("Invalid resident validity bounds")
        ctx.enqueue_function[resident_validity_flags[packed, DType.uint8]](
            validity.value() if validity else bits,
            UInt32(offset) if validity else UInt32(0),
            UInt32(rows),
            UInt32(Bool(validity)),
            UInt32(test.present),
            flags,
            grid_dim=(rows + 63) // 64,
            block_dim=64,
        )
    scope.record_launches()
    return FilterMask(reservation^, List[UInt64](), None, flags^)


def _evaluate_logic[
    packed: Bool
](
    ctx: DeviceContext,
    scope: Scope,
    plan: ResidentPredicate,
    inputs: List[NumericView],
    bits: DeviceBuffer[DType.uint8],
    columns: Dict[String, NativeColumnAny],
    text: Dict[String, ArcPointer[ResidentText]],
    start: Int,
    rows: Int,
    mut stages: List[FilterMask],
) raises:
    # Ordered launches allow a consumed right operand's allocation to
    # serve a later leaf. The left slot holds the result after each merge.
    var slots = List[DeviceBuffer[DType.uint32]]()
    var depth = 0
    var branch = 0
    var test = 0
    var pair = 0
    var input = 0
    var length = (rows + 31) // 32 if packed else rows
    for op in plan.code:
        if op == MASK_AND or op == MASK_OR:
            depth -= 1
            ctx.enqueue_function[combine_resident_flags](
                slots[depth - 1],
                slots[depth],
                UInt32(length),
                UInt32(op == MASK_OR),
                grid_dim=(length + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            continue
        var target = Optional[DeviceBuffer[DType.uint32]]()
        if depth < len(slots):
            target = slots[depth].copy()
        var next: FilterMask
        if op == PAIR_LEAF:
            ref spec = plan.pairs[pair]
            pair += 1
            ref a = text[spec.source][]
            ref b = text[spec.pattern][]
            var owned = 0 if target else 4 * length
            var reservation = _NativeReservation(scope, owned, owned=owned)
            var flags = (
                target.value().copy() if target else ctx.enqueue_create_buffer[
                    DType.uint32
                ](length)
            )
            ctx.enqueue_function[resident_pair_flags[packed]](
                a.directory,
                a.payload,
                UInt32(len(a.payload)),
                b.directory,
                b.payload,
                UInt32(len(b.payload)),
                spec.options,
                UInt32(start),
                UInt32(rows),
                flags,
                grid_dim=(rows + 63) // 64,
                block_dim=64,
            )
            scope.record_launches()
            next = FilterMask(reservation^, List[UInt64](), None, flags^)
        elif op == VALIDITY_LEAF:
            next = _validity_mask[packed](
                ctx,
                scope,
                plan.validity[test],
                columns,
                text,
                bits,
                target,
                start,
                rows,
            )
            test += 1
        elif op == NUMERIC_LEAF:
            ref numeric = plan.branches[branch]
            branch += 1
            var segment = List[NumericView]()
            for _ in range(len(numeric.inputs)):
                segment.append(inputs[input].copy())
                input += 1
            next = enqueue_filter_mask[packed](
                ctx, scope, numeric, [segment^], bits, rows, reuse=target
            )
        else:
            ref spec = plan.text[op]
            ref source = text[spec.column][]
            if spec.regex_program:
                next = _text_mask[packed, True](
                    ctx, scope, spec, source, target, False, start, rows
                )
            else:
                next = _text_mask[packed, False](
                    ctx, scope, spec, source, target, False, start, rows
                )
        if depth == len(slots):
            slots.append(next.flags.copy())
        stages.append(next^)
        depth += 1


def enqueue_resident_mask[
    packed: Bool = False
](
    ctx: DeviceContext,
    scope: Scope,
    plan: ResidentPredicate,
    inputs: List[NumericView],
    bits: DeviceBuffer[DType.uint8],
    columns: Dict[String, NativeColumnAny],
    text: Dict[String, ArcPointer[ResidentText]],
    start: Int,
    rows: Int,
) raises -> ResidentMask:
    var stages = List[FilterMask]()
    var length = (rows + 31) // 32 if packed else rows
    # Check the complete chain before submitting its first predicate.
    for pair in plan.pairs:
        ref a = text[pair.source][]
        ref b = text[pair.pattern][]
        if (
            start < 0
            or rows <= 0
            or start + rows > min(a.length, b.length)
            or start + rows >= min(len(a.directory), len(b.directory))
        ):
            raise Error("Invalid resident text pair window")
        if a.max_width > 65536 or b.max_width > 256:
            raise Error("Resident text comparison exceeds row byte limits")
    _ = scope.check(plan.metadata() + 4 * length * plan.masks)
    try:
        if plan.code:
            _evaluate_logic[packed](
                ctx,
                scope,
                plan,
                inputs,
                bits,
                columns,
                text,
                start,
                rows,
                stages,
            )
        else:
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
                var target = Optional[DeviceBuffer[DType.uint32]]()
                if stages:
                    target = stages[0].flags.copy()
                var next: FilterMask
                if spec.regex_program:
                    next = _text_mask[packed, True](
                        ctx,
                        scope,
                        spec,
                        source,
                        target,
                        Bool(stages),
                        start,
                        rows,
                    )
                else:
                    next = _text_mask[packed, False](
                        ctx,
                        scope,
                        spec,
                        source,
                        target,
                        Bool(stages),
                        start,
                        rows,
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


struct SummarySelection[packed: Bool = False](Movable):
    """Retain one selection across scans, retries and queue drains."""

    var dummy: _NativeReservation
    var bits: DeviceBuffer[DType.uint8]
    var inputs: List[NumericView]
    var mask: ResidentMask

    def __init__(
        out self,
        scope: Scope,
        plan: ResidentPredicate,
        columns: Dict[String, NativeColumnAny],
        text: Dict[String, ArcPointer[ResidentText]],
        rows: Int,
    ) raises:
        var dummy = _NativeReservation(scope, 1, owned=1)
        var ctx = scope.context()
        var bits = ctx.enqueue_create_buffer[DType.uint8](1)
        var inputs = List[NumericView]()
        for name in plan.inputs:
            inputs.append(resident_view(columns[name], bits))
        var mask = enqueue_resident_mask[Self.packed](
            ctx,
            scope,
            plan,
            inputs,
            bits,
            columns,
            text,
            0,
            rows,
        )
        self.dummy = dummy^
        self.bits = bits^
        self.inputs = inputs^
        self.mask = mask^

    def drain(self, scope: Scope):
        # A later binding or reservation error can precede the first sync.
        try:
            scope.synchronize()
        except:
            pass
