"""Compile snapshot predicates, sharing row masks with native selection."""
from max.gpu.host import DeviceBuffer
from .accelerator.gpu.target import MetalContext as DeviceContext
from std.memory import ArcPointer
from dataframe import LazyFrame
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
    var text: Optional[LiteralFilter]
    var inputs: List[String]

    def metadata(self) -> Int:
        if self.text:
            # The shared mask owner retains the aligned host and device
            # descriptors through the last dependent command.
            return 16 * max(1, (len(self.text.value().literal) + 7) // 8)
        return 8 * (2 + predicate_words(self.numeric.value().predicate))


def resident_predicate(region: LazyFrame) raises -> Optional[ResidentPredicate]:
    var numeric = plan_row_filter(region)
    if numeric:
        var inputs = numeric.value().inputs.copy()
        return ResidentPredicate(numeric^, None, inputs^)
    var text = plan_utf8_filter(region)
    if text and not text.value().project:
        return ResidentPredicate(None, text^, List[String]())
    return None


def _text_mask[
    packed: Bool, program: Bool
](
    ctx: DeviceContext,
    scope: Scope,
    spec: LiteralFilter,
    source: ResidentText,
    start: Int,
    rows: Int,
) raises -> FilterMask:
    if start < 0 or rows <= 0 or start + rows > source.length:
        raise Error("Invalid resident text predicate window")
    var width = len(spec.literal)
    var count = max(1, (width + 7) // 8)
    var length = (rows + 31) // 32 if packed else rows
    var owned = count * 8 + 4 * length
    var reservation = _NativeReservation(
        scope, owned + 8 * count, owned=owned, staging=8 * count
    )
    var words = List[UInt64](length=count, fill=0)
    var bytes = words.unsafe_ptr().unsafe_bitcast[UInt8]()
    for i in range(width):
        bytes[unsafe_offset=i] = spec.literal[i]
    var descriptor = ctx.enqueue_create_buffer[DType.uint64](count)
    var flags = ctx.enqueue_create_buffer[DType.uint32](length)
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
) raises -> FilterMask:
    if plan.numeric:
        return enqueue_filter_mask[packed](
            ctx, scope, plan.numeric.value(), [inputs.copy()], bits, rows
        )
    ref spec = plan.text.value()
    ref source = text[spec.column][]
    if spec.regex_program:
        return _text_mask[packed, True](ctx, scope, spec, source, start, rows)
    return _text_mask[packed, False](ctx, scope, spec, source, start, rows)
