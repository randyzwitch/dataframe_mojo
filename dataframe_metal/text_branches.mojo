"""One direct Boolean or signed integer condition choosing UTF-8 literals."""
from std.time import perf_counter_ns
from dataframe import (
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    StringColumn,
    col,
    lit,
    when,
)
from dataframe.planning.properties import _same_expr
from dataframe.expr import (
    COL,
    EQ,
    NE,
    GT,
    GE,
    LT,
    LE,
    LIT_INT,
    LIT_STRING,
    WHEN,
    UNTYPED,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.erased_input import numeric_views
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.row_selection import TICKET_BLOCK, scan_ticket_counts
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.text_branches import text_branch_ranks, text_branch_bytes
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumnAny
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct TextBranchPlan(Copyable, Movable):
    var source: String
    var output: String
    var dtype: DataType
    var op: Int
    var target: Int64
    var yes: String
    var no: String


def plan_text_branch(region: LazyFrame) raises -> Optional[TextBranchPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].kind != SELECT
        or nodes[1].left != 0
        or len(nodes[1].exprs) != 1
    ):
        return None
    ref expr = nodes[1].exprs[0]
    ref tree = expr._nodes
    var n = len(tree)
    if n not in [4, 6] or tree[0].op != COL:
        return None
    ref root = tree[n - 1]
    if (
        root.op != WHEN
        or root.left != n - 4
        or root.right != n - 3
        or root.extra != n - 2
        or tree[root.right].op != LIT_STRING
        or tree[root.extra].op != LIT_STRING
    ):
        return None
    var frame = row_scan_frame(region, 0)
    ref name = tree[0].text
    if name not in frame.columns():
        return None
    var source = frame.column(name)
    var dtype = source.dtype()
    var condition = col(name)
    var op = 0
    var target = Int64(0)
    if n == 4:
        if dtype != DataType.BOOL:
            return None
    else:
        if (
            dtype not in [DataType.INT32, DataType.INT64]
            or tree[1].op != LIT_INT
            or tree[2].op not in [EQ, NE, LT, LE, GT, GE]
            or tree[2].left != 0
            or tree[2].right != 1
            or tree[2].extra >= 0
        ):
            return None
        op = tree[2].op
        target = tree[1].integer
        # Reconstruct only signed operands. Implicit syntax adopts the
        # column type, so decline out-of-range literals before narrowing.
        ref literal = tree[1]
        var rhs: Expr
        if literal.text == UNTYPED:
            if dtype == DataType.INT32 and (
                target < Int64(Int32.min) or target > Int64(Int32.max)
            ):
                return None
            rhs = Expr(Int(target))
        elif not literal.text.byte_length():
            rhs = lit(target)
        elif (
            len(literal.dtypes) == 1
            and literal.dtypes[0]
            and literal.dtypes[0].value() == DataType.INT32
            and target >= Int64(Int32.min)
            and target <= Int64(Int32.max)
        ):
            rhs = lit(Int32(target))
        else:
            return None
        condition = condition._binary(rhs, op)
    ref yes = tree[root.right].text
    ref no = tree[root.extra].text
    if max(yes.byte_length(), no.byte_length()) > 256:
        return None
    var expected = when(condition).then(yes).otherwise(no)
    if not _same_expr(expr, expected.alias(expr._name)):
        return None
    for part in source.chunks():
        if len(part) and not _physical_predicate_buffers(part):
            return None
    return TextBranchPlan(
        name.copy(), expr._name.copy(), dtype, op, target, yes.copy(), no.copy()
    )


def _branch_window(
    scope: Scope,
    input: Series,
    plan: TextBranchPlan,
    literals: List[UInt8],
    mut times: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Metal text branches require an Apple compilation target")
    else:
        var started = Int(perf_counter_ns())
        var rows = len(input)
        var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
        var yes = plan.yes.byte_length()
        var no = plan.no.byte_length()
        var offset_bytes = (rows + 1) * 8
        var owned = 1 + 4 * rows + 4 * (blocks + 2) + len(literals)
        var staging = 8
        var reservation = _NativeReservation(
            scope, owned + staging, owned=owned, staging=staging
        )
        var ctx = scope.context()
        var dummy = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        # Compact uploads preserve sliced validity and keep each window
        # independent of page alignment under a tight device budget.
        var frame = DataFrame([input.copy()])
        var views = numeric_views(
            frame, plan.source, scope, False, dummy, owners
        )
        if len(views) != 1 or views[0].rows != rows:
            raise Error(
                "Metal text predicate did not produce one compact input"
            )
        ref view = views[0]
        var ranks = ctx.enqueue_create_buffer[DType.uint32](rows)
        var counts = ctx.enqueue_create_buffer[DType.uint32](blocks + 2)
        var arms = ctx.enqueue_create_buffer[DType.uint8](len(literals))
        var totals = List[UInt32](length=2, fill=0)
        try:
            scope.enqueue_upload(ctx, arms, literals.unsafe_ptr())
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[text_branch_ranks](
                view.values,
                view.bits,
                UInt32(view.value_bit_offset),
                UInt32(view.bit_offset),
                UInt32(view.nullable),
                UInt32(view.tag),
                UInt32(plan.op),
                plan.target,
                UInt32(rows),
                ranks,
                counts,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            ctx.enqueue_function[scan_ticket_counts](
                counts, UInt32(rows), grid_dim=1, block_dim=TICKET_BLOCK
            )
            scope.record_launches()
            scope.enqueue_download(
                ctx,
                counts.create_sub_buffer[DType.uint32](blocks, 2),
                totals.unsafe_ptr(),
            )
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                frame^,
                views^,
                owners^,
                dummy^,
                ranks^,
                counts^,
                arms^,
                totals^,
                reservation^,
            )
            raise error^
        if totals[1] != 0 or Int(totals[0]) > rows:
            raise Error("Invalid Metal text branch count")
        var chosen = Int(totals[0])
        var length = chosen * yes + (rows - chosen) * no
        var result_bytes = offset_bytes + max(length, 1)
        var result_reservation = _NativeReservation(
            scope, 2 * result_bytes, owned=result_bytes, staging=result_bytes
        )
        var offsets = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(length, 1))
        var host_offsets = List[Int64](length=rows + 1, fill=0)
        var host_bytes = List[UInt8](length=length, fill=0)
        try:
            ctx.enqueue_function[text_branch_bytes](
                ranks,
                counts,
                arms,
                UInt32(yes),
                UInt32(no),
                UInt32(rows),
                offsets,
                data,
                grid_dim=blocks,
                block_dim=TICKET_BLOCK,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, offsets, host_offsets.unsafe_ptr())
            if length:
                scope.enqueue_download(ctx, data, host_bytes.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (
                frame^,
                views^,
                owners^,
                dummy^,
                ranks^,
                counts^,
                arms^,
                offsets^,
                data^,
                host_offsets^,
                host_bytes^,
                reservation^,
                result_reservation^,
            )
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if host_offsets[0] != 0 or host_offsets[rows] != Int64(length):
            raise Error("Invalid Metal branch output span")
        var output = Series(
            plan.output.copy(),
            StringColumn(
                bytes=host_bytes^,
                offsets=host_offsets^,
                bits=List[UInt8](),
                length=rows,
            ),
        )
        _ = (
            frame^,
            views^,
            owners^,
            dummy^,
            ranks^,
            counts^,
            arms^,
            offsets^,
            data^,
            totals^,
            reservation^,
            result_reservation^,
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        return output^


def execute_text_branch(
    region: LazyFrame, plan: TextBranchPlan
) raises -> Tuple[DataFrame, HandoffTimings]:
    var frame = row_scan_frame(region, 0)
    var source = frame.column(plan.source)
    var times = HandoffTimings()
    if not len(source):
        return (
            DataFrame([Series(plan.output, StringColumn(List[String]()))]),
            times^,
        )
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    var yes = plan.yes.byte_length()
    var no = plan.no.byte_length()
    var literals = List[UInt8](capacity=max(1, yes + no))
    literals.extend(plan.yes.as_bytes())
    literals.extend(plan.no.as_bytes())
    if not len(literals):
        literals.append(0)
    # Worst-case window: compact Int64 + bitmap (9/row), ranks (4/row),
    # scan counts (<=4/row), and both device and staging offsets/payload.
    # The fixed term covers one offset pair, scan status, and dummy buffers.
    # Chunked input is processed one physical slice at a time.
    var fixed = 40 + len(literals)
    var width = max(1, max(yes, no))
    var per_row = 33 + 2 * width
    var limit = min(65536, 1048576 // width)
    var memory = scope.info()
    if memory[2] >= 0:
        _ = scope.check(fixed + per_row)
        limit = min(limit, (memory[2] - memory[0] - fixed) // per_row)
    var parts = List[Series]()
    for part in source.chunks():
        for start in range(0, len(part), limit):
            var window = part.slice(start, min(limit, len(part) - start))
            parts.append(_branch_window(scope, window, plan, literals, times))
    var frame_out = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (frame_out^, times^)
