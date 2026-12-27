"""Materialize a single native Float32 feature on Metal."""
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.expr import COL
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.faults import data_fault
from .accelerator.gpu.erased_input import numeric_views, single_native_span
from .accelerator.gpu.materialize_expression import materialize_expression
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import NativeColumnAny, _NativeReservation
from .predicate_program import PredicateProgram
from .expression_plan import compile_expression, ExpressionTree
from .typed_expression_plan import compile_typed_expression
from .value_program_metadata import pack_value_program
from .row_selection_layout import row_scan_frame


def plan_projection(region: LazyFrame) raises -> Optional[ExpressionTree]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return None
    ref root = nodes[1]
    if root.kind != SELECT or root.left != 0 or len(root.exprs) != 1:
        return None
    ref expr = root.exprs[0]
    if len(expr._nodes) < 2:
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max):
        return None
    var compiled = compile_typed_expression(expr, frame, projection_math=True)
    if not compiled:
        compiled = compile_expression(expr, frame)
    if not compiled:
        return None
    var tree = compiled.take()
    if tree.dtype != DataType.FLOAT32:
        return None
    var source = frame.column(tree.seed)
    if source.dtype() != DataType.FLOAT32 or (
        len(source) and not single_native_span(source)
    ):
        return None
    for part in source.chunks():
        if not len(part):
            continue
        ref values = part._data[Column[Float32]]
        if values._data.repeats() or values._bits.repeats():
            return None
    for i in range(len(tree.nodes)):
        ref node = tree.nodes[i]
        if node.op == COL:
            if node.column != tree.seed:
                return None
            node.input = 0
    return tree^


def projection_key(tree: ExpressionTree) -> String:
    var key = String("float32_projection:v1")
    for node in tree.nodes:
        key += ":" + String(node.op) + "/" + String(node.tag)
    return key^


def execute_projection(
    region: LazyFrame, tree: ExpressionTree, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Float32 projection requires Metal")
    else:
        var frame = row_scan_frame(region, 0)
        var rows = frame.height()
        if not rows:
            ref name = region._plan._nodes[1].exprs[0]._name
            return (
                DataFrame([Series.full_null(name, DataType.FLOAT32, 0)]),
                HandoffTimings(),
            )
        if region._plan._device_observation:
            region._plan._device_observation.value()[].provider = "metal"
        var started = Int(perf_counter_ns())
        var times = HandoffTimings()
        var scope = Scope(
            budget=region._plan.device_memory_limit(),
            service=shared_service(),
            observation=region._plan._device_observation,
        )
        var ctx = scope.context()
        times.context_ns = Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        var dummy = _NativeReservation(scope, 1, owned=1)
        var empty = ctx.enqueue_create_buffer[DType.uint8](1)
        var owners = List[NativeColumnAny]()
        var inputs = numeric_views(
            frame, tree.seed, scope, zero_copy, empty, owners, coalesce=True
        )
        if len(inputs) != 1 or inputs[0].tag != 2 or inputs[0].rows != rows:
            raise Error("Unexpected Metal projection source window")
        var words = pack_value_program(
            tree.nodes, List[PredicateProgram](), inputs
        )
        var owned = 5 * rows + 8 * len(words)
        var reservation = _NativeReservation(
            scope, 2 * owned, owned=owned, staging=owned
        )
        var program = ctx.enqueue_create_buffer[DType.uint64](len(words))
        var output = ctx.enqueue_create_buffer[DType.float32](rows)
        var status = ctx.enqueue_create_buffer[DType.uint8](rows)
        var values = List[Float32](unsafe_uninit_length=rows)
        var states = List[UInt8](unsafe_uninit_length=rows)
        try:
            ctx.enqueue_copy(program, words.unsafe_ptr())
            scope.record_upload(8 * len(words))
            times.upload_ns = Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[materialize_expression](
                program,
                UInt32(len(tree.nodes)),
                UInt32(rows),
                inputs[0].values,
                inputs[0].bits,
                output,
                status,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
            scope.enqueue_download(ctx, output, values.unsafe_ptr())
            scope.enqueue_download(ctx, status, states.unsafe_ptr())
            scope.synchronize()
            times.kernel_ns = Int(perf_counter_ns()) - started
        except error:
            scope.synchronize()
            _ = (
                owners^,
                empty^,
                inputs^,
                words^,
                program^,
                output^,
                status^,
                reservation^,
                dummy^,
                values^,
                states^,
            )
            raise error^
        _ = (
            owners^,
            empty^,
            inputs^,
            words^,
            program^,
            output^,
            status^,
            reservation^,
            dummy^,
        )
        started = Int(perf_counter_ns())
        var valid = List[Bool](capacity=rows)
        for state in states:
            if state > 1:
                raise data_fault(
                    "Metal projection needs checked CPU evaluation"
                )
            valid.append(Bool(state))
        var result = DataFrame(
            [
                Series(
                    region._plan._nodes[1].exprs[0]._name.copy(),
                    Column[Float32](values^, valid),
                )
            ]
        )
        times.finish_ns = Int(perf_counter_ns()) - started
        scope.mark_success()
        return (result^, times^)
