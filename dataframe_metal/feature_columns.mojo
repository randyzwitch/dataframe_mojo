"""Independent, length-preserving features over a shared frame scan."""
from dataframe import DataFrame, Expr, LazyFrame, Series
from dataframe.expr import COL
from dataframe.planning.model import SCAN_FRAME, SELECT, WITH_COLUMNS
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .row_selection_layout import row_scan_frame
from .cast_columns import plan_cast_column, execute_cast_column
from .date_parts import plan_date_part, execute_date_part
from .double_projection import plan_double_projection, execute_double_projection
from .materialize_projection import plan_projection, execute_projection
from .text_lengths import plan_text_length, execute_text_length
from .utf8_literal_predicate import plan_utf8_filter, execute_utf8_filter
from .list_positions import plan_list_position, execute_list_position


def _single_feature(region: LazyFrame, expression: Expr) -> LazyFrame:
    # Keep the original scan, its projection, observation and budget. All
    # siblings read the same columns even when an output replaces its input.
    var one = region.copy()
    ref root = one._plan._nodes[1]
    root.kind = SELECT
    root.exprs = [expression.copy()]
    return one^


def supports_features(region: LazyFrame) raises -> Bool:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 2
        or nodes[0].kind != SCAN_FRAME
        or nodes[0].source_failure
    ):
        return False
    ref root = nodes[1]
    if (
        root.kind not in [SELECT, WITH_COLUMNS]
        or root.left != 0
        or not root.exprs
    ):
        return False
    if root.kind == SELECT and len(root.exprs) == 1:
        return Bool(plan_cast_column(region))
    var columns = row_scan_frame(region, 0).columns()
    var names = List[String]()
    var device = False
    for expression in root.exprs:
        if expression._name in names or not expression._nodes:
            return False
        names.append(expression._name.copy())
        if len(expression._nodes) == 1:
            ref leaf = expression._nodes[0]
            if leaf.op != COL or leaf.text not in columns:
                return False
            continue
        var one = _single_feature(region, expression)
        if not (
            plan_text_length(one)
            or plan_utf8_filter(one)
            or plan_date_part(one)
            or plan_list_position(one)
            or plan_cast_column(one)
            or plan_double_projection(one)
            or plan_projection(one)
        ):
            return False
        device = True
    return device


def _evaluate_feature(
    one: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    if plan_text_length(one):
        return execute_text_length(one)
    var utf8 = plan_utf8_filter(one)
    if utf8:
        return execute_utf8_filter(one, utf8.value())
    if plan_date_part(one):
        return execute_date_part(one, zero_copy)
    if plan_list_position(one):
        return execute_list_position(one)
    var cast = plan_cast_column(one)
    if cast:
        return execute_cast_column(one, cast.value(), zero_copy)
    if plan_double_projection(one):
        return execute_double_projection(one, zero_copy)
    var projection = plan_projection(one)
    if projection:
        return execute_projection(one, projection.value(), zero_copy)
    raise Error("Metal unsupported feature column")


def execute_features(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    if not supports_features(region):
        raise Error("Metal unsupported feature projection")
    ref root = region._plan._nodes[1]
    var source = row_scan_frame(region, 0)
    var append = root.kind == WITH_COLUMNS
    var names = source.columns()
    var columns = source._columns.copy() if append else List[Series]()
    var times = HandoffTimings()
    for expression in root.exprs:
        var field: Series
        if len(expression._nodes) == 1:
            field = source.column(expression._nodes[0].text).rename(
                expression._name
            )
        else:
            var one = _single_feature(region, expression)
            var result = _evaluate_feature(one, zero_copy)
            if result[0].height() != source.height() or result[0].width() != 1:
                raise Error("Unexpected Metal feature projection shape")
            field = result[0].column(expression._name)
            times.context_ns += result[1].context_ns
            times.upload_ns += result[1].upload_ns
            times.kernel_ns += result[1].kernel_ns
            times.finish_ns += result[1].finish_ns
        if append and expression._name in names:
            columns[names.index(expression._name)] = field^
        else:
            columns.append(field^)
    return (DataFrame(columns^, height=source.height()), times^)
