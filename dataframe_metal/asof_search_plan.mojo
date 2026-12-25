"""Narrow admission for direct ordered-key as-of searches."""
from std.collections import Optional
from dataframe import Column, DataType, LazyFrame, Series
from dataframe.lazy import ASOF, SCAN_FRAME
from .row_selection_layout import row_scan_frame
from .row_rolling_plan import _native_input
from dataframe.query_execution.asof_sink import asof_outputs
from dataframe.asof import asof_key_checks


@fieldwise_init
struct AsOfSearchPlan(Copyable, Movable):
    var left_key: String
    var right_key: String
    var strategy: String
    var exact: Bool
    var has_tolerance: Bool
    var tolerance: UInt64
    var rows: Int
    var right_rows: Int
    var dtype: DataType
    var outputs: List[Tuple[Int, String]]


def _ordered_right[D: DType](series: Series) raises -> Bool:
    # Check order across chunk boundaries without concatenating the column.
    var previous = Scalar[D](0)
    var have = False
    for part in series.chunks():
        if not len(part):
            continue
        ref values = part._data[Column[Scalar[D]]]
        if values.null_count():
            return False
        for row in range(len(values)):
            var current = values._get(row)
            if have and current < previous:
                return False
            previous = current
            have = True
    return True


def plan_asof_search(region: LazyFrame) raises -> Optional[AsOfSearchPlan]:
    ref nodes = region._plan._nodes
    if (
        len(nodes) != 3
        or nodes[0].kind != SCAN_FRAME
        or nodes[1].kind != SCAN_FRAME
        or nodes[0].source_failure
        or nodes[1].source_failure
    ):
        return None
    ref node = nodes[2]
    if (
        node.kind != ASOF
        or node.left != 0
        or node.right != 1
        or node.asof_group_count() != 0
        or node.text not in ["backward", "forward", "nearest"]
        or len(node.join_left_keys()) != 1
        or len(node.join_right_keys()) != 1
    ):
        return None
    var left = row_scan_frame(region, 0)
    var right = row_scan_frame(region, 1)
    var left_name = node.join_left_keys()[0].copy()
    var right_name = node.join_right_keys()[0].copy()
    if left_name not in left.columns() or right_name not in right.columns():
        return None
    var left_series = left.column(left_name)
    var right_series = right.column(right_name)
    if left_series.dtype() != right_series.dtype():
        return None
    var dtype = left_series.dtype()
    if dtype not in [DataType.INT32, DataType.INT64] and not (
        dtype.is_date() or dtype.is_datetime() or dtype.is_duration()
    ):
        return None
    if left.height() >= Int(Int32.max) or right.height() >= Int(Int32.max):
        return None
    comptime widths: Array[DType, 2] = [DType.int32, DType.int64]
    comptime for i in range(len(widths)):
        comptime D = widths[i]
        if dtype.physical() == DataType.of(D):
            if (
                not _native_input[D](left_series)
                or not _native_input[D](right_series)
                or not _ordered_right[D](right_series)
            ):
                return None
    # CPU key validation and right-column naming, including suffix collisions.
    var checked_tolerance = asof_key_checks(
        left_series, right_series, node.text, node.asof_tolerance
    )
    var tolerance = UInt64(0)
    if checked_tolerance[0]:
        tolerance = (
            UInt64.max if checked_tolerance[1]
            >= Int128(UInt64.max) else checked_tolerance[1].cast[DType.uint64]()
        )
    var outputs = asof_outputs(
        left,
        right,
        left_name,
        right_name,
        List[String](),
        node.text,
        node.asof_tolerance,
        node.join_suffix(),
    )
    return AsOfSearchPlan(
        left_name^,
        right_name^,
        node.text.copy(),
        node.asof_allow_exact_matches(),
        checked_tolerance[0],
        tolerance,
        left.height(),
        right.height(),
        dtype,
        outputs^,
    )
