"""Narrow admission for direct ordered-key as-of searches."""
from std.collections import Optional
from dataframe import DataFrame, Column, DataType, LazyFrame, Series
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
    var grouped: Bool
    var group_keys: List[String]
    var left_group_ids: List[Int32]
    var group_starts: List[Int32]
    var group_stops: List[Int32]
    var right_order: List[Int]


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


def _pair_id(first: Int32, second: Int32) -> Int:
    # Each first component owns a disjoint block of 2^32 signed Int keys.
    return Int(first) * 4294967296 + (Int(second) - Int(Int32.min))


def _ordered_groups[
    D: DType
](right_group: Series, second: Series, right_key: Series) raises -> Bool:
    # Validate only the per-group order during support and placement probes.
    ref groups = right_group._data[Column[Int32]]
    ref other = second._data[Column[Int32]]
    ref keys = right_key._data[Column[Scalar[D]]]
    if groups.null_count() or other.null_count() or keys.null_count():
        return False
    var previous = Dict[Int, Int]()
    for row in range(len(groups)):
        var group = _pair_id(groups._get(row), other._get(row))
        if group in previous and keys._get(row) < keys._get(previous[group]):
            return False
        previous[group] = row
    return True


def index_asof_groups(
    mut plan: AsOfSearchPlan, left: DataFrame, right: DataFrame
) raises:
    # A stable counting scatter keeps the original duplicate order. Only
    # execution needs the right permutation and one group ID per probe.
    var first = plan.group_keys[0].copy()
    var second = plan.group_keys[len(plan.group_keys) - 1].copy()
    var left_group = left.column(first).rechunk()
    var right_group = right.column(first).rechunk()
    var left_second = left.column(second).rechunk()
    var right_second = right.column(second).rechunk()
    ref other = right_second._data[Column[Int32]]
    ref probes = left_second._data[Column[Int32]]
    var ids = Dict[Int, Int]()
    ref groups = right_group._data[Column[Int32]]
    for row in range(len(groups)):
        var group = _pair_id(groups._get(row), other._get(row))
        if group not in ids:
            ids[group] = len(plan.group_stops)
            plan.group_stops.append(0)
        plan.group_stops[ids[group]] += 1
    var offset = Int32(0)
    for i in range(len(plan.group_stops)):
        var size = plan.group_stops[i]
        plan.group_starts.append(offset)
        plan.group_stops[i] = offset
        offset += size
    plan.right_order = List[Int](length=len(groups), fill=0)
    for row in range(len(groups)):
        var group = ids[_pair_id(groups._get(row), other._get(row))]
        plan.right_order[Int(plan.group_stops[group])] = row
        plan.group_stops[group] += 1
    ref values = left_group._data[Column[Int32]]
    plan.left_group_ids = List[Int32](length=len(values), fill=-1)
    for row in range(len(values)):
        if values._valid(row) and probes._valid(row):
            var group = _pair_id(values._get(row), probes._get(row))
            if group in ids:
                plan.left_group_ids[row] = Int32(ids[group])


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
        or node.asof_group_count() > 2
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
            if not _native_input[D](left_series) or not _native_input[D](
                right_series
            ):
                return None
    var grouped = node.asof_group_count() > 0
    var by = List[String]()
    if grouped:
        for i in range(node.asof_group_count()):
            var name = node.asof_group(i).copy()
            if name not in left.columns() or name not in right.columns():
                return None
            var lhs = left.column(name)
            var rhs = right.column(name).rechunk()
            if (
                lhs.dtype() != DataType.INT32
                or rhs.dtype() != DataType.INT32
                or not _native_input[DType.int32](lhs)
                or not rhs._data.isa[Column[Int32]]()
            ):
                return None
            by.append(name.copy())
        var right_group = right.column(by[0]).rechunk()
        var second = right.column(by[len(by) - 1]).rechunk()
        var right_search_key = right_series.rechunk()
        var accepted_groups = False
        comptime widths: Array[DType, 2] = [DType.int32, DType.int64]
        comptime for i in range(len(widths)):
            comptime D = widths[i]
            if dtype.physical() == DataType.of(D):
                accepted_groups = _ordered_groups[D](
                    right_group, second, right_search_key
                )
        if not accepted_groups:
            return None
    else:
        comptime widths: Array[DType, 2] = [DType.int32, DType.int64]
        comptime for i in range(len(widths)):
            comptime D = widths[i]
            if dtype.physical() == DataType.of(D):
                if not _ordered_right[D](right_series):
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
        by,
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
        grouped,
        by^,
        List[Int32](),
        List[Int32](),
        List[Int32](),
        List[Int](),
    )
