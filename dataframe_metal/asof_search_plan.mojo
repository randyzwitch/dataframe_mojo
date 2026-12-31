"""Plan direct as-of searches and prepare stable partitions for Metal."""
from std.collections import Optional
from std.memory import bitcast
from dataframe import DataFrame, Column, DataType, LazyFrame, Series
from dataframe.lazy import ASOF, SCAN_FRAME
from .row_selection_layout import row_scan_frame
from .row_rolling_plan import _native_input
from dataframe.query_execution.asof_sink import asof_outputs
from dataframe.asof import asof_buckets, asof_key_checks
from dataframe.categorical import unify
from dataframe.kernels.hashing import encode_rows


comptime ASOF_TYPES: Array[DType, 11] = [
    DType.int8,
    DType.int16,
    DType.int32,
    DType.int64,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
    DType.float16,
    DType.float32,
    DType.float64,
]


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
    var indexed: Bool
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
            comptime if D.is_floating_point():
                if have and previous != previous and current == current:
                    return False
            previous = current
            have = True
    return True


def _number_groups(
    mut plan: AsOfSearchPlan, left: DataFrame, right: DataFrame
) raises -> Tuple[List[Int], Int]:
    if not plan.group_keys:
        plan.left_group_ids = List[Int32](length=plan.rows, fill=0)
        return (List[Int](), 1)
    # Match the CPU sink's label unification and row equality. Only the
    # execution path constructs IDs, stable buckets and a row permutation.
    var stacked = List[Series]()
    for name in plan.group_keys:
        var lhs = left.column(name)
        var rhs = right.column(name)
        if lhs.dtype().is_categorical() or rhs.dtype().is_categorical():
            unify(lhs, rhs)
        # Encode build rows first. Dense first-occurrence IDs then keep
        # left-only groups out of the bounds uploaded to the device.
        stacked.append(rhs.append(lhs))
    var keys = encode_rows(stacked, False)
    var right_ids = List[Int](capacity=plan.right_rows)
    var groups = 1
    for row in range(plan.right_rows):
        # Bucket zero holds unmatchable right tuples. No probe can
        # reach it, even if all the right grouping values are missing.
        var group = keys.ids[row] + 1
        right_ids.append(group)
        groups = max(groups, group + 1)
    for row in range(plan.rows):
        var group = keys.ids[plan.right_rows + row] + 1
        plan.left_group_ids.append(
            Int32(group) if 0 < group and group < groups else Int32(-1)
        )
    return (right_ids^, groups)


def index_asof_groups(
    mut plan: AsOfSearchPlan, left: DataFrame, right: DataFrame
) raises:
    var numbered = _number_groups(plan, left, right)
    var groups = numbered[1]
    var buckets = asof_buckets(
        right.column(plan.right_key).rechunk(),
        numbered[0],
        List[Bool](length=groups, fill=True),
        plan.strategy == "nearest",
    )
    for i in range(groups):
        plan.group_starts.append(Int32(buckets[0][i]))
        plan.group_stops.append(Int32(buckets[0][i + 1]))
    # For nearest, the CPU buckets also identify where a missing
    # timestamp interrupts a run of duplicate keys. Append optional
    # per-row limits after the group bounds for a single upload.
    for marker in buckets[2]:
        plan.group_stops.append(Int32(min(marker, Int(Int32.max))))
    plan.right_order = buckets[1].copy()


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
    if not (
        (dtype.is_integer() and dtype.bit_width() <= 64)
        or dtype in [DataType.FLOAT16, DataType.FLOAT32, DataType.FLOAT64]
        or dtype.is_date()
        or dtype.is_datetime()
        or dtype.is_duration()
    ):
        return None
    if left.height() >= Int(Int32.max) or right.height() >= Int(Int32.max):
        return None
    comptime for i in range(len(ASOF_TYPES)):
        comptime D = ASOF_TYPES[i]
        if dtype.physical() == DataType.of(D):
            if not _native_input[D](left_series) or not _native_input[D](
                right_series
            ):
                return None
    if right.height() and right_series.null_count() == right.height():
        return None
    var indexed = node.asof_group_count() > 0
    var by = List[String]()
    if indexed:
        # Combined row encoding has signed 32-bit IDs.
        if left.height() + right.height() >= Int(Int32.max):
            return None
        var left_names = left.columns()
        var right_names = right.columns()
        for i in range(node.asof_group_count()):
            var name = node.asof_group(i).copy()
            if name not in left_names or name not in right_names:
                return None
            var a = left.column(name).dtype()
            var b = right.column(name).dtype()
            if a.is_categorical() or b.is_categorical():
                if not (
                    (a.is_categorical() or a == DataType.STRING)
                    and (b.is_categorical() or b == DataType.STRING)
                ):
                    return None
            elif a != b or not (
                a.is_numeric()
                or a.is_temporal()
                or a in [DataType.STRING, DataType.BOOL]
            ):
                return None
            by.append(name.copy())
    else:
        comptime for i in range(len(ASOF_TYPES)):
            comptime D = ASOF_TYPES[i]
            if dtype.physical() == DataType.of(D):
                indexed = not _ordered_right[D](right_series)
    # CPU key validation and right-column naming, including suffix collisions.
    var checked_tolerance = asof_key_checks(
        left_series, right_series, node.text, node.asof_tolerance
    )
    var tolerance = UInt64(0)
    if checked_tolerance[0] and dtype.is_float():
        # Treat negative zero as a zero threshold. Validation already
        # excluded negative numbers and NaN.
        tolerance = bitcast[DType.uint64](checked_tolerance[2]) & UInt64(
            0x7FFFFFFFFFFFFFFF
        )
    elif checked_tolerance[0]:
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
        indexed,
        by^,
        List[Int32](),
        List[Int32](),
        List[Int32](),
        List[Int](),
    )
