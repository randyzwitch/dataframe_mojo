"""Admission for a sorted one-key merge of two native frame scans."""
from dataframe import Column, DataFrame, DataType, LazyFrame
from dataframe.lazy import SORT, CONCAT, SCAN_FRAME
from .row_selection_layout import gather_supported, row_scan_frame


comptime WIDTHS: Array[DType, 8] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
]


@fieldwise_init
struct MergeOrderedPlan(Copyable, Movable):
    var key: String
    var dtype: DataType
    var columns: List[String]
    var left_rows: Int
    var right_rows: Int
    var rows: Int


def _native_key_input[D: DType](frame: DataFrame, name: String) raises -> Bool:
    var parts = frame.column(name).chunks()
    if len(parts) > 1:
        return False
    for part in parts:
        if not len(part):
            continue
        if not part._data.isa[Column[Scalar[D]]]():
            return False
        ref values = part._data[Column[Scalar[D]]]
        if values._data.repeats() or values._bits.repeats():
            return False
    return True


def _is_sorted_key[D: DType](frame: DataFrame, name: String) raises -> Bool:
    var key = frame.column(name).numeric[D]()
    var previous_valid = False
    var have_previous = False
    var previous = Scalar[D](0)
    for row in range(frame.height()):
        var valid = key.is_valid(row)
        var value = key._get(row)
        if have_previous:
            if not valid and previous_valid:
                return False
            if valid and previous_valid and value < previous:
                return False
        previous = value
        previous_valid = valid
        have_previous = True
    return True


def plan_merge_ordered(region: LazyFrame) raises -> Optional[MergeOrderedPlan]:
    ref nodes = region._plan._nodes
    if len(nodes) != 4:
        return None
    ref left_scan = nodes[0]
    ref right_scan = nodes[1]
    ref concat = nodes[2]
    ref sort = nodes[3]
    if (
        left_scan.kind != SCAN_FRAME
        or right_scan.kind != SCAN_FRAME
        or left_scan.source_failure
        or right_scan.source_failure
        or concat.kind != CONCAT
        or concat.left != 0
        or concat.right != 1
        or sort.kind != SORT
        or sort.left != 2
        or len(sort.sort_keys()) != 1
        or len(sort.sort_options()) != 2
        or sort.sort_options()[0]
        or sort.sort_options()[1]
        or not sort.maintain_order
        or sort.sort_limit() >= 0
    ):
        return None
    var left = row_scan_frame(region, 0)
    var right = row_scan_frame(region, 1)
    if not left.height() or not right.height():
        return None
    if left.columns() != right.columns():
        return None
    for name in left.columns():
        if left.column(name).dtype() != right.column(name).dtype():
            return None
    var key_name = sort.sort_keys()[0].copy()
    if key_name not in left.columns():
        return None
    var dtype = left.column(key_name).dtype()
    if right.column(key_name).dtype() != dtype:
        return None
    if left.height() + right.height() >= Int(Int32.max):
        return None
    var columns = left.columns()
    if not gather_supported(left, columns) or not gather_supported(
        right, columns
    ):
        return None
    comptime for i in range(len(WIDTHS)):
        comptime D = WIDTHS[i]
        if dtype == DataType.of(D):
            if not _native_key_input[D](left, key_name):
                return None
            if not _native_key_input[D](right, key_name):
                return None
            if not _is_sorted_key[D](left, key_name):
                return None
            if not _is_sorted_key[D](right, key_name):
                return None
            return MergeOrderedPlan(
                key_name^,
                dtype,
                columns^,
                left.height(),
                right.height(),
                left.height() + right.height(),
            )
    return None


def merge_ordered_key(plan: MergeOrderedPlan) -> String:
    return String("stable_sorted_integer_merge:v1:") + plan.dtype.name()
