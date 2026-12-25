"""Admission and calendar preparation for direct business-day projections."""
from dataframe import Column, DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    CAST,
    DT_ADD_BUSINESS_DAYS,
    DT_IS_BUSINESS_DAY,
    DT_BUSINESS_DAY_COUNT,
    STRUCT_PACK,
    struct_pack_children,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.temporal import BusinessCalendar
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct BusinessDayPlan(Copyable, Movable):
    var left: String
    var right: String
    var output: String
    var op: Int
    var per_day: Int64
    var week_mask: UInt8
    var holidays: List[Int64]


def _calendar(options: String) raises -> Tuple[UInt8, List[Int64]]:
    # The public calendar parses, filters, sorts and deduplicates holidays.
    var calendar = BusinessCalendar(options)
    var mask = UInt8(0)
    for i in range(7):
        if calendar.mask[i]:
            mask |= UInt8(1) << UInt8(i)
    return (mask, calendar.holidays.copy())


def _eligible_date_series(series: Series) raises -> Bool:
    if (
        series.is_chunked()
        or (len(series) and series.n_chunks() != 1)
        or len(series) > Int(Int32.max)
    ):
        return False
    if len(series) == 0:
        return True
    var ticks = series.with_dtype(DataType.INT64)
    return _physical_predicate_buffers(ticks)


def plan_business_day(region: LazyFrame) raises -> Optional[BusinessDayPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref root = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or root.kind != SELECT
        or root.left != 0
        or len(root.exprs) != 1
    ):
        return None
    ref expr = root.exprs[0]
    ref nodes = expr._nodes
    var frame = row_scan_frame(region, 0)
    if len(nodes) == 2:
        ref input = nodes[0]
        ref op = nodes[1]
        if (
            input.op != COL
            or op.op != DT_IS_BUSINESS_DAY
            or op.left != 0
            or op.right >= 0
            or op.extra >= 0
            or input.text not in frame.columns()
        ):
            return None
        var source = frame.column(input.text)
        var dtype = source.dtype()
        if not (dtype.is_date() or dtype.is_datetime()):
            return None
        if dtype.is_datetime() and dtype.time_zone().byte_length():
            return None
        if not _eligible_date_series(source):
            return None
        var week_mask, holidays = _calendar(op.text2)
        var per_day = (
            Int64(0) if dtype.is_date() else dtype.per_second() * 86400
        )
        return BusinessDayPlan(
            input.text.copy(),
            String(),
            expr._name.copy(),
            op.op,
            per_day,
            week_mask,
            holidays^,
        )
    if len(nodes) == 5:
        ref cast_node = nodes[2]
        ref offset = nodes[4]
        if (
            nodes[0].op != COL
            or nodes[1].op != COL
            or cast_node.op != CAST
            or cast_node.left != 1
            or cast_node.text != DataType.INT64.name()
            or nodes[3].op != STRUCT_PACK
            or offset.op != DT_ADD_BUSINESS_DAYS
            or offset.left != 3
            or offset.text2 != "1111100"
            or (offset.text != "forward" and offset.text != "backward")
            or nodes[0].text not in frame.columns()
            or nodes[1].text not in frame.columns()
        ):
            return None
        var fields = struct_pack_children(nodes[3])
        if len(fields) != 2 or fields[0] != 0 or fields[1] != 2:
            return None
        var dates = frame.column(nodes[0].text)
        var amounts = frame.column(nodes[1].text)
        if (
            dates.dtype() != DataType.DATE
            or amounts.dtype() != DataType.INT64
            or not _eligible_date_series(dates)
            or not _eligible_date_series(amounts)
        ):
            return None
        for series in [dates^, amounts^]:
            if not len(series):
                continue
            ref column = series._data[Column[Int64]]
            for row in range(len(series)):
                if column._get(row) < Int64(Int32.min) or column._get(
                    row
                ) > Int64(Int32.max):
                    return None
        return BusinessDayPlan(
            nodes[0].text.copy(),
            nodes[1].text.copy(),
            expr._name.copy(),
            offset.op,
            0,
            UInt8(31 if offset.text == "forward" else 0),
            List[Int64](),
        )
    if len(nodes) != 4:
        return None
    ref left = nodes[0]
    ref right = nodes[1]
    ref pack = nodes[2]
    ref op = nodes[3]
    if (
        left.op != COL
        or right.op != COL
        or pack.op != STRUCT_PACK
        or op.op != DT_BUSINESS_DAY_COUNT
        or op.left != 2
        or op.right >= 0
        or op.extra >= 0
        or left.text not in frame.columns()
        or right.text not in frame.columns()
    ):
        return None
    var children = struct_pack_children(pack)
    if len(children) != 2 or children[0] != 0 or children[1] != 1:
        return None
    var a = frame.column(left.text)
    var b = frame.column(right.text)
    if (
        a.dtype() != DataType.DATE
        or b.dtype() != DataType.DATE
        or len(a) != len(b)
        or not _eligible_date_series(a)
        or not _eligible_date_series(b)
    ):
        return None
    var week_mask, holidays = _calendar(op.text2)
    return BusinessDayPlan(
        left.text.copy(),
        right.text.copy(),
        expr._name.copy(),
        op.op,
        0,
        week_mask,
        holidays^,
    )
