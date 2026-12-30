"""Admission for temporal reductions and indexed order statistics."""
from .accelerator.gpu.target import METAL_SIMD32
from .accelerator.gpu.short_window import SHORT_WINDOW
from dataframe import DataType, LazyFrame, Series
from dataframe.expr import (
    COL,
    ROLLING_SUM_BY,
    ROLLING_MEAN_BY,
    ROLLING_MIN_BY,
    ROLLING_MAX_BY,
    ROLLING_STD_BY,
    ROLLING_VAR_BY,
    ROLLING_QUANTILE_BY,
    ROLLING_RANK_BY,
    rolling_options,
)
from dataframe.window_quantile import _method_code, rank_method_code
from dataframe.lazy import SCAN_FRAME, SELECT
from dataframe.kernels.temporal import Offset, ZonedOffset
from dataframe.time.temporal import zone_of
from .rolling_clock import RollingCalendar
from dataframe.time.windows import (
    positive_period,
    closed_sides,
    negate_period,
    _position,
)
from dataframe.storage.column import Column
from .rolling_extrema_plan import order_values_supported
from .row_filter_plan import _physical_predicate_buffers
from .row_selection_layout import row_scan_frame


comptime _MAX_ROLLING_BY_WINDOW = 4096
comptime _MAX_ROLLING_BY_SCAN_PAIRS = 32_000_000


@fieldwise_init
struct RollingByPlan(Copyable, Movable):
    var source: String
    var index: String
    var output: String
    var op: Int
    var offset: Int64
    var calendar: Optional[RollingCalendar]
    var min_samples: Int
    var ddof: Int
    var quantile: Float64
    var method: Int
    var closed_left: Bool
    var closed_right: Bool
    var rows: Int
    var order_width: Int
    var tree_width: Int
    var preceding: Int
    var following: Int


def plan_rolling_by(region: LazyFrame) raises -> Optional[RollingByPlan]:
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
    if len(nodes) != 3:
        return None
    ref value = nodes[0]
    ref by = nodes[1]
    ref op = nodes[2]
    if (
        value.op != COL
        or by.op != COL
        or op.op
        not in [
            ROLLING_SUM_BY,
            ROLLING_MEAN_BY,
            ROLLING_MIN_BY,
            ROLLING_MAX_BY,
            ROLLING_STD_BY,
            ROLLING_VAR_BY,
            ROLLING_QUANTILE_BY,
            ROLLING_RANK_BY,
        ]
        or op.left != 0
        or op.right != 1
        or op.floating < 0
        or op.min_count < 0
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if value.text not in frame.columns() or by.text not in frame.columns():
        return None
    var source = frame.column(value.text)
    var index = frame.column(by.text)
    var dtype = index.dtype()
    var quantile_mode = op.op == ROLLING_QUANTILE_BY
    var rank_mode = op.op == ROLLING_RANK_BY
    var ordered = quantile_mode or rank_mode
    var extrema = op.op in [ROLLING_MIN_BY, ROLLING_MAX_BY]
    if ordered or extrema:
        if not order_values_supported(source, rank_mode):
            return None
    elif source.dtype() != DataType.INT32 or source.is_chunked():
        return None
    if (
        not (dtype.is_date() or dtype.is_datetime())
        or len(source) != len(index)
        or len(source) >= Int(Int32.max)
        or index.is_chunked()
    ):
        return None
    positive_period(op.text)
    if len(source) > 65536 and not ordered and not extrema:
        return None
    var sides = closed_sides(
        rolling_options(op).closed if quantile_mode or rank_mode else op.text2
    )
    if rank_mode and not sides[1]:
        return None
    if len(index) and index.null_count() != 0:
        return None
    var times = index.with_dtype(DataType.INT64)
    if len(times) and not _physical_predicate_buffers(times):
        return None
    ref clock = times._data[Column[Int64]]
    for row in range(1, len(times)):
        if clock._get(row) < clock._get(row - 1):
            return None
    var period = negate_period(op.text)
    var zoned = dtype.is_datetime() and dtype.time_zone().byte_length() > 0
    var shifted = Offset.unused(dtype)
    var local = ZonedOffset.unused(dtype)
    if zoned:
        local = ZonedOffset(dtype, period)
    else:
        shifted = Offset(dtype, period)
    # Negative shifts are elapsed ticks. Positive shifts are whole Date
    # months. Zero selects a second plane of per-row calendar starts.
    var shift = local.ticks if zoned else shifted.ticks
    var months = local.months if zoned else shifted.months
    if months > 0 or months < -(Int64(1) << 60):
        return None
    var calendar = Optional[RollingCalendar]()
    if months and dtype.is_date() and not shift:
        shift = -months
    elif months or local.days:
        shift = 0
        calendar = RollingCalendar(
            shifted.copy(), local^, zone_of(dtype), dtype.name() + ":" + op.text
        )
    elif shift >= 0:
        return None
    elif zoned:
        # Validate the zone even for a fixed duration, as on the CPU.
        _ = zone_of(dtype)
    var rows = len(times)
    var lo = 0
    var hi = 0
    var scan_pairs = 0
    var widest = 0
    var preceding = 0
    var following = 0
    for row in range(rows):
        var tick = clock._get(row)
        var start_wide: Int128
        if calendar or months:
            try:
                start_wide = Int128(
                    calendar.value().apply(tick) if calendar else shifted.apply(
                        tick
                    )
                )
            except:
                return None
        else:
            start_wide = Int128(tick) + Int128(shift)
        if start_wide < Int128(Int64.min) or start_wide > Int128(Int64.max):
            return None
        if sides[1] and tick == Int64.max:
            return None
        var start = Int64(start_wide)
        if start >= tick:
            return None
        var below = start if sides[0] else start + 1
        var until = tick + 1 if sides[1] else tick
        # A repeated local hour or a shorter destination month can move
        # the start backwards. Recompute the halo from the earlier row.
        if calendar and lo and clock._get(lo - 1) >= below:
            lo = _position(clock._ptr(), 0, lo, below)
        while lo < rows and clock._get(lo) < below:
            lo += 1
        hi = max(hi, lo)
        while hi < rows and clock._get(hi) < until:
            hi += 1
        var span = hi - lo
        if ordered or extrema:
            widest = max(widest, span)
            if span:
                # Equal timestamps can put the last required value to
                # the right of the output row even for trailing windows.
                preceding = max(preceding, row - lo)
                following = max(following, hi - row - 1)
                scan_pairs += span
            continue
        if span > _MAX_ROLLING_BY_WINDOW:
            return None
        scan_pairs += span
        if scan_pairs > _MAX_ROLLING_BY_SCAN_PAIRS:
            return None
    var tree_width = 0
    if extrema and (
        source.dtype() != DataType.INT32
        or source.is_chunked()
        or rows > 65536
        or widest > _MAX_ROLLING_BY_WINDOW
        or scan_pairs > _MAX_ROLLING_BY_SCAN_PAIRS
    ):
        tree_width = max(widest, 1)
    if (
        not ordered
        and not tree_width
        and len(source)
        and not _physical_predicate_buffers(source)
    ):
        return None
    var quantile = Float64(0.5)
    var method = 0
    if quantile_mode:
        var options = rolling_options(op)
        quantile = options.quantile
        if not (quantile >= 0.0 and quantile <= 1.0):
            return None
        method = _method_code(options.method)
    elif rank_mode:
        var options = rolling_options(op)
        method = rank_method_code(options.rank_method)
        if method == 4 and not options.seed:
            return None
    # Native orders use the largest observed span to choose between
    # local selection and the full index.
    var order_width = 0
    if ordered and (
        widest > SHORT_WINDOW
        or rows > 65536
        or source.dtype() != DataType.INT32
        or source.is_chunked()
        or (rank_mode and method == 4)
    ):
        if widest > SHORT_WINDOW and (
            not METAL_SIMD32
            or (rank_mode and method == 3 and rows > Int(Int32.max) // 3)
        ):
            return None
        order_width = max(widest, 1)
    var cap = max(rows + 1, 65537)
    var min_samples = cap if op.floating >= Float64(cap) else Int(op.floating)
    return RollingByPlan(
        value.text.copy(),
        by.text.copy(),
        expr._name.copy(),
        op.op,
        shift,
        calendar^,
        min_samples,
        op.min_count,
        quantile,
        method,
        sides[0],
        sides[1],
        rows,
        order_width,
        tree_width,
        preceding,
        following,
    )
