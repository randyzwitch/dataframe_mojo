"""Restricted standalone fixed-row integer rolling extrema and order statistics."""
from max.gpu.globals import WARP_SIZE
from dataframe import DataType, LazyFrame
from .row_rolling_plan import ROW_INTEGER_TYPES, _native_input
from dataframe.expr import (
    COL,
    ROLLING_MIN,
    ROLLING_MAX,
    ROLLING_QUANTILE,
    ROLLING_RANK,
    rolling_options,
)
from dataframe.lazy import SCAN_FRAME, SELECT
from .row_selection_layout import row_scan_frame


@fieldwise_init
struct RollingExtremaPlan(Copyable, Movable):
    var column: String
    var output: String
    var width: Int
    var needed: Int
    var center: Bool
    var minimum: Bool
    var quantile: Float64
    var method: String
    var rank: String

    def uses_index(self) -> Bool:
        return self.width > (255 if self.method or self.rank else 128)


def plan_rolling_extrema(
    region: LazyFrame,
) raises -> Optional[RollingExtremaPlan]:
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
    ref expression = root.exprs[0]
    if len(expression._nodes) != 2:
        return None
    ref source = expression._nodes[0]
    ref window = expression._nodes[1]
    if (
        source.op != COL
        or window.left != 0
        or window.op
        not in [ROLLING_MIN, ROLLING_MAX, ROLLING_QUANTILE, ROLLING_RANK]
        or window.integer < 1
        or window.integer > Int64(Int32.max)
        or window.floating < -1
        or window.floating > Float64(Int32.max)
        or Float64(Int(window.floating)) != window.floating
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if frame.height() >= Int(Int32.max) or source.text not in frame.columns():
        return None
    var series = frame.column(source.text)
    if not series.dtype().is_integer() or series.dtype().bit_width() > 64:
        return None
    comptime for i in range(len(ROW_INTEGER_TYPES)):
        comptime D = ROW_INTEGER_TYPES[i]
        if series.dtype() == DataType.of(D) and not _native_input[D](series):
            return None
    var options = rolling_options(window)
    if options.weights:
        return None
    if window.op in [ROLLING_MIN, ROLLING_MAX] and window.integer > 128:
        if series.dtype() != DataType.INT32 or WARP_SIZE != 32:
            return None
    if window.op in [ROLLING_QUANTILE, ROLLING_RANK]:
        if series.dtype() != DataType.INT32:
            return None
        if window.integer > 255 and (
            WARP_SIZE != 32
            or (
                window.op == ROLLING_RANK
                and options.rank_method == "dense"
                and frame.height() > Int(Int32.max) // 3
            )
        ):
            return None
        if window.op == ROLLING_QUANTILE:
            if not (
                0 <= options.quantile and options.quantile <= 1
            ) or options.method not in [
                "nearest",
                "lower",
                "higher",
                "midpoint",
                "linear",
                "equiprobable",
            ]:
                return None
        elif options.rank_method not in ["min", "max", "average", "dense"]:
            return None
    var needed = Int(window.integer)
    if window.floating >= 0:
        needed = Int(window.floating)
        if Float64(needed) != window.floating or needed > Int(window.integer):
            return None
    return RollingExtremaPlan(
        source.text.copy(),
        expression._name.copy(),
        Int(window.integer),
        needed,
        options.center,
        window.op == ROLLING_MIN,
        options.quantile,
        options.method if window.op == ROLLING_QUANTILE else String(),
        options.rank_method if window.op == ROLLING_RANK else String(),
    )
