"""Standalone fixed-row numeric extrema and native rolling order statistics."""
from .accelerator.gpu.target import METAL_SIMD32
from .accelerator.gpu.short_window import SHORT_WINDOW
from dataframe import BoolColumn, DataType, LazyFrame, Series
from .general_sort_plan import SORT_DTYPES
from .row_rolling_plan import _native_input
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
    var dtype: DataType
    var seed: Optional[Int]

    def uses_order_keys(self) -> Bool:
        return (Bool(self.method) or Bool(self.rank)) and (
            self.width > 255
            or self.dtype != DataType.INT32
            or self.rank == "random"
        )

    def uses_tree(self) -> Bool:
        return (
            not self.method
            and not self.rank
            and (not self.dtype.is_integer() or self.dtype.bit_width() > 64)
        )

    def uses_edges(self) -> Bool:
        return (
            self.width > 128
            and not self.method
            and not self.rank
            and not self.uses_tree()
        )


def order_values_supported(source: Series, rank: Bool) raises -> Bool:
    var dtype = source.dtype()
    if rank and dtype == DataType.BOOL:
        for part in source.chunks():
            if len(part):
                if not part._data.isa[BoolColumn]():
                    return False
                ref values = part._data[BoolColumn]
                if values._data.repeats() or values._bits.repeats():
                    return False
        return True
    if not dtype.is_numeric() and not (rank and dtype.is_temporal()):
        return False
    comptime for i in range(len(SORT_DTYPES)):
        comptime D = SORT_DTYPES[i]
        if dtype.physical() == DataType.of(D):
            return _native_input[D](source)
    return False


def order_output(dtype: DataType) -> DataType:
    if dtype == DataType.FLOAT32 or dtype.is_decimal():
        return dtype
    return DataType.FLOAT64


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
    if not order_values_supported(series, window.op == ROLLING_RANK):
        return None
    var options = rolling_options(window)
    if options.weights:
        return None
    if window.op in [ROLLING_QUANTILE, ROLLING_RANK]:
        if (
            window.integer > SHORT_WINDOW
            and (
                window.integer > 255
                or series.dtype() != DataType.INT32
                or options.rank_method == "random"
            )
            and (
                not METAL_SIMD32
                or (
                    window.op == ROLLING_RANK
                    and options.rank_method == "dense"
                    and frame.height() > Int(Int32.max) // 3
                )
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
        elif options.rank_method == "random":
            if not options.seed:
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
        series.dtype(),
        options.seed.copy(),
    )
