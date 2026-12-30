"""Calendar starts for Metal time windows with nonuniform tick offsets."""
from dataframe import Column, Series
from dataframe.kernels.temporal import Offset, ZonedOffset
from dataframe.time.timezone import TimeZone
from .accelerator.gpu.query_scope import Scope, checked_mul
from .accelerator.gpu.reduction_inputs import _place
from .accelerator.gpu.typed_storage import NativeColumn, _NativeReservation


@fieldwise_init
struct RollingCalendar(Copyable, Movable):
    var naive: Offset
    var local: ZonedOffset
    var zone: TimeZone
    var key: String

    def apply(self, tick: Int64) raises -> Int64:
        if self.local.months or self.local.days:
            return self.local.apply(tick, self.zone)
        return self.naive.apply(tick)


def place_clock(
    scope: Scope,
    ticks: Series,
    zero_copy: Bool,
    calendar: Optional[RollingCalendar],
) raises -> NativeColumn[DType.int64]:
    """The first n words are sorted instants. An optional second n are starts."""
    if not calendar:
        return _place[DType.int64](scope, ticks, zero_copy)
    var n = len(ticks)
    # Check both device planes and the temporary host plane before
    # computing any lower keys. Tiled calls only stage the current halo.
    _ = scope.check(checked_mul(n, 24))
    var size = checked_mul(n, 8)
    var staging = _NativeReservation(scope, size, staging=size)
    ref clock = ticks._data[Column[Int64]]
    var starts = List[Int64](capacity=n)
    for row in range(n):
        starts.append(calendar.value().apply(clock._get(row)))
    var combined = Series._from_chunks(
        [Series("clock", clock.copy()), Series("clock", Column[Int64](starts^))]
    )
    # Upload both chunks synchronously. The temporary plane cannot back
    # a page mapping after this function returns.
    var placed = _place[DType.int64](scope, combined, False)
    _ = (combined^, staging^)
    return placed^
