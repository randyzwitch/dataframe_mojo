"""Stable bounded ranking workspace for single-buffer device snapshots."""
from max.gpu.host import DeviceBuffer
from std.sys import size_of
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.topk import TOPK_LANES, merge_topk_runs, select_topk_runs
from .accelerator.gpu.typed_storage import _NativeReservation
from .topk_plan import MAX_TOPK
from .topk_reduce import _groups, _tile_width


struct RankBuffers(Movable):
    """Keep both ping-pong runs alive until the caller has drained its batch."""

    var keys: DeviceBuffer[DType.uint64]
    var ids: DeviceBuffer[DType.uint32]
    var _other_keys: DeviceBuffer[DType.uint64]
    var _other_ids: DeviceBuffer[DType.uint32]
    var _reservation: _NativeReservation
    var _rows: Int
    var _k: Int

    def __init__(out self, scope: Scope, rows: Int, k: Int) raises:
        if not 1 <= k <= MAX_TOPK or rows < k or rows >= Int(Int32.max):
            raise Error("Invalid resident ranking dimensions")
        var entries = _groups(rows, _tile_width(k)) * k
        var reservation = _NativeReservation(scope, entries * 24)
        var ctx = scope.context()
        self.keys = ctx.enqueue_create_buffer[DType.uint64](entries)
        self.ids = ctx.enqueue_create_buffer[DType.uint32](entries)
        self._other_keys = ctx.enqueue_create_buffer[DType.uint64](entries)
        self._other_ids = ctx.enqueue_create_buffer[DType.uint32](entries)
        self._reservation = reservation^
        self._rows = rows
        self._k = k

    def enqueue[
        D: DType
    ](
        mut self,
        values: DeviceBuffer[D],
        bits: DeviceBuffer[DType.uint8],
        descending: Bool,
        *,
        bit_offset: Int = 0,
        nullable: Bool = False,
        nulls_last: Bool = True,
        selected: Optional[DeviceBuffer[DType.uint32]] = None,
    ) raises:
        comptime if not METAL_TARGET:
            raise Error("Resident ranking requires Metal")
        else:
            if len(values) < self._rows or (
                selected and len(selected.value()) < self._rows
            ):
                raise Error("Invalid resident ranking buffer")
            if nullable and (
                bit_offset < 0 or bit_offset + self._rows > 8 * len(bits)
            ):
                raise Error("Invalid resident ranking validity")
            ref scope = self._reservation.scope
            var ctx = scope.context()
            var k = self._k
            var groups = len(self.keys) // k
            var flags = (
                UInt32(descending)
                | (UInt32(nulls_last) << 1)
                | (UInt32(nullable) << 2)
                | (UInt32(Bool(selected)) << 4)
            )
            # The merge output is unused during selection and stands in for
            # the ignored mask argument when no filter was requested.
            var raw = values.create_sub_buffer[DType.uint8](
                0, len(values) * size_of[Scalar[D]]()
            )
            comptime for width in [1, TOPK_LANES, MAX_TOPK]:
                if _tile_width(k) == width:
                    ctx.enqueue_function[select_topk_runs[D, width]](
                        raw,
                        bits,
                        selected.value() if selected else self._other_ids,
                        UInt64(0),
                        UInt32(bit_offset),
                        UInt32(0),
                        UInt32(self._rows),
                        flags,
                        UInt32(groups),
                        UInt32(k),
                        UInt32(0),
                        self.keys,
                        self.ids,
                        grid_dim=groups,
                        block_dim=TOPK_LANES,
                    )
                    scope.record_launches()
            while groups > 1:
                var merged = (groups + 1) // 2
                ctx.enqueue_function[merge_topk_runs](
                    self.keys,
                    self.ids,
                    UInt32(groups),
                    UInt32(k),
                    self._other_keys,
                    self._other_ids,
                    grid_dim=(merged * k + TOPK_LANES - 1) // TOPK_LANES,
                    block_dim=TOPK_LANES,
                )
                scope.record_launches()
                swap(self.keys, self._other_keys)
                swap(self.ids, self._other_ids)
                groups = merged
