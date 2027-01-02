"""Paged Metal scans for overlapping time windows."""
from std.time import perf_counter_ns
from max.gpu.host import DeviceBuffer
from dataframe import Series
from .accelerator.gpu.dynamic_ranges import PREFIX_BLOCK, scan_time_tiles
from .accelerator.gpu.packed_bool_input import place_packed_bool
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.reduction_inputs import _place, HandoffTimings
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation, NativeColumnAny
from .row_filter_plan import _physical_predicate_buffers


def _range_input[
    dtype: DType, packed_bool: Bool
](
    scope: Scope,
    piece: Series,
    zero_copy: Bool,
    mut owners: List[NativeColumnAny],
) raises -> Tuple[
    DeviceBuffer[dtype], DeviceBuffer[DType.uint8], UInt64, UInt64, UInt32
]:
    var ctx = scope.context()
    var data: DeviceBuffer[dtype]
    var bitmap: DeviceBuffer[DType.uint8]
    var value_offset: UInt64
    var bit_offset: UInt64
    var nullable: UInt32
    comptime if packed_bool:
        var views = place_packed_bool(
            piece,
            scope,
            zero_copy and _physical_predicate_buffers(piece),
            owners,
            True,
        )
        ref view = views[0]
        data = rebind[DeviceBuffer[dtype]](view.values.copy())
        bitmap = view.bits.copy()
        value_offset = UInt64(view.value_bit_offset)
        bit_offset = UInt64(view.bit_offset)
        nullable = UInt32(view.nullable)
    else:
        var input = _place[dtype](scope, piece, zero_copy)
        var bits = input.validity()
        data = input.values()
        bitmap = bits.take() if bits else ctx.enqueue_create_buffer[
            DType.uint8
        ](1)
        value_offset = UInt64(input.value_offset)
        bit_offset = UInt64(input.validity_bit_offset)
        nullable = UInt32(input.has_validity())
        owners.append(NativeColumnAny(input))
    return (data^, bitmap^, value_offset, bit_offset, nullable)


def _scan_page[
    dtype: DType, packed_bool: Bool
](
    scope: Scope,
    piece: Series,
    zero_copy: Bool,
    mut prefix: List[Int128],
    mut times: HandoffTimings,
) raises:
    comptime if not METAL_TARGET:
        raise Error("Time prefixes require Metal")
    else:
        comptime out = DType.uint16 if packed_bool else DType.int64
        comptime stride = 2 if dtype == DType.int64 or dtype == DType.uint64 else 1
        comptime dummy = 0 if packed_bool else 1
        var started = Int(perf_counter_ns())
        var ctx = scope.context()
        var size = len(piece)
        var bytes = size * stride * (2 if packed_bool else 8)
        var hold = _NativeReservation(
            scope, 2 * bytes + dummy, owned=bytes + dummy, staging=bytes
        )
        var owners = List[NativeColumnAny]()
        var data, bitmap, value_offset, bit_offset, nullable = _range_input[
            dtype, packed_bool
        ](scope, piece, zero_copy, owners)
        var output = ctx.enqueue_create_buffer[out](size * stride)
        var local = List[Scalar[out]](length=size * stride, fill=0)
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        try:
            ctx.enqueue_function[scan_time_tiles[dtype, out, packed_bool]](
                data,
                bitmap,
                UInt32(size),
                value_offset,
                bit_offset,
                nullable,
                output,
                grid_dim=(size + PREFIX_BLOCK - 1) // PREFIX_BLOCK,
                block_dim=PREFIX_BLOCK,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, local.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (owners^, data^, bitmap^, output^, hold^, local^)
            raise error^
        _ = (owners^, data^, bitmap^, output^, hold^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        for start in range(0, size, PREFIX_BLOCK):
            var carry = prefix[len(prefix) - 1]
            for i in range(start, min(start + PREFIX_BLOCK, size)):
                var word = Int64(local[i * stride + stride - 1])
                var total = Int128(word >> 8)
                comptime if stride == 2:
                    total = (total << 32) + Int128(local[2 * i])
                # At most 65,536 rows. The low 32 bits hold the valid
                # count, leaving room for even a prefix of UInt64.max.
                prefix.append(carry + (total << 32) + Int128(word & 255))
        times.finish_ns += Int(perf_counter_ns()) - started


def time_prefix[
    dtype: DType, packed_bool: Bool
](
    scope: Scope, source: Series, zero_copy: Bool, mut times: HandoffTimings
) raises -> List[Int128]:
    var live, _, budget = scope.info()
    var size = len(source)
    if budget >= 0:
        var available = budget - live
        # Include output staging, both packed maps or a native input
        # with validity and a dummy byte. The reservation checks one row.
        comptime if packed_bool:
            size = max(
                1,
                available // 36 * 8 if available
                >= 36 else (available - 4) // 4,
            )
        else:
            size = max(
                1,
                (available - 1)
                // (
                    41 if source.dtype().bit_width()
                    == 64 else 17 + source.dtype().bit_width() // 8
                ),
            )
    var prefix = List[Int128](capacity=len(source) + 1)
    prefix.append(0)
    var start = 0
    while start < len(source):
        var count = min(size, len(source) - start)
        var piece = source.slice(start, count)
        _scan_page[dtype, packed_bool](
            scope, piece, zero_copy and budget < 0, prefix, times
        )
        start += count
    return prefix^
