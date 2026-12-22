"""Share repeated Metal mappings of the same live, page-aligned host range."""
from max.gpu.host import DeviceBuffer
from std.collections import Dict
from std.ffi import external_call
from std.memory import Pointer
from std.sys import size_of
from dataframe import Column, DataType, Series
from .numeric_view import NumericView
from .query_scope import Scope, checked_add, checked_mul
from .typed_storage import _NativeReservation, coalesced_native_chunks


struct NativePageInputs(Movable):
    # All byte windows retain their original columns through the GPU drain.
    # Only equal whole-page ranges share a buffer and its query reservation.
    var page: Int
    var indices: Dict[Tuple[Int, Int], Int]
    var buffers: List[DeviceBuffer[DType.uint8]]
    var reservations: List[_NativeReservation]

    def __init__(out self):
        self.page = Int(external_call["getpagesize", Int32]())
        self.indices = Dict[Tuple[Int, Int], Int]()
        self.buffers = List[DeviceBuffer[DType.uint8]]()
        self.reservations = List[_NativeReservation]()

    def _map(
        mut self, scope: Scope, address: Int, count: Int
    ) raises -> Tuple[DeviceBuffer[DType.uint8], Int]:
        var offset = address % self.page
        var base = address - offset
        var length = (
            checked_add(checked_add(offset, count), self.page - 1)
            // self.page
            * self.page
        )
        var key = (base, length)
        var index = self.indices.get(key, -1)
        if index < 0:
            var reservation = _NativeReservation(scope, length, mapped=length)
            var mapped = scope.context().wrap_host_memory[DType.uint8](
                Pointer[UInt8, MutAnyOrigin](unsafe_from_address=base),
                length,
            )
            index = len(self.buffers)
            self.buffers.append(mapped^)
            self.reservations.append(reservation^)
            self.indices[key] = index
        return (self.buffers[index].copy(), offset)

    def _views[
        D: DType
    ](
        mut self, source: Series, scope: Scope, empty: DeviceBuffer[DType.uint8]
    ) raises -> Optional[List[NumericView]]:
        var parts = coalesced_native_chunks[D](source)
        comptime width = size_of[Scalar[D]]()
        # Leave the native upload fallback available for unaligned storage.
        for part in parts:
            if not part._data.isa[Column[Scalar[D]]]():
                return None
            if Int(part._data[Column[Scalar[D]]].unsafe_values()) % width:
                return None
        var result = List[NumericView](capacity=len(parts))
        for part in parts:
            ref col = part._data[Column[Scalar[D]]]
            var size = checked_mul(len(col), width)
            var values = self._map(scope, Int(col.unsafe_values()), size)
            var nullable = col.null_count() > 0
            var bits = empty.copy()
            var offset = 0
            if nullable:
                var bit = col.validity_offset()
                var address = Int(col.unsafe_validity().unsafe_offset(bit // 8))
                var count = checked_add(checked_add(bit % 8, len(col)), 7) // 8
                var validity = self._map(scope, address, count)
                bits = validity[0].copy()
                offset = validity[1] * 8 + bit % 8
            comptime tag = 0 if D == DType.int32 else (
                1 if D == DType.int64 else 2
            )
            result.append(
                NumericView(
                    values[0].create_sub_buffer[DType.uint8](values[1], size),
                    bits^,
                    offset,
                    len(col),
                    tag,
                    nullable,
                )
            )
        return result^

    def views(
        mut self, source: Series, scope: Scope, empty: DeviceBuffer[DType.uint8]
    ) raises -> Optional[List[NumericView]]:
        if source.dtype() == DataType.INT32:
            return self._views[DType.int32](source, scope, empty)
        if source.dtype() == DataType.INT64:
            return self._views[DType.int64](source, scope, empty)
        if source.dtype() == DataType.FLOAT32:
            return self._views[DType.float32](source, scope, empty)
        return None
