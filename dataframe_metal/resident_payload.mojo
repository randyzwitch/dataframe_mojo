"""Read a bounded projection in the order of device selection tickets."""
from std.sys import size_of
from std.memory import Pointer
from max.gpu.host import DeviceBuffer
from dataframe import Column, DataType, Series
from dataframe.storage.boolean import BoolColumn
from .accelerator.gpu.query_scope import Scope
from .group_finish import _float_group_key
from .accelerator.gpu.erased_input import resident_view, _native_view
from .accelerator.gpu.ranked_values import ranked_values
from .accelerator.gpu.typed_storage import (
    NativeColumnAny,
    NativeColumn,
    _NativeReservation,
)


def gather_selected_into[
    D: DType
](
    scope: Scope,
    owner: NativeColumnAny,
    ids: DeviceBuffer[DType.uint32],
    count: Int,
    destination: Pointer[Scalar[D], MutAnyOrigin],
) raises -> List[UInt8]:
    """Gather into caller-owned, already reserved storage and return validity."""
    if count < 1 or count > 65536 or count > owner.length or count > len(ids):
        raise Error("Invalid resident selection count")
    var ctx = scope.context()
    var size = size_of[Scalar[D]]()
    var total = (size + 1) * count
    var reservation = _NativeReservation(
        scope, total + count, owned=total, staging=count
    )
    var data = ctx.enqueue_create_buffer[D](count)
    var bytes = data.create_sub_buffer[DType.uint8](0, count * size)
    var mask = ctx.enqueue_create_buffer[DType.uint8](count)
    var packed = owner.is_packed_bool()
    var source = resident_view(owner, mask) if packed else _native_view[D](
        owner._storage[NativeColumn[D]], mask, 0
    )
    var flags = List[UInt8](length=count, fill=0)
    try:
        ctx.enqueue_function[ranked_values](
            ids,
            source.values,
            source.bits,
            UInt32(source.rows),
            UInt32(count),
            UInt32(0 if packed else size),
            UInt32(source.value_bit_offset),
            UInt64(source.bit_offset),
            UInt32(source.nullable),
            bytes,
            mask,
            grid_dim=(count + 127) // 128,
            block_dim=128,
        )
        scope.record_launches()
        scope.enqueue_download(ctx, data, destination)
        scope.enqueue_download(ctx, mask, flags.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (reservation^, data^, bytes^, mask^, source^, flags^)
        raise error^
    _ = (reservation^, data^, bytes^, mask^, source^)
    return flags^


def _gather[
    D: DType
](
    scope: Scope,
    owner: NativeColumnAny,
    field: Series,
    ids: DeviceBuffer[DType.uint32],
    count: Int,
    group_key: Bool,
) raises -> Series:
    var size = size_of[Scalar[D]]() * count
    _ = scope.check(2 * (size + count))
    var hold = _NativeReservation(scope, size, staging=size)
    var values = List[Scalar[D]](length=count, fill=0)
    var flags = gather_selected_into[D](
        scope, owner, ids, count, values.unsafe_ptr()
    )
    _ = hold^
    var packed = owner.is_packed_bool()
    var valid = List[Bool](capacity=count)
    for flag in flags:
        if flag > 1:
            raise Error("Invalid resident ranked payload position")
        valid.append(flag != 0)
    comptime if D == DType.uint8:
        if packed:
            var bools = List[Bool](capacity=count)
            for v in values:
                bools.append(v != 0)
            var booleans = Series(field.name(), BoolColumn(bools^, valid))
            booleans._field_metadata = field._field_metadata.copy()
            return booleans^
    if group_key:
        # Every distinct non-null code has a representative. Check these
        # before restoring a logical dtype that would dereference codes.
        comptime if D == DType.uint8 or D == DType.uint16 or D == DType.uint32:
            if owner.logical.is_categorical():
                var labels = owner.logical.dictionary()
                for i in range(count):
                    if valid[i] and Int(values[i]) >= len(labels[]):
                        raise Error("Categorical code outside its dictionary")
                    comptime if D == DType.uint32:
                        if valid[i] and labels[].canonical:
                            values[i] = (
                                labels[].canonical[Int(values[i])].cast[D]()
                            )
        comptime if D.is_floating_point():
            for i in range(count):
                if valid[i]:
                    values[i] = _float_group_key[D](values[i])
    var result = Series(field.name(), Column[Scalar[D]](values^, valid))
    if result.dtype() != field.dtype():
        result = result.with_dtype(field.dtype())
    result._field_metadata = field._field_metadata.copy()
    return result^


def read_selected(
    scope: Scope,
    owner: NativeColumnAny,
    field: Series,
    ids: DeviceBuffer[DType.uint32],
    count: Int,
    *,
    group_key: Bool = False,
) raises -> Series:
    if count == 0:
        return field.copy()
    if count < 0 or count > 65536 or count > owner.length or count > len(ids):
        raise Error("Invalid resident selection count")
    comptime types: Array[DType, 11] = [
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
    comptime for j in range(len(types)):
        comptime D = types[j]
        if owner._storage.isa[NativeColumn[D]]():
            return _gather[D](scope, owner, field, ids, count, group_key)
    raise Error("Unsupported resident ranked payload")
