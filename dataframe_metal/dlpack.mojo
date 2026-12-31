"""Explicit synchronous Metal imports and exports for native DLPack consumers."""

from std.ffi import OwnedDLHandle
from std.memory import Pointer
from std.os import getenv
from std.sys import CompilationTarget, size_of
from dataframe import Column, DataFrame, DataType, FeatureMatrix, Series
from dataframe.io.arrow import _at, _leak, _read, _reclaim, _span
from dataframe.io.dlpack import _Delete, _Managed
from .accelerator.gpu.query_scope import checked_mul
from .accelerator.gpu.target import METAL_TARGET, METAL_SIMD32
from .accelerator.gpu.row_selection import TICKET_BLOCK
from .resident_payload import gather_selected_into
from .resident_predicate import ResidentPredicate, resident_predicate
from .accelerator.gpu.typed_storage import NativeColumn, _NativeReservation
from .resident import ResidentFrame, _new_scope


comptime _Release = def(Int) thin abi("C") -> None


@fieldwise_init
struct _MetalOwner(Movable):
    var library: OwnedDLHandle
    var objc: OwnedDLHandle
    var reservation: _NativeReservation
    var release: _Release
    var buffer: Int
    var shape: List[Int64]
    var strides: List[Int64]

    def __deinit__(deinit self):
        # Also release on failure before ownership reaches a consumer.
        if self.buffer:
            self.release(self.buffer)


def _delete_metal(tensor: Pointer[_Managed, MutAnyOrigin]) abi("C"):
    var handle = _reclaim[_Managed](Int(tensor))
    var owner = _reclaim[_MetalOwner](handle.manager_ctx)
    _ = owner^


def _make_owner(
    var reservation: _NativeReservation,
    shape: Tuple[Int, Int],
    strides: Tuple[Int, Int],
    source: Int = 0,
) raises -> _MetalOwner:
    var library = OwnedDLHandle(
        "/System/Library/Frameworks/Metal.framework/Metal"
    )
    var objc = OwnedDLHandle("/usr/lib/libobjc.A.dylib")
    var length = reservation.bytes
    var create_device = library.get_function[Int](
        "MTLCreateSystemDefaultDevice"
    )
    var lookup = objc.get_function[Int]("sel_registerName")
    var message = objc.get_function[Int]("objc_msgSend")
    var symbol = objc.get_symbol[NoneType]("objc_release")
    if not symbol:
        raise Error("Missing Metal object release function")
    var address = Int(symbol.value())
    var release = Pointer(to=address).unsafe_bitcast[_Release]()[]
    var selector = String(
        "newBufferWithBytes:length:options:"
    ) if source else String("newBufferWithLength:options:")
    var create_buffer = lookup(selector.as_c_string_span().ptr())
    var max_name = String("maxBufferLength")
    var maximum = lookup(max_name.as_c_string_span().ptr())
    # Both the creation function and the newBuffer method return +1.
    var device = create_device()
    if not device:
        raise Error("No default Metal device for DLPack export")
    var buffer = 0
    if length:
        if length <= message(device, maximum):
            # Both allocation methods use MTLResourceStorageModeShared.
            if source:
                buffer = message(device, create_buffer, source, length, Int(0))
            else:
                buffer = message(device, create_buffer, length, Int(0))
    release(device)
    if length and not buffer:
        raise Error("Cannot allocate Metal DLPack buffer")
    return _MetalOwner(
        library^,
        objc^,
        reservation^,
        release,
        buffer,
        [Int64(shape[0]), Int64(shape[1])],
        [Int64(strides[0]), Int64(strides[1])],
    )


def _descriptor(var storage: _MetalOwner, bits: UInt8) -> Int:
    comptime assert size_of[_Managed]() == 80
    var owner = _leak(storage^)
    ref state = _at[_MetalOwner](owner)[]
    var callback: _Delete = _delete_metal
    return _leak(
        _Managed(
            1,
            2,
            owner,
            Pointer(to=callback).unsafe_bitcast[Int]()[],
            2,  # DLPACK_FLAG_BITMASK_IS_COPIED
            state.buffer,
            8,
            0,
            2,  # kDLMetal, device zero, two dimensions
            2,
            bits,
            1,
            Int(Pointer(to=state.shape[0])),
            Int(Pointer(to=state.strides[0])),
            0,
        )
    )


def export_metal_dlpack[
    D: DType
](matrix: FeatureMatrix[D], *, memory_limit_bytes: Int = -1) raises -> Int:
    """Copy into an independent MTLBuffer and transfer a versioned DLPack handle.

    Apple silicon device zero only. The caller must call the descriptor's
    deleter exactly once after all GPU use, even if it rejects the tensor.
    The producer library must remain loaded until the deleter returns.
    """
    comptime if not METAL_TARGET or not CompilationTarget.is_macos():
        raise Error("Metal DLPack export requires an Apple Metal target")
    else:
        var setting = getenv("DATAFRAME_ACCEL_DEVICE")
        if setting and Int(setting) != 0:
            raise Error("Metal DLPack export requires device zero")
        var values = matrix.values()
        var length = checked_mul(len(values), size_of[Scalar[D]]())
        var scope = _new_scope(memory_limit_bytes)
        var reservation = _NativeReservation(scope, length, output=length)
        var owner = _make_owner(
            reservation^,
            matrix.shape(),
            matrix.strides(),
            Int(values.unsafe_values()) if length else 0,
        )
        _ = values^
        return _descriptor(owner^, UInt8(8 * size_of[Scalar[D]]()))


def _export_window(
    snapshot: ResidentFrame, plan: ResidentPredicate, width: Int, matches: Int
) raises -> Int:
    # During the counting pass (width zero), only the prefix directory,
    # mask and a placeholder ticket are needed. During the second pass,
    # the final tensor is already charged. Masks expire before gathers.
    var high = min(snapshot._rows, 65536)
    var live, _, budget = snapshot._scope.info()
    if budget < 0 or not high:
        return high
    var low = 0
    var lanes = 32 if METAL_SIMD32 else 1
    var metadata = plan.metadata()
    while low < high:
        var rows = low + (high - low + 1) // 2
        var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
        var count = min(rows, matches)
        var fixed = 1 + 4 * (blocks + 2 + max(1, count)) + 8
        var masks = metadata + 4 * ((rows + lanes - 1) // lanes) * plan.masks
        var gather = count * (width + 2)
        var needed = fixed + max(masks, gather)
        if needed <= budget - live:
            low = rows
        else:
            if rows == 1:
                # A consumer may release a prior tensor between info()
                # and check(). If that freed enough space, use one row.
                _ = snapshot._scope.check(needed)
                return 1
            high = rows - 1
    return low


def _selected_length(
    snapshot: ResidentFrame, plan: ResidentPredicate
) raises -> Int:
    if not snapshot._rows:
        return 0
    var window = _export_window(snapshot, plan, 0, 0)
    var rows = 0
    for start in range(0, snapshot._rows, window):
        var size = min(window, snapshot._rows - start)
        var tickets, hold, found = snapshot._page_tickets(
            plan, start, size, 0, 0
        )
        rows += found
        _ = (tickets^, hold^)
    return rows


def _export_matches[
    D: DType
](
    snapshot: ResidentFrame,
    names: List[String],
    plan: ResidentPredicate,
    rows: Int,
    output: Pointer[Scalar[D], MutAnyOrigin],
) raises:
    var window = _export_window(snapshot, plan, size_of[Scalar[D]](), rows)
    var written = 0
    for start in range(0, snapshot._rows, window):
        var size = min(window, snapshot._rows - start)
        var tickets, hold, found = snapshot._page_tickets(
            plan, start, size, 0, rows - written
        )
        if found > rows - written:
            raise Error("Resident DLPack selection exceeded its count")
        if found:
            for i in range(len(names)):
                var source = snapshot._columns[names[i]].view(start, size)
                var flags = gather_selected_into[D](
                    snapshot._scope,
                    source,
                    tickets,
                    found,
                    output.unsafe_offset(i * rows + written),
                )
                for flag in flags:
                    if flag != 1:
                        raise Error(
                            "Metal DLPack requires valid selected values"
                        )
            written += found
        _ = (tickets^, hold^)
    if written != rows:
        raise Error("Incomplete resident DLPack selection")


def _export_columns[
    D: DType
](snapshot: ResidentFrame, names: List[String]) raises -> Int:
    var rows = snapshot._rows
    var plan = Optional[ResidentPredicate]()
    if snapshot._filters:
        plan = resident_predicate(snapshot._schema, snapshot._filters)
        if not plan:
            raise Error("Unsupported resident DLPack filter")
        rows = _selected_length(snapshot, plan.value())
    var length = checked_mul(
        checked_mul(rows, len(names)), size_of[Scalar[D]]()
    )
    ref scope = snapshot._scope
    var owner = _make_owner(
        _NativeReservation(scope, length, output=length),
        (rows, len(names)),
        (1, rows),
    )
    if length:
        # Copy straight into the shared buffer's CPU-accessible storage.
        # The output owns the bytes and does not alias any input pages.
        var lookup = owner.objc.get_function[Int]("sel_registerName")
        var message = owner.objc.get_function[Int]("objc_msgSend")
        var method = String("contents")
        var address = message(
            owner.buffer, lookup(method.as_c_string_span().ptr())
        )
        if not address:
            raise Error("Cannot access Metal DLPack output storage")
        var output = _at[Scalar[D]](address)
        if plan:
            _export_matches[D](snapshot, names, plan.value(), rows, output)
            return _descriptor(owner^, UInt8(8 * size_of[Scalar[D]]()))
        var ctx = scope.context()
        try:
            for i in range(len(names)):
                ref source = snapshot._columns[names[i]]._storage[
                    NativeColumn[D]
                ]
                var values = source.values().create_sub_buffer[D](
                    source.value_offset, rows
                )
                scope.enqueue_download(
                    ctx, values, output.unsafe_offset(i * rows)
                )
            scope.synchronize()
        except error:
            scope.synchronize()
            _ = owner^
            raise error^
    return _descriptor(owner^, UInt8(8 * size_of[Scalar[D]]()))


def export_resident_dlpack(
    snapshot: ResidentFrame, names: List[String]
) raises -> Int:
    """Copy selected non-null Float32 or Float64 values into a dense F-order tensor.

    The consumer must release the versioned handle once after its last use.
    The copy counts against the snapshot budget through that release.
    """
    comptime if not METAL_TARGET or not CompilationTarget.is_macos():
        raise Error("Metal DLPack export requires an Apple Metal target")
    else:
        var setting = getenv("DATAFRAME_ACCEL_DEVICE")
        if setting and Int(setting) != 0:
            raise Error("Metal DLPack export requires device zero")
        if not names:
            raise Error("Expected columns from a Metal snapshot")
        var dtype = snapshot._schema.column(names[0]).dtype()
        if dtype != DataType.FLOAT32 and dtype != DataType.FLOAT64:
            raise Error("Expected Float32 or Float64 columns for Metal DLPack")
        for name in names:
            if (
                name not in snapshot._columns
                or snapshot._columns[name].logical != dtype
            ):
                raise Error("Expected resident columns of the same float type")
            if not snapshot._filters and snapshot._columns[name].has_validity():
                raise Error("Metal DLPack cannot represent missing values")
        if dtype == DataType.FLOAT32:
            return _export_columns[DType.float32](snapshot, names)
        return _export_columns[DType.float64](snapshot, names)


def _shared_contents(buffer: Int, offset: UInt64, length: Int) raises -> Int:
    var library = OwnedDLHandle(
        "/System/Library/Frameworks/Metal.framework/Metal"
    )
    var objc = OwnedDLHandle("/usr/lib/libobjc.A.dylib")
    var lookup = objc.get_function[Int]("sel_registerName")
    var message = objc.get_function[Int]("objc_msgSend")
    var storage = String("storageMode")
    var size = String("length")
    var contents = String("contents")
    var device = String("device")
    var registry = String("registryID")
    var registry_id = lookup(registry.as_c_string_span().ptr())
    if message(buffer, lookup(storage.as_c_string_span().ptr())) != 0:
        raise Error("Expected a shared-storage Metal DLPack buffer")
    var capacity = message(buffer, lookup(size.as_c_string_span().ptr()))
    if capacity < length or offset > UInt64(capacity - length):
        raise Error("Metal DLPack tensor exceeds buffer length")
    var source = message(buffer, lookup(device.as_c_string_span().ptr()))
    var create = library.get_function[Int]("MTLCreateSystemDefaultDevice")
    var release = objc.get_function[NoneType]("objc_release")
    var current = create()
    if not current:
        raise Error("No default Metal device for DLPack import")
    var same = message(current, registry_id) == message(source, registry_id)
    release(current)
    if not source or not same:
        raise Error("Expected a buffer on the default Metal device")
    var base = message(buffer, lookup(contents.as_c_string_span().ptr()))
    if not base:
        raise Error("Cannot read Metal DLPack buffer")
    return base + Int(offset)


def _copy_columns[
    D: DType
](
    names: List[String], rows: Int, row_step: Int, col_step: Int, start: Int
) raises -> DataFrame:
    var columns = List[Series](capacity=len(names))
    for j in range(len(names)):
        var values = List[Scalar[D]](capacity=rows)
        if rows:
            if row_step == 1:
                values.extend(_span[Scalar[D]](start, j * col_step, rows))
            else:
                for i in range(rows):
                    values.append(
                        _read[Scalar[D]](start, j * col_step + i * row_step)
                    )
        columns.append(Series(names[j], Column[Scalar[D]](values^)))
    return DataFrame(columns^, height=rows)


def _read_tensor(tensor: _Managed, names: List[String]) raises -> DataFrame:
    comptime if not METAL_TARGET or not CompilationTarget.is_macos():
        raise Error("Metal DLPack import requires an Apple Metal target")
    else:
        if tensor.major != 1:
            raise Error("Expected a version 1 DLPack tensor")
        var setting = getenv("DATAFRAME_ACCEL_DEVICE")
        if (
            (setting and Int(setting) != 0)
            or tensor.device_type != 8
            or tensor.device_id != 0
        ):
            raise Error("Expected a Metal DLPack tensor on device zero")
        if (
            tensor.flags > 3
            or tensor.ndim != 2
            or not tensor.shape
            or not names
        ):
            raise Error(
                "Expected a two-dimensional DLPack tensor with column names"
            )
        if (
            tensor.code != 2
            or Int(tensor.bits) not in [32, 64]
            or tensor.lanes != 1
        ):
            raise Error("Metal DLPack import requires Float32 or Float64")
        var rows = Int(_read[Int64](tensor.shape, 0))
        var cols = Int(_read[Int64](tensor.shape, 1))
        if rows < 0 or cols != len(names):
            raise Error("Metal DLPack shape does not match the columns")
        var width = Int(tensor.bits) // 8
        var length = checked_mul(checked_mul(rows, cols), width)
        var row_step = cols
        var col_step = 1
        if tensor.strides:
            row_step = Int(_read[Int64](tensor.strides, 0))
            col_step = Int(_read[Int64](tensor.strides, 1))
            if not (
                (row_step == cols and col_step == 1)
                or (row_step == 1 and col_step == rows)
            ):
                raise Error("Expected dense C or F strides for Metal DLPack")
        elif tensor.minor >= 2:
            raise Error("Missing strides on a Metal DLPack tensor")
        var start = 0
        if length:
            if not tensor.data or tensor.byte_offset % UInt64(width):
                raise Error("Missing or unaligned Metal DLPack data")
            start = _shared_contents(tensor.data, tensor.byte_offset, length)
        if tensor.bits == 32:
            return _copy_columns[DType.float32](
                names, rows, row_step, col_step, start
            )
        return _copy_columns[DType.float64](
            names, rows, row_step, col_step, start
        )


def _release_tensor(pointer: Pointer[_Managed, MutAnyOrigin]):
    if pointer[].deleter:
        var release = Pointer(to=pointer[].deleter).unsafe_bitcast[_Delete]()[]
        release(pointer)


def import_metal_dlpack(
    mut handle: Int, names: List[String]
) raises -> DataFrame:
    """Consume a trusted DLManagedTensorVersioned pointer into owned columns.

    The producer must complete all writes and keep the descriptor and
    shared MTLBuffer valid until release. Pass ownership only once. This
    clears handle and invokes any deleter even if validation fails.
    """
    if not handle:
        raise Error("Expected an owned Metal DLPack tensor")
    var pointer = _at[_Managed](handle)
    handle = 0
    var result: DataFrame
    try:
        result = _read_tensor(pointer[], names)
    except error:
        _release_tensor(pointer)
        raise error^
    _release_tensor(pointer)
    return result^
