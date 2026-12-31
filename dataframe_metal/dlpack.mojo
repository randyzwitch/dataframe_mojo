"""Explicit synchronous Metal copies for native DLPack consumers."""

from std.ffi import OwnedDLHandle
from std.memory import Pointer
from std.os import getenv
from std.sys import CompilationTarget, size_of
from dataframe import Column, FeatureMatrix
from dataframe.io.arrow import _at, _leak, _reclaim
from dataframe.io.dlpack import _Delete, _Managed
from .accelerator.gpu.query_scope import checked_mul
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .resident import _new_scope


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


def _delete_metal(tensor: Pointer[_Managed, MutAnyOrigin]) abi("C"):
    var handle = _reclaim[_Managed](Int(tensor))
    var owner = _reclaim[_MetalOwner](handle.manager_ctx)
    if owner.buffer:
        owner.release(owner.buffer)
    # Keep the framework, reservation and layout alive through objc_release.
    _ = owner^


def _copy_buffer[
    D: DType
](
    library: OwnedDLHandle,
    objc: OwnedDLHandle,
    values: Column[Scalar[D]],
    length: Int,
) raises -> Tuple[Int, _Release]:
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
    var selector = String("newBufferWithBytes:length:options:")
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
            # MTLResourceStorageModeShared. The copy completes before
            # this method returns, so the consumer can use any queue.
            buffer = message(
                device,
                create_buffer,
                Int(values.unsafe_values()),
                length,
                Int(0),
            )
    release(device)
    if length and not buffer:
        raise Error("Cannot allocate Metal DLPack buffer")
    return (buffer, release)


def export_metal_dlpack[
    D: DType
](matrix: FeatureMatrix[D], *, memory_limit_bytes: Int = -1) raises -> Int:
    """Copy into an independent MTLBuffer and transfer a versioned DLPack handle.

    Apple silicon device zero only. The caller must call the descriptor's
    deleter exactly once after all GPU use, even if it rejects the tensor.
    The producer library must remain loaded until the deleter returns.
    """
    comptime assert size_of[_Managed]() == 80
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
        var library = OwnedDLHandle(
            "/System/Library/Frameworks/Metal.framework/Metal"
        )
        var objc = OwnedDLHandle("/usr/lib/libobjc.A.dylib")
        var buffer, release = _copy_buffer[D](library, objc, values, length)
        var shape = matrix.shape()
        var strides = matrix.strides()
        var owner = _leak(
            _MetalOwner(
                library^,
                objc^,
                reservation^,
                release,
                buffer,
                [Int64(shape[0]), Int64(shape[1])],
                [Int64(strides[0]), Int64(strides[1])],
            )
        )
        ref state = _at[_MetalOwner](owner)[]
        var callback: _Delete = _delete_metal
        return _leak(
            _Managed(
                1,
                2,
                owner,
                Pointer(to=callback).unsafe_bitcast[Int]()[],
                2,  # DLPACK_FLAG_BITMASK_IS_COPIED
                buffer,
                8,
                0,
                2,  # kDLMetal, device zero, two dimensions
                2,
                UInt8(8 * size_of[Scalar[D]]()),
                1,
                Int(Pointer(to=state.shape[0])),
                Int(Pointer(to=state.strides[0])),
                0,
            )
        )
