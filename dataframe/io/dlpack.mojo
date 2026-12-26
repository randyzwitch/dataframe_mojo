"""Read-only CPU tensor exchange via the DLPack 1.0 C ABI."""

from std.memory import Pointer
from std.sys import size_of
from dataframe.series import Series
from .arrow import _at, _leak, _reclaim
from .matrix import FeatureMatrix


@fieldwise_init
struct _Owner(Movable):
    var storage: Series
    var shape: List[Int64]
    var strides: List[Int64]


@fieldwise_init
struct _Managed(Movable):
    # DLManagedTensorVersioned with the DLTensor and its fields inlined.
    var major: UInt32
    var minor: UInt32
    var manager_ctx: Int
    var deleter: Int
    var flags: UInt64
    var data: Int
    var device_type: Int32
    var device_id: Int32
    var ndim: Int32
    var code: UInt8
    var bits: UInt8
    var lanes: UInt16
    var shape: Int
    var strides: Int
    var byte_offset: UInt64


comptime _Delete = def(Pointer[_Managed, MutAnyOrigin]) thin abi("C") -> None


def _delete(tensor: Pointer[_Managed, MutAnyOrigin]) abi("C"):
    var handle = _reclaim[_Managed](Int(tensor))
    _ = _reclaim[_Owner](handle.manager_ctx)


def export_dlpack[
    D: DType
](matrix: FeatureMatrix[D], *, device: String = "cpu") raises -> Int:
    """Transfer a read-only DLManagedTensorVersioned pointer to a C consumer.

    Supports synchronous CPU Float32 and Float64 matrices in either dense
    order. The consumer must call the descriptor's deleter exactly once,
    including when it rejects the tensor. No further packing takes place.
    """
    comptime assert size_of[_Managed]() == 80
    if device != "cpu":
        raise Error("DLPack export supports only CPU memory")
    var dimensions = matrix.shape()
    var steps = matrix.strides()
    var values = matrix.values()
    var data = 0 if len(values) == 0 else Int(values.unsafe_values())
    var owner = _leak(
        _Owner(
            Series("values", values^),
            [Int64(dimensions[0]), Int64(dimensions[1])],
            [Int64(steps[0]), Int64(steps[1])],
        )
    )
    ref state = _at[_Owner](owner)[]
    var callback: _Delete = _delete
    return _leak(
        _Managed(
            1,
            0,
            owner,
            Pointer(to=callback).unsafe_bitcast[Int]()[],
            1,  # DLPACK_FLAG_BITMASK_READ_ONLY
            data,
            1,
            0,
            2,  # kDLCPU on device 0, two dimensions
            2,
            UInt8(8 * size_of[Scalar[D]]()),
            1,  # scalar kDLFloat
            Int(Pointer(to=state.shape[0])),
            Int(Pointer(to=state.strides[0])),
            0,
        )
    )
