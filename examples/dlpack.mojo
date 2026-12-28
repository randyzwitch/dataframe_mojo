"""Optional C entry point exercised by the NumPy DLPack contract."""

from std.math import nan
from std.memory import Pointer
from dataframe import Column, DataFrame, FeatureMatrix, Series, export_dlpack


@export
def example_tensor(mode: Int, source: Int) abi("C") -> Int:
    try:
        var x = Series("x", Column[Float32]([99, 1, 2, 3])).slice(1, 2)
        if mode == 5 or mode == 6:
            x = Series(
                "x",
                Column[Float32](
                    [99, 7, nan[DType.float32](), 4], [True, False, True, True]
                ),
            ).slice(1, 3)
        var frame = DataFrame([x.copy()])
        if mode == 1 or mode == 2 or mode == 7:
            frame = DataFrame([x.copy(), Series("y", Column[Int32]([3, 4]))])
        if source:
            Pointer[Int, MutAnyOrigin](unsafe_from_address=source)[] = Int(
                x.float32().unsafe_values()
            )
        if mode == 2:
            return export_dlpack(FeatureMatrix[DType.float64](frame, order="F"))
        if mode == 7:
            frame = frame.clear()
        var matrix = FeatureMatrix[DType.float32](
            frame, null_as_nan=mode == 6, copy=mode == 8
        )
        if mode == 3:
            return export_dlpack(matrix, device="metal")
        if mode == 4:
            return export_dlpack(
                FeatureMatrix[DType.float32](frame, order="bad")
            )
        return export_dlpack(matrix)
    except:
        return 0
