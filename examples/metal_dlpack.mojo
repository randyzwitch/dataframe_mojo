"""Produce independent Metal DLPack tensors for a native consumer."""
from dataframe import Column, DataFrame, Series, FeatureMatrix
from dataframe_metal.dlpack import export_metal_dlpack


@export
def example_metal_tensor(mode: Int, limit: Int) abi("C") -> Int:
    try:
        var frame = DataFrame(
            [
                Series("x", Column[Float32]([99, 1, 2, 3])),
                Series("y", Column[Int32]([0, 4, 5, 6])),
            ]
        ).slice(1, 3)
        if mode == 1:
            return export_metal_dlpack(
                FeatureMatrix[DType.float64](frame, order="F"),
                memory_limit_bytes=limit,
            )
        if mode == 2:
            frame = frame.clear()
        if mode == 3:
            frame = frame.select(["x"])
        return export_metal_dlpack(
            FeatureMatrix[DType.float32](frame),
            memory_limit_bytes=limit,
        )
    except:
        return 0
