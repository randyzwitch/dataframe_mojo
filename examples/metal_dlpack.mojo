"""Produce independent Metal DLPack tensors for a native consumer."""
from dataframe import Column, DataFrame, Series, FeatureMatrix
from dataframe_metal.dlpack import export_metal_dlpack, import_metal_dlpack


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


@export
def example_read_metal_tensor(address: Int) abi("C") -> Int:
    # Validate after the importer's call to the foreign deleter.
    var handle = address
    try:
        var frame = import_metal_dlpack(handle, ["x", "y"])
        if handle or frame.width() != 2:
            return -1
        if not frame.height():
            return 1
        if frame.height() != 3:
            return -1
        var packed = FeatureMatrix[DType.float64](frame)
        var values = packed.values()
        for i in range(3):
            if values._get(2 * i) != Float64(i + 1) or values._get(
                2 * i + 1
            ) != Float64(i + 4):
                return -1
        return frame.column("x").dtype().bit_width()
    except:
        return -1 if handle else 0
