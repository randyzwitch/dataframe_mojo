"""Produce independent Metal DLPack tensors for a native consumer."""
from dataframe import (
    Column,
    DataFrame,
    Series,
    FeatureMatrix,
    col,
    lit,
    StringColumn,
)
from dataframe_metal.dlpack import (
    export_metal_dlpack,
    import_metal_dlpack,
    export_resident_dlpack,
)
from dataframe_metal.resident import ResidentFrame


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


def _filtered_tensor(mode: Int) raises -> Int:
    var labels = List[String]()
    var x = List[Float64]()
    var y = List[Float64]()
    var valid = List[Bool]()
    for i in range(65540):
        var row = i - 3
        labels.append("yes" if row % 1024 == 0 else "no")
        x.append(Float64(row))
        y.append(Float64(-row))
        valid.append(row % 1024 == 0)
    var frame = DataFrame(
        [
            Series("label", StringColumn(labels^)),
            Series("x", Column[Float64](x^, valid)),
            Series("y", Column[Float64](y^)),
        ]
    ).slice(3, 65537)
    var limit = -1
    if mode != 12:
        var baseline = ResidentFrame(frame).memory_info().live_reserved
        # 65 rows by two Float64 fields need 1040 retained bytes.
        limit = baseline + (4096 if mode == 13 else 1041)
    var snapshot = ResidentFrame(
        frame, memory_limit_bytes=limit, map_input=mode == 12
    )
    var view = snapshot.filter(col("label").str().starts_with("y"))
    return export_resident_dlpack(view, ["x", "y"])


@export
def example_resident_tensor(mode: Int, limit: Int) abi("C") -> Int:
    try:
        if mode >= 12:
            return _filtered_tensor(mode)
        var frame = DataFrame(
            [
                Series("y", Column[Float32]([98, 4, 5, 6])),
                Series("x", Column[Float32]([99, 1, 2, 3])),
            ]
        ).slice(1, 3)
        if mode == 1:
            frame = DataFrame(
                [
                    Series("y", Column[Float64]([98, 4, 5, 6])),
                    Series("x", Column[Float64]([99, 1, 2, 3])),
                ]
            ).slice(1, 3)
        if mode == 2:
            frame = frame.clear()
        if mode in [3, 9, 10]:
            frame = DataFrame(
                [
                    Series("x", Column[Float32]([1, 2, 3])),
                    Series(
                        "y", Column[Float32]([4, 5, 6], [True, False, True])
                    ),
                ]
            )
        if mode == 4:
            frame = DataFrame(
                [
                    Series("x", Column[Float32]([1, 2, 3])),
                    Series("y", Column[Float64]([4, 5, 6])),
                ]
            )
        var snapshot = ResidentFrame(
            frame, memory_limit_bytes=limit, map_input=mode == 1
        )
        if mode == 5:
            return export_resident_dlpack(
                snapshot.filter(col("x") > lit(Float32(1))), ["x", "y"]
            )
        if mode == 9:
            return export_resident_dlpack(
                snapshot.filter(col("x") > 0.0), ["x", "y"]
            )
        if mode == 10:
            return export_resident_dlpack(
                snapshot.filter(col("y").is_not_null()), ["x", "y"]
            )
        if mode == 11:
            return export_resident_dlpack(
                snapshot.filter(col("x") > 10.0), ["x", "y"]
            )
        if mode == 6:
            return export_resident_dlpack(snapshot, ["x", "absent"])
        if mode == 7:
            return export_resident_dlpack(snapshot, [])
        if mode == 8:
            # The reservation is shared with the frame and released by the
            # tensor deleter. Round-trip once, then reuse the exact budget.
            var handle = export_resident_dlpack(snapshot, ["x", "y"])
            var retained = snapshot.memory_info().retained_output
            var result = import_metal_dlpack(handle, ["x", "y"])
            if (
                retained != 24
                or snapshot.memory_info().retained_output
                or not result.select(["y", "x"]).equals(frame)
            ):
                return 0
        return export_resident_dlpack(snapshot, ["x", "y"])
    except:
        return 0
