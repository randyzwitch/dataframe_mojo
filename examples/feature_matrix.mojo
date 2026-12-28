"""Pack features in the model's column order and inspect the physical layout."""
from dataframe import Column, DataFrame, FeatureMatrix, Series


def main() raises:
    var frame = DataFrame(
        [
            Series("quantity", Column[Int32]([2, 3, 5])),
            Series("weight", Column[Float32]([0.25, 0.5, 1.5])),
        ]
    )
    for order in ["C", "F"]:
        var matrix = FeatureMatrix[DType.float32](frame, order=order)
        var shape = matrix.shape()
        var strides = matrix.strides()
        var data = matrix.values()
        print(
            order,
            shape[0],
            shape[1],
            strides[0],
            strides[1],
            matrix.packed_bytes(),
        )
        print(data.to_list())
