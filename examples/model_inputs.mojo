"""Split first, fit bounded preprocessing on training rows, then pack model inputs."""
from std.os import makedirs
from dataframe import (
    Column,
    DataFrame,
    FeatureMatrix,
    DataType,
    Series,
    StringColumn,
    read_ipc,
    write_ipc,
)


def fit_area_mean(training: DataFrame) raises -> Float32:
    var total = Float64(0)
    var count = 0
    for row in range(training.height()):
        var value = training.item(row, "area")
        if not value.is_null():
            total += Float64(value.float32())
            count += 1
    if count == 0:
        raise Error("Training split has no observed area values")
    return Float32(total / Float64(count))


def fit_bounded_labels(training: DataFrame, limit: Int) raises -> List[String]:
    var labels = List[String]()
    for row in range(training.height()):
        var value = training.item(row, "neighborhood")
        if value.is_null():
            continue
        var label = value.string()
        if label not in labels and len(labels) < limit:
            labels.append(label)
    return labels^


def label_code(label: String, labels: List[String]) -> Int32:
    for i in range(len(labels)):
        if labels[i] == label:
            return Int32(i + 1)
    # Zero is reserved for null or unseen labels.
    return 0


def make_features(
    frame: DataFrame, labels: List[String], mean_area: Float32
) raises -> DataFrame:
    var area = List[Float32](capacity=frame.height())
    var rooms = List[Int32](capacity=frame.height())
    var neighborhood = List[Int32](capacity=frame.height())
    for row in range(frame.height()):
        var area_value = frame.item(row, "area")
        area.append(mean_area if area_value.is_null() else area_value.float32())
        rooms.append(frame.item(row, "rooms").int32())
        var label = frame.item(row, "neighborhood")
        neighborhood.append(
            0 if label.is_null() else label_code(label.string(), labels)
        )
    return DataFrame(
        [
            Series("area", Column[Float32](area^)),
            Series("rooms", Column[Int32](rooms^)),
            Series("neighborhood_code", Column[Int32](neighborhood^)),
        ]
    )


def main() raises:
    var raw = DataFrame(
        [
            Series(
                "area",
                Column[Float32](
                    [100, 0, 120, 140, 130, 0],
                    [True, False, True, True, True, False],
                ),
            ),
            Series("rooms", Column[Int32]([2, 3, 4, 3, 5, 2])),
            Series(
                "neighborhood",
                StringColumn(
                    ["north", "south", "north", "", "east", "north"],
                    [True, True, True, False, True, True],
                ),
            ),
        ]
    )

    # Holdout rows are selected before fitting either statistic or mapping.
    var train_rows: List[Int] = [0, 1, 2, 3]
    var holdout_rows: List[Int] = [4, 5]
    var training = raw.take(train_rows)
    var holdout = raw.take(holdout_rows)

    var mean_area = fit_area_mean(training)
    var labels = fit_bounded_labels(training, 2)
    var train_features = make_features(training, labels, mean_area)
    var holdout_features = make_features(holdout, labels, mean_area)

    # Keep an interoperable CPU table boundary while model tooling evolves.
    makedirs("build/model-inputs", exist_ok=True)
    write_ipc(train_features, "build/model-inputs/train.arrow")
    write_ipc(holdout_features, "build/model-inputs/holdout.arrow")
    var train_from_ipc = read_ipc("build/model-inputs/train.arrow")
    var holdout_from_ipc = read_ipc("build/model-inputs/holdout.arrow")

    var train_matrix = FeatureMatrix[DType.float32](train_from_ipc, order="C")
    var holdout_matrix = FeatureMatrix[DType.float32](
        holdout_from_ipc, order="C"
    )
    var train_shape = train_matrix.shape()
    var holdout_shape = holdout_matrix.shape()
    if train_shape[0] != 4 or train_shape[1] != 3:
        raise Error("Unexpected training matrix shape")
    if holdout_shape[0] != 2 or holdout_shape[1] != 3:
        raise Error("Unexpected holdout matrix shape")
    if train_from_ipc.columns() != ["area", "rooms", "neighborhood_code"]:
        raise Error("Feature order changed at the model boundary")
    if train_from_ipc.column("area").dtype() != DataType.FLOAT32:
        raise Error("Area feature dtype changed at the model boundary")
    if train_from_ipc.column("rooms").dtype() != DataType.INT32:
        raise Error("Room feature dtype changed at the model boundary")
    if train_from_ipc.column("neighborhood_code").dtype() != DataType.INT32:
        raise Error("Category code dtype changed at the model boundary")
    if (
        train_matrix.value(0, 0) != 100
        or train_matrix.value(0, 1) != 2
        or train_matrix.value(0, 2) != 1
    ):
        raise Error("Training sample row or feature order mismatch")
    if (
        holdout_matrix.value(0, 0) != 130
        or holdout_matrix.value(0, 1) != 5
        or holdout_matrix.value(0, 2) != 0
    ):
        raise Error("Holdout sample row alignment mismatch")
    if train_matrix.value(1, 0) != 120:
        raise Error("Training-only area imputation mismatch")
    if train_matrix.value(3, 2) != 0 or holdout_matrix.value(0, 2) != 0:
        raise Error("Null and unseen labels must use the reserved code")
    if holdout_matrix.value(1, 2) != 1:
        raise Error("Known holdout label did not reuse the training code")

    print("training rows, features:", train_shape[0], train_shape[1])
    print("holdout rows, features:", holdout_shape[0], holdout_shape[1])
    print("training matrix:", train_matrix.values().to_list())
    print("holdout matrix:", holdout_matrix.values().to_list())
    print("feature dtypes:", train_from_ipc.dtypes())
    print("training labels:", labels)
    print(
        "matrix bytes:",
        train_matrix.packed_bytes(),
        holdout_matrix.packed_bytes(),
    )
