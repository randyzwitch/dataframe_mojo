"""Turn a raw table into model-ready features without leaking holdout rows.

Run from the repository root after `pixi run prepare-native`:
`pixi run mojo run -I . examples/model_features.mojo`.
The walkthrough is in docs/dev/model-features.md.
"""
from std.os import makedirs
from std.testing import assert_almost_equal, assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    read_ipc,
    write_ipc,
)


def raw_table() raises -> DataFrame:
    """Nine customers. Rows 1-6 are for training, rows 7-9 are held out."""
    return DataFrame(
        [
            Series("id", Column[Int64]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
            Series(
                "age",
                Column[Int64](
                    [34, 45, 0, 29, 51, 38, 42, 0, 33],
                    [True, True, False, True, True, True, True, False, True],
                ),
            ),
            Series(
                "income",
                Column[Float64](
                    [52000, 72000, 62000, 0, 72000, 52000, 57000, 82000, 0],
                    [True, True, True, False, True, True, True, True, False],
                ),
            ),
            Series(
                "city",
                Column[String](
                    [
                        "paris",
                        "berlin",
                        "paris",
                        "rome",
                        "",
                        "berlin",
                        "oslo",
                        "paris",
                        "",
                    ],
                    [True, True, True, True, False, True, True, True, False],
                ),
            ),
            Series("bought", Column[Int64]([1, 0, 1, 0, 1, 0, 1, 0, 1])),
        ]
    )


def feature_names(cities: List[String]) -> List[String]:
    """The feature columns, in the order the model reads them."""
    var names: List[String] = [
        "age",
        "age_missing",
        "income_z",
        "income_missing",
    ]
    for city in cities:
        names.append("city_" + city)
    return names^


def features(
    rows: DataFrame,
    age_median: Float64,
    income_mean: Float64,
    income_std: Float64,
    cities: List[String],
) raises -> DataFrame:
    """Apply statistics and categories fitted on the training rows.

    The output columns depend only on the arguments, never on which values
    `rows` happens to hold, so training and holdout rows get one schema.
    """
    var columns: List[Expr] = [
        col("id"),
        col("bought"),
        # A missing age takes the training median. The flag keeps the fact
        # that it was missing.
        col("age").fill_null(age_median).alias("age"),
        col("age").is_null().alias("age_missing"),
        # Centre and scale income with the training mean and deviation.
        # A missing income becomes the training mean, which scales to 0.
        (
            (col("income").fill_null(income_mean) - income_mean) / income_std
        ).alias("income_z"),
        col("income").is_null().alias("income_missing"),
    ]
    # One 0/1 column per city seen in training. A city that training never
    # saw, or a null, matches none of them and is 0 in every column.
    for city in cities:
        columns.append(
            (col("city") == city).fill_null(False).alias("city_" + city)
        )
    var names = feature_names(cities)
    var out = rows.select_exprs(columns)
    # A model reads one numeric type. The cast also turns the true/false
    # flags into 1.0/0.0.
    for name in names:
        out = out.with_columns(col(name).cast("float32"))
    # Sort by id so that row i of the features is row i of the labels.
    return out.sort("id")


def check_model_input(frame: DataFrame, names: List[String], rows: Int) raises:
    """What must hold before the features go to a model."""
    assert_equal(frame.height(), rows)
    assert_true(frame.columns() == names)
    for name in names:
        var column = frame.column(name)
        assert_true(column.dtype() == DataType.FLOAT32)
        assert_equal(column.null_count(), 0)
        assert_true(not column.is_nan().any().bool())


def main() raises:
    var raw = raw_table()

    # 1. Split first. Nothing below may read the holdout rows to decide a
    # statistic or a category.
    var train = raw.filter(col("id") <= 6)
    var holdout = raw.filter(col("id") > 6)
    assert_equal(train.height(), 6)
    assert_equal(holdout.height(), 3)

    # 2. Fit on the training rows only.
    var fitted = train.select(
        col("age").median().alias("age_median"),
        col("income").mean().alias("income_mean"),
        col("income").std().alias("income_std"),
    )
    print("== fitted on training rows ==")
    print(fitted)
    var age_median = fitted.item(0, "age_median").float64()
    var income_mean = fitted.item(0, "income_mean").float64()
    var income_std = fitted.item(0, "income_std").float64()
    assert_almost_equal(age_median, 38.0)
    assert_almost_equal(income_mean, 62000.0)
    assert_almost_equal(income_std, 10000.0)
    var seen = (
        train.select(col("city").drop_nulls().unique().sort())
        .column("city")
        .string()
    )
    var cities = List[String]()
    for i in range(len(seen)):
        cities.append(seen.value(i))
    assert_true(cities == ["berlin", "paris", "rome"])

    # 3. `to_dummies` names its columns after the values it finds, so the two
    # splits would disagree. This is why step 4 does not use it.
    var train_dummies = train.select("city").to_dummies("city")
    var holdout_dummies = holdout.select("city").to_dummies("city")
    print("== to_dummies columns ==")
    print("train:  ", train_dummies.columns())
    print("holdout:", holdout_dummies.columns())
    assert_true(train_dummies.columns() != holdout_dummies.columns())

    # 4. Transform both splits with the fitted values.
    var train_rows = features(
        train, age_median, income_mean, income_std, cities
    )
    var holdout_rows = features(
        holdout, age_median, income_mean, income_std, cities
    )
    var names = feature_names(cities)
    var x_train = train_rows.select(names)
    var y_train = train_rows.select("bought")
    var x_holdout = holdout_rows.select(names)
    var y_holdout = holdout_rows.select("bought")
    print("== training features ==")
    print(x_train)
    print("== holdout features ==")
    print(x_holdout)

    # 5. Check the model boundary: shape, order, dtype, no nulls, no NaN.
    check_model_input(x_train, names, 6)
    check_model_input(x_holdout, names, 3)
    assert_true(x_train.schema() == x_holdout.schema())
    assert_equal(x_train.width(), 7)
    # Rows are still in id order, so features and labels line up.
    assert_true(
        holdout_rows.column("id").equals(Series("id", Column[Int64]([7, 8, 9])))
    )
    assert_true(
        y_holdout.equals(
            DataFrame([Series("bought", Column[Int64]([1, 0, 1]))])
        )
    )
    assert_equal(y_train.height(), x_train.height())
    # Sample rows, worked out by hand. id 7 lives in a city training never
    # saw. id 8 has no age. id 9 has no income and no city.
    var expected_holdout = DataFrame(
        [
            Series("age", Column[Float32]([42, 38, 33])),
            Series("age_missing", Column[Float32]([0, 1, 0])),
            Series("income_z", Column[Float32]([-0.5, 2, 0])),
            Series("income_missing", Column[Float32]([0, 0, 1])),
            Series("city_berlin", Column[Float32]([0, 0, 0])),
            Series("city_paris", Column[Float32]([0, 1, 0])),
            Series("city_rome", Column[Float32]([0, 0, 0])),
        ]
    )
    for name in names:
        var got = x_holdout.column(name).float32()
        var want = expected_holdout.column(name).float32()
        for i in range(3):
            assert_almost_equal(
                Float64(got.value(i)), Float64(want.value(i)), atol=1e-6
            )

    # 6. Many categories make many mostly-zero columns. One column of small
    # integer codes holds the same information. An enum is a string type
    # with a fixed list of allowed values; its codes are their positions.
    # Code 0 is kept for "not seen in training", which covers null too.
    var city_type = DataType.enum(cities)
    var coded = holdout.select(
        col("id"),
        (
            col("city")
            .cast(city_type, strict=False)
            .cat()
            .physical()
            .cast("int64")
            + 1
        )
        .fill_null(0)
        .cast("uint8")
        .alias("city_code"),
    ).sort("id")
    print("== one code column instead of one column per city ==")
    print(coded)
    assert_true(
        coded.column("city_code").equals(
            Series("city_code", Column[UInt8]([0, 2, 0]))
        )
    )

    # 7. Hand the features over as an Arrow IPC file, which Python, R and
    # other Arrow readers open without conversion.
    makedirs("build", exist_ok=True)
    var path = "build/model_features_holdout.arrow"
    write_ipc(x_holdout, path)
    var reread = read_ipc(path)
    assert_true(reread.equals(x_holdout))
    assert_true(reread.schema() == x_holdout.schema())
    print(
        "wrote", path, reread.shape()[0], "rows,", reread.shape()[1], "columns"
    )
