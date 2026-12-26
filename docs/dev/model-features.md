# From a raw table to model-ready features

A model reads a block of numbers: every row the same width, every column in
a known position, no missing values. A raw table has mixed types, nulls and
text categories. This walkthrough makes the steps between the two explicit,
and keeps one rule throughout: nothing learned from the holdout rows may
shape the features.

The program is
[`examples/model_features.mojo`](../../examples/model_features.mojo). It
builds its nine-row table in code. Its last step writes an Arrow IPC file,
which needs the native library, so prepare that once:

```sh
pixi run prepare-native
pixi run mojo run -I . examples/model_features.mojo
```

The output shown here is pasted from a run. The program asserts the fitted
values, the checks in step 5 and every holdout feature value. It uses no
machine learning library; the optional Python snippet at the end shows where
one would start.

## The raw table

| id | age | income | city | bought |
| ---: | ---: | ---: | --- | ---: |
| 1 | 34 | 52000 | paris | 1 |
| 2 | 45 | 72000 | berlin | 0 |
| 3 | null | 62000 | paris | 1 |
| 4 | 29 | null | rome | 0 |
| 5 | 51 | 72000 | null | 1 |
| 6 | 38 | 52000 | berlin | 0 |
| 7 | 42 | 57000 | oslo | 1 |
| 8 | null | 82000 | paris | 0 |
| 9 | 33 | null | null | 1 |

`bought` is the label, the value the model learns to predict. Rows 1 to 6
are training rows. Rows 7 to 9 are holdout rows, set aside to measure the
model on data it has not seen. The holdout rows include a city that never
appears in training (`oslo`) and nulls in every feature column.

## 1. Split before anything else

```mojo
var train = raw.filter(col("id") <= 6)
var holdout = raw.filter(col("id") > 6)
```

If a mean or a list of categories were computed on the whole table first,
the holdout rows would influence the training features. The model's holdout
score would then look better than it should. This is called leakage.

## 2. Fit on the training rows only

"Fitting" here means computing the few values the transformation needs: the
median age, the mean and standard deviation of income, and the list of
cities.

```mojo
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
var seen = (
    train.select(col("city").drop_nulls().unique().sort())
    .column("city")
    .string()
)
var cities = List[String]()
for i in range(len(seen)):
    cities.append(seen.value(i))
```

```text
shape: (1, 3)
┌────────────┬─────────────┬────────────┐
│ age_median ┆ income_mean ┆ income_std │
│ ---        ┆ ---         ┆ ---        │
│ f64        ┆ f64         ┆ f64        │
╞════════════╪═════════════╪════════════╡
│ 38.0       ┆ 62000.0     ┆ 10000.0    │
└────────────┴─────────────┴────────────┘
```

Aggregations skip nulls, so the median comes from five ages and the mean
from five incomes. The cities are sorted so that their order does not depend
on row order.

## 3. Why not `to_dummies`

`to_dummies` turns a column into one 0/1 column per distinct value (a
"one-hot" encoding). It names the columns after the values it finds in the
frame it is given, so two frames with different values get different
columns:

```mojo
var train_dummies = train.select("city").to_dummies("city")
var holdout_dummies = holdout.select("city").to_dummies("city")
print("== to_dummies columns ==")
print("train:  ", train_dummies.columns())
print("holdout:", holdout_dummies.columns())
```

```text
train:   [city_berlin, city_null, city_paris, city_rome]
holdout: [city_null, city_oslo, city_paris]
```

A model trained on the first layout cannot read the second. `to_dummies` is
fine for looking at one table. For features, build the columns from the
fitted list instead.

## 4. Transform both splits with the same function

```mojo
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
```

Each choice is written out:

- **Missing numbers.** A null age becomes the training median, and
  `age_missing` records that it was null. A null income becomes the
  training mean, which is 0 after scaling.
- **Scaling.** `income_z` is the income minus the training mean, divided by
  the training standard deviation.
- **Categories.** There is one column per training city, in sorted order.
  `col("city") == city` is null for a null city, and `fill_null(False)`
  turns that into "no". A city unseen in training matches no column, so its
  row is all zeros.
- **Types.** Every feature is cast to Float32. The flags become 1.0 and 0.0.
- **Row order.** The result is sorted by `id`, and the label is taken from
  the same sorted frame, so row *i* of the features belongs to row *i* of
  the labels.

The column list comes from `feature_names`, which depends only on the fitted
cities. Selecting by that list fixes the column order.

```text
== training features ==
shape: (6, 7)
┌──────┬─────────────┬──────────┬────────────────┬─────────────┬────────────┬───────────┐
│ age  ┆ age_missing ┆ income_z ┆ income_missing ┆ city_berlin ┆ city_paris ┆ city_rome │
│ ---  ┆ ---         ┆ ---      ┆ ---            ┆ ---         ┆ ---        ┆ ---       │
│ f32  ┆ f32         ┆ f32      ┆ f32            ┆ f32         ┆ f32        ┆ f32       │
╞══════╪═════════════╪══════════╪════════════════╪═════════════╪════════════╪═══════════╡
│ 34.0 ┆ 0.0         ┆ -1.0     ┆ 0.0            ┆ 0.0         ┆ 1.0        ┆ 0.0       │
│ 45.0 ┆ 0.0         ┆ 1.0      ┆ 0.0            ┆ 1.0         ┆ 0.0        ┆ 0.0       │
│ 38.0 ┆ 1.0         ┆ 0.0      ┆ 0.0            ┆ 0.0         ┆ 1.0        ┆ 0.0       │
│ 29.0 ┆ 0.0         ┆ 0.0      ┆ 1.0            ┆ 0.0         ┆ 0.0        ┆ 1.0       │
│ 51.0 ┆ 0.0         ┆ 1.0      ┆ 0.0            ┆ 0.0         ┆ 0.0        ┆ 0.0       │
│ 38.0 ┆ 0.0         ┆ -1.0     ┆ 0.0            ┆ 1.0         ┆ 0.0        ┆ 0.0       │
└──────┴─────────────┴──────────┴────────────────┴─────────────┴────────────┴───────────┘
== holdout features ==
shape: (3, 7)
┌──────┬─────────────┬──────────┬────────────────┬─────────────┬────────────┬───────────┐
│ age  ┆ age_missing ┆ income_z ┆ income_missing ┆ city_berlin ┆ city_paris ┆ city_rome │
│ ---  ┆ ---         ┆ ---      ┆ ---            ┆ ---         ┆ ---        ┆ ---       │
│ f32  ┆ f32         ┆ f32      ┆ f32            ┆ f32         ┆ f32        ┆ f32       │
╞══════╪═════════════╪══════════╪════════════════╪═════════════╪════════════╪═══════════╡
│ 42.0 ┆ 0.0         ┆ -0.5     ┆ 0.0            ┆ 0.0         ┆ 0.0        ┆ 0.0       │
│ 38.0 ┆ 1.0         ┆ 2.0      ┆ 0.0            ┆ 0.0         ┆ 1.0        ┆ 0.0       │
│ 33.0 ┆ 0.0         ┆ 0.0      ┆ 1.0            ┆ 0.0         ┆ 0.0        ┆ 0.0       │
└──────┴─────────────┴──────────┴────────────────┴─────────────┴────────────┴───────────┘
```

In the holdout features, id 7 (`oslo`) has zeros in all three city columns.
id 8 had no age: it gets 38 and `age_missing` 1. id 9 had no income and no
city.

## 5. Check the boundary

Before the features leave the dataframe, the program checks what a model
assumes without saying:

```mojo
def check_model_input(frame: DataFrame, names: List[String], rows: Int) raises:
    """What must hold before the features go to a model."""
    assert_equal(frame.height(), rows)
    assert_true(frame.columns() == names)
    for name in names:
        var column = frame.column(name)
        assert_true(column.dtype() == DataType.FLOAT32)
        assert_equal(column.null_count(), 0)
        assert_true(not column.is_nan().any().bool())
```

It also asserts that the training and holdout features have equal schemas
(same names, same order, same types), that the ids come out as 7, 8, 9, and
that the three holdout rows equal values worked out by hand.

## 6. Many categories: one code column instead of many 0/1 columns

One-hot columns grow with the number of categories. A column with 10,000
distinct values becomes 10,000 columns that are almost all zero. A single
column of integer codes carries the same information, and models with
embedding layers or native category support read codes directly.

An enum is a string type with a fixed list of allowed values. Casting to an
enum built from the fitted cities gives each value its position in that
list. With `strict=False` a value outside the list becomes null instead of
raising an error. The program shifts the codes up by one and uses 0 for
"not seen in training", which also covers null.

```mojo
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
```

```text
shape: (3, 2)
┌─────┬───────────┐
│ id  ┆ city_code │
│ --- ┆ ---       │
│ i64 ┆ u8        │
╞═════╪═══════════╡
│ 7   ┆ 0         │
│ 8   ┆ 2         │
│ 9   ┆ 0         │
└─────┴───────────┘
```

## 7. Hand over

There is no direct export to a dense matrix yet (issue #1841). Until there
is, Arrow is the hand-over format. `write_ipc` writes an Arrow IPC file,
also called Feather v2, and keeps the column order and the Float32 type.

```mojo
makedirs("build", exist_ok=True)
var path = "build/model_features_holdout.arrow"
write_ipc(x_holdout, path)
var reread = read_ipc(path)
assert_true(reread.equals(x_holdout))
assert_true(reread.schema() == x_holdout.schema())
```

Reading the file from Python is optional and needs only PyArrow and NumPy:

```python
import numpy as np
import pyarrow.feather as feather

table = feather.read_table("build/model_features_holdout.arrow")
matrix = np.column_stack([column.to_numpy() for column in table.columns])
print(table.column_names)
print(matrix.dtype, matrix.shape)
print(matrix)
```

```text
['age', 'age_missing', 'income_z', 'income_missing', 'city_berlin', 'city_paris', 'city_rome']
float32 (3, 7)
[[42.   0.  -0.5  0.   0.   0.   0. ]
 [38.   1.   2.   0.   0.   1.   0. ]
 [33.   0.   0.   1.   0.   0.   0. ]]
```

To pass columns to another library in the same process without a file, see
[Arrow interchange](arrow.md). For the file format, see [IPC](ipc.md).
