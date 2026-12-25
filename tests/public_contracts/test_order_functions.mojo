"""search_sorted, rle/rle_id, peak_max/peak_min, repeat_by, extend_constant,
shuffle and sample: eager and lazy, under over(), in group_by().agg(), on
chunked and empty input."""
# contract-group: expr.order_functions
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from dataframe import (
    AnyValue,
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    StringColumn,
    as_struct,
    col,
    lit,
)
from tests.support.coverage_generators import chunk_layout


def _uints(series: Series) raises -> List[Int]:
    """The values as Int, -1 for null."""
    var wide = series.cast(DataType.INT64)
    var out = List[Int]()
    for i in range(len(wide)):
        var value = wide.get(i)
        out.append(-1 if value.is_null() else Int(value.int64()))
    return out^


def _flags(series: Series) raises -> List[Int]:
    """Bool values as 1/0, -1 for null."""
    assert_equal(series.dtype(), DataType.BOOL)
    var out = List[Int]()
    for i in range(len(series)):
        var value = series.get(i)
        out.append(-1 if value.is_null() else Int(value.bool()))
    return out^


def _expect(got: List[Int], expected: List[Int], label: String) raises:
    assert_equal(len(got), len(expected), label)
    for i in range(len(got)):
        assert_equal(got[i], expected[i], label + " row " + String(i))


def _modes(frame: DataFrame, exprs: List[Expr]) raises -> List[DataFrame]:
    """The same select, eager and lazy, on plain and chunked input."""
    var out = List[DataFrame]()
    for source in [frame.copy(), chunk_layout(frame)]:
        out.append(source.select_exprs(exprs))
        out.append(source.lazy().select_exprs(exprs).collect(batch_size=2))
    return out^


def _runs_frame() raises -> DataFrame:
    var nan = Float64(0) / Float64(0)
    return DataFrame(
        [
            Series(
                "x",
                Column[Float64](
                    [1.0, 0.0, nan, nan, 0.0, 0.0, 2.0, -0.0, 0.0, 3.0],
                    [
                        True,
                        False,
                        True,
                        True,
                        False,
                        False,
                        True,
                        True,
                        True,
                        True,
                    ],
                ),
            ),
            Series("g", Column[Int64]([1, 1, 1, 2, 2, 2, 2, 1, 1, 1])),
        ]
    )


def test_rle_id_and_rle() raises:
    var frame = _runs_frame()
    var exprs: List[Expr] = [
        col("x").rle_id().alias("id"),
        col("x").rle_id().over("g").alias("by_g"),
    ]
    for result in _modes(frame, exprs):
        assert_equal(result.column("id").dtype(), DataType.UINT32)
        # Nulls form one run, NaN one run, -0.0 equals 0.0.
        _expect(
            _uints(result.column("id")), [0, 1, 2, 2, 3, 3, 4, 5, 5, 6], "id"
        )
        _expect(
            _uints(result.column("by_g")),
            [0, 1, 2, 0, 1, 1, 2, 3, 3, 4],
            "by_g",
        )
    for source in [frame.copy(), chunk_layout(frame)]:
        for runs in [
            source.select_exprs([col("x").rle().alias("r")]).column("r"),
            source.lazy()
            .select_exprs([col("x").rle().alias("r")])
            .collect(batch_size=3)
            .column("r"),
        ]:
            assert_equal(
                runs.dtype(),
                DataType.struct(
                    [String("len"), "value"],
                    [DataType.UINT32, DataType.FLOAT64],
                ),
            )
            assert_equal(len(runs), 7)
            var lengths = List[Int]()
            for i in range(len(runs)):
                lengths.append(Int(runs.get(i).struct_field("len").uint32()))
            _expect(lengths, [1, 1, 2, 2, 1, 2, 1], "rle len")
            assert_true(runs.get(1).struct_field("value").is_null())
            assert_equal(runs.get(4).struct_field("value").float64(), 2.0)
    # Per group, as a list of runs.
    var grouped = (
        frame.lazy()
        .group_by("g")
        .agg([col("x").rle().alias("r")])
        .sort("g")
        .collect()
    )
    assert_equal(len(grouped.column("r").get(0).list()), 5)
    assert_equal(len(grouped.column("r").get(1).list()), 3)
    # Group by the streaks.
    var streaks = (
        DataFrame([Series("s", Column[Int64]([1, 1, 2, 2, 1, 3, 3, 3]))])
        .lazy()
        .with_columns([col("s").rle_id().alias("run")])
        .group_by("run")
        .agg([col("s").first().alias("value"), col("s").len().alias("n")])
        .sort("run")
        .collect()
    )
    _expect(_uints(streaks.column("value")), [1, 2, 1, 3], "streak value")
    _expect(_uints(streaks.column("n")), [2, 2, 1, 3], "streak length")
    # Strings and structs.
    var text = DataFrame(
        [Series("t", Column[String](["a", "a", "b", "a", "a"]))]
    )
    _expect(
        _uints(text.select_exprs([col("t").rle_id()]).column("t")),
        [0, 0, 1, 2, 2],
        "text ids",
    )


def test_runs_of_every_type_follow_value_equality() raises:
    """One pattern of runs written in each storage type: a, a, null, null,
    b, a, a, b, b, null. Runs are found by comparing each row with the one
    before it as stored (numbers, strings' bytes, categorical codes), so
    every type gives the same runs; a struct takes the general path and
    agrees. In Float64 `a` alternates 0.0 and -0.0, in Float32 it is NaN:
    one value each. In the short strings `a` is the empty string, which is
    not a null; the long strings differ in their last byte only."""
    var nan = Float64(0) / Float64(0)
    var valid: List[Bool] = [
        True,
        True,
        False,
        False,
        True,
        True,
        True,
        True,
        True,
        False,
    ]
    var whole = Column[Int64]([7, 7, 0, 5, 9, 7, 7, 9, 9, 7], valid.copy())
    var zeros = Column[Float64](
        [0.0, -0.0, 1.0, 0.0, 2.5, -0.0, 0.0, 2.5, 2.5, 0.0], valid.copy()
    )
    var nans = Column[Float64](
        [nan, nan, 1.0, nan, 1.5, nan, nan, 1.5, 1.5, nan], valid.copy()
    )
    var short = Column[String](
        ["", "", "x", "", "x", "", "", "x", "x", ""], valid.copy()
    )
    var stem = String("a value too long to be held inside its descriptor ")
    var long = List[String]()
    for letter in ["a", "a", "b", "b", "b", "a", "a", "b", "b", "a"]:
        long.append(stem + letter)
    var flags = Column[Bool](
        [True, True, False, True, False, True, True, False, False, True],
        valid.copy(),
    )
    var frame = DataFrame(
        [
            Series("i64", whole^),
            Series("zeros", zeros^),
            Series("nans", nans^),
            Series("short", short^),
            Series("long", Column[String](long^, valid.copy())),
            Series("flags", flags^),
            Series("g", Column[Int64]([1, 1, 1, 2, 2, 2, 2, 1, 1, 1])),
        ]
    ).with_columns(
        [
            col("i64").cast(DataType.INT8).alias("i8"),
            col("i64").cast(DataType.UINT64).alias("u64"),
            col("i64").cast(DataType.INT128).alias("i128"),
            col("i64").cast(DataType.decimal(10, 2)).alias("decimal"),
            col("i64").cast(DataType.DATE).alias("date"),
            col("nans").cast(DataType.FLOAT32).alias("f32"),
            col("nans").cast(DataType.FLOAT16).alias("f16"),
            col("long").cast(DataType.CATEGORICAL).alias("category"),
            col("long").cast(DataType.BINARY).alias("binary"),
            as_struct([col("i64"), col("short")], "record"),
        ]
    )
    # The same strings held as views: a descriptor per row over shared bytes.
    var viewed = List[Series]()
    var texts: List[String] = ["short", "long"]
    for name in texts:
        var strings = frame.column(name)._data[StringColumn]._as_views()
        assert_true(strings._is_view_storage())
        viewed.append(Series(name + "_views", strings^))
    frame = frame.hstack(viewed)
    var names: List[String] = [
        "i64",
        "i8",
        "u64",
        "i128",
        "decimal",
        "date",
        "zeros",
        "nans",
        "f32",
        "f16",
        "short",
        "long",
        "short_views",
        "long_views",
        "category",
        "binary",
        "flags",
        "record",
    ]
    for name in names:
        var exprs: List[Expr] = [
            col(name).rle_id().alias("id"),
            col(name).rle_id().over("g").alias("by_g"),
        ]
        for result in _modes(frame, exprs):
            _expect(
                _uints(result.column("id")),
                [0, 0, 1, 1, 2, 3, 3, 4, 4, 5],
                name + " id",
            )
            _expect(
                _uints(result.column("by_g")),
                [0, 0, 1, 0, 1, 2, 2, 2, 2, 3],
                name + " by_g",
            )
        for runs in _modes(frame, [col(name).rle().alias("r")]):
            var lengths = List[Int]()
            var nulls = List[Int]()
            for i in range(runs.height()):
                var run = runs.column("r").get(i)
                lengths.append(Int(run.struct_field("len").uint32()))
                nulls.append(Int(run.struct_field("value").is_null()))
            _expect(lengths, [2, 2, 1, 2, 2, 1], name + " rle len")
            # A struct of null fields is a value, not a null.
            if name != "record":
                _expect(nulls, [0, 1, 0, 0, 0, 1], name + " rle nulls")
    # One value spread over every row is one run.
    var constant = frame.with_columns([lit(Int64(4)).alias("four")])
    for result in _modes(
        constant,
        [
            col("four").rle_id().alias("id"),
            col("four").rle_id().over("g").alias("by_g"),
        ],
    ):
        for name in ["id", "by_g"]:
            _expect(
                _uints(result.column(name)),
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                "constant " + name,
            )
    assert_equal(constant.select_exprs([col("four").rle()]).height(), 1)


def test_peaks() raises:
    var frame = DataFrame(
        [
            Series(
                "p",
                Column[Int64](
                    [1, 3, 2, 0, 5, 1, 4, 4, 2, 7],
                    [
                        True,
                        True,
                        True,
                        False,
                        True,
                        True,
                        True,
                        True,
                        True,
                        True,
                    ],
                ),
            ),
            Series("g", Column[Int64]([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])),
        ]
    )
    var exprs: List[Expr] = [
        col("p").peak_max().alias("max"),
        col("p").peak_min().alias("min"),
        col("p").peak_max().over("g").alias("max_g"),
    ]
    for result in _modes(frame, exprs):
        _expect(
            _flags(result.column("max")),
            [0, 1, 0, -1, -1, 0, 0, 0, 0, 1],
            "peak_max",
        )
        _expect(
            _flags(result.column("min")),
            [0, 0, -1, -1, 0, 1, 0, 0, 1, 0],
            "peak_min",
        )
        _expect(
            _flags(result.column("max_g")),
            [0, 1, 0, -1, -1, 0, 0, 0, 0, 1],
            "peak_max over",
        )
    var nan = Float64(0) / Float64(0)
    var floats = DataFrame(
        [Series("f", Column[Float64]([1.0, nan, 0.0, 2.0, 1.0]))]
    )
    _expect(
        _flags(floats.select_exprs([col("f").peak_max()]).column("f")),
        [0, 1, 0, 1, 0],
        "NaN largest",
    )
    _expect(
        _flags(
            DataFrame([Series("n", Column[Int64]([-3]))])
            .select_exprs([col("n").peak_min()])
            .column("n")
        ),
        [1],
        "ends compare with 0",
    )
    with assert_raises(contains="peak_max requires a numeric"):
        _ = DataFrame([Series("s", Column[String](["a"]))]).select_exprs(
            [col("s").peak_max()]
        )


def test_search_sorted() raises:
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int64](
                    [1, 2, 2, 2, 5, 0], [True, True, True, True, True, False]
                ),
            ),
            Series(
                "e",
                Column[Int64](
                    [0, 2, 3, 9, 0, 2], [True, True, True, True, False, True]
                ),
            ),
        ]
    )
    var exprs: List[Expr] = [
        col("x").search_sorted(col("e"), "left").alias("left"),
        col("x").search_sorted(col("e"), "right").alias("right"),
        col("x").search_sorted(col("e")).alias("any"),
    ]
    for result in _modes(frame, exprs):
        assert_equal(result.column("left").dtype(), DataType.UINT32)
        # A null goes to the nulls at the end.
        _expect(_uints(result.column("left")), [0, 1, 4, 5, 5, 1], "left")
        _expect(_uints(result.column("right")), [0, 4, 4, 5, 6, 4], "right")
        _expect(_uints(result.column("any")), [0, 1, 4, 5, 5, 1], "any")
    # A single value gives one row; a float searches an integer column in
    # their common type.
    var one = (
        frame.lazy()
        .select_exprs([col("x").search_sorted(2, "right").alias("r")])
        .collect()
    )
    _expect(_uints(one.column("r")), [4], "scalar")
    var half = frame.select_exprs([col("x").search_sorted(1.5).alias("h")])
    _expect(_uints(half.column("h")), [1], "float")
    var down = DataFrame([Series("d", Column[Int64]([5, 2, 2, 1]))])
    _expect(
        _uints(
            down.select_exprs(
                [col("d").search_sorted(2, "left", descending=True)]
            ).column("d")
        ),
        [1],
        "descending",
    )
    var words = DataFrame([Series("w", Column[String](["a", "b", "b", "d"]))])
    _expect(
        _uints(
            words.select_exprs([col("w").search_sorted("b", "right")]).column(
                "w"
            )
        ),
        [3],
        "strings",
    )
    # Per group.
    var groups = DataFrame(
        [
            Series("k", Column[Int64]([1, 1, 2, 2, 2])),
            Series("v", Column[Int64]([1, 1, 2, 3, 3])),
        ]
    )
    var agg = (
        groups.lazy()
        .group_by("k")
        .agg([col("v").search_sorted(2).alias("ss")])
        .sort("k")
        .collect()
    )
    _expect(_uints(agg.column("ss").get(0).list()), [2], "group 1")
    _expect(_uints(agg.column("ss").get(1).list()), [0], "group 2")
    with assert_raises(contains="side must be"):
        _ = frame.select_exprs([col("x").search_sorted(1, "middle")])
    # Series forms.
    var sorted = Series("s", Column[Int64]([1, 3, 5]))
    _expect(
        _uints(sorted.search_sorted(Series("q", Column[Int64]([0, 3, 6])))),
        [0, 1, 3],
        "series",
    )
    _expect(_uints(sorted.search_sorted(4, "right")), [2], "series scalar")


def test_repeat_by_and_extend_constant() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Int64]([1, 0, 3, 4], [True, False, True, True])),
            Series("n", Column[Int64]([2, 3, 0, 1], [True, True, False, True])),
        ]
    )
    var exprs: List[Expr] = [
        col("x").repeat_by(col("n")).alias("r"),
        col("x").repeat_by(2).alias("two"),
        col("x").repeat_by("n").alias("named"),
    ]
    for result in _modes(frame, exprs):
        var r = result.column("r")
        assert_equal(r.dtype(), DataType.list(DataType.INT64))
        _expect(_uints(r.get(0).list()), [1, 1], "r0")
        _expect(_uints(r.get(1).list()), [-1, -1, -1], "null value")
        assert_true(r.get(2).is_null())
        _expect(_uints(r.get(3).list()), [4], "r3")
        _expect(_uints(result.column("two").get(3).list()), [4, 4], "two")
        _expect(_uints(result.column("named").get(0).list()), [1, 1], "named")
    var exploded = (
        frame.lazy()
        .select_exprs([col("x").repeat_by(col("n")).explode().alias("e")])
        .collect()
    )
    _expect(_uints(exploded.column("e")), [1, 1, -1, -1, -1, -1, 4], "explode")
    with assert_raises(contains="repeat_by needs a count"):
        _ = frame.select_exprs([col("x").repeat_by(-1)])
    with assert_raises(contains="repeat_by needs integer"):
        _ = frame.select_exprs([col("x").repeat_by(1.5)])
    # extend_constant
    for source in [frame.copy(), chunk_layout(frame)]:
        for result in [
            source.select_exprs([col("x").extend_constant(9, 2)]),
            source.lazy()
            .select_exprs([col("x").extend_constant(9, 2)])
            .collect(batch_size=2),
        ]:
            assert_equal(result.column("x").dtype(), DataType.INT64)
            _expect(_uints(result.column("x")), [1, -1, 3, 4, 9, 9], "ext")
    var none = frame.select_exprs([col("x").extend_constant(5, 0)])
    assert_equal(none.height(), 4)
    var text = DataFrame([Series("t", Column[String](["a"]))])
    var extended = text.select_exprs([col("t").extend_constant("z", 2)])
    assert_equal(extended.column("t").get(2).string(), "z")
    with assert_raises(contains="extend_constant needs a single value"):
        _ = frame.select_exprs([col("x").extend_constant(col("n"), 1)])
    # Series forms.
    var s = Series("x", Column[Int64]([2, 3]))
    _expect(
        _uints(s.repeat_by(Series("n", Column[Int64]([1, 2]))).get(1).list()),
        [3, 3],
        "series repeat_by",
    )
    _expect(_uints(s.extend_constant(7, 1)), [2, 3, 7], "series extend")


def _sorted_ints(series: Series) raises -> List[Int]:
    var values = _uints(series)
    sort(values)
    return values^


def test_shuffle_and_sample() raises:
    var values = List[Int64]()
    var keys = List[Int64]()
    for i in range(200):
        values.append(Int64(i))
        keys.append(Int64(i % 3))
    var frame = DataFrame(
        [Series("v", Column[Int64](values^)), Series("k", Column[Int64](keys^))]
    )
    var exprs: List[Expr] = [
        col("v").shuffle(seed=7).alias("s"),
        col("v").shuffle(seed=7).over("k").alias("s_k"),
    ]
    var first = frame.select_exprs(exprs)
    var expected = List[Int]()
    for i in range(200):
        expected.append(i)
    # A permutation, the same in every mode and layout.
    _expect(_sorted_ints(first.column("s")), expected, "permutation")
    var moved = 0
    var order = _uints(first.column("s"))
    for i in range(200):
        if order[i] != i:
            moved += 1
    assert_true(moved > 100)
    for result in _modes(frame, exprs):
        _expect(_uints(result.column("s")), order, "seeded shuffle")
        _expect(
            _uints(result.column("s_k")),
            _uints(first.column("s_k")),
            "seeded over",
        )
    # over() keeps each value in its own partition.
    var by_key = _uints(first.column("s_k"))
    for i in range(200):
        assert_equal(by_key[i] % 3, i % 3)
    # sample
    var picked = (
        frame.lazy()
        .select_exprs([col("v").sample(n=10, seed=3).alias("v")])
        .collect()
    )
    assert_equal(picked.height(), 10)
    var drawn = _uints(picked.column("v"))
    for i in range(1, 10):
        # Without shuffle the rows keep their order, and none repeats.
        assert_true(drawn[i] > drawn[i - 1])
    var again = frame.select_exprs([col("v").sample(n=10, seed=3).alias("v")])
    _expect(_uints(again.column("v")), drawn, "eager equals lazy")
    var share = frame.select_exprs([col("v").sample(fraction=0.25, seed=1)])
    assert_equal(share.height(), 50)
    var replaced = frame.select_exprs(
        [col("v").sample(n=500, with_replacement=True, seed=2)]
    )
    assert_equal(replaced.height(), 500)
    var per_group = (
        frame.lazy()
        .group_by("k")
        .agg([col("v").sample(n=4, seed=5).alias("v")])
        .sort("k")
        .collect()
    )
    for g in range(3):
        var rows = _uints(per_group.column("v").get(g).list())
        assert_equal(len(rows), 4)
        for value in rows:
            assert_equal(value % 3, g)
    with assert_raises(contains="larger sample"):
        _ = frame.select_exprs([col("v").sample(n=201)])
    with assert_raises(contains="not both"):
        _ = frame.select_exprs([col("v").sample(n=2, fraction=0.5)])
    # Series forms.
    var series = frame.column("v")
    _expect(_uints(series.shuffle(seed=7)), order, "series shuffle equals expr")


def test_empty_input() raises:
    var frame = DataFrame(
        [
            Series("x", Column[Int64](List[Int64]())),
            Series("n", Column[Int64](List[Int64]())),
        ]
    )
    var exprs: List[Expr] = [
        col("x").rle_id().alias("id"),
        col("x").peak_max().alias("pm"),
        col("x").repeat_by(col("n")).alias("r"),
        col("x").shuffle(seed=1).alias("s"),
    ]
    for result in _modes(frame, exprs):
        assert_equal(result.height(), 0)
        assert_equal(result.column("id").dtype(), DataType.UINT32)
        assert_equal(result.column("pm").dtype(), DataType.BOOL)
    for result in [
        frame.select_exprs([col("x").rle().alias("r")]),
        frame.lazy().select_exprs([col("x").rle().alias("r")]).collect(),
    ]:
        assert_equal(result.height(), 0)
    var searched = frame.select_exprs([col("x").search_sorted(3).alias("s")])
    _expect(_uints(searched.column("s")), [0], "search empty")
    var extended = frame.select_exprs([col("x").extend_constant(1, 2)])
    _expect(_uints(extended.column("x")), [1, 1], "extend empty")
