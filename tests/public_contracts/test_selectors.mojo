"""The selectors module picks columns by dtype and name, combines them as
sets, and the name namespace renames what they expand to, the same eagerly
and lazily."""
# contract-group: api.inspect
from std.testing import assert_equal, assert_true, assert_raises
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    BoolColumn,
    col,
    sum_horizontal,
)
from dataframe import all as all_columns
from dataframe import selectors as cs
from tests.support.coverage_compare import assert_frame


def _every_dtype(n: Int) raises -> DataFrame:
    """One column of each kind of dtype, all null."""
    var names: List[String] = [
        "i8",
        "i64",
        "u32",
        "f32",
        "f64",
        "dec",
        "s",
        "b",
        "cat",
        "en",
        "d",
        "dt",
        "dtz",
        "dur",
        "tm",
        "lst",
        "st",
        "bin",
    ]
    var dtypes: List[DataType] = [
        DataType.INT8,
        DataType.INT64,
        DataType.UINT32,
        DataType.FLOAT32,
        DataType.FLOAT64,
        DataType.parse("decimal[10,2]"),
        DataType.STRING,
        DataType.BOOL,
        DataType.parse("categorical"),
        DataType.parse('enum["x","y"]'),
        DataType.DATE,
        DataType.datetime("us"),
        DataType.datetime("ms", "UTC"),
        DataType.duration("us"),
        DataType.TIME,
        DataType.list(DataType.INT64),
        DataType.struct(["f"], [DataType.INT64]),
        DataType.BINARY,
    ]
    var columns = List[Series]()
    for i in range(len(names)):
        columns.append(Series.full_null(names[i], dtypes[i], n))
    return DataFrame(columns^)


def _picks(frame: DataFrame, selector: Expr) raises -> List[String]:
    """The columns `selector` picks, eagerly; lazily (optimized or not) it
    must pick the same ones."""
    var eager = frame.select(selector).columns()
    for optimize in [False, True]:
        assert_equal(
            frame.lazy().select(selector).collect(optimize=optimize).columns(),
            eager,
        )
    return eager^


def _no_columns() -> List[String]:
    return List[String]()


def test_selectors_pick_each_kind_of_dtype() raises:
    for n in [0, 2]:
        var frame = _every_dtype(n)
        assert_equal(_picks(frame, cs.all()), frame.columns())
        assert_equal(
            _picks(frame, cs.numeric()),
            ["i8", "i64", "u32", "f32", "f64", "dec"],
        )
        assert_equal(_picks(frame, cs.string()), ["s"])
        assert_equal(_picks(frame, cs.boolean()), ["b"])
        assert_equal(_picks(frame, cs.categorical()), ["cat"])
        assert_equal(_picks(frame, cs.enum()), ["en"])
        assert_equal(_picks(frame, cs.datetime()), ["dt", "dtz"])
        assert_equal(_picks(frame, cs.datetime("ms")), ["dtz"])
        assert_equal(_picks(frame, cs.datetime("ns")), _no_columns())
        assert_equal(_picks(frame, cs.datetime(time_zone=None)), ["dt"])
        assert_equal(_picks(frame, cs.datetime(time_zone="*")), ["dtz"])
        assert_equal(_picks(frame, cs.datetime(time_zone="UTC")), ["dtz"])
        assert_equal(
            _picks(frame, cs.datetime("us", time_zone="UTC")), _no_columns()
        )
        assert_equal(
            _picks(frame, cs.datetime(time_zone="Europe/Paris")),
            _no_columns(),
        )
        assert_equal(
            _picks(frame, cs.datetime(["us", "ms"], time_zone=["UTC", None])),
            ["dt", "dtz"],
        )
        assert_equal(_picks(frame, cs.datetime(["ns", "us"])), ["dt"])
        assert_equal(
            _picks(frame, cs.by_dtype("string", "int64")), ["i64", "s"]
        )
        assert_equal(_picks(frame, cs.by_dtype(["decimal"])), ["dec"])
        assert_equal(_picks(frame, cs.by_dtype(["datetime"])), ["dt", "dtz"])
        assert_equal(_picks(frame, cs.by_dtype(["datetime[ms, UTC]"])), ["dtz"])
        assert_equal(
            _picks(frame, cs.by_dtype(["list", "struct"])), ["lst", "st"]
        )
        assert_equal(_picks(frame, cs.by_dtype(["int16"])), _no_columns())
        assert_equal(
            _picks(frame, cs.matches("^d")), ["dec", "d", "dt", "dtz", "dur"]
        )
        assert_equal(
            _picks(frame, cs.matches("t")),
            ["cat", "dt", "dtz", "tm", "lst", "st"],
        )
        assert_equal(_picks(frame, cs.matches("^zzz$")), _no_columns())
        # An empty match keeps the input's height.
        assert_equal(frame.select(cs.matches("^zzz$")).height(), n)
        with assert_raises(contains="Unknown selector dtype"):
            _ = frame.select(cs.by_dtype(["not a dtype"]))
        with assert_raises(contains="Unknown selector dtype"):
            _ = frame.clear().select(cs.by_dtype(["not a dtype"]))


def test_selectors_combine_as_sets_in_schema_order() raises:
    var frame = _every_dtype(2)
    var numeric: List[String] = ["i8", "i64", "u32", "f32", "f64", "dec"]
    var united = numeric.copy()
    united.append("s")
    assert_equal(_picks(frame, cs.numeric() | cs.string()), united)
    # Schema order, whatever order the operands come in.
    assert_equal(_picks(frame, cs.string() | cs.numeric()), united)
    assert_equal(_picks(frame, cs.numeric() & cs.matches("^i")), ["i8", "i64"])
    assert_equal(
        _picks(frame, cs.numeric() - cs.matches("^f")),
        ["i8", "i64", "u32", "dec"],
    )
    assert_equal(
        _picks(frame, cs.numeric() ^ cs.matches("^(i|s$)")),
        ["u32", "f32", "f64", "dec", "s"],
    )
    var rest = List[String]()
    for name in frame.columns():
        if name not in numeric:
            rest.append(name)
    assert_equal(_picks(frame, ~cs.numeric()), rest)
    assert_equal(_picks(frame, ~cs.all()), _no_columns())
    assert_equal(_picks(frame, ~~cs.numeric()), numeric)
    assert_equal(
        _picks(frame, (cs.numeric() | cs.boolean()) - cs.by_dtype("bool")),
        numeric,
    )
    assert_equal(_picks(frame, cs.numeric() & cs.string()), _no_columns())


def test_combined_selectors_expand_in_every_verb() raises:
    var frame = DataFrame(
        [
            Series("id", Column[Int64]([1, 1, 2])),
            Series("a", Column[Int64]([1, 2, 3])),
            Series("x", Column[Float64]([0.5, 1.5, 2.5])),
        ]
    )
    var values = cs.numeric() - cs.matches("^id$")
    var scaled = frame.with_columns(values * 10)
    var expected = DataFrame(
        [
            Series("id", Column[Int64]([1, 1, 2])),
            Series("a", Column[Int64]([10, 20, 30])),
            Series("x", Column[Float64]([5.0, 15.0, 25.0])),
        ]
    )
    assert_frame(scaled, expected)
    assert_frame(frame.lazy().with_columns(values * 10).collect(), expected)
    var grouped = frame.group_by(["id"], maintain_order=True).agg(values.sum())
    var expected_groups = DataFrame(
        [
            Series("id", Column[Int64]([1, 2])),
            Series("a", Column[Int64]([3, 3])),
            Series("x", Column[Float64]([2.0, 2.5])),
        ]
    )
    assert_frame(grouped, expected_groups)
    assert_frame(
        frame.lazy()
        .group_by(["id"], maintain_order=True)
        .agg(values.sum())
        .collect(),
        expected_groups,
    )
    var total = frame.select(
        sum_horizontal([cs.by_dtype("int64") - cs.matches("^id$")]).alias("t")
    )
    assert_equal(total.column("t").get(2).int64(), Int64(3))
    # explain() names the columns a selector expanded to.
    var text = frame.lazy().select(values).explain(streaming=False)
    assert_true("SELECT a, x" in text, text)


def test_set_operators_stay_boolean_outside_bare_selectors() raises:
    var frame = DataFrame(
        [
            Series("p", BoolColumn([True, False])),
            Series("q", BoolColumn([False, False])),
        ]
    )
    # A selector beside a column is a Boolean expression per column.
    var either = frame.select((cs.boolean() | col("q")).name().suffix("_or"))
    assert_equal(either.columns(), ["p_or", "q_or"])
    assert_true(either.item(0, "p_or").bool())
    assert_true(not either.item(1, "p_or").bool())
    # all() outside the selectors module keeps `~` as NOT.
    var negated = frame.select(~all_columns())
    assert_equal(negated.columns(), ["p", "q"])
    assert_true(not negated.item(0, "p").bool())
    assert_true(negated.item(0, "q").bool())
    # A renamed selector is an expression: `~` negates its values.
    var renamed = frame.select(~cs.boolean().name().suffix("_n"))
    assert_equal(renamed.columns(), ["p_n", "q_n"])
    assert_true(renamed.item(1, "p_n").bool())
    assert_frame(
        frame.lazy().select(~cs.boolean().name().suffix("_n")).collect(),
        renamed,
    )


def _shout(name: String) -> String:
    return name + "!"


def _names(frame: DataFrame, expression: Expr) raises -> List[String]:
    var eager = frame.select(expression).columns()
    assert_equal(frame.lazy().select(expression).collect().columns(), eager)
    return eager^


def test_name_namespace_renames_each_expanded_output() raises:
    var frame = DataFrame(
        [
            Series("a", Column[Int64]([1])),
            Series("Bb", Column[Int64]([2])),
            Series("c_x", Column[Int64]([3])),
        ]
    )
    assert_equal(
        _names(frame, cs.all().name().prefix("p_")), ["p_a", "p_Bb", "p_c_x"]
    )
    assert_equal(
        _names(frame, cs.all().name().suffix("_s")), ["a_s", "Bb_s", "c_x_s"]
    )
    assert_equal(
        _names(frame, cs.all().name().to_uppercase()), ["A", "BB", "C_X"]
    )
    assert_equal(
        _names(frame, cs.all().name().to_lowercase()), ["a", "bb", "c_x"]
    )
    assert_equal(
        _names(frame, cs.all().name().map(_shout)), ["a!", "Bb!", "c_x!"]
    )
    assert_equal(
        _names(frame, cs.all().name().replace("_x$", "_y")), ["a", "Bb", "c_y"]
    )
    assert_equal(
        _names(frame, cs.all().name().replace("(.)", "$1$1")),
        ["aa", "BBbb", "cc__xx"],
    )
    assert_equal(
        _names(frame, cs.all().name().replace(".", "-", literal=True)),
        ["a", "Bb", "c_x"],
    )
    # Operations compose in order.
    assert_equal(
        _names(frame, (cs.all() + 1).name().suffix("_s").name().prefix("p_")),
        ["p_a_s", "p_Bb_s", "p_c_x_s"],
    )
    assert_equal(
        _names(frame, cs.all().name().prefix("p_").name().to_uppercase()),
        ["P_A", "P_BB", "P_C_X"],
    )
    # keep() undoes earlier renames.
    assert_equal(
        _names(frame, cs.all().name().prefix("p_").name().keep()),
        ["a", "Bb", "c_x"],
    )
    # On one column: applied to the current name, an alias included.
    assert_equal(_names(frame, col("a").name().suffix("_x")), ["a_x"])
    assert_equal(
        _names(frame, col("a").alias("b").name().suffix("_x")), ["b_x"]
    )
    assert_equal(
        _names(frame, (col("a") + col("Bb")).alias("z").name().keep()), ["a"]
    )
    assert_equal(_names(frame, col("Bb").name().map(_shout)), ["Bb!"])
    # An alias after a rename wins.
    assert_equal(_names(frame, col("a").name().prefix("p_").alias("q")), ["q"])
    with assert_raises():
        _ = col("a").name().replace("(", "x")


def test_selectors_beyond_narwhals_pick_by_dtype_name_and_position() raises:
    for n in [0, 2]:
        var frame = _every_dtype(n)
        assert_equal(_picks(frame, cs.integer()), ["i8", "i64", "u32"])
        assert_equal(_picks(frame, cs.signed_integer()), ["i8", "i64"])
        assert_equal(_picks(frame, cs.unsigned_integer()), ["u32"])
        assert_equal(_picks(frame, cs.float()), ["f32", "f64"])
        assert_equal(_picks(frame, cs.decimal()), ["dec"])
        assert_equal(
            _picks(frame, cs.temporal()), ["d", "dt", "dtz", "dur", "tm"]
        )
        assert_equal(_picks(frame, cs.date()), ["d"])
        assert_equal(_picks(frame, cs.time()), ["tm"])
        assert_equal(_picks(frame, cs.duration()), ["dur"])
        assert_equal(_picks(frame, cs.duration("us")), ["dur"])
        assert_equal(_picks(frame, cs.duration(["ms", "ns"])), _no_columns())
        assert_equal(_picks(frame, cs.nested()), ["lst", "st"])
        assert_equal(_picks(frame, cs.binary()), ["bin"])
        assert_equal(
            _picks(frame, cs.starts_with("d")),
            ["dec", "d", "dt", "dtz", "dur"],
        )
        assert_equal(
            _picks(frame, cs.ends_with("z", "32")), ["u32", "f32", "dtz"]
        )
        assert_equal(_picks(frame, cs.contains("at")), ["cat"])
        assert_equal(_picks(frame, cs.contains(["^"])), _no_columns())
        # by_name and by_index keep the listed order.
        assert_equal(_picks(frame, cs.by_name("s", "i8")), ["s", "i8"])
        assert_equal(_picks(frame, cs.by_index(-1, 0)), ["bin", "i8"])
        assert_equal(
            _picks(frame, cs.by_name(["zz", "b"], require_all=False)), ["b"]
        )
        assert_equal(
            _picks(frame, cs.by_index([99], require_all=False)), _no_columns()
        )
        with assert_raises(contains="Unknown selector column"):
            _ = frame.select(cs.by_name("zz"))
        with assert_raises(contains="out of range"):
            _ = frame.select(cs.by_index(99))
        # In a set operation they take schema order like the rest.
        assert_equal(
            _picks(frame, cs.by_name("s", "i8") | cs.boolean()),
            ["i8", "s", "b"],
        )
        assert_equal(
            _picks(frame, cs.numeric() - cs.by_name("dec")),
            ["i8", "i64", "u32", "f32", "f64"],
        )


def _with_nulls() raises -> DataFrame:
    return DataFrame(
        [
            Series("id", Column[Int64]([2, 1, 2])),
            Series("a", Column[Int64]([1, 2, 3], [True, False, True])),
            Series("b", Column[Int64]([4, 5, 6])),
            Series("x", Column[Float64]([0.5, 0.0, 1.5], [True, False, True])),
        ]
    )


def test_column_list_methods_take_selectors() raises:
    var frame = _with_nulls()
    var lazy = frame.lazy()
    var values = cs.integer() - cs.by_name("id")

    var dropped = frame.drop(cs.integer())
    assert_equal(dropped.columns(), ["x"])
    assert_frame(lazy.drop(cs.integer()).collect(), dropped)
    assert_frame(frame.drop(col(["a", "b"])), frame.select(["id", "x"]))

    var cast = frame.cast(values, "float64")
    assert_true(cast.column("a").dtype() == DataType.FLOAT64)
    assert_true(cast.column("b").dtype() == DataType.FLOAT64)
    assert_true(cast.column("id").dtype() == DataType.INT64)
    assert_equal(cast.columns(), frame.columns())
    assert_frame(lazy.cast(values, "float64").collect(), cast)

    var filled = frame.fill_null(0, subset=cs.integer())
    assert_equal(filled.item(1, "a").int64(), Int64(0))
    assert_true(filled.column("x").null_count() == 1)
    assert_frame(lazy.fill_null(0, subset=cs.integer()).collect(), filled)
    assert_frame(frame.fill_null(0, subset=cs.matches("^zz$")), frame)
    assert_frame(lazy.fill_null(0, subset=cs.matches("^zz$")).collect(), frame)

    var long = frame.unpivot(on=values, index=["id"])
    assert_frame(long, frame.unpivot(["a", "b"], ["id"]))
    assert_frame(lazy.unpivot(on=values, index=["id"]).collect(), long)
    with assert_raises(contains="matched no columns"):
        _ = frame.unpivot(on=cs.boolean())
    with assert_raises(contains="matched no columns"):
        _ = lazy.unpivot(on=cs.boolean())

    var sorted = frame.sort(cs.by_name("id", "b"))
    assert_frame(sorted, frame.sort(["id", "b"]))
    assert_frame(lazy.sort(cs.by_name("id", "b")).collect(), sorted)

    with assert_raises(contains="column names or a selector"):
        _ = frame.drop(col("a") + 1)
