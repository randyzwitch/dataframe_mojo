"""Narwhals dtypes and Schema (#1700): `dtypes` members are the DataTypes
they name, with Narwhals' defaults, and a Schema is an ordered name -> dtype
mapping that frames, plans, readers and Arrow agree on, eager and lazy."""
# contract-group: api.narwhals
# contract-group: table.schema
from std.collections import Dict
from std.os import getenv, mkdir
from std.os.path import exists
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Field,
    Schema,
    Series,
    col,
    export_arrow,
    from_dict,
    from_dicts,
    read_csv,
    scan_csv,
)
from dataframe.io.arrow import ArrowArray, ArrowSchema, _call_array_release
from dataframe import dtypes, selectors as cs
from tests.support.coverage_compare import assert_frame


def _frame() raises -> DataFrame:
    return DataFrame(
        [
            Series("a", Column[Int64]([1, 2, 3])),
            Series("s", Column[String](["x", "y", "z"])),
            Series("f", Column[Float64]([0.5, 1.5, 2.5])),
        ]
    )


def _path(name: String) raises -> String:
    var root = getenv("COVERAGE_TEST_TMP") + "/dtypes-schema"
    if not exists(root):
        mkdir(root)
    return root + "/" + name


def test_dtypes_name_the_flat_types() raises:
    assert_equal(dtypes.Int8, DataType.INT8)
    assert_equal(dtypes.Int16, DataType.INT16)
    assert_equal(dtypes.Int32, DataType.INT32)
    assert_equal(dtypes.Int64, DataType.INT64)
    assert_equal(dtypes.Int128, DataType.INT128)
    assert_equal(dtypes.UInt8, DataType.UINT8)
    assert_equal(dtypes.UInt16, DataType.UINT16)
    assert_equal(dtypes.UInt32, DataType.UINT32)
    assert_equal(dtypes.UInt64, DataType.UINT64)
    assert_equal(dtypes.UInt128, DataType.UINT128)
    assert_equal(dtypes.Float16, DataType.FLOAT16)
    assert_equal(dtypes.Float32, DataType.FLOAT32)
    assert_equal(dtypes.Float64, DataType.FLOAT64)
    assert_equal(dtypes.Boolean, DataType.BOOL)
    assert_equal(dtypes.String, DataType.STRING)
    assert_equal(dtypes.Binary, DataType.BINARY)
    assert_equal(dtypes.Categorical, DataType.CATEGORICAL)
    assert_equal(dtypes.Date, DataType.DATE)
    assert_equal(dtypes.Time, DataType.TIME)


def test_dtype_constructors_use_narwhals_defaults() raises:
    # Narwhals: Datetime(time_unit="us", time_zone=None), Duration("us"),
    # Decimal(precision=None -> 38, scale=0).
    assert_equal(dtypes.Datetime(), DataType.datetime("us"))
    assert_equal(dtypes.Datetime().time_zone(), "")
    var zoned = dtypes.Datetime("ms", "UTC")
    assert_equal(zoned.unit(), "ms")
    assert_equal(zoned.time_zone(), "UTC")
    assert_equal(dtypes.Datetime(time_unit="ns"), DataType.datetime("ns"))
    assert_equal(dtypes.Duration(), DataType.duration("us"))
    assert_equal(dtypes.Duration("ns").unit(), "ns")
    assert_equal(dtypes.Decimal().precision(), 38)
    assert_equal(dtypes.Decimal().scale(), 0)
    assert_equal(dtypes.Decimal(10, 2), DataType.decimal(10, 2))
    var labels = dtypes.Enum(["b", "a"])
    assert_true(labels.is_enum())
    assert_equal(labels.categories(), ["b", "a"])
    assert_equal(dtypes.List(dtypes.Int64), DataType.list(DataType.INT64))
    assert_equal(dtypes.List(dtypes.Int64).inner(), dtypes.Int64)
    var array = dtypes.Array(dtypes.Int8, 3)
    assert_true(array.is_array())
    assert_equal(array.width(), 3)
    assert_equal(array.inner(), dtypes.Int8)
    var from_fields = dtypes.Struct(
        [Field("a", dtypes.Int64), Field("b", dtypes.String)]
    )
    var from_mapping = dtypes.Struct({"a": dtypes.Int64, "b": dtypes.String})
    assert_equal(from_fields, from_mapping)
    assert_equal(from_fields.field_names(), ["a", "b"])
    assert_equal(
        dtypes.List(dtypes.Struct({"t": dtypes.Datetime("ms", "UTC")})).name(),
        "list[struct[t: datetime[ms, UTC]]]",
    )
    with assert_raises(contains="time unit"):
        _ = dtypes.Datetime("s")
    with assert_raises(contains="precision"):
        _ = dtypes.Decimal(39)
    with assert_raises(contains="unique"):
        _ = dtypes.Struct([Field("a", dtypes.Int64), Field("a", dtypes.Int8)])


def test_dtypes_go_where_dtype_names_do() raises:
    var frame = _frame()
    var by_name = frame.select(col("a").cast("int32"))
    assert_frame(frame.select(col("a").cast(dtypes.Int32)), by_name)
    assert_frame(
        frame.lazy().select(col("a").cast(dtypes.Int32)).collect(), by_name
    )
    # Frame casts by selector and by mapping.
    var narrowed = frame.cast(cs.by_dtype(dtypes.Int64), dtypes.Int8)
    assert_equal(narrowed.schema()["a"], dtypes.Int8)
    assert_frame(
        frame.lazy().cast(cs.by_dtype(dtypes.Int64), dtypes.Int8).collect(),
        narrowed,
    )
    var mapping = Dict[String, DataType]()
    mapping["a"] = dtypes.Float32
    mapping["f"] = dtypes.Float32
    var floats = frame.cast(mapping)
    assert_equal(
        floats.dtypes(), [dtypes.Float32, dtypes.String, dtypes.Float32]
    )
    assert_frame(frame.lazy().cast(mapping).collect(), floats)
    assert_frame(frame.cast({"a": dtypes.Int16}), frame.cast({"a": "int16"}))
    # Selectors by exact dtype, as separate arguments or a list.
    assert_equal(
        frame.select(cs.by_dtype(dtypes.Int64, dtypes.Float64)).columns(),
        ["a", "f"],
    )
    assert_equal(
        frame.lazy().select(cs.by_dtype([dtypes.String])).collect().columns(),
        ["s"],
    )
    var zoned = frame.select_exprs(
        [col("a").cast(dtypes.Datetime("ms", "UTC")).alias("t"), col("a")]
    )
    assert_equal(
        zoned.select(cs.by_dtype(dtypes.Datetime("ms", "UTC"))).columns(),
        ["t"],
    )
    assert_equal(
        zoned.select(cs.by_dtype(dtypes.Datetime("us", "UTC"))).width(), 0
    )
    var nested = frame.select(col("a").implode())
    assert_equal(
        nested.select(cs.by_dtype(dtypes.List(dtypes.Int64))).columns(), ["a"]
    )
    # strptime takes the target type.
    var text = DataFrame([Series("d", Column[String](["2024-01-02"]))])
    var parsed = text.select(col("d").str().strptime(dtypes.Date, "%Y-%m-%d"))
    assert_equal(parsed.schema()["d"], dtypes.Date)
    assert_frame(
        text.lazy()
        .select(col("d").str().strptime(dtypes.Date, "%Y-%m-%d"))
        .collect(),
        parsed,
    )
    assert_frame(
        DataFrame([text.column("d").str().strptime(dtypes.Date, "%Y-%m-%d")]),
        parsed,
    )


def test_schema_is_an_ordered_mapping() raises:
    var schema = Schema({"b": dtypes.Int64, "a": dtypes.String})
    assert_equal(len(schema), 2)
    assert_equal(schema.len(), 2)
    assert_equal(schema.names(), ["b", "a"])
    assert_equal(schema.keys(), ["b", "a"])
    assert_equal(schema.dtypes(), [dtypes.Int64, dtypes.String])
    assert_equal(schema.values(), [dtypes.Int64, dtypes.String])
    assert_equal(schema["a"], dtypes.String)
    assert_true("b" in schema)
    assert_false("c" in schema)
    assert_true(schema.get("a"))
    assert_false(schema.get("c"))
    with assert_raises(contains="Unknown column"):
        _ = schema["c"]
    var seen = List[String]()
    for name in schema:
        seen.append(name)
    assert_equal(seen, ["b", "a"])
    var items = schema.items()
    assert_equal(items[1].name, "a")
    assert_equal(items[1].dtype, dtypes.String)
    assert_equal(String(schema), 'Schema({"b": int64, "a": string})')
    # Every way to build one agrees.
    assert_equal(Schema({"b": "int64", "a": "string"}), schema)
    assert_equal(Schema(["b", "a"], [dtypes.Int64, dtypes.String]), schema)
    assert_equal(
        Schema([Field("b", dtypes.Int64), Field("a", dtypes.String)]), schema
    )
    var pairs: List[Tuple[String, DataType]] = [
        ("b", dtypes.Int64),
        ("a", dtypes.String),
    ]
    assert_equal(Schema(pairs), schema)
    var names = Dict[String, String]()
    names["b"] = "int64"
    names["a"] = "string"
    assert_equal(Schema(names), schema)
    # Order matters, as for an OrderedDict.
    assert_true(Schema({"a": dtypes.String, "b": dtypes.Int64}) != schema)
    # A repeated name keeps its first position and its last dtype.
    var repeated: List[Tuple[String, DataType]] = [
        ("x", dtypes.Int64),
        ("y", dtypes.String),
        ("x", dtypes.Int8),
    ]
    assert_equal(Schema(repeated), Schema({"x": "int8", "y": "string"}))
    assert_equal(len(Schema()), 0)
    with assert_raises(contains="not-a-dtype"):
        _ = Schema({"x": "not-a-dtype"})
    with assert_raises(contains="one dtype per name"):
        _ = Schema(["x"], List[DataType]())


def test_frames_and_plans_return_one_schema() raises:
    var frame = _frame()
    var expected = Schema(
        {"a": dtypes.Int64, "s": dtypes.String, "f": dtypes.Float64}
    )
    assert_equal(frame.schema(), expected)
    assert_equal(frame.collect_schema(), expected)
    assert_equal(frame.lazy().schema(), expected)
    assert_equal(frame.lazy().collect_schema(), expected)
    var plan = frame.lazy().with_columns(
        col("a").cast(dtypes.Float32).alias("g")
    )
    assert_equal(plan.collect_schema()["g"], dtypes.Float32)
    assert_equal(plan.collect_schema(), plan.collect().schema())
    assert_equal(plan.columns(), plan.collect_schema().names())
    # Categoricals compare by type, not by the labels their data holds.
    var cats = frame.select(col("s").cast(dtypes.Categorical))
    assert_equal(cats.schema(), Schema({"s": dtypes.Categorical}))
    assert_equal(cats.lazy().head(0).collect_schema(), cats.schema())
    var labels = dtypes.Enum(["x", "y", "z"])
    var enums = frame.select(col("s").cast(labels))
    assert_equal(enums.schema(), Schema({"s": labels}))
    assert_true(enums.schema() != Schema({"s": dtypes.Enum(["z", "y", "x"])}))


def test_schema_round_trips_through_arrow() raises:
    var schema = Schema(
        {
            "i": dtypes.Int32,
            "u": dtypes.UInt8,
            "f": dtypes.Float32,
            "b": dtypes.Boolean,
            "s": dtypes.String,
            "bin": dtypes.Binary,
            "d": dtypes.Date,
            "t": dtypes.Time,
            "ts": dtypes.Datetime("ms", "UTC"),
            "dur": dtypes.Duration("ns"),
            "dec": dtypes.Decimal(10, 2),
            "e": dtypes.Enum(["lo", "hi"]),
            "c": dtypes.Categorical,
            "l": dtypes.List(dtypes.Int64),
            "a": dtypes.Array(dtypes.Float64, 2),
            "st": dtypes.Struct({"x": dtypes.Int64, "y": dtypes.String}),
        }
    )
    var exported = schema.to_arrow()
    assert_true(exported.release != 0)
    assert_equal(Int(exported.n_children), len(schema))
    var back = Schema.from_arrow(exported)
    assert_equal(exported.release, 0)
    # An enum crosses Arrow as a plain dictionary and reads back as a
    # categorical with its labels (#1742); every other type round-trips.
    assert_true(back["e"].is_categorical())
    assert_false(back["e"].is_enum())
    assert_equal(back.names(), schema.names())
    for name in schema:
        if name != "e":
            assert_equal(back[name], schema[name])
    var empty = Schema().to_arrow()
    assert_equal(len(Schema.from_arrow(empty)), 0)
    # A frame's exported schema reads back as the frame's schema.
    var frame = _frame()
    var array = ArrowArray()
    var described = ArrowSchema()
    export_arrow(frame, array, described)
    assert_equal(Schema.from_arrow(described), frame.schema())
    _call_array_release(Pointer(to=array).unsafe_origin_cast[MutAnyOrigin]())
    assert_equal(array.release, 0)
    var released = Schema().to_arrow()
    _ = Schema.from_arrow(released)
    with assert_raises(contains="released"):
        _ = Schema.from_arrow(released)


def test_constructors_and_readers_take_a_schema() raises:
    var frame = _frame()
    var schema = Schema(
        {"f": dtypes.Float32, "a": dtypes.Int32, "s": dtypes.String}
    )
    var typed = from_dict(frame.to_dict(), schema)
    assert_equal(typed.schema(), schema)
    var literal = from_dict(
        frame.to_dict(),
        {"a": dtypes.Int8, "s": dtypes.String, "f": dtypes.Float64},
    )
    assert_equal(literal.schema()["a"], dtypes.Int8)
    assert_equal(from_dicts(frame.to_dicts(), schema).schema(), schema)
    assert_frame(DataFrame.from_dicts(frame.to_dicts(), schema), typed)
    var path = _path("schema.csv")
    frame.write_csv(path)
    # An explicit CSV schema names the file's columns in file order.
    var in_file = Schema(
        {"a": dtypes.Int32, "s": dtypes.String, "f": dtypes.Float32}
    )
    var read = read_csv(path, in_file)
    assert_equal(read.schema(), in_file)
    assert_frame(read, typed.select(["a", "s", "f"]))
    # schema_overrides takes dtypes or dtype names.
    var overrides = Schema({"a": dtypes.Int16})
    var narrowed = read_csv(path, schema_overrides=overrides)
    assert_equal(narrowed.schema()["a"], dtypes.Int16)
    assert_frame(scan_csv(path, schema_overrides=overrides).collect(), narrowed)
    var names = Dict[String, String]()
    names["a"] = "int16"
    assert_frame(read_csv(path, schema_overrides=names), narrowed)
    assert_equal(
        scan_csv(path, schema_overrides=overrides).collect_schema(),
        narrowed.schema(),
    )
