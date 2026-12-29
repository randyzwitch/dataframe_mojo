# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import Column, DataFrame, DataType, Series, StringColumn, col
from dataframe_metal.text_lengths import execute_text_length, plan_text_length


# requires: metal
def test_metal_text_length_codepoints_bytes_alias_and_null_slice() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "text",
        StringColumn(
            ["ignore", "", "a", "é", "🙂", "aé🙂"],
            [True, True, True, True, True, False],
        ),
    ).slice(1, 5)
    var frame = DataFrame(
        [Series._from_chunks([source.slice(0, 2), source.slice(2, 3)])]
    )
    var chars_query = frame.lazy().select(
        col("text").str().len_chars().alias("characters")
    )
    var bytes_query = frame.lazy().select(
        col("text").str().len_bytes().alias("bytes")
    )
    var routed = chars_query.profile(accelerator=require_metal())
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    assert_true(Bool(plan_text_length(chars_query)))
    assert_true(Bool(plan_text_length(bytes_query)))
    var obs = ArcPointer(DeviceObservation())
    bytes_query._plan._device_observation = obs
    var chars = execute_text_length(chars_query)[0].copy()
    var bytes = execute_text_length(bytes_query)[0].copy()
    assert_true(chars.equals(chars_query.collect(engine="cpu")))
    assert_true(bytes.equals(bytes_query.collect(engine="cpu")))
    assert_equal(obs[].completed_launches.load(), Int64(2))
    assert_equal(obs[].upload_bytes.load(), Int64(7 * 8))

    chars_query._plan._device_memory_limit = 48
    var bounded_observation = ArcPointer(DeviceObservation())
    chars_query._plan._device_observation = bounded_observation
    var bounded = execute_text_length(chars_query)[0].copy()
    assert_true(bounded.equals(chars))
    assert_true(bounded_observation[].peak_reserved_bytes.load() <= 48)
    assert_true(bounded.equals(chars_query.collect(engine="cpu")))
    assert_true(bounded_observation[].completed_launches.load() > 2)
    var valid: List[Bool] = [True, True, True, True, False]
    assert_true(
        chars.column("characters").equals(
            Series("characters", Column[Int64]([0, 1, 1, 1, 0], valid))
        )
    )
    assert_true(
        bytes.column("bytes").equals(
            Series("bytes", Column[Int64]([0, 1, 2, 4, 0], valid))
        )
    )
    chars_query._plan._device_memory_limit = 1
    with assert_raises(contains="budget"):
        _ = execute_text_length(chars_query)


# requires: metal
def test_metal_binary_size_bytes_preserves_dtype_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var binary = StringColumn.from_bytes(
        [[0, 255, 65], [], [128, 129], [1, 2, 3, 4]],
        [True, True, False, True],
    )
    var frame = DataFrame(
        [Series("payload", binary^).with_dtype(DataType.BINARY)]
    )
    var query = frame.lazy().select(
        col("payload").bin().size("b").alias("nbytes")
    )
    assert_true(Bool(plan_text_length(query)))
    var actual = execute_text_length(query)[0].copy()
    assert_true(actual.equals(query.collect(engine="cpu")))
    assert_true(actual.column("nbytes").dtype() == DataType.UINT32)
    assert_true(
        actual.column("nbytes").equals(
            Series(
                "nbytes",
                Column[UInt32]([3, 0, 0, 4], [True, True, False, True]),
            )
        )
    )
    assert_true(
        not plan_text_length(
            frame.lazy().select(col("payload").bin().size("kb"))
        )
    )


# requires: metal
def test_metal_category_lengths_enum_codes_and_sliced_nulls() raises:
    from dataframe.dtype import CategoricalDictionary
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var labels = CategoricalDictionary()
    labels.append("é")
    labels.append("雪a")
    labels.append("")
    var cats = Series(
        "s",
        Column[UInt32](
            [0, 1, 0, 2, UInt32.max, 1], [True, True, True, True, False, True]
        ),
    ).with_dtype(DataType.categorical(labels^))
    var enums = Series(
        "s",
        Column[UInt8](
            [0, 1, 0, 2, 255, 1], [True, True, True, True, False, True]
        ),
    ).with_dtype(DataType.enum(["é", "雪a", ""]))
    var many: List[String] = ["é", "雪a", ""]
    for i in range(260):
        many.append(String(i))
    var wide = Series(
        "s",
        Column[UInt16](
            [0, 1, 0, 2, 65535, 1], [True, True, True, True, False, True]
        ),
    ).with_dtype(DataType.enum(many))
    for source in [cats.copy(), enums.copy(), wide.copy()]:
        var frame = DataFrame([source.slice(1, 5)])
        for chars in [False, True]:
            var cat = col("s").cat()
            var expression = cat.len_chars() if chars else cat.len_bytes()
            var query = frame.lazy().select(expression.alias("n"))
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            var actual = execute_text_length(query)
            var lengths: List[Int64] = [4, 2, 0, 0, 4]
            if chars:
                lengths = [2, 1, 0, 0, 2]
            var expected = DataFrame(
                [
                    Series(
                        "n",
                        Column[Int64](
                            lengths^, [True, True, True, False, True]
                        ),
                    )
                ]
            )
            assert_true(actual[0].equals(expected))
            assert_true(query.collect(engine="cpu").equals(expected))
            assert_equal(obs[].completed_launches.load(), Int64(1))
        var empty = frame.clear()
        var q = empty.lazy().select(col("s").cat().len_bytes())
        assert_true(Bool(plan_text_length(q)))
        assert_equal(execute_text_length(q)[0].height(), 0)


# requires: metal
def test_metal_ascii_case_sliced_nullable_and_empty_strings() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "text",
        StringColumn(
            ["outside", "aBc", "", "MiXeD", "hidden"],
            [True, True, True, True, False],
        ),
    ).slice(1, 4)
    var frame = DataFrame(
        [Series._from_chunks([source.slice(0, 2), source.slice(2, 2)])]
    )
    var upper = frame.lazy().select(
        col("text").str().to_uppercase().alias("case")
    )
    var lower = frame.lazy().select(
        col("text").str().to_lowercase().alias("case")
    )
    assert_true(Bool(plan_text_length(upper)))
    assert_true(Bool(plan_text_length(lower)))
    var observation = ArcPointer(DeviceObservation())
    upper._plan._device_observation = observation
    var actual_upper = execute_text_length(upper)[0].copy()
    var actual_lower = execute_text_length(lower)[0].copy()
    assert_true(
        actual_upper.equals(
            DataFrame(
                [
                    Series(
                        "case",
                        StringColumn(
                            ["ABC", "", "MIXED", ""],
                            [True, True, True, False],
                        ),
                    )
                ]
            )
        )
    )
    assert_true(actual_upper.equals(upper.collect(engine="cpu")))
    assert_true(
        actual_lower.equals(
            DataFrame(
                [
                    Series(
                        "case",
                        StringColumn(
                            ["abc", "", "mixed", ""],
                            [True, True, True, False],
                        ),
                    )
                ]
            )
        )
    )
    assert_true(actual_lower.equals(lower.collect(engine="cpu")))
    assert_equal(observation[].completed_launches.load(), Int64(2))
    # The null slot still spans six bytes ("hidden"). One row requires
    # two Int64 offsets plus input, output and staging for all six bytes.
    var bounded = ArcPointer(DeviceObservation())
    upper._plan._device_memory_limit = 34
    upper._plan._device_observation = bounded
    assert_true(execute_text_length(upper)[0].equals(actual_upper))
    assert_true(bounded[].completed_launches.load() > 2)
    var declined = ArcPointer(DeviceObservation())
    upper._plan._device_observation = declined
    upper._plan._device_memory_limit = 33
    with assert_raises(contains="budget"):
        _ = execute_text_length(upper)
    assert_equal(declined[].completed_launches.load(), Int64(0))


# requires: metal
def test_metal_unicode_uppercase_expansion_budget() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()

    var frame = DataFrame(
        [
            Series(
                "text",
                StringColumn(
                    [
                        "ASCII",
                        "café",
                        "雪",
                        "🙂",
                        "",
                        "ßﬃ",
                        "ΐ",
                        "𐐨\x00",
                        "hidden",
                    ],
                    [True, True, True, True, True, True, True, True, False],
                ),
            )
        ]
    )
    var expr = col("text").str().to_uppercase().alias("case")
    var query = frame.lazy().select(expr)
    assert_true(plan_text_length(query).value().expanded_case)
    query._plan._device_memory_limit = 60
    var routed = query.profile(accelerator=MetalRuntime(memory_limit_bytes=60))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 1)
    assert_true(routed[0].equals(query.collect(engine="cpu")))
    assert_equal(routed[0].column("case").string().value(5), "SSFFI")
    assert_equal(routed[0].column("case").string().value(6), "Ϊ́")
    # Two offsets, two input bytes, six bytes each for output and staging.
    var worst = (
        DataFrame([Series("text", StringColumn(["ΐ"]))]).lazy().select(expr)
    )
    var obs = ArcPointer(DeviceObservation())
    worst._plan._device_observation = obs
    worst._plan._device_memory_limit = 29
    with assert_raises(contains="budget"):
        _ = execute_text_length(worst)
    assert_equal(obs[].completed_launches.load(), Int64(0))
    worst._plan._device_memory_limit = 30
    assert_true(
        execute_text_length(worst)[0].equals(worst.collect(engine="cpu"))
    )
    assert_equal(obs[].peak_reserved_bytes.load(), Int64(30))


# requires: metal
def test_metal_binary_get_sliced_windows_signed_indices_and_bounds() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var binary = StringColumn.from_bytes(
        [[17], [0, 255, 65], [], [128, 129], [], [255], [42]],
        [True, True, False, True, True, True, True],
    )
    var source = Series("payload", binary^).with_dtype(DataType.BINARY)
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 3), source.slice(4, 2)])]
    )
    for index in [0, 1, 3, -1, -2, -3, Int.min, Int.max]:
        var query = frame.lazy().select(
            col("payload").bin().get(index, null_on_oob=True).alias("byte")
        )
        assert_true(Bool(plan_text_length(query)))
        query._plan._device_memory_limit = 40
        var observation = ArcPointer(DeviceObservation())
        query._plan._device_observation = observation
        var result = execute_text_length(query)[0].copy()
        assert_true(result.column("byte").dtype() == DataType.UINT8)
        assert_true(result.equals(query.collect(engine="cpu")))
        assert_equal(observation[].completed_launches.load(), Int64(5))
        assert_true(observation[].peak_reserved_bytes.load() <= 40)

    # An empty null row must not fault, while a valid empty row must.
    var strict = (
        frame.slice(0, 3)
        .lazy()
        .select(col("payload").bin().get(-1).alias("last"))
    )
    var last = execute_text_length(strict)[0].copy()
    assert_true(last.equals(strict.collect(engine="cpu")))
    assert_true(
        last.column("last").equals(
            Series("last", Column[UInt8]([65, 0, 129], [True, False, True]))
        )
    )
    var fault = frame.lazy().select(col("payload").bin().get(0))
    with assert_raises(contains="bin.get index is out of bounds"):
        _ = execute_text_length(fault)
    with assert_raises(contains="bin.get index is out of bounds"):
        _ = fault.collect(engine="cpu")
    fault._plan._device_memory_limit = 34
    var rejected = ArcPointer(DeviceObservation())
    fault._plan._device_observation = rejected
    with assert_raises(contains="budget"):
        _ = execute_text_length(fault)
    assert_equal(rejected[].completed_launches.load(), Int64(0))


# requires: metal
def test_metal_text_slice_bounds_unicode_binary_chunks_and_empty() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var raw = Series(
        "x",
        StringColumn(
            ["skip", "aé🙂", "éb", "", "null", "abc", "雪a", "z"],
            [True, True, True, True, False, True, True, True],
        ),
    )
    var parts = Series._from_chunks([raw.slice(1, 4), raw.slice(5, 3)])
    var frame = DataFrame([parts.copy()])
    var s = col("x").str()
    var inputs = [
        s.slice(1, 1),
        s.head(2),
        s.tail(1),
        s.slice(-8, 2),
        s.slice(-2),
        s.tail(0),
        s.slice(20, 1),
    ]
    var answers: List[List[String]] = [
        ["é", "́", "", "", "b", "a", ""],
        ["aé", "é", "", "", "ab", "雪a", "z"],
        ["🙂", "b", "", "", "c", "a", "z"],
        ["aé", "é", "", "", "ab", "雪a", "z"],
        ["é🙂", "́b", "", "", "bc", "雪a", "z"],
        ["", "", "", "", "", "", ""],
        ["", "", "", "", "", "", ""],
    ]
    for i in range(len(inputs)):
        var query = frame.lazy().select(inputs[i].alias("y"))
        var seen = ArcPointer(DeviceObservation())
        query._plan._device_memory_limit = 70
        query._plan._device_observation = seen
        var actual = execute_text_length(query)[0].copy()
        var expected = Series(
            "y",
            StringColumn(
                answers[i].copy(), [True, True, True, False, True, True, True]
            ),
        )
        assert_true(actual.column("y").equals(expected))
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(seen[].completed_launches.load() >= 4)
        assert_true(seen[].peak_reserved_bytes.load() <= 70)
    var binary = DataFrame([raw.slice(1, 7).with_dtype(DataType.BINARY)])
    var b = col("x").bin()
    for expr in [
        b.slice(-8, 2),
        b.head(2),
        b.tail(1),
        b.slice(1, 3),
        b.tail(0),
    ]:
        var query = binary.lazy().select(expr.alias("y"))
        query._plan._device_memory_limit = 60
        var actual = execute_text_length(query)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("y").dtype() == DataType.BINARY)
        assert_true(actual.item(3, "y").is_null())
    var clipped = execute_text_length(binary.lazy().select(b.slice(-8, 2)))[
        0
    ].copy()
    assert_true(
        clipped.column("x").equals(
            Series(
                "x",
                StringColumn(
                    ["a", "", "", "", "", "", ""],
                    [True, True, True, False, True, True, True],
                ),
            ).with_dtype(DataType.BINARY)
        )
    )
    assert_true(not plan_text_length(binary.lazy().select(b.slice(0, -2))))
    assert_true(not plan_text_length(frame.lazy().select(s.slice(0, -2))))
    var empty = binary.clear()
    assert_true(
        execute_text_length(empty.lazy().select(b.head(1)))[0].equals(empty)
    )


# requires: metal
def test_metal_category_slice_reuses_label_bounds() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe.dtype import CategoricalDictionary

    _ = require_metal()
    var labels = CategoricalDictionary()
    labels.append("a🙂")
    labels.append("雪é")
    labels.append("")
    var cat = Series(
        "x",
        Column[UInt32](
            [2, 0, 1, UInt32.max, 0, 2], [True, True, True, False, True, True]
        ),
    ).with_dtype(DataType.categorical(labels^))
    var enum_values = Series(
        "x",
        Column[UInt8](
            [2, 0, 1, 255, 0, 2], [True, True, True, False, True, True]
        ),
    ).with_dtype(DataType.enum(["a🙂", "雪é", ""]))
    for values in [cat^, enum_values^]:
        var frame = DataFrame([values.slice(1, 5)])
        var query = frame.lazy().select(col("x").cat().slice(-2, 1).alias("y"))
        var actual = execute_text_length(query)[0].copy()
        var expected = Series(
            "y",
            StringColumn(
                ["a", "e", "", "a", ""], [True, True, False, True, True]
            ),
        )
        assert_true(actual.column("y").equals(expected))
        assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_hex_string_and_binary_projections() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "s",
        StringColumn(
            ["outside", "00fF", "", "9", "aA", "zz", "00 1", "🙂", "aB12", "f"],
            [True, True, True, True, True, True, True, True, True, False],
        ),
    )
    for binary in [False, True]:
        var input = source.copy()
        if binary:
            input = input.with_dtype(DataType.BINARY)
        var frame = DataFrame(
            [Series._from_chunks([input.slice(1, 5), input.slice(6, 4)])]
        )
        var x = col("s")
        var encode = x.bin().encode("hex") if binary else x.str().encode("hex")
        var decode = (
            x.bin()
            .decode("hex", strict=False) if binary else x.str()
            .decode("hex", strict=False)
        )
        for expr in [encode.copy(), decode.copy()]:
            var query = frame.lazy().select(expr.alias("out"))
            assert_true(Bool(plan_text_length(query)))
            var observed = ArcPointer(DeviceObservation())
            query._plan._device_observation = observed
            query._plan._device_memory_limit = 44
            var actual = execute_text_length(query)[0].copy()
            assert_true(actual.equals(query.collect(engine="cpu")))
            assert_true(observed[].completed_launches.load() > 2)
            assert_true(observed[].peak_reserved_bytes.load() <= 44)
            var empty = frame.clear().lazy().select(expr.alias("out"))
            assert_true(
                execute_text_length(empty)[0].equals(
                    empty.collect(engine="cpu")
                )
            )
        var strict = x.bin().decode("hex") if binary else x.str().decode("hex")
        for index in [2, 4, 5, 6]:
            var bad = frame.slice(index, 1).lazy().select(strict)
            with assert_raises(contains="invalid `hex` encoding"):
                _ = execute_text_length(bad)
        var valid = frame.slice(7, 2).lazy().select(strict)
        assert_true(
            execute_text_length(valid)[0].equals(valid.collect(engine="cpu"))
        )
        var other = (
            x.bin()
            .decode("base64url") if binary else x.str()
            .decode("base64url")
        )
        assert_true(not plan_text_length(frame.lazy().select(other)))

    var raw = StringColumn.from_bytes(
        [[255, 0, 128], [], [255, 255], [65, 97]], [True, True, False, True]
    )
    var payload = DataFrame([Series("b", raw^).with_dtype(DataType.BINARY)])
    var query = payload.lazy().select(col("b").bin().encode("hex").alias("h"))
    var encoded = execute_text_length(query)[0].copy()
    assert_true(encoded.equals(query.collect(engine="cpu")))
    assert_equal(encoded.item(0, "h").string(), String("ff0080"))
    query._plan._device_memory_limit = 30
    var rejected = ArcPointer(DeviceObservation())
    query._plan._device_observation = rejected
    with assert_raises(contains="budget"):
        _ = execute_text_length(query)
    assert_equal(rejected[].completed_launches.load(), Int64(0))


# requires: metal
def test_metal_latin_nfd() raises:
    from tests.support.metal_outcomes import require_metal

    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    ["skip", "Été", "", "ÿÅñØß", "ascii"],
                    [True, True, False, True, True],
                ),
            ).slice(1, 4)
        ]
    )
    var x = col("s").str()
    var query = frame.lazy().select(x.normalize("NFD").alias("normalized"))
    var expected = query.collect(engine="cpu")
    assert_true(Bool(plan_text_length(query)))
    assert_true(execute_text_length(query)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    assert_true(report.item(report.height() - 1, "result_used").bool())
    assert_true(
        report.item(report.height() - 1, "gpu_completed_launches").int64() > 0
    )
    assert_true(Bool(plan_text_length(frame.lazy().select(x.normalize("NFC")))))
    var complex_frame = DataFrame([Series("s", StringColumn(["é", "東京"]))])
    assert_true(
        not Bool(
            plan_text_length(complex_frame.lazy().select(x.normalize("NFD")))
        )
    )


# requires: metal
def test_metal_latin_nfd_full_range() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe.text.unicode.normalization import normalize_series

    _ = require_metal()
    var bytes = List[UInt8]()
    for i in range(256):
        if i < 128:
            bytes.append(UInt8(i))
        else:
            bytes.append(UInt8(192 + i // 64))
            bytes.append(UInt8(128 + i % 64))
    var all_chars = String(unsafe_from_utf8=Span(bytes))
    var s = Series("s", StringColumn([all_chars.copy(), "", all_chars.copy()]))
    var frame = DataFrame([s.copy()])
    var query = frame.lazy().select(col("s").str().normalize("NFD"))
    var got = execute_text_length(query)[0].copy()
    var reference = normalize_series(s, "NFD")
    assert_true(got.column("s").equals(reference))


# requires: metal
def test_metal_base64_encode_rows() raises:
    from tests.support.metal_outcomes import require_metal

    var device = require_metal()
    var source = Series(
        "s",
        StringColumn(
            ["skip", "", "f", "fo", "foo", "🙂", "ignored", "é"],
            [True, True, True, True, True, True, False, True],
        ),
    )
    for binary in [False, True]:
        var input = source.copy()
        if binary:
            input = input.with_dtype(DataType.BINARY)
        var frame = DataFrame(
            [Series._from_chunks([input.slice(1, 4), input.slice(5, 3)])]
        )
        var x = col("s")
        var expr = (
            x.bin().encode("base64") if binary else x.str().encode("base64")
        )
        var query = frame.lazy().select(expr.alias("encoded"))
        assert_true(Bool(plan_text_length(query)))
        var expected = query.collect(engine="cpu")
        var routed = query.profile(accelerator=device)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = 80
        assert_true(execute_text_length(query)[0].equals(expected))
        assert_true(observed[].completed_launches.load() > 2)
        assert_true(observed[].peak_reserved_bytes.load() <= 80)
        var empty = frame.clear().lazy().select(expr.alias("encoded"))
        assert_true(
            execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
        )
        var other = (
            x.bin()
            .encode("base64url") if binary else x.str()
            .encode("base64url")
        )
        assert_true(not plan_text_length(frame.lazy().select(other)))


# requires: metal
def test_metal_latin1_and_cjk_lowercase() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var expr = col("text").str().to_lowercase().alias("lower")
    var frame = DataFrame([Series("text", StringColumn(["Río", "雪"]))])
    var query = frame.lazy().select(expr)
    var expected = query.collect(engine="cpu")
    assert_true(Bool(plan_text_length(query)))
    assert_true(execute_text_length(query)[0].equals(expected))
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var source = Series(
        "text",
        StringColumn(
            ["outside", "ÀÖ×ØÞ", "ßÿ", "一龥", "İ", "ÉCOLE", ""],
            [True, True, True, True, False, True, True],
        ),
    )
    var mixed = DataFrame(
        [Series._from_chunks([source.slice(1, 3), source.slice(4, 3)])]
    )
    var sliced = mixed.lazy().select(expr)
    sliced._plan._device_memory_limit = 46
    assert_true(
        execute_text_length(sliced)[0].equals(sliced.collect(engine="cpu"))
    )


# requires: metal
def test_metal_unicode_lowercase_width_changes() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()

    var runtime = MetalRuntime(memory_limit_bytes=80)
    var source = Series(
        "text",
        StringColumn(
            ["skip", "AΣ́", "Ω한", "Ὸ", "Ѡ", "KẞȺ", "𐐀İ\x00🙂", "hidden", ""],
            [True, True, True, True, True, True, True, False, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 4), source.slice(5, 4)])]
    )
    var query = frame.lazy().select(col("text").str().to_lowercase())
    assert_true(plan_text_length(query).value().expanded_case)
    query._plan._device_memory_limit = 80
    var expected = query.collect(engine="cpu")
    var result = execute_text_length(query)[0].copy()
    assert_true(result.equals(expected))
    assert_equal(result.column("text").string().value(4), "kßⱥ")
    assert_equal(result.column("text").string().value(5), "𐐨i̇\x00🙂")
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 2)


# requires: metal
def test_metal_case_agrees_with_mojo_for_all_scalars() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var inputs = List[String]()
    var want = List[String]()
    var upper = List[String]()
    var row = String()
    var count = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        row += String(chr(cp))
        count += 1
        if count % 512 == 0:
            want.append(row.lower())
            upper.append(row.upper())
            inputs.append(row^)
            row = String()
    assert_equal(count, 1112064)
    assert_equal(row.byte_length(), 0)
    var frame = DataFrame([Series("s", StringColumn(inputs^))])
    var query = frame.lazy().select(
        col("s").str().to_lowercase().alias("lower")
    )
    var result = execute_text_length(query)[0].copy()
    var expected = DataFrame([Series("lower", StringColumn(want^))])
    assert_true(result.equals(expected))
    var upper_query = frame.lazy().select(
        col("s").str().to_uppercase().alias("upper")
    )
    var actual = execute_text_length(upper_query)[0].copy()
    assert_true(
        actual.equals(DataFrame([Series("upper", StringColumn(upper^))]))
    )


# requires: metal
def test_metal_mixed_latin_ideograph_nfd() raises:
    from tests.support.metal_outcomes import require_metal

    var frame = DataFrame(
        [
            Series("s", StringColumn(["AÉ雪ç", "一ÿ鿿Å", "雪", "À雪É", ""])),
        ]
    )
    var expr = col("s").str().normalize("NFD").alias("nfd")
    var query = frame.lazy().select(expr)
    var expected = query.collect(engine="cpu")
    assert_true(Bool(plan_text_length(query)))
    assert_true(execute_text_length(query)[0].equals(expected))
    var routed = query.profile(accelerator=require_metal())
    assert_true(routed[0].equals(expected))
    ref report = routed[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    for value in ["雪가", "éé", "Ā", "䷿", "ꀀ"]:
        var other = DataFrame([Series("s", StringColumn([value]))])
        assert_true(not Bool(plan_text_length(other.lazy().select(expr))))


# requires: metal
def test_metal_dotted_i_lowercase_and_decomposition() raises:
    from tests.support.metal_outcomes import require_metal
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation

    var runtime = require_metal()
    var source = Series(
        "s",
        StringColumn(
            ["skip", "İ", "Iİİi", "Éİ雪", "İ", "", "a\x00İ", "×Êi", "İı"],
            [True, True, True, True, False, True, True, True, False],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 3), source.slice(4, 5)])]
    )
    var s = col("s").str()
    for expr in [s.to_lowercase(), s.normalize("NFD")]:
        var query = frame.lazy().select(expr.alias("answer"))
        var plan = plan_text_length(query)
        assert_true(Bool(plan))
        var expected = query.collect(engine="cpu")
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        query._plan._device_memory_limit = 76
        assert_true(execute_text_length(query)[0].equals(expected))
        assert_true(obs[].peak_reserved_bytes.load() <= 76)
        assert_true(obs[].completed_launches.load() > 2)
        var result = query.profile(accelerator=runtime)
        assert_true(result[0].equals(expected))
        var last = result[1].height() - 1
        assert_true(result[1].item(last, "result_device").string() == "metal")
        assert_true(result[1].item(last, "gpu_completed_launches").int64() > 0)
    var mapped = frame.lazy().select(s.to_lowercase())
    assert_true(plan_text_length(mapped).value().expanded_case)
    var lower = execute_text_length(mapped)[0].column("s").string()
    assert_true(lower.value(0) == "i̇")
    assert_true(lower.value(1) == "ii̇i̇i")
    assert_true(lower.value(5) == "a\x00i̇")


# requires: metal
def test_metal_nfc_latin_composition_and_row_boundaries() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe.text.unicode.normalization import normalize_series

    var runtime = require_metal()
    var bytes = List[UInt8]()
    for i in range(256):
        if i < 128:
            bytes.append(UInt8(i))
        else:
            bytes.append(UInt8(192 + i // 64))
            bytes.append(UInt8(128 + i % 64))
    var all_chars = String(unsafe_from_utf8=Span(bytes)) + "İ雪"
    var original = Series("s", StringColumn([all_chars.copy()]))
    var input = normalize_series(original, "NFD").rename("s")
    var expr = col("s").str().normalize("NFC")
    var roundtrip = DataFrame([input^]).lazy().select(expr)
    assert_true(execute_text_length(roundtrip)[0].column("s").equals(original))
    var source = Series(
        "s",
        StringColumn(
            ["skip", "é", "ñİ", "åö", "雪", "́", "", "çÛ", "İé", "ÿ"],
            [True, True, True, True, True, False, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 4), source.slice(5, 5)])]
    )
    var query = frame.lazy().select(expr.alias("nfc"))
    var expected = query.collect(engine="cpu")
    var obs = ArcPointer(DeviceObservation())
    query._plan._device_observation = obs
    query._plan._device_memory_limit = 48
    assert_true(execute_text_length(query)[0].equals(expected))
    assert_true(obs[].completed_launches.load() > 2)
    assert_true(obs[].peak_reserved_bytes.load() <= 48)
    var routed = query.profile(accelerator=runtime)
    assert_true(routed[0].equals(expected))
    var last = routed[1].height() - 1
    assert_true(routed[1].item(last, "result_device").string() == "metal")
    assert_true(routed[1].item(last, "gpu_completed_launches").int64() > 0)
    for unsupported in ["́", "á̧", "Ệ", "a̧", "ë̕", "가", "Ā", "ẏ"]:
        var other = DataFrame([Series("s", StringColumn(["e", unsupported]))])
        assert_true(not Bool(plan_text_length(other.lazy().select(expr))))


# requires: metal
def test_metal_greek_cyrillic_lowercase_mixed_chunks() raises:
    from tests.support.metal_outcomes import require_metal

    var labels = List[String]()
    var valid = List[Bool]()
    for cp in range(0x0386, 0x0460):
        if cp in [0x038B, 0x038D, 0x03A2] or (cp > 0x03CE and cp < 0x0400):
            continue
        var raw: List[UInt8] = [
            UInt8(0xC0 | (cp >> 6)),
            UInt8(0x80 | (cp & 63)),
        ]
        var token = String(unsafe_from_utf8=Span(raw))
        labels.append("İÉΣ" + token + "雪")
        valid.append(True)
        labels.append(token + "Σ")
        valid.append(True)
    labels.append("ignored🙂")
    valid.append(False)
    labels.append("")
    valid.append(True)
    var size = len(labels)
    var source = Series("s", StringColumn(labels^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [source.slice(1, 59), source.slice(60, size - 60)]
            )
        ]
    )
    var query = frame.lazy().select(
        col("s").str().to_lowercase().alias("lower")
    )
    var want = query.collect(engine="cpu")
    assert_true(plan_text_length(query).value().expanded_case)
    query._plan._device_memory_limit = 2048
    assert_true(execute_text_length(query)[0].equals(want))
    var result = query.profile(accelerator=require_metal())
    assert_true(result[0].equals(want))
    var last = result[1].height() - 1
    assert_equal(result[1].item(last, "result_device").string(), "metal")
    assert_true(result[1].item(last, "gpu_completed_launches").int64() > 1)
    var upper = frame.lazy().select(col("s").str().to_uppercase())
    assert_true(
        execute_text_length(upper)[0].equals(upper.collect(engine="cpu"))
    )
    for op in [
        col("s").str().normalize("NFD"),
        col("s").str().normalize("NFC"),
    ]:
        assert_true(not Bool(plan_text_length(frame.lazy().select(op))))


# requires: metal
def test_metal_nfc_latin_combining_sequences() raises:
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    from dataframe.text.unicode.normalization import normalize_series

    _ = require_metal()
    var runtime = MetalRuntime(memory_limit_bytes=48)
    # Each decomposable Latin-1 letter, precomposed and split, followed
    # by every pair of class-230 marks in U+0300..0314. Include split İ.
    var original = List[String]()
    for cp in range(0xC0, 0x100):
        original.append(String(chr(cp)))
    original.append("İ")
    var series = Series("s", StringColumn(original^))
    var nfd = normalize_series(series, "NFD").string()
    var values = List[String]()
    for i in range(len(nfd)):
        var pair = nfd.value(i)
        if pair.byte_length() != 3:
            continue
        for a in range(0x300, 0x315):
            for b in range(0x300, 0x315):
                var marks = String(chr(a)) + String(chr(b))
                values.append(pair + marks)
                if i < 64:
                    values.append(series.string().value(i) + marks)
    var input = Series("s", StringColumn(values^))
    var expected = normalize_series(input, "NFC").rename("s")
    var frame = DataFrame([input^])
    var query = frame.lazy().select(col("s").str().normalize("NFC"))
    query._plan._device_memory_limit = 8192
    var actual = execute_text_length(query)[0].column("s")
    assert_true(actual.equals(expected))
    var sliced = Series(
        "s",
        StringColumn(
            ["skip", "á̀", "Ế", "ë́", "Ḉ", "Ǚ", "À́", "́", ""],
            [True, True, True, True, True, True, True, False, True],
        ),
    )
    var mixed = DataFrame(
        [Series._from_chunks([sliced.slice(1, 3), sliced.slice(4, 5)])]
    )
    var routed = mixed.lazy().select(col("s").str().normalize("NFC"))
    routed._plan._device_memory_limit = 48
    var result = routed.profile(accelerator=runtime)
    assert_true(result[0].equals(routed.collect(engine="cpu")))
    var last = result[1].height() - 1
    assert_equal(result[1].item(last, "result_device").string(), "metal")
    assert_true(result[1].item(last, "gpu_completed_launches").int64() > 2)


# requires: metal
def test_metal_base64_decode_rows() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.handoff import region_key

    var runtime = require_metal()
    var source = Series(
        "s",
        StringColumn(
            [
                "outside",
                "",
                "Zm9v",
                "Y Q = =",
                "AB==",
                "/w==",
                "Z m 8=\n",
                "AAEC",
                "ignored!",
                "🙂",
                "A==",
                "YQ==YQ==",
                "AA=",
                "AA===",
                "/w",
                "_w==",
                "AAA=",
                "AAAA!!!!",
                "AA== \t\n",
                "AAAAA",
                "AA==A",
                " \t",
                "AAAA\nAA==",
                "end",
            ],
            [
                True,
                True,
                True,
                True,
                True,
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
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                True,
            ],
        ),
    )
    for binary in [False, True]:
        var input = source.with_dtype(
            DataType.BINARY
        ) if binary else source.copy()
        var frame = DataFrame(
            [Series._from_chunks([input.slice(1, 8), input.slice(9, 14)])]
        )
        var x = col("s")
        var expr = (
            x.bin()
            .decode("base64", strict=False) if binary else x.str()
            .decode("base64", strict=False)
        )
        var strict = (
            x.bin().decode("base64") if binary else x.str().decode("base64")
        )
        var query = frame.lazy().select(expr.alias("decoded"))
        assert_true(Bool(plan_text_length(query)))
        assert_true(
            region_key(query)
            != region_key(frame.lazy().select(strict.alias("decoded")))
        )
        var cpu = query.collect(engine="cpu")
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(cpu))
        ref report = routed[1]
        var last = report.height() - 1
        assert_equal(report.item(last, "result_device").string(), "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        query._plan._device_memory_limit = 96
        assert_true(execute_text_length(query)[0].equals(cpu))
        assert_true(obs[].completed_launches.load() > 2)
        assert_true(obs[].peak_reserved_bytes.load() <= 96)
        var valid = frame.slice(0, 8).lazy().select(strict)
        assert_true(
            execute_text_length(valid)[0].equals(valid.collect(engine="cpu"))
        )
        var empty = frame.clear().lazy().select(strict)
        assert_true(
            execute_text_length(empty)[0].equals(empty.collect(engine="cpu"))
        )
        for row in [8, 9, 10, 11, 12, 13, 14, 16, 18, 19]:
            var bad = frame.slice(row, 1).lazy().select(strict)
            with assert_raises(contains="invalid `base64` encoding"):
                _ = execute_text_length(bad)
        var refused = ArcPointer(DeviceObservation())
        query._plan._device_observation = refused
        # One quartet fits, but a later eight-byte row needs 52 bytes.
        query._plan._device_memory_limit = 50
        with assert_raises(contains="budget"):
            _ = execute_text_length(query)
        assert_equal(refused[].completed_launches.load(), 0)


# requires: metal
def test_metal_base64_decode_binary_alphabet() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var rows = List[List[UInt8]]()
    var valid = List[Bool]()
    for i in range(256):
        # All possible bytes as a symbol, as skipped whitespace, and
        # after padding. Binary rows can contain invalid UTF-8.
        rows.append([UInt8(i), 65, 65, 65])
        rows.append([89, UInt8(i), 81, 61, 61])
        rows.append([89, 81, 61, 61, UInt8(i)])
        for _ in range(3):
            valid.append(True)
    var raw = StringColumn.from_bytes(rows, valid)
    var frame = DataFrame([Series("value", raw^).with_dtype(DataType.BINARY)])
    var query = frame.lazy().select(
        col("value").bin().decode("base64", strict=False)
    )
    var expected = query.collect(engine="cpu")
    query._plan._device_memory_limit = 4096
    assert_true(execute_text_length(query)[0].equals(expected))
