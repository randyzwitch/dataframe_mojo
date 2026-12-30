"""Metal literal replacement uses row-local, non-overlapping device matches."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_raises
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from dataframe import DataFrame, Series, StringColumn, col
from dataframe_metal.text_replace import execute_text_replace, plan_text_replace


# requires: metal
def test_metal_literal_replacement_limits_unicode_aliases_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var raw = Series(
        "s",
        StringColumn(
            [
                "skip",
                "aaaaa",
                "aa",
                "",
                "hidden",
                "é🙂é",
                "a.a",
                "ab",
                "ba",
                "aa",
            ],
            [True, True, True, True, False, True, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 4), raw.slice(5, 5)])]
    )
    var s = col("s").str()
    for expr in [
        s.replace("aa", "X"),
        s.replace("aa", "XX", n=2),
        s.replace("aa", "X", n=0),
        s.replace("aa", "", n=-2),
        s.replace_all("aa", "a"),
        s.replace_all("a", "$1$$"),
        s.replace_all("é", "🙂a"),
        s.replace_all(".", "$1", literal=True),
        s.replace("a.", "!", literal=True, n=2),
        s.replace_all("missing", ""),
    ]:
        var query = frame.lazy().select(expr.alias("out"))
        var admitted = plan_text_replace(query)
        assert_true(Bool(admitted))
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = 56
        var answer = execute_text_replace(query, admitted.value())[0].copy()
        assert_true(answer.equals(query.collect(engine="cpu")))
        assert_true(answer.item(3, "out").is_null())
        assert_true(observed[].completed_launches.load() > 2)
        assert_true(observed[].peak_reserved_bytes.load() <= 56)
        var empty = frame.clear().lazy().select(expr.alias("out"))
        var plan = plan_text_replace(empty)
        assert_true(Bool(plan))
        assert_true(
            execute_text_replace(empty, plan.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )


# requires: metal
def test_metal_literal_replacement_declines_regex_and_preflights_all_chunks() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("s", StringColumn(["a"])),
                    Series("s", StringColumn(["aaaaaaaaaa"])),
                ]
            )
        ]
    )
    var s = col("s").str()
    var large = String()
    for _ in range(129):
        large += "é"
    for unsupported in [
        s.replace("a+", "x"),
        s.replace_all(".", "$1"),
        s.replace_all("", "x", literal=True),
        s.replace_all(large, "a"),
        s.replace_all("x", large),
        s.replace_all("a", "x").str().replace_all("x", "y"),
    ]:
        assert_true(not plan_text_replace(frame.lazy().select(unsupported)))
    var query = frame.lazy().select(s.replace_all("a", "xy").alias("value"))
    var plan = plan_text_replace(query)
    assert_true(Bool(plan))
    var seen = ArcPointer(DeviceObservation())
    query._plan._device_observation = seen
    query._plan._device_memory_limit = 46
    with assert_raises(contains="budget"):
        _ = execute_text_replace(query, plan.value())
    assert_equal(seen[].completed_launches.load(), Int64(0))
    query._plan._device_memory_limit = 47
    var actual = execute_text_replace(query, plan.value())[0].copy()
    assert_equal(
        actual.item(1, "value").string(), String("xyxyxyxyxyxyxyxyxyxy")
    )


# requires: metal
def test_metal_regex_replace_templates() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.utf8_literal_predicate import (
        plan_utf8_filter,
        literal_key,
    )

    var runtime = require_metal()
    var labels: List[String] = [
        "skip",
        "ab",
        "",
        "aéab",
        "ab-123 ab-4 ab",
        "null",
        "é",
        "🙂ab🙂",
        "aba",
        "a\nb",
        "ß",
        "猫",
        "!!!",
        "\x00a",
        "A1.a.2",
        "bbb",
        "a-2 a a-345",
        "aa",
        "é-é",
        "a\n\n",
    ]
    for v in range(256):
        var text = String()
        var code = v
        for _ in range(4):
            text += ["a", "é", "b", "!"][code % 4]
            code //= 4
        labels.append(text^)
    var valid = List[Bool](length=len(labels), fill=True)
    valid[5] = False
    valid[9] = False
    var n = len(labels)
    var src = Series("s", StringColumn(labels^, valid))
    var data = DataFrame(
        [
            Series._from_chunks(
                [src.slice(1, 4), src.slice(5, 13), src.slice(18, n - 18)]
            )
        ]
    )
    var s = col("s").str()
    for expr in [
        s.replace("a+", "X"),
        s.replace("a+", "X", n=0),
        s.replace("a+", "X", n=-2),
        s.replace_all("a*", "[~$0~]"),
        s.replace_all("a*?", "<$0>"),
        s.replace_all("(?:ab|a)", ""),
        s.replace_all("([aé]+)(b?)", "$2/$1/$2"),
        s.replace_all("((a)|(b))+", "$3.$2.$1.$0"),
        s.replace_all("(?P<word>ab?)(?:-([0-9]+))?", "<$word>$2$$"),
        s.replace("(a)?(b)", "$1-$2"),
        s.replace_all("(?P<first>a+?)(a*)", "${first}${2}${first}"),
        s.replace_all("(é|🙂)", "$1$1"),
        s.replace_all("[a!]+", "$$:$missing:$42:$0!"),
        s.replace_all("(.*)", "[$1]"),
        s.replace_all("(?m)^|$", "♥"),
        s.replace_all("(?s)(.)", "$0:$1"),
        s.replace_all("(?:)", "/"),
        s.replace_all("", "$1"),
        s.replace("", "$1", literal=True, n=2),
        s.replace("", "$0", n=0),
    ]:
        var q = data.lazy().select(expr.alias("changed"))
        var plan = plan_utf8_filter(q)
        assert_true(Bool(plan))
        assert_true(literal_key(plan.value()).startswith("utf8_replace:v1:"))
        var report = q.profile(accelerator=runtime)
        assert_true(report[0].equals(q.collect(engine="cpu")))
        var last = report[1].height() - 1
        assert_true(report[1].item(last, "result_used").bool())
        assert_true(report[1].item(last, "result_device").string() == "metal")
        assert_true(report[1].item(last, "gpu_completed_launches").int64() > 0)
    for unsupported in [
        s.replace("a+", "x", n=2),
        s.replace_all("(", "!"),
        s.replace_all("a+", String("x") * 257),
        s.replace_all("(a?)*", "$1"),
        s.replace_all("((ab){40})", "$1"),
    ]:
        assert_true(not plan_utf8_filter(data.lazy().select(unsupported)))


# requires: metal
def test_metal_regex_replace_budget() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.metal import MetalRuntime
    from dataframe_metal.utf8_literal_predicate import (
        plan_utf8_filter,
        execute_utf8_filter,
    )

    _ = require_metal()
    var input = Series("s", StringColumn(List[String](length=130, fill="abé")))
    var data = DataFrame([input.slice(3, 126)])
    var s = col("s").str()
    var pattern = "(a)(b)(é)"
    for replacement in ["$$$0", "$2$2", "$3$1$1$3", "$3$2$1"]:
        var q = data.lazy().select(s.replace_all(pattern, replacement))
        var report = q.profile(
            accelerator=MetalRuntime(memory_limit_bytes=1024)
        )
        assert_true(report[0].equals(q.collect(engine="cpu")))
        var last = report[1].height() - 1
        var words = (
            1 if replacement
            == "$$$0" else 3 if replacement
            == "$2$2" else 5 if replacement
            == "$3$1$1$3" else 7
        )
        assert_equal(
            report[1].item(last, "download_bytes").int64(),
            Int64(data.height() * 20 * words),
        )
        assert_true(report[1].item(last, "gpu_completed_launches").int64() > 5)
        assert_true(report[1].item(last, "peak_reserved_bytes").int64() <= 1024)
    var huge = Series("s", StringColumn([String("ab") * 14]))
    var uneven = DataFrame([Series._from_chunks([data.column("s"), huge^])])
    var query = uneven.lazy().select(s.replace_all(pattern, "$2$1$3"))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 1024
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(query, plan_utf8_filter(query).value())
    assert_equal(stats[].launches.load(), Int64(0))


# requires: metal
def test_metal_literal_replacement_columns_preserve_row_alignment() raises:
    from tests.support.metal_outcomes import require_metal
    from std.testing import assert_false

    var runtime = require_metal()
    var body = Series(
        "s",
        StringColumn(
            [
                "skip",
                "aaaaa",
                "aa",
                "éaaé",
                "none",
                "gone",
                "",
                "a.a",
                "aaaa",
                "aa",
            ],
            [True, True, True, True, True, False, True, True, True, True],
        ),
    ).slice(1, 9)
    var values = Series(
        "v",
        StringColumn(
            ["skip", "skip", "$1", "", "🙂", "hidden", "!", "z", "$$", "a", "é"],
            [True, True, True, True, True, False, True, True, True, True, True],
        ),
    ).slice(2, 9)
    var frame = DataFrame(
        [
            Series._from_chunks([body.slice(0, 3), body.slice(3, 6)]),
            Series._from_chunks(
                [values.slice(0, 1), values.slice(1, 5), values.slice(6, 3)]
            ),
        ]
    )
    var s = col("s").str()
    var v = col("v")
    for expr in [
        s.replace("aa", v),
        s.replace("aa", v, n=2),
        s.replace("aa", v, n=0),
        s.replace("aa", v, n=-2),
        s.replace_all("aa", v),
        s.replace_all("é", v),
        s.replace_all(".", v, literal=True),
        s.replace_all("missing", v),
    ]:
        var q = frame.lazy().select(expr.alias("result"))
        var expected = q.collect(engine="cpu", optimize=False, streaming=False)
        var actual, report = q.profile(accelerator=runtime)
        assert_true(actual.equals(expected))
        assert_true(actual.item(3, "result").is_null())
        assert_true(actual.item(4, "result").is_null())
        assert_equal(
            report.item(report.height() - 1, "result_device").string(), "metal"
        )
        var offered = plan_text_replace(q)
        assert_true(Bool(offered))
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        q._plan._device_memory_limit = 61
        assert_true(
            execute_text_replace(q, offered.value())[0].equals(expected)
        )
        assert_true(obs[].completed_launches.load() >= 4)
        assert_true(obs[].peak_reserved_bytes.load() <= 61)
        var empty = frame.clear().lazy().select(expr.alias("result"))
        var empty_plan = plan_text_replace(empty)
        assert_true(Bool(empty_plan))
        assert_true(
            execute_text_replace(empty, empty_plan.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )
    for expr in [
        s.replace_all("", v),
        s.replace_all("a+", v),
        s.replace_all("a", v.str().to_lowercase()),
    ]:
        assert_false(Bool(plan_text_replace(frame.lazy().select(expr))))
    for width in [256, 257]:
        var other = DataFrame(
            [
                Series("s", StringColumn(["a", "aa"])),
                Series("v", StringColumn(["b", String("x") * width])),
            ]
        )
        var q = other.lazy().select(s.replace_all("a", v))
        var offered = plan_text_replace(q)
        assert_equal(Bool(offered), width == 256)
        if offered:
            var out = execute_text_replace(q, offered.value())[0].copy()
            assert_true(out.equals(q.collect(engine="cpu")))
            assert_equal(out.item(1, "s").string().byte_length(), 512)


# requires: metal
def test_metal_regex_replacement_column() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.utf8_literal_predicate import (
        plan_utf8_filter,
        literal_key,
        execute_utf8_filter,
    )

    var runtime = require_metal()
    var source = Series(
        "s",
        StringColumn(
            [
                "skip",
                "aba",
                "b",
                "aa",
                "a",
                "hidden",
                "no",
                "ab",
                "🙂aé",
                "",
                "ba",
                "é",
                "abc",
            ],
            [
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
            ],
        ),
    ).slice(1, 12)
    var replacements = Series(
        "v",
        StringColumn(
            [
                "skip",
                "skip",
                "$2$1",
                "[$1]",
                "$0$0",
                "<$word>",
                "unused",
                "null",
                "$$$2",
                "🫶$0",
                "x",
                "$missing",
                "$42",
                "$1$2$2",
            ],
            [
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
            ],
        ),
    ).slice(2, 12)
    var frame = DataFrame(
        [
            Series._from_chunks([source.slice(0, 5), source.slice(5, 7)]),
            Series._from_chunks(
                [
                    replacements.slice(0, 2),
                    replacements.slice(2, 6),
                    replacements.slice(8, 4),
                ]
            ),
        ]
    )
    var s = col("s").str()
    var v = col("v")
    for expr in [
        s.replace_all("(?P<word>a)?(b)", v),
        s.replace("(?P<word>a+)", v, n=0),
        s.replace_all("(a*)", v),
        s.replace("(?s)(.)", v),
        s.replace_all("", v, literal=True),
        s.replace_all("é|🙂", v),
        s.replace_all("a+", col("s")),
    ]:
        var q = frame.lazy().select(expr.alias("result"))
        var offered = plan_utf8_filter(q)
        assert_true(Bool(offered))
        assert_true(
            literal_key(offered.value()).startswith("utf8_replace_rows:v1:")
        )
        var expected = q.collect(engine="cpu", optimize=False, streaming=False)
        var actual, report = q.profile(accelerator=runtime)
        assert_true(actual.equals(expected))
        assert_equal(
            report.item(report.height() - 1, "result_device").string(), "metal"
        )
        var observed = ArcPointer(DeviceObservation())
        q._plan._device_observation = observed
        q._plan._device_memory_limit = len(offered.value().literal) + 480
        assert_true(execute_utf8_filter(q, offered.value())[0].equals(expected))
        assert_true(observed[].completed_launches.load() >= 2)
        assert_true(
            observed[].peak_reserved_bytes.load()
            <= Int64(len(offered.value().literal) + 480)
        )
        var empty = frame.clear().lazy().select(expr)
        var plan = plan_utf8_filter(empty)
        assert_true(
            execute_utf8_filter(empty, plan.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )
    var both = frame.lazy().select(s.replace_all("(?P<word>a)?(b)", v))
    assert_equal(plan_utf8_filter(both).value().result_words(), 5)
    for unsupported in [
        s.replace_all("a+", v.str().to_lowercase()),
        s.replace("a+", v, n=2),
        s.replace_all("(", v),
        s.replace_all("(ab){40}", v),
    ]:
        assert_true(not plan_utf8_filter(frame.lazy().select(unsupported)))
    for width in [256, 257]:
        var wide = (
            DataFrame(
                [
                    Series("s", StringColumn(["ab", "ba"])),
                    Series("v", StringColumn(["$0", String("x") * width])),
                ]
            )
            .lazy()
            .select(s.replace_all("(a)", v))
        )
        assert_equal(Bool(plan_utf8_filter(wide)), width == 256)
        assert_true(
            wide.collect(accelerator=runtime).equals(wide.collect(engine="cpu"))
        )
