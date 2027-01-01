"""UTF-8 literal matching is byte exact, including non-ASCII and nulls."""
# contract-group: execution.backends
from std.testing import assert_true, assert_raises, assert_equal
from dataframe import Column, DataFrame, Series, StringColumn, col
from dataframe_metal.utf8_literal_predicate import (
    plan_utf8_filter,
    execute_utf8_filter,
)


# requires: metal
def test_metal_utf8_literal_predicates_nullable_slices_and_inversion() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation

    var text = Series(
        "s",
        StringColumn(
            [
                "ignore",
                "éclair",
                "é",
                "beta",
                "café",
                "",
                "naïve",
                "élan",
                "è",
                "école",
                "xé",
                "z",
                "é",
            ],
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
                False,
                True,
                True,
                True,
            ],
        ),
    )
    var parts = Series._from_chunks([text.slice(1, 7), text.slice(8, 5)])
    var frame = DataFrame([parts^])
    var expressions = [
        col("s").str().starts_with("é"),
        col("s").str().ends_with("é"),
        col("s").str().contains("é", literal=True),
        ~col("s").str().starts_with("é"),
        col("s").str().contains("", literal=True),
        col("s").str().ends_with("absent"),
    ]
    var expected = List[List[Int]]()
    expected.append([0, 1, 6, 11])
    expected.append([1, 3, 9, 11])
    expected.append([0, 1, 3, 6, 9, 11])
    expected.append([3, 4, 5, 7, 9, 10])
    expected.append([0, 1, 3, 4, 5, 6, 7, 9, 10, 11])
    expected.append(List[Int]())
    for i in range(len(expressions)):
        var q = frame.lazy().filter(expressions[i])
        var plan = plan_utf8_filter(q)
        assert_true(Bool(plan))
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        var result = execute_utf8_filter(q, plan.value())
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(result[0].equals(frame.take(expected[i])))
    var regex = frame.lazy().filter(col("s").str().contains(".*"))
    assert_true(Bool(plan_utf8_filter(regex)))
    var limited = frame.lazy().filter(expressions[0])
    limited._plan._device_memory_limit = 8
    var refused = ArcPointer(DeviceObservation())
    limited._plan._device_observation = refused
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(limited, plan_utf8_filter(limited).value())
    assert_equal(refused[].launches.load(), Int64(0))

    var bounded = frame.lazy().filter(expressions[2])
    bounded._plan._device_memory_limit = 64
    var bounded_observation = ArcPointer(DeviceObservation())
    bounded._plan._device_observation = bounded_observation
    var actual = execute_utf8_filter(
        bounded, plan_utf8_filter(bounded).value()
    )[0].copy()
    assert_true(actual.equals(frame.take(expected[2])))
    assert_true(actual.equals(bounded.collect(engine="cpu")))
    assert_true(bounded_observation[].completed_launches.load() > 6)
    assert_true(bounded_observation[].peak_reserved_bytes.load() <= 64)

    var small = Series("s", StringColumn(["a", "a"]))
    var wide = Series(
        "s",
        StringColumn(
            ["aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"]
        ),
    )
    var late = DataFrame([Series._from_chunks([small^, wide^])])
    var failed = late.lazy().filter(col("s").str().starts_with("a"))
    failed._plan._device_memory_limit = 64
    failed._plan._device_observation = refused
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(failed, plan_utf8_filter(failed).value())
    assert_equal(refused[].launches.load(), Int64(0))

    var empty = DataFrame(
        [
            Series("s", StringColumn(["", ""])),
            Series("id", Column[Int32]([1, 2])),
        ]
    )
    var query = empty.lazy().filter(col("s").str().ends_with("")).select(["id"])
    var projected = execute_utf8_filter(query, plan_utf8_filter(query).value())
    assert_true(projected[0].equals(DataFrame([empty.column("id")])))


# requires: metal
def test_metal_utf8_literal_boolean_output_preserves_null_positions() raises:
    from tests.support.metal_outcomes import require_metal
    from std.memory import ArcPointer
    from dataframe import BoolColumn, Expr
    from dataframe.execution_observation import DeviceObservation

    _ = require_metal()
    var chunk = Series(
        "s",
        StringColumn(
            ["skip", "éx", "", "abc", "café"], [True, True, True, False, True]
        ),
    ).slice(1, 4)
    var text = Series._from_chunks(
        [chunk.copy(), Series("s", StringColumn(["xx", "é"]))]
    )
    var frame = DataFrame([text^])
    var exprs: List[Expr] = [
        col("s").str().starts_with("é"),
        ~col("s").str().ends_with("é"),
        col("s").str().contains("é", literal=True),
        col("s").str().starts_with(""),
    ]
    var valid: List[Bool] = [True, True, False, True, True, True]
    for i in range(len(exprs)):
        var query = frame.lazy().select(exprs[i].alias("flag"))
        var plan = plan_utf8_filter(query)
        assert_true(Bool(plan))
        var expected: List[Bool] = [True, False, False, False, False, True]
        if i == 1:
            expected = [True, True, False, False, True, False]
        elif i == 2:
            expected = [True, False, False, True, False, True]
        elif i == 3:
            expected = [True, True, False, True, True, True]
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = 64
        var actual = execute_utf8_filter(query, plan.value())[0].copy()
        assert_true(
            actual.column("flag").equals(
                Series("flag", BoolColumn(expected, valid))
            )
        )
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_equal(observed[].download_bytes.load(), Int64(24))
        assert_true(observed[].completed_launches.load() >= 3)
    assert_true(
        Bool(
            plan_utf8_filter(
                frame.lazy().select(col("s").str().contains("ab.*"))
            )
        )
    )


# requires: metal
def test_metal_utf8_compare_membership_and_missing_values() raises:
    from dataframe import Expr
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var values = Series(
        "s",
        StringColumn(
            ["skip", "", "a", "a:", "a:b", "é", "x", "雪", "a:"],
            [True, True, True, True, True, True, False, True, True],
        ),
    )
    var frame = DataFrame(
        [
            values.slice(1, 8),
            Series("index", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7])),
        ]
    )
    var labels: List[String] = ["", "a:b", "雪", "é", "雪"]
    var cases: List[Expr] = [
        col("s") == "a:",
        col("s") != "a:",
        col("s") < "a:",
        col("s") <= "a:",
        col("s") > "a:",
        col("s") >= "a:",
        col("s").eq_missing("a:"),
        col("s").ne_missing("a:"),
        col("s").is_in(labels),
        ~col("s").is_in(labels),
        ~col("s").ne_missing("a:"),
        col("s") == "",
    ]
    var matches: List[List[Int]] = [
        [2, 7],
        [0, 1, 3, 4, 6],
        [0, 1],
        [0, 1, 2, 7],
        [3, 4, 6],
        [2, 3, 4, 6, 7],
        [2, 7],
        [0, 1, 3, 4, 5, 6],
        [0, 3, 4, 6],
        [1, 2, 7],
        [2, 7],
        [0],
    ]
    for idx in range(len(cases)):
        var q = frame.lazy().filter(cases[idx])
        var p = plan_utf8_filter(q)
        assert_true(Bool(p))
        var kept = execute_utf8_filter(q, p.value())[0].copy()
        assert_true(kept.equals(frame.take(matches[idx])))
        assert_true(kept.equals(q.collect(engine="cpu")))
        var projection = frame.lazy().select(cases[idx].alias("flag"))
        var pp = plan_utf8_filter(projection)
        assert_true(Bool(pp))
        var actual = execute_utf8_filter(projection, pp.value())[0].copy()
        assert_true(actual.equals(projection.collect(engine="cpu")))
        for i in range(frame.height()):
            if i == 5 and idx not in [6, 7, 10]:
                assert_true(actual.item(i, "flag").is_null())
            else:
                assert_equal(actual.item(i, "flag").bool(), i in matches[idx])
        if idx in [0, 7, 8]:
            var evidence = projection.profile(accelerator=runtime)
            ref report = evidence[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var too_long = String()
    for _ in range(257):
        too_long += "a"
    assert_true(not plan_utf8_filter(frame.lazy().filter(col("s") == too_long)))
    assert_true(
        not plan_utf8_filter(
            frame.lazy().select(col("s").is_in(List[String]([too_long.copy()])))
        )
    )


# requires: metal
def test_metal_binary_literal_bytes_and_nulls() raises:
    from dataframe import DataType
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var values = StringColumn.from_bytes(
        [[1], [0, 255, 65], [0, 255], [255, 65], [], [0, 255], [65, 0, 255]],
        [True, True, True, True, True, False, True],
    )
    var frame = DataFrame(
        [Series("v", values^).with_dtype(DataType.BINARY).slice(1, 6)]
    )
    var binary = col("v").bin()
    var pattern: List[UInt8] = [0, 255]
    var exprs = [
        binary.starts_with(pattern),
        binary.ends_with(pattern),
        binary.contains(pattern),
        ~binary.contains(pattern),
        binary.contains("A"),
        binary.starts_with(List[UInt8]()),
    ]
    var matches: List[List[Int]] = [
        [0, 1],
        [1, 5],
        [0, 1, 5],
        [2, 3],
        [0, 2, 5],
        [0, 1, 2, 3, 5],
    ]
    for i in range(len(exprs)):
        var query = frame.lazy().filter(exprs[i])
        var accepted = plan_utf8_filter(query)
        assert_true(Bool(accepted))
        var actual = execute_utf8_filter(query, accepted.value())[0].copy()
        assert_true(actual.equals(frame.take(matches[i])))
        assert_true(actual.equals(query.collect(engine="cpu")))
        var flags = frame.lazy().select(exprs[i].alias("flag"))
        var plan = plan_utf8_filter(flags)
        var projected = execute_utf8_filter(flags, plan.value())[0].copy()
        assert_true(projected.equals(flags.collect(engine="cpu")))
        for row in range(frame.height()):
            if row == 4:
                assert_true(projected.item(row, "flag").is_null())
            else:
                assert_equal(
                    projected.item(row, "flag").bool(), row in matches[i]
                )
    var exact = List[UInt8](length=256, fill=255)
    assert_true(
        Bool(plan_utf8_filter(frame.lazy().filter(binary.contains(exact))))
    )
    exact.append(0)
    assert_true(
        not plan_utf8_filter(frame.lazy().filter(binary.contains(exact)))
    )
    assert_true(
        not plan_utf8_filter(
            frame.lazy().filter(col("v").str().starts_with("A"))
        )
    )


# requires: metal
def test_metal_utf8_literal_occurrences_slices_nonoverlap_and_empty() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var text = Series(
        "s",
        StringColumn(
            ["skip", "é🙂aa", "aaaaa", "", "aa", "é", "🙂🙂", "a.a", "aa"],
            [True, True, True, True, False, True, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 4), text.slice(5, 4)])]
    )
    var s = col("s").str()
    for pattern in ["aa", "", ".", "🙂", "missing"]:
        for expr in [
            s.find(pattern, literal=True),
            s.count_matches(pattern, literal=True),
        ]:
            var query = frame.lazy().select(expr.alias("result"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan))
            var observed = ArcPointer(DeviceObservation())
            query._plan._device_observation = observed
            query._plan._device_memory_limit = 64
            var actual = execute_utf8_filter(query, plan.value())[0].copy()
            assert_true(actual.equals(query.collect(engine="cpu")))
            assert_equal(observed[].download_bytes.load(), Int64(32))
            assert_true(observed[].completed_launches.load() > 2)
            assert_true(observed[].peak_reserved_bytes.load() <= 64)

    var find = frame.lazy().select(s.find("aa", literal=True).alias("offset"))
    var found = execute_utf8_filter(find, plan_utf8_filter(find).value())
    assert_true(
        found[0]
        .column("offset")
        .equals(
            Series(
                "offset",
                Column[UInt32](
                    [6, 0, 0, 0, 0, 0, 0, 0],
                    [True, True, False, False, False, False, False, True],
                ),
            )
        )
    )
    var count = frame.lazy().select(
        s.count_matches("aa", literal=True).alias("n")
    )
    var counted = execute_utf8_filter(count, plan_utf8_filter(count).value())
    assert_true(
        counted[0]
        .column("n")
        .equals(
            Series(
                "n",
                Column[UInt32](
                    [1, 2, 0, 0, 0, 0, 0, 1],
                    [True, True, True, False, True, True, True, True],
                ),
            )
        )
    )
    for regex in [s.find(".*"), s.count_matches("(a|b)+")]:
        assert_true(Bool(plan_utf8_filter(frame.lazy().select(regex))))


# requires: metal
def test_metal_contains_any_packed_literals_and_ascii_folding() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var source = Series(
        "s",
        StringColumn(
            ["skip", "xABC", "abc", "É", "é", "", "1:a", "ABC", "🙂!", "a.a"],
            [True, True, True, True, True, True, True, False, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([source.slice(1, 4), source.slice(5, 5)])]
    )
    var s = col("s").str()
    var patterns: List[String] = ["abc", "É", "1:", "🙂", ".", "abc"]
    var folded = s.contains_any(patterns, ascii_case_insensitive=True)
    var cases = [
        s.contains_any(patterns),
        folded.copy(),
        ~folded,
        s.contains_any(["no", ""]),
        s.contains_any(["bc", "abc", "ab"]),
    ]
    var rows: List[List[Int]] = [
        [1, 2, 5, 7, 8],
        [0, 1, 2, 5, 7, 8],
        [3, 4],
        [0, 1, 2, 3, 4, 5, 7, 8],
        [1],
    ]
    for i in range(len(cases)):
        var query = frame.lazy().select(cases[i].alias("hit"))
        var plan = plan_utf8_filter(query)
        assert_true(Bool(plan))
        var observed = ArcPointer(DeviceObservation())
        query._plan._device_observation = observed
        query._plan._device_memory_limit = 72
        var projected = execute_utf8_filter(query, plan.value())[0].copy()
        assert_true(projected.equals(query.collect(engine="cpu")))
        assert_true(projected.item(6, "hit").is_null())
        assert_true(observed[].completed_launches.load() > 2)
        assert_true(observed[].peak_reserved_bytes.load() <= 72)
        var filtered = frame.lazy().filter(cases[i])
        var selected = plan_utf8_filter(filtered)
        assert_true(Bool(selected))
        var actual = execute_utf8_filter(filtered, selected.value())[0].copy()
        assert_true(actual.equals(frame.take(rows[i])))
    assert_true(
        not plan_utf8_filter(
            frame.lazy().select(s.contains_any(List[String]()))
        )
    )
    # Include each byte-length prefix in the shared literal budget.
    var many = List[String](length=86, fill="x")
    assert_true(not plan_utf8_filter(frame.lazy().filter(s.contains_any(many))))


# requires: metal
def test_metal_literal_extraction() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var text = Series(
        "s",
        StringColumn(
            ["skip", "aaaaa", "aa", "", "éé", "xaa"],
            [True, True, False, True, True, True],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 3), text.slice(4, 2)])]
    )
    var s = col("s").str()
    for pattern in ["aa", "é", "absent"]:
        for expr in [
            s.extract(pattern, 0),
            s.extract_all(pattern),
            s.extract_groups(String("(") + pattern + ")"),
            s.extract_groups("x(a)a"),
        ]:
            var query = frame.lazy().select(expr.alias("matches"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan))
            var actual = execute_utf8_filter(query, plan.value())[0].copy()
            var expected = query.collect(engine="cpu")
            assert_true(actual.equals(expected))
            var evidence = query.profile(accelerator=runtime)
            assert_true(evidence[0].equals(expected))
            ref report = evidence[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    for unsupported in [
        s.extract("aa"),
        s.extract_groups("(aa"),
        s.extract_groups("aa"),
    ]:
        assert_true(not plan_utf8_filter(frame.lazy().select(unsupported)))


# requires: metal
def test_metal_find_trailing_dot() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var text = Series(
        "s",
        StringColumn(
            ["skip", "éab", "abab", "ab", "", "a", "a\na🙂", "a\r", "aé", "ab"],
            [True, True, True, True, True, True, True, True, True, False],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 4), text.slice(5, 5)])]
    )
    var s = col("s").str()
    for pattern in ["a.", "é.", "ab."]:
        var query = frame.lazy().select(s.find(pattern).alias("offset"))
        var plan = plan_utf8_filter(query)
        assert_true(Bool(plan))
        var expected = query.collect(engine="cpu")
        assert_true(
            execute_utf8_filter(query, plan.value())[0].equals(expected)
        )
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    for unsupported in ["+", "a{80,81}"]:
        assert_true(
            not plan_utf8_filter(frame.lazy().select(s.find(unsupported)))
        )


# requires: metal
def test_metal_single_regex_operator_offsets_runs_and_filters() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.utf8_literal_predicate import literal_key

    var runtime = require_metal()
    var text = Series(
        "s",
        StringColumn(
            [
                "ignore",
                "aabaaa",
                "ababa",
                "aaabaab",
                "",
                "éa🙂🙂é",
                "ééé中",
                "a\na🙂",
                "é\ré",
                "🙂",
                "aab",
                "a🫐b",
                "aaaaa",
                "abaaaaaabaa",
                "中中🙂",
                "baaaba",
                "a🙂🙂a",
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
    )
    var frame = DataFrame(
        [Series._from_chunks([text.slice(1, 6), text.slice(7, 10)])]
    )
    var s = col("s").str()
    for pattern in [
        "",
        "a",
        "a+",
        "a+b",
        "a+aab",
        "(a)+",
        "(ab)+",
        "(aba)+",
        "(?:aa)+",
        "éa(🙂)+",
        "a(?:ba)+",
        "(中)+",
        "ba+ba",
        "a+aaabaa",
        "🙂+",
        "é+中",
        "a🙂+é",
        ".",
        ".a",
        "a.b",
        "é.é",
    ]:
        for expr in [
            s.find(pattern),
            s.count_matches(pattern),
            s.contains(pattern),
            ~s.contains(pattern, strict=False),
        ]:
            var query = frame.lazy().select(expr.alias("answer"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan))
            query._plan._device_memory_limit = 96
            var got = execute_utf8_filter(query, plan.value())[0].copy()
            assert_true(got.equals(query.collect(engine="cpu")), pattern)
    for expr in [
        s.contains("a+b"),
        ~s.contains("a.a"),
        s.contains("(ab)+"),
        ~s.contains("a(?:🙂)+"),
    ]:
        var query = frame.lazy().filter(expr)
        var plan = plan_utf8_filter(query)
        assert_true(Bool(plan))
        assert_true(
            execute_utf8_filter(query, plan.value())[0].equals(
                query.collect(engine="cpu")
            )
        )
    for pattern in ["()+", "(?:)+", "+"]:
        for expr in [
            s.find(pattern),
            s.count_matches(pattern),
            s.contains(pattern),
        ]:
            assert_true(not plan_utf8_filter(frame.lazy().select(expr)))
    var runs = frame.lazy().select(s.count_matches("a+"))
    var dot = frame.lazy().select(s.count_matches("a."))
    assert_true(
        literal_key(plan_utf8_filter(runs).value())
        != literal_key(plan_utf8_filter(dot).value())
    )
    var group = frame.lazy().select(s.count_matches("(ab)+"))
    var prefixed = frame.lazy().select(s.count_matches("a(b)+"))
    assert_true(
        literal_key(plan_utf8_filter(group).value())
        != literal_key(plan_utf8_filter(prefixed).value())
    )
    var grouped = group.profile(accelerator=runtime)
    assert_true(grouped[0].equals(group.collect(engine="cpu")))
    var end = grouped[1].height() - 1
    assert_equal(grouped[1].item(end, "result_device").string(), "metal")
    assert_true(grouped[1].item(end, "gpu_completed_launches").int64() > 0)
    var routed = runs.profile(accelerator=runtime)
    assert_true(routed[0].equals(runs.collect(engine="cpu")))
    var last = routed[1].height() - 1
    assert_true(routed[1].item(last, "result_device").string() == "metal")
    assert_true(routed[1].item(last, "gpu_completed_launches").int64() > 0)


# requires: metal
def test_metal_ascii_class_regex_groups_anchors_and_suffixes() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.utf8_literal_predicate import literal_key
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var text = Series(
        "s",
        StringColumn(
            [
                "ignore",
                "",
                "123",
                "12323",
                "🙂123é４",
                "not-a-match",
                "a_bb9",
                "a\n",
                "abcabc",
                "éaZé",
                "a12a23",
                "a123x23",
                "１２",
                "abab",
                "🙂123é🙂45é",
                "é1",
                "99923999",
                "abc",
                "0",
                "1é",
                "xx1abxx2ab",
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
                True,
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
            ],
        ),
    )
    var frame = DataFrame(
        [
            Series._from_chunks(
                [text.slice(1, 6), text.slice(7, 9), text.slice(16, 5)]
            )
        ]
    )
    var s = col("s").str()
    for pattern in [
        "[ab]+",
        "[0-9]",
        "[0-9]+",
        "[[:digit:]]+",
        "^[A-Za-z0-9_]+$",
        "^[a-z]",
        "[a-z]+$",
        "é[A-Za-z]+é",
        "🙂[0-9]+é",
        "[0-9]+23",
        "[0-9]+23$",
        "[ab]+ab",
        "a[0-9]+23",
        "[ab]ab",
        "xx[0-9]+ab",
        "[a-z&&b-d]+",
        "[a-zA-Z_]+",
        "[0-9]+é",
        "[0-9]+9",
        "a[0-9]a",
    ]:
        for expr in [
            s.find(pattern),
            s.count_matches(pattern),
            s.contains(pattern),
            ~s.contains(pattern, strict=False),
        ]:
            var query = frame.lazy().select(expr.alias("result"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan), pattern)
            assert_true(literal_key(plan.value()).startswith("utf8_class:v1:"))
            var obs = ArcPointer(DeviceObservation())
            query._plan._device_observation = obs
            query._plan._device_memory_limit = 96
            var answer = execute_utf8_filter(query, plan.value())[0].copy()
            assert_true(answer.equals(query.collect(engine="cpu")), pattern)
            assert_true(obs[].peak_reserved_bytes.load() <= 96)
            assert_true(obs[].completed_launches.load() > 3)
    for query in [
        frame.lazy().filter(s.contains("^[A-Za-z0-9_]+$")),
        frame.lazy().filter(~s.contains("[0-9]+23")),
        frame.lazy().select(s.find("[ab]+ab")),
        frame.lazy().select(s.count_matches("[0-9]+")),
        frame.lazy().select(s.contains("🙂[0-9]+é")),
    ]:
        var profile = query.profile(accelerator=runtime)
        assert_true(profile[0].equals(query.collect(engine="cpu")))
        var last = profile[1].height() - 1
        assert_true(profile[1].item(last, "result_used").bool())
        assert_equal(profile[1].item(last, "result_device").string(), "metal")
        assert_true(profile[1].item(last, "gpu_completed_launches").int64() > 0)
    for unsupported in ["[", "[]", "[z-a]"]:
        assert_true(
            not plan_utf8_filter(frame.lazy().select(s.find(unsupported))),
            unsupported,
        )
    var literal = frame.lazy().select(s.find("[0-9]+", literal=True))
    var plain = plan_utf8_filter(literal).value().copy()
    assert_true(
        execute_utf8_filter(literal, plain)[0].equals(
            literal.collect(engine="cpu")
        )
    )
    var refused = frame.lazy().select(s.find("[0-9]+"))
    var stats = ArcPointer(DeviceObservation())
    refused._plan._device_observation = stats
    refused._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(refused, plan_utf8_filter(refused).value())
    assert_equal(stats[].launches.load(), Int64(0))


# requires: metal
def test_metal_unicode_class_repeats_and_properties() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.utf8_literal_predicate import literal_key
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var labels: List[String] = [
        "ignored",
        "",
        "١۲４9a3",
        "ééééé",
        "猫é猫💡",
        "🙂é猫éé🙂",
        "🪁🙂a🙂🙂🙂z",
        "🙂αβγΩé",
        "ééé",
        "KkK",
        "x\n y",
        "a12ab",
        "☃🙂XY",
        "a🙂a🙂a🙂a",
        "🥲",
        "é猫猫猫猫é",
        "12",
        "ababa",
        "é🙂a🙂🙂",
        "Xδ",
        "߿ࠀ",
        "𐀀",
        "\x00é\x00",
        "éééZ",
        "a12345z",
        "🙂🙂",
    ]
    var valid = List[Bool](length=len(labels), fill=True)
    valid[4] = False
    valid[15] = False
    var size = len(labels)
    var text = Series("s", StringColumn(labels^, valid))
    var data = DataFrame(
        [Series._from_chunks([text.slice(1, 9), text.slice(10, size - 10)])]
    )
    var s = col("s").str()
    for pattern in [
        "[é]+",
        "[^a]",
        "[^é猫]+",
        "[aé猫🙂]+",
        "^[é猫]+$",
        "🙂[α-ωΩ]+é",
        "[🙂-🙃]+",
        "é[🙂a]+🙂",
        "[é猫]+é",
        "[é猫]+é$",
        "[é猫]{2,3}é",
        "[é]{2,}Z",
        "[é]{2}",
        "[é]+?",
        "[é猫]{1,3}?é",
        "[ab]+?",
        "[0-9]{2,3}z",
        "[a🙂]{1,2}🙂",
        "[a🙂]{2,3}?a",
        "[é猫&&[^猫]]+",
        "(?i)[k]+",
        "\\d+",
        "\\w+",
        "\\s",
        "\\D+",
        "\\p{Greek}+",
        "\\P{Greek}+",
        "\\pL+",
        "\\A\\p{Letter}+\\z",
        "[\\x{0}-\\x{10FFFF}]+",
    ]:
        for expr in [
            s.find(pattern),
            s.count_matches(pattern),
            s.contains(pattern),
            ~s.contains(pattern, strict=False),
        ]:
            var q = data.lazy().select(expr.alias("answer"))
            var plan = plan_utf8_filter(q)
            assert_true(Bool(plan), pattern)
            assert_true(
                literal_key(plan.value()).startswith("utf8_scalar_class:v1:"),
                pattern,
            )
            var expected = q.collect(engine="cpu")
            var got = execute_utf8_filter(q, plan.value())[0].copy()
            assert_true(
                got.equals(expected), String("regex mismatch ", pattern)
            )
    for q in [
        data.lazy().select(s.find("\\p{Greek}+")),
        data.lazy().select(s.count_matches("[🙂a]{1,3}?")),
        data.lazy().filter(s.contains("[^é]+$")),
        data.lazy().filter(~s.contains("\\d+")),
    ]:
        var profile = q.profile(accelerator=runtime)
        var end = profile[1].height() - 1
        assert_true(profile[0].equals(q.collect(engine="cpu")))
        assert_equal(profile[1].item(end, "result_device").string(), "metal")
        assert_true(profile[1].item(end, "gpu_completed_launches").int64() >= 2)
    var tiled = data.lazy().select(s.find("[é猫🙂]+"))
    var plan = plan_utf8_filter(tiled)
    var stats = ArcPointer(DeviceObservation())
    tiled._plan._device_observation = stats
    tiled._plan._device_memory_limit = 112
    var actual = execute_utf8_filter(tiled, plan.value())[0].copy()
    assert_true(actual.equals(tiled.collect(engine="cpu")))
    assert_true(stats[].peak_reserved_bytes.load() <= 112)
    assert_true(stats[].completed_launches.load() > 4)
    var refused = data.lazy().select(s.count_matches("\\w+"))
    var stats2 = ArcPointer(DeviceObservation())
    refused._plan._device_observation = stats2
    refused._plan._device_memory_limit = 128
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(refused, plan_utf8_filter(refused).value())
    assert_equal(stats2[].launches.load(), Int64(0))
    for pattern in ["[é]{257}", "\\p{bad_name}", "[🙂"]:
        assert_true(
            not plan_utf8_filter(data.lazy().select(s.find(pattern))), pattern
        )


# requires: metal
def test_metal_regex_program_priorities_and_empty_matches() raises:
    from dataframe_metal.utf8_literal_predicate import literal_key
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var labels: List[String] = [
        "ignored",
        "",
        "a",
        "aa",
        "aaaaa",
        "abab",
        "ababc",
        "abcabc",
        "a+",
        "!!!",
        "αβ aγ\nxy\n",
        "🙂🙂a🙂雪",
        "19a23",
        "Az_2",
        "\x00m\x00",
        "a\nbé",
        "a\r\nb",
        "é猫aé0",
        "١٢-٣٤",
        "x漢字y",
        "美🙂猫",
        "xy\nabc\nA",
        "éaAßkK",
        "🇺🇸",
        "ΣσςΑ",
        "αβ9猫",
        "A🙂B",
        "a123a",
    ]
    # Exhaust the short strings where alternative order, repetition
    # and the empty-match suppression rule interact.
    for number in range(1024):
        var value = String()
        var code = number
        for _ in range(5):
            value += ["a", "b", "é", "\n"][code % 4]
            code //= 4
        labels.append(value^)
    var valid = List[Bool](length=len(labels), fill=True)
    for row in range(33, len(labels), 37):
        valid[row] = False
    var n = len(labels)
    var field = Series("s", StringColumn(labels^, valid))
    var data = DataFrame(
        [
            Series._from_chunks(
                [
                    field.slice(1, 29),
                    field.slice(30, 511),
                    field.slice(541, n - 541),
                ]
            )
        ]
    )
    var s = col("s").str()
    for pattern in [
        ".*",
        ".*?",
        ".+",
        "(?s:.)*",
        "(?m)^.*$",
        "(?m)^[a-z]+$",
        "^(a|b)+$",
        "a|ab",
        "ab|a",
        "(a|aa)",
        "(aa|a)",
        "a.*b|a",
        "(?:ab|é)+?a",
        "a(b|é)?",
        "aa*|b",
        "a?b?",
        "a+?",
        "a*b",
        "(ab)*",
        "(ab)+?",
        "(a+)+",
        "((ab))+",
        "(a)+b",
        "a.(ab)+",
        "a+(b)+",
        "^a+",
        "a++",
        "a\\.",
        "^a.",
        "(?s)a.",
        "[a].",
        "a+b+",
        "a+.",
        "a..",
        "a\\+",
        "a{2}",
        "a{0,2}?b",
        "a{1,3}a",
        "a|",
        "|a",
        "(?:^|b)",
        "$",
        "^",
        "\\b",
        "\\B",
        "\\<\\w+\\>",
        "\\b[éa]+\\b",
        "(?-u:\\b)[a-z]+",
        "(?i)ab|é",
        "[a][b]",
        "[ab]|a",
        "[éa]*",
        "[é]*",
        "[0-9]*",
        "[0-9]?",
        "[猫]{0,2}",
        "[é][a]",
        "a[0-9]+.",
        "\\p{Greek}+\\d+",
        "\\d{2}-\\d{2}",
        "\\w+\\W+\\w+",
        "🙂(?:🙂|猫)*",
        "([A-Za-z_][A-Za-z0-9_]*)",
        "^(?:[A-Za-z]+|\\p{Greek}+)[0-9]*$",
    ]:
        for expr in [
            s.find(pattern),
            s.count_matches(pattern),
            s.contains(pattern),
            ~s.contains(pattern),
        ]:
            var q = data.lazy().select(expr.alias("result"))
            var plan = plan_utf8_filter(q)
            assert_true(Bool(plan), String("plan ", pattern))
            assert_true(
                literal_key(plan.value()).startswith("utf8_program:v1:"),
                pattern,
            )
            var expected = q.collect(engine="cpu")
            var actual = execute_utf8_filter(q, plan.value())[0].copy()
            if not actual.equals(expected):
                for i in range(data.height()):
                    if not actual.slice(i, 1).equals(expected.slice(i, 1)):
                        raise Error(
                            "Regex ",
                            pattern,
                            " failed at row ",
                            i,
                            " options ",
                            plan.value().options,
                        )
                raise Error("Regex result shape mismatch ", pattern)
    for q in [
        data.lazy().select(s.find("ab|é")),
        data.lazy().select(s.count_matches("a*")),
        data.lazy().filter(s.contains("(?:ab|é)+$")),
        data.lazy().filter(~s.contains("\\b[a-z]+\\b")),
    ]:
        var report = q.profile(accelerator=runtime)
        assert_true(report[0].equals(q.collect(engine="cpu")))
        var last = report[1].height() - 1
        assert_equal(report[1].item(last, "result_device").string(), "metal")
        assert_true(report[1].item(last, "result_used").bool())
        assert_true(report[1].item(last, "gpu_completed_launches").int64() >= 3)


# requires: metal
def test_metal_regex_program_budget_and_declines() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var labels = List[String]()
    for i in range(337):
        labels.append("aba" if i % 3 else "猫🙂🙂")
    var data = DataFrame([Series("s", StringColumn(labels^))])
    var s = col("s").str()
    var q = data.lazy().select(s.count_matches("a.*b|🙂+"))
    var report = q.profile(accelerator=MetalRuntime(memory_limit_bytes=1024))
    assert_true(report[0].equals(q.collect(engine="cpu")))
    var end = report[1].height() - 1
    assert_true(report[1].item(end, "peak_reserved_bytes").int64() <= 1024)
    assert_true(report[1].item(end, "gpu_completed_launches").int64() > 4)
    var observation = ArcPointer(DeviceObservation())
    q._plan._device_observation = observation
    q._plan._device_memory_limit = 32
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(q, plan_utf8_filter(q).value())
    assert_equal(observation[].launches.load(), Int64(0))
    var empty = data.clear().lazy().select(s.find("a*"))
    assert_true(
        execute_utf8_filter(empty, plan_utf8_filter(empty).value())[0].equals(
            empty.collect(engine="cpu")
        )
    )
    for pattern in [
        "(",
        "[a-",
        "a{20,3}",
        "(?:a?)*",
        "(?:a?)+",
        "a{4097}",
        "(a|aa){257}",
        "(ab){2049}",
        "(?i:ab){40}",
        "(ab){39,40}",
        "a{100000}",
        "(a{65}){65}",
        String("a") * 257,
    ]:
        assert_true(
            not plan_utf8_filter(data.lazy().select(s.find(pattern))), pattern
        )


# requires: metal
def test_metal_regex_capture_priority_names_and_empty_strings() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.utf8_literal_predicate import literal_key

    var runtime = require_metal()
    var labels: List[String] = [
        "skip",
        "id-12 and id-7",
        "id",
        "Straße 9",
        "no digits",
        "",
        "aa",
        "猫猫é42",
        "aéba",
        "aba",
        "abab",
        "🙂é猫",
        "a\n123",
        "éa💡",
        "aaabc",
        "aab",
        "δ١٢",
        "a\x00b",
        "🙂🙂έ",
        "猫",
        "é",
        "id-",
        "a",
        "abc",
        "b",
        "!",
    ]
    for v in range(1024):
        var text = String()
        var code = v
        for _ in range(5):
            text += ["a", "b", "é", "!"][code % 4]
            code //= 4
        labels.append(text^)
    var valid = List[Bool](length=len(labels), fill=True)
    valid[6] = False
    valid[13] = False
    var n = len(labels)
    var input = Series("s", StringColumn(labels^, valid))
    var data = DataFrame(
        [
            Series._from_chunks(
                [
                    input.slice(1, 12),
                    input.slice(13, 108),
                    input.slice(121, n - 121),
                ]
            )
        ]
    )
    var s = col("s").str()
    for pattern in [
        "(?P<name>\\w+)(?:-(\\d+))?",
        "(?<x>a)?(b+)",
        "(a)(a)",
        "(aa)",
        "()",
        "a(a+)",
        "([é猫]+)(\\d*)",
        "(a?)(b*)",
        "(a|ab)(b?)",
        "(ab|a)(b?)",
        "(?P<first>a+?)(a*)",
        "(?P<first>a+)(a*)",
        "((a)|(b))+",
        "(?:(a)|(b))+",
        "((a?)(b))+",
        "(?P<part>ab|é)+",
        "(a)?b|é(a)",
        "(x)?|a",
        "(?m)^([0-9]+)$",
        "([🙂猫]+)(.*)",
        "^(a)*?a$",
        "(\\b)(\\w+)",
    ]:
        for expr in [
            s.extract(pattern),
            s.extract(pattern, 0),
            s.extract_groups(pattern),
        ]:
            var query = data.lazy().select(expr.alias("parts"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan), pattern)
            var expected = query.collect(engine="cpu")
            var actual = execute_utf8_filter(query, plan.value())[0].copy()
            if not actual.equals(expected):
                for i in range(data.height()):
                    if not actual.slice(i, 1).equals(expected.slice(i, 1)):
                        raise Error(
                            "Capture ",
                            pattern,
                            " at row ",
                            i,
                            " in ",
                            literal_key(plan.value()),
                        )
                raise Error("Capture shape mismatch ", pattern)
    for expr in [
        s.extract("(a)?(b+)", 2),
        s.extract("(?:ab|é)+", 0),
        s.extract_groups("(?P<key>\\w+)(?:-(\\d+))?"),
        s.extract("((a)|(b))+", 3),
        s.extract(".*?", 0),
    ]:
        var query = data.lazy().select(expr.alias("captures"))
        var plan = plan_utf8_filter(query)
        assert_true(literal_key(plan.value()).startswith("utf8_captures:v1:"))
        var report = query.profile(accelerator=runtime)
        var expected = query.collect(engine="cpu")
        assert_true(report[0].equals(expected))
        var end = report[1].height() - 1
        assert_equal(report[1].item(end, "result_device").string(), "metal")
        assert_equal(
            report[1].item(end, "gpu_completed_launches").int64(), Int64(3)
        )
        assert_equal(
            report[1].item(end, "download_bytes").int64(),
            Int64(8 * data.height() * len(plan.value().capture_names)),
        )
        var empty = data.clear().lazy().select(expr.alias("captures"))
        assert_true(
            execute_utf8_filter(empty, plan_utf8_filter(empty).value())[
                0
            ].equals(empty.collect(engine="cpu"))
        )


# requires: metal
def test_metal_regex_capture_budget_and_parent_validity() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var labels = List[String]()
    var validity = List[Bool]()
    for i in range(263):
        labels.append(["a", "ab", "é", "a-1", "b-2", "", "a\x00"][i % 7])
        validity.append(i % 11 != 5)
    var input = Series("s", StringColumn(labels^, validity))
    var data = DataFrame([input.slice(3, 253)])
    var s = col("s").str()
    var expr = s.extract_groups("^(?P<key>[ab])(?:-([0-9]+))?()$")
    var query = data.lazy().select(expr)
    var report = query.profile(
        accelerator=MetalRuntime(memory_limit_bytes=1024)
    )
    assert_true(report[0].equals(query.collect(engine="cpu")))
    var last = report[1].height() - 1
    assert_true(report[1].item(last, "peak_reserved_bytes").int64() <= 1024)
    assert_true(report[1].item(last, "gpu_completed_launches").int64() > 10)
    assert_equal(
        report[1].item(last, "download_bytes").int64(),
        Int64(24 * data.height()),
    )
    var huge = Series("s", StringColumn([String("a") * 2048]))
    var uneven = DataFrame([Series._from_chunks([data.column("s"), huge^])])
    var q = uneven.lazy().select(expr)
    var stats = ArcPointer(DeviceObservation())
    q._plan._device_observation = stats
    q._plan._device_memory_limit = 1024
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(q, plan_utf8_filter(q).value())
    assert_equal(stats[].launches.load(), Int64(0))
    for unsupported in [
        s.extract("a", 1),
        s.extract("(a)", 2),
        s.extract_groups("(?:a)"),
        s.extract_groups("((ab){40})"),
        s.extract("(", 0),
        s.extract_groups("(a?)*"),
    ]:
        assert_true(not plan_utf8_filter(data.lazy().select(unsupported)))


# requires: metal
def test_metal_regex_match_lists() raises:
    from dataframe_metal.utf8_literal_predicate import literal_key
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var labels: List[String] = [
        "skip",
        "",
        ",",
        ",é,,🙂,",
        "aaaa",
        "aa",
        "a\nb",
        "éé",
        "abé",
        "null",
        "b",
        "\x00",
        "猫",
        "a.*.*",
        "a--b--",
        "🍊🍊",
    ]
    for v in range(256):
        var code = v
        var text = String()
        for _ in range(4):
            text += ["a", "b", "é", "!"][code % 4]
            code //= 4
        labels.append(text^)
    var valid = List[Bool](length=len(labels), fill=True)
    valid[9] = False
    var n = len(labels)
    var source = Series("s", StringColumn(labels^, valid))
    var data = DataFrame(
        [
            Series._from_chunks(
                [
                    source.slice(1, 5),
                    source.slice(6, 9),
                    source.slice(15, n - 15),
                ]
            )
        ]
    )
    var s = col("s").str()
    for pattern in [
        "",
        "a+",
        "a*",
        "a*?",
        "(?:ab|a)",
        "(a|ab)",
        "(aa)",
        "a|",
        "|a",
        "(?s).",
        "[é🍊]+",
        "(?m)^|$",
        "\\b",
        "a?b?",
        "(?:é|!)+?",
        "a{1,2}",
        "(,)",
        "(?:)",
        "a.*b",
        "!!|a+",
        "([ab]+)(é?)",
    ]:
        for expr in [
            s.extract_all(pattern),
            s.split(pattern, literal=False),
            s.split(pattern, inclusive=True, literal=False, strict=False),
        ]:
            var query = data.lazy().select(expr.alias("parts"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan), pattern)
            assert_true(
                literal_key(plan.value()).startswith("utf8_matches:v1:"),
                pattern,
            )
            var report = query.profile(accelerator=runtime)
            assert_true(report[0].equals(query.collect(engine="cpu")), pattern)
            var last = report[1].height() - 1
            assert_true(report[1].item(last, "result_used").bool())
            assert_true(
                report[1].item(last, "result_device").string() == "metal"
            )
            assert_true(
                report[1].item(last, "gpu_completed_launches").int64() > 0
            )
    for expr in [
        s.split(",", inclusive=True),
        s.split("é"),
        s.split(".*", inclusive=True),
        s.split("--"),
        s.split("🍊", inclusive=True),
    ]:
        var q = data.lazy().select(expr)
        var report = q.profile(accelerator=runtime)
        assert_true(report[0].equals(q.collect(engine="cpu")))
        assert_true(
            report[1].item(report[1].height() - 1, "result_device").string()
            == "metal"
        )
    for expr in [
        s.split("(", literal=False, strict=False),
        s.split("(", literal=False),
        s.extract_all("(a?)*"),
        s.split("(ab){60}", literal=False),
    ]:
        assert_true(not plan_utf8_filter(data.lazy().select(expr)))


# requires: metal
def test_metal_regex_match_window_budget() raises:
    from std.memory import ArcPointer
    from dataframe.execution_observation import DeviceObservation
    from dataframe_metal.metal import MetalRuntime
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var labels = List[String](length=258, fill="éaa")
    var input = Series("s", StringColumn(labels^))
    var data = DataFrame([input.slice(3, 253)])
    var expr = col("s").str().extract_all("a*")
    var q = data.lazy().select(expr)
    var report = q.profile(accelerator=MetalRuntime(memory_limit_bytes=1024))
    assert_true(report[0].equals(q.collect(engine="cpu")))
    var last = report[1].height() - 1
    assert_true(report[1].item(last, "peak_reserved_bytes").int64() <= 1024)
    assert_true(report[1].item(last, "gpu_completed_launches").int64() > 10)
    assert_equal(
        report[1].item(last, "download_bytes").int64(),
        Int64(20 * data.height()),
    )
    var huge = Series("s", StringColumn([String("a") * 120]))
    var uneven = DataFrame([Series._from_chunks([data.column("s"), huge^])])
    var query = uneven.lazy().select(expr)
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 1024
    with assert_raises(contains="budget"):
        _ = execute_utf8_filter(query, plan_utf8_filter(query).value())
    assert_equal(stats[].launches.load(), Int64(0))


# requires: metal
def test_metal_fixed_regex_literals() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var ab = String("ab") * 40
    var repeated = String("é.") * 70
    var frame = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    [
                        "skip",
                        "🙂" + ab + ab,
                        ab,
                        String("ab") * 39,
                        String("a") * 130,
                        "x" + repeated + "y",
                        String("🙂") * 64,
                        String("é") * 128,
                        "",
                        "hidden",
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
                        True,
                        False,
                    ],
                ),
            ).slice(1, 9),
            Series("v", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
        ]
    )
    var s = col("s").str()
    for pattern in [
        "(ab){40}",
        "a{65}",
        "a{80}",
        "((?:ab){8}){5}",
        "x(é\\.){70}y",
        "(🙂){64}",
        "é{128}",
    ]:
        for expr in [
            s.find(pattern),
            s.contains(pattern),
            ~s.contains(pattern),
            s.count_matches(pattern),
        ]:
            var q = frame.lazy().select(expr.alias("hit"))
            var plan = plan_utf8_filter(q)
            assert_true(Bool(plan), pattern)
            assert_true(not plan.value().regex_program)
            assert_true(len(plan.value().literal) <= 256)
            var expected = q.collect(
                engine="cpu", optimize=False, streaming=False
            )
            var actual, report = q.profile(accelerator=runtime)
            assert_true(actual.equals(expected), pattern)
            assert_true(
                report.item(
                    report.height() - 1, "gpu_completed_launches"
                ).int64()
                > 0
            )
    var summary = (
        frame.lazy().filter(s.contains("(ab){40}")).select(col("v").sum())
    )
    var result, profile = summary.profile(accelerator=runtime)
    assert_true(result.equals(summary.collect(engine="cpu")))
    assert_equal(
        profile.item(profile.height() - 1, "result_device").string(), "metal"
    )


# requires: metal
def test_metal_regex_repeated_choices() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.resident import ResidentFrame
    from dataframe_metal.utf8_literal_predicate import literal_key

    var runtime = require_metal()
    var mixed = String("abcd") * 20
    var pair = String("éab") * 20
    var data = DataFrame(
        [
            Series(
                "s",
                StringColumn(
                    [
                        "skip",
                        "🙂" + mixed + mixed,
                        String("ab") * 39,
                        "ab" + mixed,
                        String("ab") * 38 + "adcb",
                        pair + "!" + pair,
                        "x" + String("a") * 257,
                        String("cd") * 40,
                        String("猫犬") * 21,
                        "",
                        mixed,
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
                        True,
                        True,
                        False,
                    ],
                ),
            ).slice(1, 10),
            Series("v", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])),
        ]
    )
    var s = col("s").str()
    for pattern in [
        "(ab|cd){40}",
        "(?:é|ab){40}",
        "(a|b){256}",
        "((猫|犬){40})",
        "(?:a{2}|cd|ab){40}",
    ]:
        for expr in [
            s.find(pattern),
            s.contains(pattern),
            ~s.contains(pattern),
            s.count_matches(pattern),
        ]:
            var q = data.lazy().select(expr.alias("hit"))
            var offered = plan_utf8_filter(q)
            assert_true(Bool(offered), pattern)
            assert_true(
                "utf8_repeat_choice:v1:" in literal_key(offered.value()),
                pattern,
            )
            var expected = q.collect(
                engine="cpu", optimize=False, streaming=False
            )
            var got, report = q.profile(accelerator=runtime)
            assert_true(got.equals(expected), pattern)
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var predicate = s.contains("(ab|cd){40}")
    var q = data.lazy().filter(predicate).select(col("v").sum())
    var expected = q.collect(engine="cpu")
    assert_equal(expected.item(0, "v").int64(), Int64(11))
    var actual, report = q.profile(accelerator=runtime)
    assert_true(actual.equals(expected))
    assert_equal(
        report.item(report.height() - 1, "result_device").string(), "metal"
    )
    assert_true(
        ResidentFrame(data)
        .filter(predicate)
        .select(col("v").sum())
        .equals(expected)
    )
    for pattern in [
        "(a|bc){2049}",
        "(ab|cd){2049}",
        "(ab|cd){39,40}",
        "(ab|cd){40}a",
        "(ab|cd|){40}",
        "(?i:ab|cd){40}",
        "(a|b|c|d|e|f|g|h|i|j|k|l|m|n|o|p|q){40}",
    ]:
        assert_true(
            not plan_utf8_filter(data.lazy().select(s.find(pattern))), pattern
        )
    assert_true(
        not plan_utf8_filter(data.lazy().select(s.extract("(ab|cd){40}", 1)))
    )


# requires: metal
def test_metal_regex_variable_choices() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.resident import ResidentFrame
    from dataframe_metal.utf8_literal_predicate import literal_key

    var runtime = require_metal()
    var labels = Series(
        "s",
        StringColumn(
            [
                "skip",
                String("a") * 120,
                String("a") * 40,
                "猫" + String("acd") * 40,
                String("acd") * 19,
                String("aa") * 39 + "b",
                String("ab") * 40,
                String("猫a") * 40,
                String("🙂") * 64,
                String("aa") * 40 + "a",
                "",
                "null",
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
                True,
                True,
                True,
                False,
            ],
        ),
    )
    var frame = DataFrame(
        [
            Series._from_chunks([labels.slice(1, 4), labels.slice(5, 7)]),
            Series("v", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])),
        ]
    )
    var s = col("s").str()
    for pattern in [
        "(a|cd){40}",
        "(猫|a){40}",
        "(a|aa){40}",
        "(aa|a){40}",
        "(a|ab){40}",
        "(?:🙂|a){64}",
        "(?:a|aa|b){40}",
    ]:
        for expr in [
            s.find(pattern),
            s.contains(pattern),
            ~s.contains(pattern),
            s.count_matches(pattern),
        ]:
            var query = frame.lazy().select(expr.alias("hit"))
            var plan = plan_utf8_filter(query)
            assert_true(Bool(plan), pattern)
            assert_true(
                "utf8_variable_choice:v1:" in literal_key(plan.value()), pattern
            )
            var expected = query.collect(
                engine="cpu", optimize=False, streaming=False
            )
            var got, report = query.profile(accelerator=runtime)
            assert_true(got.equals(expected), pattern)
            var end = report.height() - 1
            assert_equal(report.item(end, "result_device").string(), "metal")
            assert_true(report.item(end, "gpu_completed_launches").int64() > 0)
    # Branch order changes the width and the non-overlapping match count.
    for pattern in ["(a|aa){40}", "(aa|a){40}"]:
        var counts = (
            frame.lazy()
            .select(s.count_matches(pattern).alias("n"))
            .collect(accelerator=runtime)
        )
        assert_equal(
            counts.item(0, "n").uint32(),
            UInt32(3 if pattern == "(a|aa){40}" else 2),
        )
        assert_equal(counts.item(1, "n").uint32(), UInt32(1))
    var keep = s.contains("(a|cd){40}")
    var query = frame.lazy().filter(keep).select(col("v").sum())
    var expected = query.collect(engine="cpu")
    var got, report = query.profile(accelerator=runtime)
    assert_true(got.equals(expected))
    assert_equal(
        report.item(report.height() - 1, "result_device").string(), "metal"
    )
    assert_true(
        ResidentFrame(frame)
        .filter(keep)
        .select(col("v").sum())
        .equals(expected)
    )
    for pattern in [
        "(a|aa){257}",
        "(a|cd|){40}",
        "(a|cd){35,40}",
        "(a|cd){40}$",
        "(a|🙂){1025}",
    ]:
        assert_true(
            not plan_utf8_filter(frame.lazy().select(s.find(pattern))), pattern
        )
    assert_true(
        not plan_utf8_filter(frame.lazy().select(s.extract("(a|cd){40}", 1)))
    )


# requires: metal
def test_metal_regex_long_repetitions() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.resident import ResidentFrame
    from dataframe_metal.utf8_literal_predicate import literal_key

    var runtime = require_metal()
    var labels = Series(
        "s",
        StringColumn(
            [
                "skip",
                "猫" + String("a") * 514,
                String("a") * 256,
                String("ab") * 258,
                String("cd") * 129,
                String("🙂") * 65,
                String("acd") * 257,
                String("a") * 255 + "!",
                "",
                String("a") * 257,
            ],
            [True, True, True, True, True, True, True, True, True, False],
        ),
    )
    var frame = DataFrame(
        [
            Series._from_chunks([labels.slice(1, 3), labels.slice(4, 6)]),
            Series("v", Column[Int32]([1, 2, 3, 4, 5, 6, 7, 8, 9])),
        ]
    )
    var s = col("s").str()
    for pattern in [
        "a{257}",
        "(ab){129}",
        "(a|b){257}",
        "(ab|cd){129}",
        "(a|cd){129}",
        "(a|🙂){65}",
        "(a|cd){257}",
        "(aa|a){256}",
        "(a|ab){129}",
    ]:
        for expr in [
            s.find(pattern),
            s.contains(pattern),
            s.count_matches(pattern),
        ]:
            var q = frame.lazy().select(expr.alias("hit"))
            var offered = plan_utf8_filter(q)
            assert_true(Bool(offered), pattern)
            var key = literal_key(offered.value())
            if "{257}" in pattern:
                assert_true(":repeat=257:" in key, key)
                assert_true(
                    (":arms=1:" if pattern == "a{257}" else ":arms=2:") in key,
                    key,
                )
            var expected = q.collect(
                engine="cpu", optimize=False, streaming=False
            )
            var got, report = q.profile(accelerator=runtime)
            assert_true(got.equals(expected), pattern)
            var last = report.height() - 1
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
    var keep = s.contains("(a|cd){129}")
    var summary = frame.lazy().filter(keep).select(col("v").sum())
    var expected = summary.collect(engine="cpu")
    var actual, report = summary.profile(accelerator=runtime)
    assert_true(actual.equals(expected))
    assert_equal(
        report.item(report.height() - 1, "result_device").string(), "metal"
    )
    assert_true(
        ResidentFrame(frame)
        .filter(keep)
        .select(col("v").sum())
        .equals(expected)
    )
    for pattern in ["a{4096}", "(a{50}){50}", "(ab|cd){2048}", "(a|cd){2048}"]:
        assert_true(
            Bool(plan_utf8_filter(frame.lazy().select(s.find(pattern)))),
            pattern,
        )
    for pattern in [
        "(a|aaa){129}",
        "(a|aa){257}",
        "(a|b){4097}",
        "(a{253}){16}",
    ]:
        assert_true(
            not plan_utf8_filter(frame.lazy().select(s.find(pattern))), pattern
        )
