"""Direct Metal handoff tests for ungrouped ranks."""
# contract-group: execution.backends
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation
from std.testing import assert_false, assert_true, assert_equal
from dataframe import Column, DataFrame, Series, col
from dataframe.expr import EXPR_TOP_K
from dataframe_metal.rank_ordinal import plan_rank_ordinal, execute_rank_ordinal


# requires: metal
def test_metal_ordinal_rank_stable_nulls_and_direction() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [7, 2, 7, 4, 2, 0, 9],
                    [True, True, True, False, True, True, True],
                ),
            )
        ]
    )
    for descending in [False, True]:
        var expression = col("x").rank("ordinal", descending).alias("r")
        var query = frame.lazy().select(expression)
        assert_true(Bool(plan_rank_ordinal(query)))
        var values: List[Int64] = [4, 2, 5, 0, 3, 1, 6]
        if descending:
            values = [2, 4, 3, 0, 5, 6, 1]
        var expected = DataFrame(
            [
                Series(
                    "r",
                    Column[Int64](
                        values^, [True, True, True, False, True, True, True]
                    ),
                )
            ]
        )
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        for mapped in [False, True]:
            var actual = execute_rank_ordinal(query, mapped)
            assert_true(actual[0].equals(expected))
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(query.collect(engine="cpu").equals(expected))


# requires: metal
def test_metal_ordinal_rank_declines_unknown_methods_and_expression_trees() raises:
    var frame = DataFrame([Series("x", Column[Int32]([1, 1, 2]))])
    assert_false(
        Bool(plan_rank_ordinal(frame.lazy().select(col("x").rank("invalid"))))
    )
    assert_false(
        Bool(
            plan_rank_ordinal(
                frame.lazy().select((col("x") + 1).rank("ordinal"))
            )
        )
    )


# requires: metal
def test_metal_direct_sort_and_arg_sort_preserve_null_modes() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [7, 2, 7, 4, 2, 0, 9],
                    [True, True, True, False, True, True, True],
                ),
            )
        ]
    )
    for descending in [False, True]:
        for nulls_last in [False, True]:
            for positions in [False, True]:
                var expression = (
                    col("x")
                    .arg_sort(descending, nulls_last) if positions else col("x")
                    .sort(descending, nulls_last)
                )
                var query = frame.lazy().select(expression.alias("out"))
                assert_true(Bool(plan_rank_ordinal(query)))
                var order: List[Int] = [5, 1, 4, 0, 2, 6]
                if descending:
                    order = [6, 0, 2, 1, 4, 5]
                if nulls_last:
                    order.append(3)
                else:
                    order.insert(0, 3)
                var expected = frame.column("x").take(order).rename("out")
                if positions:
                    var ids = List[Int64]()
                    for row in order:
                        ids.append(Int64(row))
                    expected = Series("out", Column[Int64](ids^))
                var obs = ArcPointer(DeviceObservation())
                query._plan._device_observation = obs
                var actual = execute_rank_ordinal(query, False)[0].copy()
                assert_true(actual.column("out").equals(expected))
                assert_true(obs[].completed_launches.load() > 0)
                assert_true(actual.equals(query.collect(engine="cpu")))


# requires: metal
def test_metal_tied_ranks_average_dense_min_max_nan_and_zero() raises:
    from std.memory import bitcast
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var a = bitcast[DType.float32](UInt32(0x7FC00011))
    var b = bitcast[DType.float32](UInt32(0xFFC00123))
    var z = bitcast[DType.float32](UInt32(0x80000000))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [
                    Series("x", Column[Float32]([a, z, 4])),
                    Series(
                        "x",
                        Column[Float32](
                            [0, b, 0, -1], [True, True, False, True]
                        ),
                    ),
                ]
            )
        ]
    )
    var valid: List[Bool] = [True, True, True, True, True, False, True]
    for method in ["average", "min", "max", "dense"]:
        for desc in [False, True]:
            var query = frame.lazy().select(
                col("x").rank(method, desc).alias("r")
            )
            var actual = execute_rank_ordinal(query, desc)[0].copy()
            assert_true(actual.equals(query.collect(engine="cpu")))
            if method == "average":
                var means: List[Float64] = [5.5, 2.5, 4, 2.5, 5.5, 0, 1]
                if desc:
                    means = [1.5, 4.5, 3, 4.5, 1.5, 0, 6]
                assert_true(
                    actual.column("r").equals(
                        Series("r", Column[Float64](means^, valid))
                    )
                )
            else:
                var ranks: List[Int64] = [4, 2, 3, 2, 4, 0, 1]
                if desc:
                    ranks = [1, 3, 2, 3, 1, 0, 4]
                if method == "min":
                    ranks = [5, 2, 4, 2, 5, 0, 1]
                    if desc:
                        ranks = [1, 4, 3, 4, 1, 0, 6]
                if method == "max":
                    ranks = [6, 3, 4, 3, 6, 0, 1]
                    if desc:
                        ranks = [2, 5, 3, 5, 2, 0, 6]
                assert_true(
                    actual.column("r").equals(
                        Series("r", Column[Int64](ranks^, valid))
                    )
                )


# requires: metal
def test_metal_rank_ordinal_distinct_masks_match_cpu_and_known_flags() raises:
    from dataframe import Expr
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 2, 1, 3, 2, 0, 4, 0],
                    [True, True, True, True, True, False, True, False],
                ),
            )
        ]
    )
    var expressions: List[Expr] = [
        col("x").is_duplicated().alias("duplicated"),
        col("x").is_unique().alias("unique"),
        col("x").is_first_distinct().alias("first"),
        col("x").is_last_distinct().alias("last"),
    ]
    var expected: List[List[Bool]] = [
        [True, True, True, False, True, True, False, True],
        [False, False, False, True, False, False, True, False],
        [True, True, False, True, False, True, True, False],
        [False, False, True, True, True, False, True, True],
    ]
    for operation in range(len(expressions)):
        var query = frame.lazy().select(expressions[operation])
        assert_true(Bool(plan_rank_ordinal(query)))
        var actual = execute_rank_ordinal(query, operation % 2 == 0)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        for row in range(frame.height()):
            assert_equal(
                actual.item(row, expressions[operation]._name).bool(),
                expected[operation][row],
            )


# requires: metal
def test_metal_rank_ordinal_distinct_float_nan_zero_and_null_equality() raises:
    from std.memory import bitcast
    from dataframe import Expr
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var raw: List[UInt32] = [
        0x00000000,
        0x80000000,
        0x7FC00001,
        0x7FC00002,
        0x3F800000,
        0,
        0x7FC00003,
        0,
    ]
    var values = List[Float32]()
    for bits in raw:
        values.append(bitcast[DType.float32](bits))
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Float32](
                    values^,
                    [True, True, True, True, True, False, True, False],
                ),
            )
        ]
    )
    var expressions: List[Expr] = [
        col("x").is_duplicated().alias("duplicated"),
        col("x").is_unique().alias("unique"),
        col("x").is_first_distinct().alias("first"),
        col("x").is_last_distinct().alias("last"),
    ]
    var expected: List[List[Bool]] = [
        [True, True, True, True, False, True, True, True],
        [False, False, False, False, True, False, False, False],
        [True, False, True, False, True, True, False, False],
        [False, True, False, False, True, False, True, True],
    ]
    for operation in range(len(expressions)):
        var query = frame.lazy().select(expressions[operation])
        assert_true(Bool(plan_rank_ordinal(query)))
        var actual = execute_rank_ordinal(query, operation % 2 == 1)[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        for row in range(frame.height()):
            assert_equal(
                actual.item(row, expressions[operation]._name).bool(),
                expected[operation][row],
            )


# requires: metal
def test_metal_frame_duplicate_masks_multiple_keys_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe import lit

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "x",
                Column[Int32](
                    [1, 2, 1, 1, 0, 0, 2],
                    [True, True, True, True, False, False, True],
                ),
            ),
            Series("y", Column[Int64]([9, 3, 9, 4, 4, 4, 5])),
        ]
    )
    var one = List[String](["x"])
    var both = List[String](["x", "y"])
    for keys in [one^, both^]:
        for duplicate in [True, False]:
            var query = (
                frame.lazy()
                .is_duplicated(keys) if duplicate else frame.lazy()
                .is_unique(keys)
            )
            assert_true(Bool(plan_rank_ordinal(query)))
            var cpu = query.collect(engine="cpu")
            assert_true(execute_rank_ordinal(query, duplicate)[0].equals(cpu))
            var routed = query.profile(accelerator=runtime)
            assert_true(routed[0].equals(cpu))
            ref report = routed[1]
            var i = report.height() - 1
            assert_true(report.item(i, "result_device").string() == "metal")
            assert_true(report.item(i, "result_used").bool())
            assert_true(report.item(i, "gpu_completed_launches").int64() > 0)
    var other = frame.lazy().select(col("x").len().over("x") > lit(Int64(2)))
    assert_false(Bool(plan_rank_ordinal(other)))
    var ordered = frame.lazy().select(
        col("x").len().over("x", order_by="y") == lit(Int64(1))
    )
    assert_false(Bool(plan_rank_ordinal(ordered)))


# requires: metal
def test_metal_ordered_payloads_ties_limits_and_missing() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [4, 1, 4, 2, 1, 4], [True, True, True, False, True, True]
                ),
            ),
            Series("s", Column[Int16]([2, 1, 0, 0, 0, 1])),
            Series(
                "p",
                Column[Int64](
                    [10, 11, 12, 13, 14, 15],
                    [True, True, True, False, True, False],
                ),
            ),
            Series(
                "missing",
                Column[Int32](
                    [0, 0, 0, 0, 0, 0],
                    [False, False, False, False, False, False],
                ),
            ),
        ]
    )
    var p = col("p")
    var expressions = [
        p.sort_by("k"),
        p.sort_by(col("k"), True, True),
        p.sort_by(["k", "s"]),
        p.top_k_by("k", 2),
        p.bottom_k_by("k", 9),
        p.top_k_by(["k", "s"], 3),
        p.bottom_k_by(["k", "s"], 2),
        p.min_by("k"),
        p.max_by("k"),
        p.min_by("missing"),
        p.max_by("missing"),
        p.max_by([col("k"), col("s")]),
        p.min_by(["missing", "s"]),
        p.first("k"),
        p.last("k"),
        p.first("k", ignore_nulls=True),
        p.last("k", ignore_nulls=True),
        p.last(["k", "s"]),
        p.top_k(3),
        p.bottom_k(0),
    ]
    var picks = List[List[Int]]()
    picks.append([3, 1, 4, 0, 2, 5])
    picks.append([0, 2, 5, 1, 4, 3])
    picks.append([3, 4, 1, 2, 5, 0])
    picks.append([0, 2])
    picks.append([1, 4, 0, 2, 5, 3])
    picks.append([0, 5, 2])
    picks.append([4, 1])
    picks.append([1])
    picks.append([0])
    picks.append([-1])
    picks.append([-1])
    picks.append([0])
    picks.append([2])
    picks.append([3])
    picks.append([5])
    picks.append([1])
    picks.append([2])
    picks.append([0])
    picks.append([4, 2, 1])
    picks.append(List[Int]())
    assert_equal(len(picks), len(expressions))
    for i in range(len(expressions)):
        var query = frame.lazy().select(expressions[i].alias("out"))
        var expected = DataFrame(
            [frame.column("p").take_or_null(picks[i]).rename("out")]
        )
        assert_true(Bool(plan_rank_ordinal(query)), String(i))
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        for mapped in [True, False]:
            var actual = execute_rank_ordinal(query, mapped)
            assert_true(actual[0].equals(expected), String(i))
        assert_equal(obs[].completed_launches.load() > 0, len(picks[i]) > 0)
        assert_true(query.collect(engine="cpu").equals(expected), String(i))
    for bad in [
        p.top_k(-1),
        p.top_k_by("k", -2),
        p.sort_by(col("k") + 1),
        p.max_by([col("k") + 1, col("s")]),
        (p + 1).max_by("k"),
    ]:
        assert_false(Bool(plan_rank_ordinal(frame.lazy().select(bad))))
    for expr in [p.last("k"), p.min_by("k"), p.top_k(2)]:
        var empty = frame.clear()
        var query = empty.lazy().select(expr)
        var answer = execute_rank_ordinal(query)
        assert_true(query.collect(engine="cpu").equals(answer[0]))
        assert_equal(
            answer[0].height(),
            0 if expr._nodes[len(expr._nodes) - 1].op == EXPR_TOP_K else 1,
        )


# requires: metal
def test_metal_stable_unique_rows_counts_modes() raises:
    from dataframe import StringColumn
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var key = Series(
        "k",
        Column[Int32](
            [3, 1, 3, 0, 1, 2, 0, 2],
            [True, True, True, False, True, True, False, True],
        ),
    )
    var frame = DataFrame(
        [
            key.copy(),
            Series("b", Column[Int16]([0, 0, 0, 1, 0, 1, 1, 0])),
            Series("v", StringColumn(["a", "b", "c", "d", "e", "f", "g", "h"])),
        ]
    )
    var modes: List[String] = ["any", "first", "last", "none"]
    var picks: List[List[Int]] = [
        [0, 1, 3, 5, 7],
        [0, 1, 3, 5, 7],
        [2, 4, 5, 6, 7],
        [5, 7],
    ]
    for i in range(len(modes)):
        var q = frame.lazy().unique(
            ["k", "b"], keep=modes[i], maintain_order=True
        )
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        var expected = frame.take(picks[i])
        var answer = execute_rank_ordinal(q)
        assert_true(answer[0].equals(expected))
        assert_true(q.collect(engine="cpu").equals(expected))
        var routed = q.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
        assert_true(obs[].completed_launches.load() > 0)
    var queries = [
        col("k").unique(),
        col("k").unique(True),
        col("k").unique_counts(),
        col("k").mode(),
    ]
    for i in range(len(queries)):
        var q = frame.lazy().select(queries[i].alias("result"))
        var expected = key.take([0, 1, 3, 5]).rename("result")
        if i == 2:
            expected = Series("result", Column[UInt32]([2, 2, 2, 2]))
        if i == 3:
            expected = key.take([1, 5, 0, 3]).rename("result")
        var actual = execute_rank_ordinal(q, False)
        assert_true(actual[0].equals(DataFrame([expected^])))
        assert_true(actual[0].equals(q.collect(engine="cpu")))
    var other = DataFrame([Series("k", Column[Int32]([2, 5, 2, 2, 7, 5]))])
    var counts = other.lazy().select(col("k").unique_counts())
    assert_true(
        execute_rank_ordinal(counts)[0].equals(
            DataFrame([Series("k", Column[UInt32]([3, 2, 1]))])
        )
    )
    var one = other.lazy().select(col("k").mode())
    assert_true(execute_rank_ordinal(one)[0].equals(other.slice(0, 1)))
    var empty = frame.clear()
    var q = empty.lazy().unique(["k"], maintain_order=True)
    assert_true(execute_rank_ordinal(q)[0].equals(empty))
    assert_false(
        Bool(plan_rank_ordinal(frame.lazy().unique(["k"], keep="bogus")))
    )
    assert_false(Bool(plan_rank_ordinal(frame.lazy().unique(["v"]))))
    assert_false(
        Bool(plan_rank_ordinal(frame.lazy().select((col("k") + 1).unique())))
    )


# requires: metal
def test_metal_partition_positions_and_counts() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series(
                "g",
                Column[Int32](
                    [1, 2, 1, 9, 1, 2, 1, 8],
                    [True, True, True, False, True, True, True, False],
                ),
            ),
            Series("t", Column[Int32]([2, 1, 1, 0, 1, 0, 3, 0])),
            Series(
                "x",
                Column[Int64](
                    [10, 0, 0, 0, 40, 50, 70, 0],
                    [True, False, False, False, True, True, True, False],
                ),
            ),
        ]
    )
    var x = col("x")
    var exprs = [
        x.cum_count(),
        x.cum_count(True),
        x.count(),
        x.len(),
        x.first(ignore_nulls=True),
        x.last(),
    ]
    var expected = [
        Series("out", Column[Int64]([2, 1, 0, 0, 1, 1, 3, 0])),
        Series("out", Column[Int64]([2, 0, 3, 0, 3, 1, 1, 0])),
        Series("out", Column[Int64]([3, 1, 3, 0, 3, 1, 3, 0])),
        Series("out", Column[Int64]([4, 2, 4, 2, 4, 2, 4, 2])),
        Series(
            "out",
            Column[Int64](
                [40, 50, 40, 0, 40, 50, 40, 0],
                [True, True, True, False, True, True, True, False],
            ),
        ),
        Series(
            "out",
            Column[Int64](
                [70, 0, 70, 0, 70, 0, 70, 0],
                [True, False, True, False, True, False, True, False],
            ),
        ),
    ]
    for i in range(len(exprs)):
        var q = frame.lazy().select(
            exprs[i].over("g", order_by="t").alias("out")
        )
        assert_true(Bool(plan_rank_ordinal(q)))
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        for mapped in [True, False]:
            var result = execute_rank_ordinal(q, mapped)[0].column("out")
            assert_true(result.equals(expected[i]))
        assert_true(obs[].completed_launches.load() > 0)
        assert_true(q.collect(engine="cpu").column("out").equals(expected[i]))
    for expr in [
        x.first().over("g"),
        x.last(ignore_nulls=True).over(
            "g", order_by="t", descending=True, nulls_last=True
        ),
        x.count().over(["g", "t"]),
    ]:
        var q = frame.lazy().select(expr)
        assert_true(execute_rank_ordinal(q)[0].equals(q.collect(engine="cpu")))
    for expr in [
        x.len().over("g", mapping_strategy="join"),
        x.first().over("g", mapping_strategy="explode"),
        x.count().over("missing"),
        x.sum().over("g"),
    ]:
        assert_false(Bool(plan_rank_ordinal(frame.lazy().select(expr))))


# requires: metal
def test_metal_ordered_unique_stable_winners_and_source_order() raises:
    from dataframe import StringColumn
    from dataframe_metal.handoff import supports, region_key
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "k",
                Column[Int32](
                    [2, 1, 2, 1, 0, 2, 0, 1, 3],
                    [True, True, True, True, False, True, False, True, True],
                ),
            ),
            Series(
                "o",
                Column[Int64](
                    [8, 3, 0, 3, -8, 7, 9, 3, 1],
                    [False, True, True, True, True, False, False, True, True],
                ),
            ),
            Series("tie", Column[Int16]([2, 0, 0, 0, 0, 1, 0, 0, 0])),
            Series(
                "__unique_order",
                StringColumn(["a", "b", "c", "d", "e", "f", "g", "h", "i"]),
            ),
        ]
    )
    # The two null order values of k=2 compare on the secondary field.
    # k=1 ties on every order field and the null subset is a single group.
    for keep in [String("first"), String("last")]:
        var picks: List[Int] = [1, 5, 6, 8]
        if keep == "last":
            picks = [2, 4, 7, 8]
        var expected = frame.take(picks)
        for stable in [False, True]:
            var q = frame.lazy().unique(
                ["k"], keep=keep, order_by=["o", "tie"], maintain_order=stable
            )
            assert_true(supports(q))
            assert_true(Bool(plan_rank_ordinal(q)))
            var cpu = q.collect(engine="cpu")
            var routed = q.profile(accelerator=runtime)
            if stable:
                assert_true(cpu.equals(expected))
                assert_true(routed[0].equals(expected))
            else:
                assert_true(routed[0].sort("k").equals(cpu.sort("k")))
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_equal(report.item(last, "result_device").string(), "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
            assert_equal(report.item(last, "download_bytes").int64(), Int64(36))
    # Same physical sort columns, different equality boundaries.
    var grouped = frame.lazy().unique(
        ["k", "o"], keep="first", order_by="tie", maintain_order=True
    )
    var ordered = frame.lazy().unique(
        ["k"], keep="first", order_by=["o", "tie"], maintain_order=True
    )
    assert_true(region_key(grouped) != region_key(ordered))
    assert_true(
        grouped.collect(accelerator=runtime).equals(
            grouped.collect(engine="cpu")
        )
    )


def test_metal_ordered_unique_rejects_changed_order_and_unsupported_fields() raises:
    from dataframe import StringColumn

    var frame = DataFrame(
        [
            Series("k", Column[Int32]([2, 1, 2])),
            Series("s", StringColumn(["b", "z", "a"])),
        ]
    )
    var scan = frame.lazy()
    assert_false(
        Bool(plan_rank_ordinal(scan.unique(["k"], keep="first", order_by="s")))
    )
    assert_false(
        Bool(plan_rank_ordinal(scan.unique(["s"], keep="last", order_by="k")))
    )
    var changed = scan.unique(
        ["k"], keep="last", order_by="k", maintain_order=True
    )
    assert_true(Bool(plan_rank_ordinal(changed)))
    changed._plan._nodes[4].set_sort_limit(1)
    assert_false(Bool(plan_rank_ordinal(changed)))
    var partial = scan.sort("k", nulls_last=True, maintain_order=True).unique(
        ["k"], keep="first"
    )
    assert_false(Bool(plan_rank_ordinal(partial)))
