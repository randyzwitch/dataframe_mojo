"""Metal selection between two bounded UTF-8 literals."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false, assert_raises
from std.memory import ArcPointer
from dataframe import (
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    Series,
    StringColumn,
    col,
    lit,
    when,
)
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.text_branches import plan_text_branch, execute_text_branch
from tests.support.metal_outcomes import require_metal


# requires: metal
def test_metal_text_branches_packed_slices_empty_arms_and_alias() raises:
    _ = require_metal()
    var raw = Series(
        "p",
        BoolColumn(
            [
                False,
                True,
                False,
                True,
                True,
                False,
                False,
                True,
                True,
                False,
                True,
            ],
            [
                True,
                True,
                True,
                False,
                True,
                True,
                False,
                True,
                True,
                False,
                True,
            ],
        ),
    )
    var frame = DataFrame(
        [Series._from_chunks([raw.slice(1, 4), raw.slice(5, 6)])]
    )
    var p = col("p")
    for expr in [
        when(p).then("é🙂").otherwise("β"),
        when(p).then("").otherwise("no"),
        when(p).then("yes").otherwise(""),
        when(p).then("").otherwise(""),
        when(p).then("ab").otherwise("cd"),
        when(p).then(lit(String("A\x00B"))).otherwise(lit(String("🌙"))),
    ]:
        var query = frame.lazy().select(expr.alias("chosen"))
        var offered = plan_text_branch(query)
        assert_true(Bool(offered))
        var actual = execute_text_branch(query, offered.value())[0].copy()
        assert_true(actual.equals(query.collect(engine="cpu")))
        assert_true(actual.column("chosen").dtype() == DataType.STRING)
        assert_equal(actual.column("chosen").null_count(), 0)
        var empty = frame.clear().lazy().select(expr.alias("chosen"))
        var plan = plan_text_branch(empty)
        assert_true(Bool(plan))
        assert_true(
            execute_text_branch(empty, plan.value())[0].equals(
                empty.collect(engine="cpu")
            )
        )
    var direct = frame.lazy().select(when(p).then("yes").otherwise("no"))
    var branch = plan_text_branch(direct)
    assert_true(Bool(branch))
    var result = execute_text_branch(direct, branch.value())[0].copy()
    assert_true(result.equals(direct.collect(engine="cpu")))
    assert_equal(result.item(0, "literal").string(), String("yes"))
    assert_equal(result.item(1, "literal").string(), String("no"))
    assert_equal(result.item(2, "literal").string(), String("no"))


# requires: metal
def test_metal_text_branches_integer_comparisons_and_public_route() raises:
    var runtime = require_metal()
    var xs = Series(
        "x",
        Column[Int32](
            [7, Int32.min, -1, 0, 1, 0, Int32.max, 42],
            [True, True, True, True, True, False, True, True],
        ),
    ).slice(1, 6)
    var frame = DataFrame([xs^])
    var x = col("x")
    for predicate in [
        x > 0,
        x >= 0,
        x < 0,
        x <= 0,
        x == lit(Int32(0)),
        x != lit(Int64(-1)),
    ]:
        var expr = when(predicate).then("✓").otherwise("else").alias("x")
        var query = frame.lazy().select(expr)
        var offered = plan_text_branch(query)
        assert_true(Bool(offered))
        var expected = query.collect(engine="cpu")
        var actual = execute_text_branch(query, offered.value())[0].copy()
        assert_true(actual.equals(expected))
        assert_equal(actual.item(4, "x").string(), String("else"))
        var routed = query.profile(accelerator=runtime)
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 3)


# requires: metal
def test_metal_text_branches_block_boundaries_and_device_budget() raises:
    var runtime = require_metal()
    var values = List[Int64]()
    for i in range(1003):
        values.append(Int64.max if i % 3 == 0 else Int64.min)
    var frame = DataFrame([Series("x", Column[Int64](values^))])
    var expr = when(col("x") >= lit(Int64.max)).then("世界").otherwise("")
    var query = frame.lazy().select(expr.alias("label"))
    var offered = plan_text_branch(query)
    assert_true(Bool(offered))
    var expected = query.collect(engine="cpu")
    var actual = execute_text_branch(query, offered.value())[0].copy()
    assert_true(actual.equals(expected))
    var stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 8192
    var bounded = execute_text_branch(query, offered.value())[0].copy()
    assert_true(bounded.equals(expected))
    assert_true(stats[].completed_launches.load() > 3)
    assert_true(stats[].peak_reserved_bytes.load() <= 8192)
    stats = ArcPointer(DeviceObservation())
    query._plan._device_observation = stats
    query._plan._device_memory_limit = 16
    with assert_raises(contains="budget"):
        _ = execute_text_branch(query, offered.value())
    assert_equal(stats[].completed_launches.load(), Int64(0))

    var flags = DataFrame([Series("p", BoolColumn([True, False, False]))])
    var public = flags.lazy().select(
        when(col("p")).then("🥝").otherwise("").alias("fruit")
    )
    var profile = public.profile(accelerator=runtime)
    assert_true(profile[0].equals(public.collect(engine="cpu")))
    ref report = profile[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() >= 3)


def test_metal_text_branches_declines_unsupported_predicates_and_arms() raises:
    var frame = DataFrame(
        [
            Series("p", BoolColumn([True, False])),
            Series("s", StringColumn(["a", "b"])),
            Series("x", Column[Int32]([0, 1])),
        ]
    )
    var p = col("p")
    var x = col("x")
    var wide = String()
    for _ in range(129):
        wide += "é"
    for expr in [
        when(p).then(col("s")).otherwise("b"),
        when(p).then("a").otherwise(col("s")),
        when(p).then("a").when(p).then("b").otherwise("c"),
        when(p).then("a").end(),
        when(x).then("a").otherwise("b"),
        when(x > lit(Float64(0.25))).then("a").otherwise("b"),
        when(x >= lit(UInt32(1))).then("a").otherwise("b"),
        when(x < 2147483648).then("a").otherwise("b"),
        when(p).then(wide).otherwise("b"),
        when(p).then("a").otherwise(wide),
    ]:
        assert_false(Bool(plan_text_branch(frame.lazy().select(expr))))
