"""The memory limit: settings, the count of memory held, and the clean
`out of memory` error raised in place of being killed by the system."""
# contract-group: execution.lifecycle
from std.os import makedirs
from std.sys import CompilationTarget
from std.testing import assert_equal, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    Series,
    col,
    lit,
    memory_limit,
    memory_usage,
    set_memory_limit,
)
from dataframe.kernels.dummies import indicator_bytes
from dataframe.storage.allocation import release_retained
from dataframe.storage.memory_limit import (
    UNLIMITED,
    available_memory,
    cgroup_memory_limit,
    parse_memory_limit,
    memory_observation,
)


def _frame(rows: Int, offset: Int = 0) raises -> DataFrame:
    var keys = List[Int64](capacity=rows)
    var values = List[Int64](capacity=rows)
    for i in range(rows):
        keys.append(Int64(i + offset))
        values.append(Int64(i % 7))
    return DataFrame(
        [
            Series("k", Column[Int64](keys^)),
            Series("v", Column[Int64](values^)),
        ]
    )


def _is_out_of_memory(message: String) -> Bool:
    return message.startswith("out of memory")


def test_memory_limit_parses_sizes_shares_and_none() raises:
    assert_equal(parse_memory_limit("1000"), 1000)
    assert_equal(parse_memory_limit("4GB"), 4_000_000_000)
    assert_equal(parse_memory_limit(" 512 MiB "), 512 * 1024 * 1024)
    assert_equal(parse_memory_limit("1.5gib"), 3 * 512 * 1024 * 1024)
    assert_equal(parse_memory_limit("2kb"), 2000)
    assert_equal(parse_memory_limit("none"), 0)
    assert_equal(parse_memory_limit("-1"), 0)
    var half = parse_memory_limit("50%")
    assert_true(half > 0 and half <= available_memory())
    for bad in ["GB", "4 parsecs", "150%"]:
        var raised = False
        try:
            _ = parse_memory_limit(bad)
        except e:
            raised = String(e).startswith("invalid memory limit")
        assert_true(raised, bad)


def test_memory_limit_setting_round_trips() raises:
    var default = memory_limit()
    assert_true(default > 0)
    if available_memory() > 0 and default != Int(UNLIMITED):
        # The default leaves a fifth of available memory as headroom.
        assert_true(default <= available_memory())
        assert_true(default >= available_memory() // 100 * 79)
    set_memory_limit(1 << 30)
    assert_equal(memory_limit(), 1 << 30)
    set_memory_limit("2GiB")
    assert_equal(memory_limit(), 2 << 30)
    set_memory_limit("none")
    assert_equal(memory_limit(), Int(UNLIMITED))
    set_memory_limit(0)
    assert_equal(memory_limit(), Int(UNLIMITED))
    set_memory_limit(default)


def _write(path: String, text: String) raises:
    with open(path, "w") as file:
        file.write(text)


def test_cgroup_limit_takes_the_smallest_limit_up_the_tree() raises:
    comptime if not CompilationTarget.is_linux():
        assert_equal(cgroup_memory_limit(), 0)
        return
    var base = String("build/memory-limit-cgroup-test")
    # cgroup v2: the scope has no limit of its own, its parent does.
    makedirs(base + "/v2/user.slice/app.scope", exist_ok=True)
    _write(base + "/proc_v2", "0::/user.slice/app.scope\n")
    _write(base + "/v2/user.slice/app.scope/memory.max", "max\n")
    _write(base + "/v2/user.slice/memory.max", "3221225472\n")
    assert_equal(
        cgroup_memory_limit(base + "/proc_v2", base + "/v2"), 3221225472
    )
    # A lower limit on the group itself wins.
    _write(base + "/v2/user.slice/app.scope/memory.max", "1073741824\n")
    assert_equal(
        cgroup_memory_limit(base + "/proc_v2", base + "/v2"), 1073741824
    )
    # cgroup v1: the memory controller's line names the group.
    makedirs(base + "/v1/memory/docker/abc", exist_ok=True)
    _write(
        base + "/proc_v1",
        "12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n",
    )
    _write(base + "/v1/memory/docker/abc/memory.limit_in_bytes", "536870912\n")
    assert_equal(
        cgroup_memory_limit(base + "/proc_v1", base + "/v1"), 536870912
    )
    # No group file, or no limit anywhere: none.
    _write(base + "/v2/user.slice/memory.max", "max\n")
    _write(base + "/v2/user.slice/app.scope/memory.max", "max\n")
    assert_equal(cgroup_memory_limit(base + "/proc_v2", base + "/v2"), 0)
    assert_equal(cgroup_memory_limit(base + "/missing", base + "/v2"), 0)


def test_memory_usage_counts_column_buffers_while_they_live() raises:
    release_retained()
    var before = memory_usage()
    var frame = _frame(1_000_000)
    var held = memory_usage() - before
    # Two Int64 columns of a million rows.
    assert_true(held >= 16_000_000, String(held))
    _ = frame^
    release_retained()
    assert_true(memory_usage() - before < 1_000_000)


def _group_by_raises(frame: DataFrame, lazy: Bool) raises -> String:
    try:
        if lazy:
            _ = (
                frame.lazy()
                .group_by("k")
                .agg(col("v").sum().alias("s"))
                .collect()
            )
        else:
            _ = frame.group_by("k").agg(col("v").sum().alias("s"))
    except e:
        return String(e)
    return String()


def test_group_by_over_the_limit_raises_and_the_process_goes_on() raises:
    var frame = _frame(300_000)
    var default = memory_limit()
    for lazy in [False, True]:
        # Freed blocks kept for reuse would be freed before an error is
        # raised; free them now so the limit below is what the query has.
        release_retained()
        var before = memory_usage()
        # Room for a fraction of the 300,000 groups' output.
        set_memory_limit(before + 1_000_000)
        var message = _group_by_raises(frame, lazy)
        set_memory_limit(default)
        assert_true(_is_out_of_memory(message), message)
        assert_true("set_memory_limit" in message, message)
        # What the failed query held was freed.
        release_retained()
        assert_true(memory_usage() - before < 1_000_000)
        # The same query runs once the limit allows it.
        assert_equal(_group_by_raises(frame, lazy), String())


def test_join_over_the_limit_raises_eagerly_and_lazily() raises:
    var left = _frame(200_000)
    var right = _frame(200_000, 100_000)
    var default = memory_limit()
    for lazy in [False, True]:
        # Freed blocks kept for reuse would be freed before an error is
        # raised; free them now so the limit below is what the query has.
        release_retained()
        var before = memory_usage()
        set_memory_limit(before + 500_000)
        var message = String()
        try:
            if lazy:
                _ = left.lazy().join(right.lazy(), on="k").collect()
            else:
                _ = left.join(right, on="k")
        except e:
            message = String(e)
        set_memory_limit(default)
        assert_true(_is_out_of_memory(message), message)
        var joined = left.join(right, on="k")
        assert_equal(joined.height(), 100_000)


def test_tables_above_the_limit_fail_the_next_query() raises:
    var frame = _frame(200_000)
    var default = memory_limit()
    set_memory_limit(memory_usage() // 2)
    var message = String()
    try:
        _ = frame.sort("v")
    except e:
        message = String(e)
    set_memory_limit(default)
    assert_true(_is_out_of_memory(message), message)
    assert_equal(frame.sort("v").height(), 200_000)


def test_a_wide_projection_holds_memory_by_the_column() raises:
    # 2,000 expressions over 2,000 columns (#1879). Each compiled
    # expression once kept its own copy of the list of input columns, the
    # width squared in all: over 2 GB here, and out of memory for a
    # crosstab with 5,700 output columns. One list for the step leaves
    # what grows with the width alone, well under the room given here.
    var width = 2000
    var columns = List[Series](capacity=width)
    var exprs = List[Expr](capacity=width)
    for c in range(width):
        var name = "c" + String(c)
        columns.append(Series(name, Column[Int64]([Int64(c), Int64(-c)])))
        exprs.append((col(name) + lit(1)).alias(name))
    var frame = DataFrame(columns^)
    var default = memory_limit()
    for lazy in [False, True]:
        release_retained()
        set_memory_limit(memory_observation().effective_used() + 600_000_000)
        var message = String()
        var last = Int64(0)
        try:
            var made = (
                frame.lazy()
                .with_columns(exprs)
                .collect() if lazy else frame.with_columns(exprs)
            )
            last = made.item(0, "c1999").int64()
        except e:
            message = String(e)
        set_memory_limit(default)
        assert_equal(message, String())
        assert_equal(last, 2000)


def _dummies_raise(frame: DataFrame, columns: List[String]) raises -> String:
    try:
        _ = frame.to_dummies(columns)
    except e:
        return String(e)
    return String()


def test_one_hot_output_is_sized_before_it_is_allocated() raises:
    # 100,000 rows of 2,000 distinct values: 200 MB of indicator columns
    # (#1815). `few` has 3 values: 300 KB.
    var rows = 100_000
    var many = List[Int64](capacity=rows)
    var few = List[Int64](capacity=rows)
    for i in range(rows):
        many.append(Int64(i % 2000))
        few.append(Int64(i % 3))
    var frame = DataFrame(
        [
            Series("few", Column[Int64](few^)),
            Series("many", Column[Int64](many^)),
        ]
    )
    var default = memory_limit()
    release_retained()
    var before = memory_usage()
    # Room for the encoding's own work, a quarter of the output's size.
    set_memory_limit(memory_observation().effective_used() + 50_000_000)
    var message = _dummies_raise(frame, ["few", "many"])
    # The size is the whole output's, whatever was encoded before it, and
    # nothing of the refused output stays counted.
    release_retained()
    var held = memory_usage() - before
    # The column that fits is encoded under the same limit.
    var fits = String()
    var ones = Int64(0)
    try:
        var encoded = frame.to_dummies(["few"])
        ones = encoded.column("few_1").cast(DataType.INT64).sum().int64()
    except e:
        fits = String(e)
    set_memory_limit(default)
    assert_true(_is_out_of_memory(message), message)
    assert_true("to_dummies of column many" in message, message)
    assert_true("100000 rows and 2000 distinct values" in message, message)
    assert_true("190.7 MiB" in message, message)
    assert_true("set_memory_limit" in message, message)
    assert_true(held < 1_000_000, String(held))
    assert_equal(fits, String())
    assert_equal(ones, 33_333)


def test_one_hot_output_is_counted_once() raises:
    # 10 indicator columns of 100,000 rows: 1 MB, counted as the columns
    # that hold it and not also as the size reserved to build them.
    var rows = 100_000
    var values = List[Int64](capacity=rows)
    for i in range(rows):
        values.append(Int64(i % 10))
    var frame = DataFrame([Series("v", Column[Int64](values^))])
    release_retained()
    var before = memory_usage()
    var encoded = frame.to_dummies()
    release_retained()
    var held = memory_usage() - before
    # The input is still held, so the growth is the output alone.
    assert_equal(frame.height(), rows)
    assert_equal(encoded.width(), 10)
    assert_true(held >= 1_000_000, String(held))
    assert_true(held < 2_000_000, String(held))


def test_one_hot_size_is_checked_arithmetic() raises:
    assert_equal(indicator_bytes(0, 0), 0)
    assert_equal(indicator_bytes(0, 7), 0)
    assert_equal(indicator_bytes(7, 0), 0)
    assert_equal(indicator_bytes(1_000_000, 10_000), 10_000_000_000)
    assert_equal(indicator_bytes(Int.max, 1), Int.max)
    for values in [2, 3, Int.max]:
        var message = String()
        try:
            _ = indicator_bytes(Int.max // 2 + 1, values)
        except e:
            message = String(e)
        assert_true(_is_out_of_memory(message), message)
    # No rows: no values, and nothing to reserve.
    var empty = DataFrame([Series("a", Column[Int64](List[Int64]()))])
    assert_equal(_dummies_raise(empty, ["a"]), String())


def test_memory_observation_platform_and_overlap() raises:
    var observed = memory_observation()
    assert_equal(observed.limit, memory_limit())
    assert_equal(observed.owned, memory_usage())
    assert_true(observed.effective_used() >= observed.owned)
    assert_equal(
        observed.headroom(), max(0, observed.limit - observed.effective_used())
    )
    comptime if CompilationTarget.is_linux():
        assert_equal(observed.resident_kind, "linux-anonymous-rss")
        assert_true(observed.resident > 0)
        assert_equal(observed.footprint, 0)
    elif CompilationTarget.is_macos():
        assert_equal(observed.resident_kind, "macos-physical-footprint")
        assert_true(observed.footprint > 0)
        assert_equal(observed.resident, 0)
    else:
        assert_equal(observed.resident_kind, "unavailable")
        assert_equal(observed.footprint, 0)
        assert_equal(observed.resident, 0)
    assert_equal(
        observed.effective_used(),
        max(observed.owned, max(observed.resident, observed.footprint)),
    )
