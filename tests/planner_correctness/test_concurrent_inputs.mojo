"""Independent inputs run at once, each from its own copy of the plan: a
union's inputs (stacked in input order, nested unions included), a join's
two computed inputs, and a stream's build sides (filtered or aggregated)
and breaker source, which run ahead of it as scheduled pipelines. Results match the inputs computed one by one, and an error in
any input reaches the caller."""
# contract-group: planner.relational
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import (
    Column,
    DataFrame,
    DataType,
    Expr,
    LazyFrame,
    Series,
    as_struct,
    col,
    lit,
)
from dataframe.frame import concat
from dataframe.row_expressions import int_range, len as row_count
from tests.support.coverage_compare import assert_frame
from tests.support.group_strategy_reference import (
    ScopedEnvironment,
    StrategyTrace,
)

comptime ROWS = 200_000


def source() raises -> DataFrame:
    var keys = List[Int64]()
    var values = List[Int64]()
    var valid = List[Bool]()
    var text = List[String]()
    for row in range(ROWS):
        keys.append(Int64((row * 7919) % 997))
        values.append(Int64(row % 1_000) - 500)
        valid.append(row % 23 != 5)
        text.append("r" + String(row % 50))
    return DataFrame(
        [
            Series("k", Column[Int64](keys^)),
            Series("v", Column[Int64](values^, valid)),
            Series("s", Column[String](text^)),
        ]
    )


def part(frame: DataFrame, shift: Int) raises -> LazyFrame:
    """One grouped input, distinct per `shift`."""
    return (
        frame.lazy()
        .filter((col("k") % lit(Int64(3))) == lit(Int64(shift)))
        .group_by("k")
        .agg([col("v").sum().alias("total"), col("v").count().alias("n")])
        .sort("k")
    )


def test_union_inputs_stack_in_order() raises:
    var frame = source()
    var inputs = List[LazyFrame]()
    for shift in range(3):
        inputs.append(part(frame, shift))
    var united = inputs[0].concat(inputs[1]).concat(inputs[2])
    var nested = inputs[0].concat(inputs[1].concat(inputs[2]))
    var expected = concat(
        [inputs[0].collect(), inputs[1].collect(), inputs[2].collect()]
    )
    assert_frame(united.collect(), expected)
    assert_frame(nested.collect(), expected)
    assert_equal(united.collect().height(), 997)


def test_an_error_in_either_input_reaches_the_caller() raises:
    var frame = source()
    var good = part(frame, 0)
    # Strings that are not integers fail a strict cast when it runs.
    var bad = frame.lazy().select_exprs(
        [col("s").cast(DataType.INT64).alias("k"), col("v").alias("total")]
    )
    with assert_raises():
        _ = good.select_exprs([col("k"), col("total")]).concat(bad).collect()
    with assert_raises():
        _ = bad.concat(good.select_exprs([col("k"), col("total")])).collect()


def totals(frame: DataFrame, shift: Int, name: String) raises -> LazyFrame:
    """Per-key totals of one third of the rows, under its own name."""
    return (
        frame.lazy()
        .filter((col("k") % lit(Int64(2))) == lit(Int64(shift % 2)))
        .group_by("k")
        .agg([col("v").sum().alias(name)])
    )


def test_join_inputs_run_at_once_and_join_as_computed() raises:
    """A join of two aggregates (both inputs computed, so both run at
    once) and a stream of left joins over three aggregates (each build
    and the source end in an aggregate, so all three
    run ahead of the stream) give what joining the separately collected
    inputs gives."""
    var frame = source()
    var a = totals(frame, 0, "a")
    var b = totals(frame, 1, "b")
    var c = frame.lazy().group_by("k").agg([col("v").count().alias("c")])
    var inner = a.join(b, ["k"]).sort("k").collect()
    var eager_inner = a.collect().join(b.collect(), on=["k"]).sort(["k"])
    assert_frame(inner, eager_inner)
    var chained = (
        c.join(a, ["k"], how="left")
        .join(b, ["k"], how="left")
        .group_by("c")
        .agg([col("a").sum().alias("a"), col("b").sum().alias("b")])
        .sort("c")
        .collect()
    )
    var eager_chained = (
        c.collect()
        .join(a.collect(), on=["k"], how="left")
        .join(b.collect(), on=["k"], how="left")
        .group_by(["c"])
        .agg([col("a").sum().alias("a"), col("b").sum().alias("b")])
        .sort(["c"])
    )
    assert_frame(chained, eager_chained)


def test_uncoalesced_right_join_inputs_run_ahead_and_match() raises:
    """A stream over a right join that keeps both key columns
    (coalesce=False), one aggregate building and another probing: the
    stream runs this join as a step, so both inputs run ahead of it, as
    for its inner and left joins. The grouped sums are what joining the
    separately collected inputs gives."""
    var frame = source()
    var a = totals(frame, 0, "a")
    var b = frame.lazy().group_by("k").agg([col("v").count().alias("c")])
    var streamed = (
        a.join(
            b,
            left_on=["k"],
            right_on=["k"],
            how="right",
            suffix="_b",
            coalesce=False,
        )
        .group_by("c")
        .agg([col("a").sum().alias("a"), col("k_b").count().alias("n")])
        .sort("c")
        .collect()
    )
    var eager = (
        a.collect()
        .join(
            b.collect(),
            left_on=["k"],
            right_on=["k"],
            how="right",
            suffix="_b",
            coalesce=False,
        )
        .group_by(["c"])
        .agg([col("a").sum().alias("a"), col("k_b").count().alias("n")])
        .sort(["c"])
    )
    assert_frame(streamed, eager)


def test_prefetched_builds_hash_their_keys_and_match() raises:
    """Two aggregates built on, by two keys and by one, under a third
    that probes (all three computed ahead of the stream): each build's
    job also hashes its keys, and the stream probes with those indexes.
    The sums are what joining the separately collected inputs gives."""
    var frame = source()
    var pairs = (
        frame.lazy()
        .filter(col("v") > lit(Int64(0)))
        .group_by(["k", "s"])
        .agg([col("v").sum().alias("p")])
    )
    var singles = totals(frame, 1, "b")
    var probe = (
        frame.lazy().group_by(["k", "s"]).agg([col("v").count().alias("c")])
    )
    var streamed = (
        probe.join(pairs, ["k", "s"], how="left")
        .join(singles, ["k"], how="left")
        .group_by("c")
        .agg([col("p").sum().alias("p"), col("b").sum().alias("b")])
        .sort("c")
        .collect()
    )
    var eager = (
        probe.collect()
        .join(pairs.collect(), on=["k", "s"], how="left")
        .join(singles.collect(), on=["k"], how="left")
        .group_by(["c"])
        .agg([col("p").sum().alias("p"), col("b").sum().alias("b")])
        .sort(["c"])
    )
    assert_frame(streamed, eager)


def test_an_error_in_a_prefetched_input_reaches_the_caller() raises:
    var frame = source()
    var good = totals(frame, 0, "a")
    var bad = (
        frame.lazy()
        .with_columns([col("s").cast(DataType.INT64).alias("x")])
        .group_by("k")
        .agg([col("x").sum().alias("x")])
    )
    var counts = frame.lazy().group_by("k").agg([col("v").count().alias("c")])
    with assert_raises():
        _ = counts.join(good, ["k"], how="left").join(bad, ["k"]).collect()


def test_whole_input_selections_cross_joined_run_ahead_and_match() raises:
    """One-row statistics of filtered bands, cross joined side by side:
    each band's selection reads its whole input, so
    each is a breaker computed ahead of the stream, and the row is what
    the separately collected bands give."""
    var frame = source()
    var row = Optional[LazyFrame]()
    var eager = Optional[DataFrame]()
    for band in range(4):
        var tag = "b" + String(band)
        var part = (
            frame.lazy()
            .filter((col("k") % lit(Int64(4))) == lit(Int64(band)))
            .select_exprs(
                [
                    col("v").mean().alias(tag + "_mean"),
                    col("v").count().alias(tag + "_n"),
                    col("v").n_unique().alias(tag + "_distinct"),
                ]
            )
        )
        var alone = part.collect()
        eager = Optional(
            eager.value().join(alone, how="cross") if eager else alone^
        )
        row = Optional(row.value().join(part, how="cross") if row else part^)
    var plan = row.take()
    var top = len(plan._plan._nodes) - 1
    assert_true(plan._ends_in_breaker(plan._plan._nodes[top].right))
    assert_frame(plan.collect(), eager.take())


def test_filtered_build_sides_run_ahead_as_scheduled_pipelines() raises:
    """Two filtered build sides, neither a breaker, are scheduled as
    sibling join-build pipelines before the stream probes them; the
    stream takes both results and their indexes, and the sums are what
    joining the separately collected inputs gives. Unoptimized, so the
    join order pass runs no input ahead itself."""
    var frame = source()
    var evens = (
        frame.lazy()
        .filter((col("k") % lit(Int64(2))) == lit(Int64(0)))
        .select(["k"])
        .unique()
        .with_columns([lit(Int64(1)).alias("even")])
    )
    var small = (
        frame.lazy()
        .filter(col("k") < lit(Int64(400)))
        .select(["k"])
        .unique()
        .with_columns([lit(Int64(2)).alias("small")])
        .filter(col("small") > lit(Int64(0)))
    )
    var dims_a = evens.collect()
    var dims_b = small.collect()
    var a = dims_a.lazy().filter(col("k") > lit(Int64(10)))
    var b = dims_b.lazy().filter(col("k") > lit(Int64(20)))
    var probe = frame.lazy().filter(col("v") > lit(Int64(-400)))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var streamed = (
        probe.join(a, ["k"])
        .join(b, ["k"])
        .group_by("s")
        .agg([col("v").sum().alias("v"), col("small").sum().alias("n")])
        .sort("s")
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "stream.scheduled_inputs" in paths, "the builds were not scheduled"
    )
    var eager = (
        probe.collect()
        .join(a.collect(), on=["k"])
        .join(b.collect(), on=["k"])
        .group_by(["s"])
        .agg([col("v").sum().alias("v"), col("small").sum().alias("n")])
        .sort(["s"])
    )
    assert_frame(streamed, eager)


def test_in_memory_build_sides_run_ahead_as_scheduled_pipelines() raises:
    """Build sides that are tables already in memory are scheduled too:
    each finishes into its hash index as a sibling join-build pipeline,
    since every join's build side was chosen before scheduling. The sums
    are what joining the tables eagerly gives."""
    var frame = source()
    var dims_a = (
        frame.lazy()
        .filter((col("k") % lit(Int64(2))) == lit(Int64(0)))
        .select(["k"])
        .unique()
        .with_columns([lit(Int64(1)).alias("even")])
        .collect()
    )
    var dims_b = (
        frame.lazy()
        .filter(col("k") < lit(Int64(400)))
        .select(["k"])
        .unique()
        .with_columns([lit(Int64(2)).alias("small")])
        .collect()
    )
    var probe = frame.lazy().filter(col("v") > lit(Int64(-400)))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var streamed = (
        probe.join(dims_a.lazy(), ["k"])
        .join(dims_b.lazy(), ["k"])
        .group_by("s")
        .agg([col("v").sum().alias("v"), col("small").sum().alias("n")])
        .sort("s")
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "stream.scheduled_inputs" in paths, "the builds were not scheduled"
    )
    var eager = (
        probe.collect()
        .join(dims_a, on=["k"])
        .join(dims_b, on=["k"])
        .group_by(["s"])
        .agg([col("v").sum().alias("v"), col("small").sum().alias("n")])
        .sort(["s"])
    )
    assert_frame(streamed, eager)


def test_operator_build_sides_schedule_their_own_inputs() raises:
    """A build side that is an operator over whole inputs (here a sort of
    a grouped stream) is a pipeline of the probe's schedule, and so is
    the stream it reads: no schedule runs inside another's task. The sums
    are what joining the inputs eagerly gives."""
    var frame = source()
    var first = part(frame, 0)
    var second = part(frame, 1)
    var probe = frame.lazy().filter(col("v") > lit(Int64(-400)))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var streamed = (
        probe.join(first, ["k"], how="left")
        .join(second, ["k"], how="left")
        .group_by("s")
        .agg(
            [
                col("total").sum().alias("t0"),
                col("total_right").sum().alias("t1"),
            ]
        )
        .sort("s")
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "stream.operator_inputs" in paths,
        "the operator's inputs were not scheduled",
    )
    var eager = (
        probe.collect()
        .join(first.collect(), on=["k"], how="left")
        .join(second.collect(), on=["k"], how="left")
        .group_by(["s"])
        .agg(
            [
                col("total").sum().alias("t0"),
                col("total_right").sum().alias("t1"),
            ]
        )
        .sort(["s"])
    )
    assert_frame(streamed, eager)


def test_aggregate_build_sides_finish_with_the_steps_above_them() raises:
    """A build side that filters and projects an aggregate's groups is an
    aggregate input of the schedule whose finish runs those steps: the
    stream reading it takes that result as its own, and no schedule runs
    inside another's task. The sums are what joining the inputs eagerly
    gives."""
    var frame = source()
    var groups = (
        frame.lazy()
        .group_by("k")
        .agg([col("v").sum().alias("total"), col("v").count().alias("n")])
        .filter(col("total") > lit(Int64(0)))
        .select(["k", "total"])
    )
    var probe = frame.lazy().filter(col("v") > lit(Int64(-400)))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var streamed = (
        probe.join(groups, ["k"])
        .group_by("s")
        .agg([col("v").sum().alias("v"), col("total").sum().alias("t")])
        .sort("s")
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "pipeline.aggregate_finish_filter" in paths,
        "the aggregate's finish did not filter its groups",
    )
    assert_true(
        "schedule.nested" not in paths, "a schedule ran inside another's task"
    )
    var eager = (
        probe.collect()
        .join(groups.collect(), on=["k"])
        .group_by(["s"])
        .agg([col("v").sum().alias("v"), col("total").sum().alias("t")])
        .sort(["s"])
    )
    assert_frame(streamed, eager)


def test_a_declined_aggregate_input_streams_the_rows_below_it() raises:
    """A build side whose aggregate the stream declines once its inputs
    are known (a distinct count of struct values with a geometry field,
    which has no key bytes, so the aggregate table holds no state for it)
    still runs in the schedule: its pipeline makes
    the joined rows, and the aggregate runs over them as an operator, with
    no schedule inside another's task. The result is what the eager steps
    give."""
    var frame = source()
    var weights = List[Int64]()
    var keys = List[Int64]()
    var shapes = List[List[UInt8]]()
    for k in range(997):
        keys.append(Int64(k))
        weights.append(Int64(k % 13))
        shapes.append([UInt8(k % 7), UInt8(k % 3)])
    var dim = DataFrame(
        [
            Series("k", Column[Int64](keys^)),
            Series("w", Column[Int64](weights^)),
            Series.binary("g", shapes).with_dtype(DataType.geometry()),
        ]
    ).lazy()
    var probe = frame.lazy().filter(col("v") > lit(Int64(-400)))
    var grouped = (
        probe.join(
            dim,
            left_on=["k"],
            right_on=["k"],
            how="right",
            suffix="_d",
            coalesce=False,
        )
        .group_by("s", maintain_order=True)
        .agg(
            [
                col("v").median().alias("m"),
                col("w").sum().alias("t"),
                as_struct([col("w"), col("g")]).n_unique().alias("f"),
            ]
        )
    )
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var streamed = (
        frame.lazy()
        .select(["s", "k"])
        .join(grouped, ["s"])
        .group_by("s")
        .agg([col("m").max().alias("m"), col("t").max().alias("t")])
        .sort("s")
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "stream.declined_rows_below" in paths,
        "the declined aggregate's input rows were not streamed",
    )
    assert_true(
        "schedule.nested" not in paths, "a schedule ran inside another's task"
    )
    var eager_grouped = (
        frame.filter(col("v") > lit(Int64(-400)))
        .join(
            dim.collect(),
            left_on=["k"],
            right_on=["k"],
            how="right",
            suffix="_d",
            coalesce=False,
        )
        .group_by(["s"], maintain_order=True)
        .agg(
            [
                col("v").median().alias("m"),
                col("w").sum().alias("t"),
                as_struct([col("w"), col("g")]).n_unique().alias("f"),
            ]
        )
    )
    var eager = (
        frame.select(["s", "k"])
        .join(eager_grouped, on=["s"])
        .group_by(["s"])
        .agg([col("m").max().alias("m"), col("t").max().alias("t")])
        .sort(["s"])
    )
    assert_frame(streamed, eager)


def test_ungrouped_distinct_counts_finish_as_rounds_of_the_schedule() raises:
    """An ungrouped stream's distinct counts finish as rounds of tasks of
    the query's schedule, every count's tables merged in its own rounds:
    no task starts parallel work of its own. The counts are what the
    eager reductions give."""
    var frame = source()
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var streamed = (
        frame.lazy()
        .filter(col("v") > lit(Int64(-400)))
        .select_exprs(
            [
                col("k").n_unique().alias("keys"),
                col("s").n_unique().alias("texts"),
                col("v").sum().alias("total"),
            ]
        )
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.filter(col("v") > lit(Int64(-400))).select_exprs(
        [
            col("k").n_unique().alias("keys"),
            col("s").n_unique().alias("texts"),
            col("v").sum().alias("total"),
        ]
    )
    assert_frame(streamed, eager)


def test_a_profiled_query_runs_its_events_in_the_one_schedule() raises:
    """With an execution report, the query's schedule runs one event at a
    time, each event's tasks on every thread, rather than its probes'
    workers and finish rounds as parallel work inside one task. The rows
    are what collecting the query gives."""
    var frame = source()
    var first = part(frame, 0)
    var probe = frame.lazy().filter(col("v") > lit(Int64(-400)))
    var query = (
        probe.join(first, ["k"])
        .group_by("s")
        .agg([col("v").sum().alias("v"), col("total").sum().alias("t")])
        .sort("s")
    )
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var profiled = query.profile()
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "schedule.nested" not in paths, "a schedule ran inside another's task"
    )
    assert_true(profiled[1].height() > 0, "the report recorded no node")
    assert_frame(profiled[0], query.collect())


def windows() -> List[Expr]:
    """Windows that all partition by `k`, alone or with `s`: ranks, sums,
    running sums, shifts, a string and a boolean result, nulls in `v`."""
    return [
        col("v").rank("min").over("k").alias("rank"),
        col("v").sum().over("k").alias("total"),
        col("v").cum_sum().over(["k", "s"], order_by="v").alias("running"),
        col("v").shift(1).over("k").alias("before"),
        col("s").first().over("k").alias("first_s"),
        (col("v").mean().over("k") > lit(Float64(0.0))).alias("above"),
        (col("v") * lit(Int64(2))).alias("double"),
    ]


def test_windows_over_shared_keys_run_as_rounds_of_the_schedule() raises:
    """A projection whose windows share a partition key, computed as an
    input of the query's schedule (here the source a filter streams), runs
    as rounds of tasks of that schedule: rows are split into bins by that
    key, each bin evaluated by one task, and the results written back to
    the rows they came from. No task starts parallel work of its own, and
    every column equals the eager projection's, row for row."""
    var frame = source().head(20_000).with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var added = (
        frame.lazy()
        .with_columns(windows())
        .filter(keep)
        .collect(optimize=False)
        .sort("row")
    )
    var exprs = windows()
    exprs.insert(0, col("row"))
    var selected = (
        frame.lazy()
        .select_exprs(exprs)
        .filter(keep)
        .collect(optimize=False)
        .sort("row")
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "window.partitioned_sink" in paths,
        "the windows did not run as a partitioned sink",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager_added = frame.with_columns(windows())
    var eager_selected = frame.select_exprs(exprs)
    assert_equal(added.columns(), eager_added.columns())
    assert_equal(selected.columns(), eager_selected.columns())
    for name in eager_added.columns():
        assert_true(
            added[name].equals(eager_added[name]), "column differs: " + name
        )
    for name in eager_selected.columns():
        assert_true(
            selected[name].equals(eager_selected[name]),
            "column differs: " + name,
        )


def test_windows_without_a_shared_key_keep_the_whole_input() raises:
    """Windows with no key in common (or over all rows) run over the whole
    input, as the eager projection does."""
    var frame = source().head(20_000)
    var exprs: List[Expr] = [
        col("v").sum().over("k").alias("by_k"),
        col("v").sum().over("s").alias("by_s"),
        col("v").cum_sum().over(order_by="k").alias("all"),
    ]
    var lazy = frame.lazy().with_columns(exprs).collect(optimize=False)
    var eager = frame.with_columns(exprs)
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)


def test_a_filter_on_windows_runs_them_as_rounds_of_the_schedule() raises:
    """A filter whose predicate holds windows computes the predicate as a
    column of a projection below it, so the windows run as rounds of the
    query's schedule like any projection's, and the filter reads that
    column. The rows kept are the eager filter's, in the same order."""
    var frame = source().head(20_000).with_row_index("row")
    var predicate = (
        col("v").cast(DataType.FLOAT64)
        > lit(Float64(0.5)) * col("v").mean().over("k")
    ) | (col("v") == col("v").min().over(["k", "s"]))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = frame.lazy().filter(predicate).collect().sort("row")
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "lazy.lower_whole_input_filter" in paths,
        "the filter's windows were not computed as a column",
    )
    assert_true(
        "window.partitioned_sink" in paths,
        "the windows did not run as a partitioned sink",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    assert_frame(lazy, frame.filter(predicate))


def test_windows_without_a_shared_key_split_by_keys() raises:
    """A projection whose windows share no key runs as one projection per
    set of windows that do, each as rounds of the query's schedule, and
    the projection reads their results; windows over all rows run in one
    more projection. Every column equals the eager projection's."""
    var frame = source().head(20_000).with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var keyed: List[Expr] = [
        col("v").sum().over("k").alias("by_k"),
        col("v").max().over(["s", "k"]).alias("by_s_k"),
        (col("v").sum().over("s") - col("v").min().over("s")).alias("by_s"),
        (col("v").rank("min").over("k") + col("row")).alias("rank_row"),
    ]
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var added = (
        frame.lazy().with_columns(keyed).filter(keep).collect().sort("row")
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "lazy.split_windows" in paths, "the windows were not split by keys"
    )
    assert_true(
        "window.partitioned_sink" in paths,
        "the windows did not run as a partitioned sink",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    assert_frame(added, frame.with_columns(keyed))
    var mixed = keyed.copy()
    mixed.append(col("v").cum_sum().over(order_by="row").alias("all"))
    mixed.insert(0, col("row"))
    var selected = (
        frame.lazy().select_exprs(mixed).filter(keep).collect().sort("row")
    )
    assert_frame(selected, frame.select_exprs(mixed))


def test_row_steps_over_windows_run_in_the_pipeline() raises:
    """Row-wise steps on window functions and sequence steps, and on the
    windows' inputs, run in the query's own pipeline: below another
    operator, no task starts jobs to evaluate rows. Every column equals the
    eager projection's."""
    var frame = source().head(20_000).with_row_index("row")
    var exprs: List[Expr] = [
        (col("v").cum_sum() * lit(Int64(2)) + col("row")).alias("running"),
        (col("v").reverse() - col("v").shift(1)).alias("ends"),
        ((col("v") * lit(Int64(3))).cum_max() - col("v").max()).alias("top"),
        (col("v").cum_sum() - col("v").sum().over("k")).alias("by_k"),
        col("v").rolling_sum(5).alias("bare"),
        col("v").alias("same"),
    ]
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var nested = ScopedEnvironment("DATAFRAME_TRACE_NESTED_JOBS", "1")
    var trace = StrategyTrace()
    var totals = (
        frame.lazy()
        .with_columns(exprs)
        .group_by("k")
        .agg([col("running").max(), col("top").min(), col("by_k").sum()])
        .collect()
        .sort("k")
    )
    var paths = trace.text()
    _ = trace^
    _ = nested^
    _ = setting^
    _ = threads^
    assert_true("lazy.lower_row_steps" in paths, "the steps were not split")
    assert_true("_RowsJob" not in paths, "a task started jobs to evaluate rows")
    assert_frame(
        totals,
        frame.with_columns(exprs)
        .group_by("k")
        .agg([col("running").max(), col("top").min(), col("by_k").sum()])
        .sort("k"),
    )
    assert_frame(
        frame.lazy().with_columns(exprs).collect(), frame.with_columns(exprs)
    )
    assert_frame(
        frame.lazy().select_exprs(exprs).collect(), frame.select_exprs(exprs)
    )


def test_reductions_beside_row_values_run_as_an_aggregate() raises:
    """A projection or filter whose expressions reduce every input row
    inside a value per row computes the reductions in an aggregate of the
    input, joined to every row, so no task evaluates them as parallel
    work of its own. Rows and values equal the eager ones, in order."""
    var frame = source().head(20_000).with_row_index("row")
    var keep = col("v") > lit(Int64(-480))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var input = frame.lazy().filter(keep)
    var exprs: List[Expr] = [
        (col("v") - col("v").min()).alias("above_min"),
        (col("v").cast(DataType.FLOAT64) / col("v").mean()).alias("share"),
        (col("row") - col("v").count()).alias("n"),
    ]
    var added = input.with_columns(exprs).collect()
    var highest = input.filter(col("v") == col("v").max()).collect()
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "lazy.lower_reductions" in paths,
        "the reductions were not computed in an aggregate",
    )
    assert_true(
        "lazy.lower_whole_input_filter" in paths,
        "the filter's reduction was not computed as a column",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var kept = frame.filter(keep)
    assert_frame(added, kept.with_columns(exprs))
    assert_frame(highest, kept.filter(col("v") == col("v").max()))


def test_a_sort_runs_as_rounds_of_the_schedule() raises:
    """A sort of every row, computed as an input of the query's schedule
    (here the source a filter streams), runs as rounds of tasks of that
    schedule: runs of sorted keys, their merge boundaries, the merged
    partitions, then the rows gathered in that order. No task starts
    parallel work of its own, and the rows equal the eager sort's."""
    var frame = source().with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = (
        frame.lazy()
        .sort(
            ["s", "v"],
            descending=[False, True],
            nulls_last=[True, False],
            maintain_order=True,
        )
        .filter(keep)
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true("sort.rounds" in paths, "the sort did not run as rounds")
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.sort(
        ["s", "v"],
        descending=[False, True],
        nulls_last=[True, False],
        maintain_order=True,
    )
    assert_equal(lazy.columns(), eager.columns())
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)


def test_a_final_sort_and_eager_sorts_run_as_rounds_of_the_schedule() raises:
    """A sort at the top of a query runs as rounds of tasks of the query's
    schedule, its computed input (an aggregate) a pipeline of the same
    schedule, with no schedule inside another's task. The eager sort, its
    expression-key form, top_k and bottom_k are one-node plans that run
    the same way. Every result equals the rows ordered by `arg_sort`."""
    var frame = source().with_row_index("row")
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var grouped = (
        frame.lazy()
        .group_by("k")
        .agg([col("v").sum().alias("total"), col("row").min().alias("first")])
        .sort(["total", "k"], descending=[True, False], nulls_last=[True, True])
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    assert_true("sort.rounds" in paths, "the final sort did not run as rounds")
    assert_true(
        "schedule.nested" not in paths, "a schedule ran inside another's task"
    )
    var groups = (
        frame.lazy()
        .group_by("k")
        .agg([col("v").sum().alias("total"), col("row").min().alias("first")])
        .collect(optimize=False)
    )
    assert_frame(
        grouped,
        groups.take(
            groups.arg_sort(
                ["total", "k"],
                descending=[True, False],
                nulls_last=[True, True],
            )
        ),
    )
    var eager_trace = StrategyTrace()
    var sorted = frame.sort(
        ["s", "v"],
        descending=[True, False],
        nulls_last=[False, True],
        maintain_order=True,
    )
    var by_expression = frame.sort(
        [col("v") * lit(Int64(-1)), col("row")],
        descending=True,
        nulls_last=True,
    )
    var top = frame.top_k(25, ["v", "row"])
    var bottom = frame.bottom_k(25, ["v", "row"])
    var eager_paths = eager_trace.text()
    _ = eager_trace^
    _ = setting^
    _ = threads^
    assert_true(
        "sort.rounds" in eager_paths, "the eager sort did not run as rounds"
    )
    assert_frame(
        sorted,
        frame.take(
            frame.arg_sort(
                ["s", "v"],
                descending=[True, False],
                nulls_last=[False, True],
                maintain_order=True,
            )
        ),
    )
    var negated = frame.with_columns([(col("v") * lit(Int64(-1))).alias("neg")])
    assert_frame(
        by_expression,
        frame.take(negated.arg_sort(["neg", "row"], descending=True)),
    )
    assert_frame(
        top,
        frame.take(frame.arg_sort(["v", "row"], descending=True)).head(25),
    )
    assert_frame(bottom, frame.take(frame.arg_sort(["v", "row"])).head(25))


def test_ranks_over_every_row_run_as_rounds_of_the_schedule() raises:
    """A projection of ranks over all rows, computed as an input of the
    query's schedule, runs as rounds of tasks of that schedule: the sort,
    peer boundaries, range summaries and ranks written. No task starts
    parallel work of its own, and the ranks equal the eager ones for
    every method, both directions, with nulls."""
    var frame = source().with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var exprs: List[Expr] = [
        col("row"),
        col("v").rank("min").alias("min"),
        col("v").rank("dense", descending=True).alias("dense"),
        col("v").rank("ordinal").alias("ordinal"),
        col("k").rank("average").alias("average"),
        col("s").rank("max", descending=True).alias("max"),
        as_struct([col("s"), col("v")]).rank("min").alias("pair"),
        as_struct([col("k"), col("s")])
        .rank("dense", descending=True)
        .alias("pair_dense"),
    ]
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = (
        frame.lazy()
        .select_exprs(exprs)
        .filter(keep)
        .collect(optimize=False)
        .sort("row")
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "window.rank_rounds" in paths, "the ranks did not run as rounds"
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.select_exprs(exprs)
    assert_equal(lazy.columns(), eager.columns())
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)


def test_top_rows_of_a_frame_run_in_a_pipeline_of_the_schedule() raises:
    """A sort limited to its first rows over a frame in memory, computed
    as an input of the query's schedule, runs as a morsel pipeline of that
    schedule into its top-N sink, not on the eager frame. No task starts
    parallel work of its own, and the rows equal the eager ones."""
    var frame = source().with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = (
        frame.lazy()
        .sort(
            ["s", "v"],
            descending=[False, True],
            nulls_last=[True, False],
            maintain_order=True,
        )
        .head(1000)
        .filter(keep)
        .collect()
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "dataframe-strategy: morsel_pipeline" in paths,
        "the top rows did not run in a pipeline",
    )
    assert_true(
        "dataframe-strategy: eager_frame" not in paths,
        "the top rows ran on the eager frame",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.sort(
        ["s", "v"],
        descending=[False, True],
        nulls_last=[True, False],
        maintain_order=True,
    ).head(1000)
    assert_equal(lazy.columns(), eager.columns())
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)


def test_collected_pieces_merge_as_a_round_of_the_schedule() raises:
    """Rows a pipeline collects in pieces (a decimal column read through a
    filter's selection) are made one chunk by a round of tasks of the
    query's schedule, by ranges of rows: no task starts parallel work of
    its own, and the rows equal the eager filter's."""
    var values = List[Int64]()
    for row in range(100_000):
        values.append(Int64(row * 37 % 100_003))
    var frame = DataFrame([Series("d", Column[Int64](values^))]).with_row_index(
        "row"
    )
    frame = frame.with_columns([col("d").cast(DataType.decimal(9, 2, 32))])
    var keep = (col("row") % lit(Int64(3))) != lit(Int64(1))
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = frame.lazy().filter(keep).collect()
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.filter(keep)
    assert_equal(lazy.columns(), eager.columns())
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)


def test_ordered_windows_over_every_row_run_as_rounds_of_the_schedule() raises:
    """A projection of windows ordered over all rows (no partition keys),
    computed as an input of the query's schedule, runs as rounds of tasks
    of that schedule: the sort, peer boundaries, the gather into sorted
    order, one evaluation task, and the results put back in row order. No
    task starts parallel work of its own, and the values equal the eager
    ones for running sums, rolling sums and row numbers, both directions,
    with nulls and tied keys."""
    var frame = source().with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var exprs: List[Expr] = [
        col("row"),
        col("v").cum_sum().over(order_by=["s", "k"]).alias("running"),
        col("v")
        .rolling_sum(11, min_samples=1)
        .over(order_by=["k"], descending=True)
        .alias("rolling"),
        (int_range(row_count()) + lit(Int64(1)))
        .over(order_by=["s"])
        .alias("number"),
        col("k"),
    ]
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = (
        frame.lazy()
        .select_exprs(exprs)
        .filter(keep)
        .collect(optimize=False)
        .sort("row")
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    assert_true(
        "window.ordered_rounds" in paths, "the windows did not run as rounds"
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.select_exprs(exprs)
    assert_equal(lazy.columns(), eager.columns())
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)


def test_reductions_over_every_row_run_as_rounds_of_the_schedule() raises:
    """A projection of values made from reductions over all rows (each a
    window over one partition with no order), computed as an input of the
    query's schedule, runs as rounds of tasks of that schedule: ranges of
    rows reduced into states of their own, then merged in row order. No
    task starts parallel work of its own, each value is a constant column,
    and the values equal the eager ones: with nulls, an order-sensitive
    reduction, two reductions in one value, a count and a string. A sum
    past Int64 still fails."""
    var frame = source().with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var exprs: List[Expr] = [
        col("v").sum().alias("total"),
        (col("v") * lit(Int64(2)) + col("k")).max().alias("big"),
        (col("v").mean() - col("v").min().cast(DataType.FLOAT64)).alias(
            "spread"
        ),
        col("v").first().alias("first"),
        col("v").count().alias("n"),
        col("v").cast(DataType.FLOAT64).std().alias("sd"),
        col("s").max().alias("s_max"),
    ]
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = (
        frame.lazy().with_columns(exprs).filter(keep).collect(optimize=False)
    )
    var selected = (
        frame.lazy()
        .select_exprs([col("row"), col("v").sum().alias("total")])
        .filter(keep)
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    assert_true(
        "window.reduce_rounds" in paths, "the reductions did not run as rounds"
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.with_columns(exprs)
    assert_equal(lazy.columns(), eager.columns())
    assert_equal(lazy.height(), eager.height())
    for name in frame.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)
    for expr in exprs:
        var name = expr._name
        assert_true(lazy[name].is_constant(), "not a constant: " + name)
        assert_frame(
            lazy.select(col(name)).head(1), eager.select(col(name)).head(1)
        )
    var picked = frame.select_exprs([col("row"), col("v").sum().alias("total")])
    assert_equal(selected.columns(), picked.columns())
    assert_true(selected["row"].equals(picked["row"]))
    assert_true(selected["total"].equals(picked["total"]))
    var big = List[Int64](length=ROWS, fill=Int64(1) << 62)
    var huge = DataFrame([Series("x", Column[Int64](big^))]).with_row_index(
        "row"
    )
    with assert_raises(contains="overflow"):
        _ = (
            huge.lazy()
            .with_columns([col("x").sum().alias("total")])
            .filter(col("row") >= lit(Int64(0)))
            .collect(optimize=False)
        )
    _ = threads^


def test_reductions_beside_row_values_run_as_rounds_of_the_schedule() raises:
    """A projection that mixes values made from reductions over all rows
    with row-valued expressions, some of which read those reductions,
    runs as rounds of tasks of the query's schedule: a round that reduces
    ranges of rows, then a round that evaluates ranges of rows with the
    reduced values given. No task starts parallel work of its own, the
    values made from reductions alone are constant columns, and every
    column equals the eager one, the row count included. A sum past Int64
    read by a row-valued expression still fails."""
    var frame = source().with_row_index("row")
    var keep = col("row") >= lit(Int64(0))
    var exprs: List[Expr] = [
        col("v").sum().alias("total"),
        (col("k") + lit(Int64(1))).alias("k1"),
        (col("v").cast(DataType.FLOAT64) - col("v").mean()).alias("centered"),
        (col("k") * row_count() - col("v").max()).alias("scaled"),
        col("s").str().to_uppercase().alias("upper"),
    ]
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var lazy = (
        frame.lazy().with_columns(exprs).filter(keep).collect(optimize=False)
    )
    var selected = (
        frame.lazy()
        .select_exprs(
            [
                col("v").sum().alias("total"),
                (col("k") * lit(Int64(2))).alias("k2"),
            ]
        )
        .filter(col("k2") >= lit(Int64(0)))
        .collect(optimize=False)
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    assert_true(
        "window.reduce_row_rounds" in paths,
        "the row-valued expressions did not run as rounds",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var eager = frame.with_columns(exprs)
    assert_equal(lazy.columns(), eager.columns())
    assert_equal(lazy.height(), eager.height())
    for name in eager.columns():
        assert_true(lazy[name].equals(eager[name]), "column differs: " + name)
    assert_true(lazy["total"].is_constant(), "not a constant: total")
    var picked = frame.select_exprs(
        [col("v").sum().alias("total"), (col("k") * lit(Int64(2))).alias("k2")]
    )
    assert_equal(selected.columns(), picked.columns())
    assert_equal(selected.height(), ROWS)
    assert_true(selected["total"].equals(picked["total"]))
    assert_true(selected["k2"].equals(picked["k2"]))
    var big = List[Int64](length=ROWS, fill=Int64(1) << 62)
    var huge = DataFrame([Series("x", Column[Int64](big^))]).with_row_index(
        "row"
    )
    with assert_raises(contains="overflow"):
        _ = (
            huge.lazy()
            .with_columns([(col("row") + col("x").sum()).alias("total")])
            .filter(col("row") >= lit(Int64(0)))
            .collect(optimize=False)
        )
    _ = threads^


def test_eager_projections_and_filters_run_as_one_node_plans() raises:
    """Eager filter, select and with_columns run as plans of one node
    over the frame: a row-wise filter or projection streams through a
    pipeline, windows that share a key run in a partitioned sink, ranks
    over every row in rank rounds, and values read from reductions over
    every row in reduction rounds. No schedule starts inside another's
    task, and every result equals the kernels', row for row."""
    var frame = source().head(50_000).with_row_index("row")
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var kept = frame.filter(col("v") > lit(Int64(0)))
    var narrow = frame.filter(col("v") > lit(Int64(0)), keep=["s"])
    var row_wise = frame.select_exprs(
        [col("row"), (col("k") * lit(Int64(2))).alias("k2")]
    )
    var added = frame.with_columns(windows())
    var ranked = frame.with_columns([col("v").rank("min").alias("r")])
    var centered = frame.select_exprs(
        [(col("v") - col("v").max()).alias("c"), col("v").sum().alias("t")]
    )
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    for name in [
        "window.partitioned_sink",
        "window.rank_rounds",
        "window.reduce_row_rounds",
    ]:
        assert_true(name in paths, "no " + name)
    assert_true(
        "schedule.nested" not in paths, "a schedule ran inside another's task"
    )
    assert_frame(kept, frame._filter(col("v") > lit(Int64(0))))
    assert_frame(narrow, frame._filter(col("v") > lit(Int64(0)), keep=["s"]))
    assert_frame(
        row_wise,
        frame._select_exprs(
            [col("row"), (col("k") * lit(Int64(2))).alias("k2")]
        ),
    )
    assert_frame(added, frame._with_columns(windows()))
    assert_frame(ranked, frame._with_columns([col("v").rank("min").alias("r")]))
    assert_frame(
        centered,
        frame._select_exprs(
            [(col("v") - col("v").max()).alias("c"), col("v").sum().alias("t")]
        ),
    )
    with assert_raises(contains="Boolean"):
        _ = frame.filter(col("v") + lit(Int64(1)))


def test_filters_on_windows_and_reductions_run_as_rounds_in_every_mode() raises:
    """A filter whose predicate holds windows or reductions over every row
    computes the predicate as a column below it, with the optimizer on or
    off, eagerly or lazily: the column's sink runs as rounds of the
    schedule and a filter step reads it. A filter that keeps each
    partition's first k rows by ordinal rank finds them in an aggregate
    of the partitions' k best rows and gathers them; the same predicate as
    a column is null where the ranked value is null. Rows equal the
    kernels' filter, in order."""
    var frame = source().head(50_000).with_row_index("row")
    var top = col("v").rank("ordinal", descending=True).over("k") <= lit(
        Int64(2)
    )
    var dense = col("v").rank("dense").over("k") <= lit(Int64(2))
    var above = col("v").cast(DataType.FLOAT64) > col("v").mean()
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var trace = StrategyTrace()
    var eager_top = frame.filter(top)
    var lazy_top = frame.lazy().filter(top).collect()
    var plain_top = frame.lazy().filter(top).collect(optimize=False)
    var eager_dense = frame.filter(dense)
    var plain_dense = frame.lazy().filter(dense).collect(optimize=False)
    var eager_above = frame.filter(above)
    var plain_above = frame.lazy().filter(above).collect(optimize=False)
    var marked = frame.with_columns([top.alias("top")])
    var paths = trace.text()
    _ = trace^
    _ = setting^
    _ = threads^
    for name in [
        "filter.top_rows_rounds",
        "window.top_rows_rounds",
        "window.partitioned_sink",
        "window.reduce_row_rounds",
    ]:
        assert_true(name in paths, "no " + name)
    assert_true(
        "filter.top_k_per_partition" not in paths,
        "a filter computed its mask over the whole frame",
    )
    assert_true(
        "parallel.jobs_in_task" not in paths,
        "a task started parallel work of its own",
    )
    var expected_top = frame._filter(top)
    assert_frame(eager_top, expected_top)
    assert_frame(lazy_top, expected_top)
    assert_frame(plain_top, expected_top)
    var expected_dense = frame._filter(dense)
    assert_frame(eager_dense, expected_dense)
    assert_frame(plain_dense, expected_dense)
    var expected_above = frame._filter(above)
    assert_frame(eager_above, expected_above)
    assert_frame(plain_above, expected_above)
    assert_frame(marked, frame._with_columns([top.alias("top")]))
    assert_true(marked["top"].null_count() > 0, "no null rank was kept null")
    # Ranked strings are not held by the table's state: the filter runs
    # over its whole input instead.
    var by_text = col("s").rank("ordinal").over("k") <= lit(Int64(2))
    var declined = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
    var watched = StrategyTrace()
    var eager_text = frame.filter(by_text)
    assert_true(
        "filter.top_rows_declined" in watched.text(),
        "the string ranks did not decline the table",
    )
    _ = watched^
    _ = declined^
    assert_frame(eager_text, frame._filter(by_text))


def _cut(column: Series, step: Int) raises -> Series:
    """`column` as chunks of `step` rows."""
    var pieces = List[Series]()
    var at = 0
    while at < len(column):
        var n = min(step, len(column) - at)
        pieces.append(column.slice(at, n))
        at += n
    return Series._from_chunks(pieces)


def test_top_rows_filter_keeps_input_order_across_chunks() raises:
    """A filter keeping each partition's first k rows gathers them range by
    range; with columns cut at different rows and a constant column, every
    range still lies in one chunk of each column, and the kept rows come
    out in input order, whether almost every row is kept or few are."""
    var frame = source().head(20_000).with_row_index("row")
    var columns = List[Series]()
    var steps: List[Int] = [1_000, 1_700, 2_300, 999]
    for c in range(frame.width()):
        columns.append(_cut(frame._columns[c], steps[c]))
    var cut = DataFrame(columns^).with_columns([lit(Int64(7)).alias("seven")])
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    for k in [1, 2, 20]:
        var top = col("v").rank("ordinal", descending=True).over("k") <= lit(
            Int64(k)
        )
        var expected = frame.with_columns(
            [lit(Int64(7)).alias("seven")]
        )._filter(top)
        assert_frame(cut.filter(top), expected)
        assert_frame(cut.lazy().filter(top).collect(), expected)
        var many = col("v").rank("ordinal").over("row") <= lit(Int64(k))
        assert_frame(cut.filter(many), cut._filter(many))
    _ = threads^


def _jobs_in_task(paths: String, sink: String, what: String) raises:
    """`sink`'s path was taken and no task started parallel work."""
    assert_true(sink in paths, what + " did not take " + sink)
    assert_true(
        "parallel.jobs_in_task" not in paths,
        what + ": a task started parallel work of its own",
    )


def test_sinks_over_chunked_inputs_start_no_work_of_their_own() raises:
    """Sinks whose inputs arrive in chunks make the columns they read one
    chunk as a round of tasks of the query's schedule (or read the chunks
    where they are): no task starts parallel work that no schedule sees.
    Every result equals the same operation over the unchunked input."""
    var frame = source().head(ROWS // 10).with_row_index("row")
    var columns = List[Series]()
    for c in range(frame.width()):
        columns.append(_cut(frame._columns[c], 5_000))
    var pieces = DataFrame(columns^)
    assert_true(pieces.column("v").is_chunked())
    var keep = col("row") >= lit(Int64(0))
    var times = List[Int64]()
    var groups = List[Int64]()
    for row in range(frame.height()):
        times.append(Int64(row // 3) * 1_000_000)
        groups.append(Int64(row % 3))
    var events = DataFrame(
        [
            Series("t", Column[Int64](times^)).with_dtype(
                DataType.datetime("us")
            ),
            Series("g", Column[Int64](groups^)),
            frame.column("v"),
        ]
    )
    var event_columns = List[Series]()
    for c in range(events.width()):
        event_columns.append(_cut(events._columns[c], 5_000))
    var chunked_events = DataFrame(event_columns^)
    var right_keys = List[Int64]()
    var payload = List[Int64]()
    var lows = List[Int64]()
    var highs = List[Int64]()
    for row in range(500):
        right_keys.append(Int64(row * 2 - 500))
        payload.append(Int64(row))
    # Enough intervals that sorting beats comparing every pair.
    for row in range(100):
        lows.append(Int64(row * 10 - 500))
        highs.append(Int64(row * 10 - 495))
    var right = DataFrame(
        [
            Series("v", Column[Int64](right_keys^)),
            Series("p", Column[Int64](payload^)),
        ]
    )
    var bounds = DataFrame(
        [
            Series("lo", Column[Int64](lows^)),
            Series("hi", Column[Int64](highs^)),
        ]
    )
    var windows: List[Expr] = [
        col("row"),
        col("v").sum().over("k").alias("total"),
        col("v").cum_sum().over("k").alias("running"),
    ]
    var ranks: List[Expr] = [
        col("row"),
        col("v").rank("dense").alias("dense"),
        as_struct([col("k"), col("v")]).rank("min").alias("pair"),
    ]
    var ordered: List[Expr] = [
        col("row"),
        col("v").cum_sum().over(order_by=["k"]).alias("running"),
    ]
    var top = col("v").rank("ordinal").over("k") <= lit(Int64(3))
    var sorted_left = pieces.sort("v").drop_nulls(["v"])
    var sorted_contiguous = frame.sort("v").drop_nulls(["v"])
    var threads = ScopedEnvironment("DATAFRAME_THREADS", "4")
    for q in range(8):
        var setting = ScopedEnvironment("DATAFRAME_TRACE_PATHS", "1")
        var trace = StrategyTrace()
        var actual: DataFrame
        var expected: DataFrame
        var sink: String
        if q == 0:
            sink = "window.partitioned_sink"
            actual = (
                pieces.lazy()
                .select_exprs(windows)
                .filter(keep)
                .collect(optimize=False)
                .sort("row")
            )
            expected = frame.select_exprs(windows)
        elif q == 1:
            sink = "window.rank_rounds"
            actual = (
                pieces.lazy()
                .select_exprs(ranks)
                .filter(keep)
                .collect(optimize=False)
                .sort("row")
            )
            expected = frame.select_exprs(ranks)
        elif q == 2:
            sink = "window.ordered_rounds"
            actual = (
                pieces.lazy()
                .select_exprs(ordered)
                .filter(keep)
                .collect(optimize=False)
                .sort("row")
            )
            expected = frame.select_exprs(ordered)
        elif q == 3:
            sink = "filter.top_rows_rounds"
            actual = pieces.lazy().filter(top).collect().sort("row")
            expected = frame._filter(top)
        elif q == 4:
            sink = "asof.rounds"
            actual = sorted_left.join_asof(right, on="v").sort("row")
            expected = sorted_contiguous.join_asof(right, on="v").sort("row")
        elif q == 5:
            sink = "range_join.rounds"
            var within: List[Expr] = [
                col("v") >= col("lo"),
                col("v") < col("hi"),
            ]
            actual = (
                pieces.lazy()
                .join_where(bounds.lazy(), within)
                .collect()
                .sort("row")
            )
            expected = (
                frame.lazy()
                .join_where(bounds.lazy(), within)
                .collect()
                .sort("row")
            )
        elif q == 6:
            sink = "unpivot.rounds"
            actual = (
                pieces.lazy()
                .unpivot(["k", "v"], ["row"])
                .collect()
                .sort(["variable", "row"])
            )
            expected = frame.unpivot(["k", "v"], ["row"]).sort(
                ["variable", "row"]
            )
        else:
            sink = "time_window.rounds"
            actual = chunked_events.rolling("t", "20s", group_by=["g"]).agg(
                [col("v").sum().alias("s")]
            )
            expected = events.rolling("t", "20s", group_by=["g"]).agg(
                [col("v").sum().alias("s")]
            )
        var paths = trace.text()
        _ = trace^
        _ = setting^
        _jobs_in_task(paths, sink, "query " + String(q))
        assert_frame(actual, expected)
    _ = threads^
