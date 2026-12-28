"""Native reductions consume retained CPU row mappings without payload gathers."""
# contract-group: execution.backends
from std.memory import bitcast, ArcPointer
from dataframe.execution_observation import DeviceObservation
from std.testing import assert_equal, assert_raises, assert_true
from dataframe import Column, DataFrame, Expr, Series, col
from dataframe.vector.selection_batches import SelectionBatch, SelectionBatches
from dataframe.query_execution.pipeline import plan_selection_batches
from dataframe_metal.selection_plan import plan_selection
from dataframe_metal.selection_reduce import (
    execute_selection_timed,
    selection_execute,
)
from dataframe_metal.accelerator.gpu.selection_inputs import (
    selection_inputs,
    selection_inputs_supported,
)
from dataframe_metal.accelerator.gpu.selection_reduce import SELECTION_WORDS
from tests.support.metal_outcomes import require_metal, same_outcome


def _expressions() -> List[Expr]:
    var expressions = List[Expr]()
    for name in ["i", "l", "f", "constant"]:
        expressions.extend(
            [
                col(name).sum().alias(name + "_sum"),
                col(name).count().alias(name + "_count"),
                col(name).mean().alias(name + "_mean"),
                col(name).min().alias(name + "_min"),
                col(name).max().alias(name + "_max"),
            ]
        )
    expressions.append(col("i").sum().alias("again"))
    return expressions^


def _batches(nulls: Bool) raises -> SelectionBatches:
    var integers = List[Int32]()
    var longs = List[Int64]()
    var floats = List[Float32]()
    var valid = List[Bool]()
    for row in range(137):
        integers.append(Int32(row % 17 - 8))
        longs.append(Int64(row % 19 - 9) * (Int64(1) << 40))
        floats.append(Float32(row % 23 - 11) / 8)
        valid.append(not nulls or row % 11 != 3)
    var source = DataFrame(
        [
            Series("i", Column[Int32](integers^, valid)),
            Series("l", Column[Int64](longs^, valid)),
            Series("f", Column[Float32](floats^, valid)),
            Series("constant", Column[Int64]._repeated(7, 137, not nulls)),
        ]
    )
    var batches = SelectionBatches(source)
    for morsel in range(4):
        var batch = SelectionBatch()
        batch.morsel = morsel
        for column in source._columns:
            batch.columns.append(column.slice(5 + morsel, 120))
        batch.starts = [2, 1, 2, 0]
        batch.lists = [0, 1, 0, 0]
        batch.count = 3017 + morsel
        var left = List[UInt32]()
        var right = List[UInt32]()
        for row in range(batch.count):
            left.append(UInt32((row * 17) % 113))
            right.append(UInt32(112 - (row * 23) % 113))
        batch.rows.append(left^)
        batch.rows.append(right^)
        batches.append(batch^)
    batches.ready = True
    return batches^


def test_metal_selection_input_owners_and_shared_row_lists() raises:
    var batches = _batches(False)
    var region = batches.schema.lazy().select_exprs(_expressions())
    var matched = plan_selection(region._plan)
    assert_true(Bool(matched))
    assert_equal(len(matched.value().fields), 4)
    var inputs = selection_inputs(matched.value(), batches)
    # Three primitive owners are shared by every sliced batch. Constants
    # are represented by one element each, never expanded to source length.
    assert_equal(len(inputs.owners), 7)
    assert_equal(len(inputs.groups), 7)
    assert_equal(inputs.selection_count, 2 * batches.rows)
    var packed = List[UInt32](length=inputs.selection_count, fill=UInt32.max)
    inputs.fill_selections(batches, packed.unsafe_ptr())
    for owner in inputs.owners:
        if owner.name() == "constant":
            assert_equal(len(owner), 1)
    assert_true(inputs.partials > 0)
    var batch_offset = 0
    for batch_index in range(len(batches.batches)):
        ref batch = batches.batches[batch_index]
        assert_equal(batch.copied_columns, 0)
        assert_true(batch.columns[3].is_constant())
        for list_index in range(len(batch.rows)):
            for row in range(batch.count):
                var at = batch_offset + list_index * batch.count + row
                assert_equal(packed[at], batch.rows[list_index][row])
        for group_index in range(len(inputs.groups)):
            ref group = inputs.groups[group_index]
            var column = matched.value().fields[group.field].column
            if batch.columns[column].is_constant():
                continue
            var descriptor = (group.first + batch_index) * SELECTION_WORDS
            var expected = batch_offset + batch.lists[column] * batch.count
            assert_equal(inputs.descriptors[descriptor + 4], UInt64(expected))
        batch_offset += len(batch.rows) * batch.count
    for group_index in range(len(inputs.groups)):
        ref group = inputs.groups[group_index]
        if inputs.owners[group.owner].name() == "constant":
            var descriptor = group.first * SELECTION_WORDS
            assert_equal(inputs.descriptors[descriptor + 4], UInt64.max - 1)

    var ranges = SelectionBatches(batches.schema)
    var batch = SelectionBatch()
    batch.columns = batches.batches[0].columns.copy()
    batch.starts = [2, 1, 2, 0]
    batch.lists = [-1, -1, -1, -1]
    batch.count = 3
    ranges.append(batch^)
    ranges.ready = True
    var range_inputs = selection_inputs(matched.value(), ranges)
    assert_equal(range_inputs.selection_count, 0)
    var empty = List[UInt32](length=1, fill=UInt32.max)
    range_inputs.fill_selections(ranges, empty.unsafe_ptr())
    assert_equal(empty[0], UInt32.max)
    for group_index in range(len(range_inputs.groups)):
        ref group = range_inputs.groups[group_index]
        var is_constant = range_inputs.owners[group.owner].name() == "constant"
        var expected = UInt64.max - 1 if is_constant else UInt64.max
        assert_equal(
            range_inputs.descriptors[group.first * SELECTION_WORDS + 4],
            expected,
        )


def test_metal_selected_partial_layout_for_exact_float_fields() raises:
    var batches = _batches(False)
    var queries: List[List[Expr]] = [
        [col("i").sum().alias("i"), col("f").mean().alias("f")],
        [col("f").sum().alias("f"), col("l").max().alias("l")],
        [col("f").min().alias("lo"), col("f").max().alias("hi")],
        [col("f").sum().alias("s"), col("f").mean().alias("m")],
    ]
    for q in range(len(queries)):
        var region = batches.schema.lazy().select_exprs(queries[q])
        var matched = plan_selection(region._plan)
        ref plan = matched.value()
        var inputs = selection_inputs(plan, batches)
        var used = List[Int](length=inputs.partials, fill=0)
        for group_index in range(len(inputs.groups)):
            ref group = inputs.groups[group_index]
            var end = group.partial
            for seg in range(group.count):
                var at = (group.first + seg) * SELECTION_WORDS
                assert_equal(Int(inputs.descriptors[at + 5]), end)
                end += Int(inputs.descriptors[at + 1])
            assert_equal(end, group.partial + group.grid)
            ref field = plan.fields[group.field]
            for i in range(group.partial, end):
                assert_equal(
                    i < inputs.exact_partials,
                    inputs.tags[group.owner] == 2 and field.needs_sum,
                )
                used[i] += 1
        assert_true(inputs.partials > 0)
        for count in used:
            assert_equal(count, 1)
        if q < 2:
            assert_true(0 < inputs.exact_partials < inputs.partials)
        elif q == 2:
            assert_equal(inputs.exact_partials, 0)
        else:
            assert_equal(inputs.exact_partials, inputs.partials)


def test_metal_selection_entrypoints_reject_invalid_maps_before_submission() raises:
    for malformed_dimensions in [False, True]:
        var batches = _batches(False)
        var region = batches.schema.lazy().select_exprs(_expressions())
        var observation = ArcPointer(DeviceObservation())
        region._plan._device_observation = observation
        var matched = plan_selection(region._plan)
        var expected = "outside its source column"
        if malformed_dimensions:
            batches.batches[0].starts = List[Int]()
            expected = "inconsistent dimensions"
        else:
            batches.batches[0].rows[0][0] = UInt32(120)
        with assert_raises(contains=expected):
            _ = selection_inputs(matched.value(), batches)
        with assert_raises(contains=expected):
            _ = execute_selection_timed(region._plan, batches)
        with assert_raises(contains=expected):
            _ = selection_execute(region._plan, batches)
        assert_equal(observation[].launches.load(), Int64(0))
        assert_equal(observation[].completed_launches.load(), Int64(0))


# requires: metal
def test_metal_selected_reductions_types_slices_nulls_duplicates_and_constants() raises:
    _ = require_metal()
    for nulls in [False, True]:
        var batches = _batches(nulls)
        var expressions = _expressions()
        var region = batches.schema.lazy().select_exprs(expressions)
        var expected = batches.materialize().select_exprs(expressions)
        var observed = ArcPointer(DeviceObservation())
        region._plan._device_observation = observed
        var measured = execute_selection_timed(region._plan, batches)
        assert_true(measured[0].equals(expected))
        assert_true(measured[1].kernel_ns > 0)
        assert_true(observed[].completed_launches.load() > 0)
        assert_equal(observed[].download_bytes.load(), Int64(0))
        # A second submission exercises retained sources after the first
        # queue has drained and its device views have been released.
        assert_true(
            execute_selection_timed(region._plan, batches)[0].equals(expected)
        )
        var empty = SelectionBatches(batches.schema)
        empty.ready = True
        assert_true(
            execute_selection_timed(region._plan, empty)[0].equals(
                batches.schema.select_exprs(expressions)
            )
        )

    # A huge logical constant still binds one scalar; the native source
    # address bound must not expand it or reject its selected copies.
    var count = Int(Int32.max) + 100
    var source = DataFrame(
        [Series("c", Column[Int64]._repeated(7, count, True))]
    )
    var batch = SelectionBatch()
    batch.columns = source._columns.copy()
    batch.starts = [0]
    batch.lists = [0]
    batch.rows.append([UInt32(0), UInt32(Int32.max), UInt32(count - 1)])
    batch.count = 3
    var batches = SelectionBatches(source)
    batches.append(batch^)
    batches.ready = True
    var region = batches.schema.lazy().select(col("c").sum())
    var plan = plan_selection(region._plan)
    assert_true(selection_inputs_supported(plan.value(), batches))
    var actual = execute_selection_timed(region._plan, batches)[0].copy()
    assert_equal(actual.item(0, "c").int64(), Int64(21))
    assert_true(source.column("c").is_constant())


# requires: metal
def test_metal_selected_float_specials_and_integer_faults() raises:
    _ = require_metal()
    var nan = bitcast[DType.float32](UInt32(0x7FC0_1234))
    var negative_zero = bitcast[DType.float32](UInt32(0x8000_0000))
    var cases: List[List[Float32]] = [
        [Float32(1), -Float32(2), Float32(0)],
        [nan, Float32(2), -Float32(3)],
        [negative_zero, negative_zero],
        [Float32(1) / Float32(0), -Float32(1) / Float32(0)],
    ]
    for values in cases:
        var source = DataFrame([Series("f", Column[Float32](values.copy()))])
        var batch = SelectionBatch()
        batch.columns = source._columns.copy()
        batch.starts = [0]
        batch.lists = [0]
        batch.rows.append([UInt32(1), 0, 1])
        batch.count = 3
        var batches = SelectionBatches(source)
        batches.append(batch^)
        batches.ready = True
        var expressions: List[Expr] = [
            col("f").min().alias("min"),
            col("f").max().alias("max"),
        ]
        var region = batches.schema.lazy().select_exprs(expressions)
        var expected = batches.materialize().select_exprs(expressions)
        var actual = execute_selection_timed(region._plan, batches)[0].copy()
        for name in ["min", "max"]:
            assert_equal(
                bitcast[DType.uint32](actual.item(0, name).float32()),
                bitcast[DType.uint32](expected.item(0, name).float32()),
            )
    # The fourth selected row is null. Three valid rows overflow both integer
    # types and span more Float32 exponents than the direct-sum proof allows.
    var valid: List[Bool] = [True, True, False]
    var source = DataFrame(
        [
            Series("i", Column[Int32]([Int32.min, 1, 0], valid)),
            Series("l", Column[Int64]([Int64.max, -1, 0], valid)),
            Series(
                "f",
                Column[Float32](
                    [bitcast[DType.float32](UInt32(0x71800000)), 1, 0], valid
                ),
            ),
        ]
    )
    var batch = SelectionBatch()
    batch.columns = source._columns.copy()
    batch.starts = [0, 0, 0]
    batch.lists = [0, 0, 0]
    batch.rows.append([UInt32(0), 1, 0, 2])
    batch.count = 4
    var batches = SelectionBatches(source)
    batches.append(batch^)
    batches.ready = True
    var expressions: List[Expr] = [
        col("i").sum(min_count=4).alias("i"),
        col("l").sum(min_count=4).alias("l"),
        col("f").sum(min_count=4).alias("f"),
        col("l").count().alias("valid"),
    ]
    var region = batches.schema.lazy().select_exprs(expressions)
    var obs = ArcPointer(DeviceObservation())
    region._plan._device_observation = obs
    var actual = execute_selection_timed(region._plan, batches)[0].copy()
    assert_true(obs[].completed_launches.load() > 0)
    assert_true(actual.equals(batches.materialize().select_exprs(expressions)))
    assert_equal(actual.item(0, "valid").int64(), Int64(3))
    for name in ["i", "l", "f"]:
        assert_true(actual.item(0, name).is_null())
        assert_equal(
            actual.column(name).dtype(), source.column(name).dtype().sum_type()
        )
    # The three valid Int32 rows add up past Int32, and their sum is an
    # Int64 value. The Int64 rows add up past Int64, which raises.
    var past32 = col("i").sum(min_count=3)
    var widened = batches.materialize().select_exprs([past32.copy()])
    assert_equal(widened.item().int64(), Int64(Int32.min) * 2 + 1)
    assert_true(
        execute_selection_timed(
            batches.schema.lazy().select(past32.copy())._plan, batches
        )[0].equals(widened)
    )
    var past64 = col("l").sum(min_count=3)
    with assert_raises(contains="overflow"):
        _ = batches.materialize().select_exprs([past64.copy()])
    with assert_raises(contains="overflow"):
        _ = execute_selection_timed(
            batches.schema.lazy().select(past64.copy())._plan, batches
        )
    var sensitive = batches.schema.lazy().select(col("f").sum(min_count=3))
    with assert_raises(contains="CPU accumulation order"):
        _ = execute_selection_timed(sensitive._plan, batches)


def _selection_report(report: DataFrame, joined: Bool) raises:
    var found = False
    for row in range(report.height()):
        var algorithm = (
            "handoff integral partials" if joined else "handoff selections"
        )
        if report.item(row, "algorithm").string() == algorithm:
            found = True
            if joined:
                assert_equal(
                    report.item(row, "gpu_completed_launches").int64(), Int64(1)
                )
                assert_equal(
                    report.item(row, "download_bytes").int64(), Int64(3 * 3 * 8)
                )
                assert_true(
                    report.item(row, "upload_bytes").int64() < 70_019 * 4
                )
            else:
                assert_equal(report.item(row, "executions").int64(), Int64(1))
                assert_equal(
                    report.item(row, "download_bytes").int64(), Int64(0)
                )
    assert_true(
        found, "expected a native selection handoff in the execution report"
    )


# requires: metal
def test_metal_selected_cpu_string_filter_and_join_use_native_reducers() raises:
    var runtime = require_metal()
    var labels = List[String]()
    var keys = List[Int64]()
    var values = List[Int64]()
    var valid = List[Bool]()
    # Exercise the retained CPU producer with a literal outside Metal's
    # 256-byte limit. Short text filters now run with their summaries.
    var keep = String("keep") * 65
    for row in range(70_019):
        labels.append(keep.copy() if row % 7 < 3 else String("drop"))
        keys.append(Int64(row % 13))
        values.append(Int64(row % 101 - 50))
        valid.append(row % 17 != 3)
    var source = DataFrame(
        [
            Series("label", Column[String](labels^)),
            Series("k", Column[Int64](keys^)),
            Series("v", Column[Int64](values^, valid)),
        ]
    )
    var dimension = DataFrame(
        [
            Series("k", Column[Int64]([1, 1, 3, 8])),
            Series("w", Column[Int32]([10, 20, 30, 80])),
        ]
    )
    for joined in [False, True]:
        var producer = source.lazy().filter(col("label") == keep)
        var expressions: List[Expr] = [
            col("v").sum().alias("sum"),
            col("v").count().alias("count"),
        ]
        if joined:
            producer = producer.join(dimension.lazy(), on="k")
            expressions.append(col("w").sum().alias("weight"))
        var batches = plan_selection_batches(
            producer._plan, len(producer._plan._nodes) - 1, 4096
        )
        assert_true(not batches[].fallback)
        for batch_index in range(len(batches[].batches)):
            ref batch = batches[].batches[batch_index]
            assert_equal(batch.copied_columns, 0)
        var query = producer.select_exprs(expressions)
        var expected = query.collect(engine="cpu")
        for optimize in [False, True]:
            var actual = query.profile(
                accelerator=runtime, optimize=optimize, batch_size=4096
            )
            assert_true(actual[0].equals(expected))
            _selection_report(actual[1], joined)
        assert_true("HANDOFF metal" in query.explain(accelerator=runtime))
    var overflow = (
        DataFrame(
            [
                Series("label", Column[String](["keep", "keep"])),
                Series("v", Column[Int64]([Int64.max, 1])),
            ]
        )
        .lazy()
        .filter(col("label") == "keep")
        .select(col("v").sum())
    )
    same_outcome(overflow)


# requires: metal
def test_metal_join_partial_carry_and_null_counts() raises:
    from dataframe_metal.integral_partials import combine_integrals

    # Two worker rows, each with a wide signed sum and a nullable count.
    # -1 + 2 wraps the low word and cancels the negative high word.
    _ = require_metal()
    var packed: List[UInt64] = [
        UInt64.max,
        UInt64.max,
        1,
        5,
        0,
        0,
        2,
        0,
        2,
        3,
        0,
        0,
    ]
    var actual = combine_integrals(packed, 2, None)
    var expected: List[UInt64] = [1, 0, 3, 8, 0, 0]
    assert_equal(actual, expected)


# requires: metal
def test_auto_prices_the_complete_retained_filter_or_join() raises:
    from dataframe.planning.graph import plan_resident_probe
    from dataframe_metal.calibration import _chunk_layout_prefix
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe_metal.calibration import _snapshot
    from dataframe_metal.retained_placement import retained_key
    from tests.execution_modes.test_metal_handoff import _calibrate
    from tests.support.group_strategy_reference import ScopedEnvironment

    _ = require_metal()
    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    # Price the retained CPU filter independently of the native text
    # summary. Both labels exceed the Metal predicate literal limit.
    var keep = String("keep") * 65
    var drop = String("drop") * 65
    var frame = DataFrame(
        [
            Series(
                "tag",
                Column[String](
                    [keep.copy(), drop.copy(), keep.copy(), keep.copy()]
                ),
            ),
            Series("k", Column[Int64]([1, 2, 2, 1])),
            Series(
                "v", Column[Int64]([9, -5, 2, 8], [True, True, False, True])
            ),
        ]
    )
    var dimension = DataFrame(
        [
            Series("k", Column[Int64]([1, 1, 2])),
            Series("w", Column[Int64]([3, 17, 5])),
        ]
    )
    var plain = frame.lazy().select(col("v").sum())
    var projected = frame.lazy().select(["v"]).select(col("v").sum())
    for query in [plain^, projected^]:
        assert_equal(
            plan_resident_probe(query._plan, require_selection=True)[1], -1
        )
    for joined in [False, True]:
        var producer = frame.lazy().filter(col("tag") == keep)
        var outputs: List[Expr] = [
            col("v").max().alias("maximum"),
            col("v").count().alias("n"),
        ]
        if joined:
            producer = producer.join(dimension.lazy(), on="k")
            outputs.append(col("w").sum().alias("total"))
        var query = producer.select_exprs(outputs)
        var expected = query.collect(engine="cpu")
        var renamed = frame.rename(
            {"tag": "new_tag", "k": "new_k", "v": "new_v"}
        )
        var other = renamed.lazy().filter(col("new_tag") == keep)
        var aliases: List[Expr] = [
            col("new_v").max().alias("renamed_max"),
            col("new_v").count().alias("renamed_count"),
        ]
        if joined:
            var right = dimension.rename({"k": "new_k", "w": "new_w"})
            other = other.join(right.lazy(), on="new_k")
            aliases.append(col("new_w").sum().alias("renamed_sum"))
        var renamed_query = other.select_exprs(aliases)
        var optimized = query._optimized()
        if joined:
            var scan_slot = optimized._plan._nodes[0].source_slot()
            assert_equal(
                optimized._plan._frames[scan_slot].height(), dimension.height()
            )
        var key = retained_key(optimized)
        var probe_scan = plan_resident_probe(
            optimized._plan, require_selection=True
        )
        assert_equal(probe_scan[1], 4)
        var index = probe_scan[0]
        ref probe = optimized._plan._frames[
            optimized._plan._nodes[index].source_slot()
        ]
        assert_true(_chunk_layout_prefix(probe._columns[0].n_chunks()) in key)
        assert_true(Bool(key))
        assert_equal(key, retained_key(renamed_query._optimized()))
        aliases[0] = col("new_v").min().alias("renamed_max")
        assert_true(
            key != retained_key(other.select_exprs(aliases)._optimized())
        )
        for choose_device in [True, False]:
            var path = (
                "build/test-retained-full-"
                + String(Int(joined))
                + "-"
                + String(Int(choose_device))
                + ".json"
            )
            # The optimized join can number its three-row build scan first.
            # Calibration measures the four-row probe, including filtered rows.
            _calibrate(
                path,
                2e7 if choose_device else 1.0,
                1.0,
                query,
                min_rows=frame.height(),
                max_rows=frame.height(),
            )
            var environment = ScopedEnvironment(
                "DATAFRAME_HANDOFF_CALIBRATION", path
            )
            var explanation = query.explain(engine="auto")
            assert_true("pipeline:retained_reduction: rows 4;" in explanation)
            assert_true(query.collect(engine="auto").equals(expected))
            var observed = query.profile(engine="auto")
            assert_true(observed[0].equals(expected))
            var launches = Int64(0)
            for row in range(observed[1].height()):
                launches += (
                    observed[1].item(row, "gpu_completed_launches").int64()
                )
            assert_equal(
                launches > 0, choose_device, query.explain(engine="auto")
            )
            if choose_device and joined:
                # A budget decline consumes the producer's existing selections
                # on CPU, including the repeated probe rows from the join.
                var limited = ScopedEnvironment(
                    "DATAFRAME_ACCEL_MEMORY_LIMIT", "1"
                )
                assert_true(query.collect(engine="auto").equals(expected))
                var declined = query.profile(engine="auto")
                assert_true(declined[0].equals(expected))
                var declines = 0
                for row in range(declined[1].height()):
                    if (
                        declined[1].item(row, "fallback_reason").string()
                        == "device_memory_budget"
                    ):
                        assert_true(declined[1].item(row, "result_used").bool())
                        assert_equal(
                            declined[1].item(row, "result_device").string(),
                            "cpu",
                        )
                        assert_equal(
                            declined[1].item(row, "device_status").string(),
                            "cpu_fallback",
                        )
                        assert_equal(
                            declined[1].item(row, "gpu_launches").int64(), 0
                        )
                        declines += 1
                assert_equal(declines, 1)
                _ = limited^
                # A physical subplan stores its build input first after
                # compaction. Profile the same rows used to price the probe.
                var physical = optimized.copy()
                physical._compact_scan_slots()
                assert_equal(
                    physical._plan._frames[0].height(), dimension.height()
                )
                var measured = physical.profile(engine="auto")
                assert_true(measured[0].equals(expected))
                var reports = 0
                for row in range(measured[1].height()):
                    if (
                        measured[1].item(row, "algorithm").string()
                        == "placed retained selections"
                    ):
                        assert_equal(
                            measured[1].item(row, "input_rows").int64(),
                            Int64(frame.height()),
                        )
                        assert_true(measured[1].item(row, "result_used").bool())
                        assert_true(
                            measured[1]
                            .item(row, "gpu_completed_launches")
                            .int64()
                            > 0
                        )
                        reports += 1
                assert_equal(reports, 1)
            assert_equal("; on metal:0" in explanation, choose_device)
            assert_equal(
                "; on metal:0" in renamed_query.explain(engine="auto"),
                choose_device,
            )
            assert_true(
                "; on metal:0"
                not in query.explain(engine="auto", streaming=False)
            )
            # A second automatic collect on the same context is a warm
            # sample. Its cost belongs to the four-row probe even if the
            # optimizer placed the three-row build scan first.
            assert_true(query.collect(engine="auto").equals(expected))
            with open(path, "r") as source:
                var profile = source.read()
                var saved = _snapshot(path, profile, key, "", frame.height())
                assert_true(Bool(saved[1]))
                assert_equal(
                    saved[1].value().sustained.last_ns > 0, choose_device
                )
            _ = environment^


def test_retained_cost_bounds_keep_any_competitive_layout() raises:
    from dataframe_metal.calibration import _snapshot, retained_may_improve
    from tests.support.group_strategy_reference import ScopedEnvironment

    var path = String("build/test-retained-cost-bounds.json")
    var env = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    var cheaper_at_small_sizes = String(
        '{"pipeline_key":"pipeline:r","min_rows":2,"max_rows":10,'
        '"cpu":{"fixed_ns":12,"row_ns":1},'
        '"cpu_materialized":{"fixed_ns":0,"row_ns":3},'
        '"accel":{"fixed_ns":50,"row_ns":1}}'
    )
    var cheaper_at_large_sizes = String(
        '{"pipeline_key":"pipeline:r","min_rows":4,"max_rows":9,'
        '"cpu":{"fixed_ns":12,"row_ns":1},'
        '"accel":{"fixed_ns":20,"row_ns":0},"startup_ns":500}'
    )
    var text = String('{"schema_version":2,"identity":{},"operators":')
    text += '{"pipeline:r":{"cpu":{"fixed_ns":12,"row_ns":1}}},"regions":{'
    text += (
        '"retained_reduction:v3:outputs=4:plan:first:7:span=x":'
        + cheaper_at_small_sizes
    )
    text += (
        ',"retained_reduction:v3:outputs=4:plan:second:1:span=x":'
        + cheaper_at_large_sizes
    )
    text += (
        ',"retained_reduction:v3:outputs=40:plan:third:7:span=x":'
        + cheaper_at_large_sizes
    )
    text += ',"unrelated":' + cheaper_at_large_sizes + "}}"
    _ = _snapshot(path, text, "", "", 0)
    # Materializing can win or tie at 2..6, and warm Metal at 8..9.
    for rows in [2, 6, 7, 8, 9, 10, 1, 2, 7, 7]:
        assert_equal(
            retained_may_improve(rows, 0, 4), 2 <= rows <= 6 or 8 <= rows <= 9
        )
    # At the same row count a profitable seven-chunk layout cannot make
    # a single-chunk probe competitive. Alternate layouts to exercise reuse.
    for chunks in [1, 7, 1, 7, 11]:
        assert_equal(retained_may_improve(4, chunks, 4), chunks == 7)
        assert_equal(retained_may_improve(8, chunks, 4), chunks == 1)
    # The four-output plan cannot use the competitive forty-output model.
    # Recheck the bound when only the output count changes.
    for outputs in [4, 40, 4, 1, 40]:
        assert_equal(retained_may_improve(8, 7, outputs), outputs == 40)
    var other = path + ".other"
    var other_env = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", other)
    assert_true(retained_may_improve(7, 0, 4))
    _ = _snapshot(
        other, text.replace("retained_reduction:", "unrelated:"), "", "", 0
    )
    assert_true(not retained_may_improve(2, 0, 4))
    _ = other_env^
    _ = env^


# requires: metal
def test_retained_calibration_separates_filter_density() raises:
    from dataframe_metal.accelerator.gpu.identity import runtime_build_id
    from dataframe_metal.retained_placement import retained_key
    from tests.execution_modes.test_metal_handoff import _calibrate
    from tests.support.group_strategy_reference import ScopedEnvironment

    _ = require_metal()
    if not runtime_build_id().startswith("dataframe-mojo-metal-v2;cpu="):
        return
    # Price the retained CPU filter independently of the native text
    # summary. Both labels exceed the Metal predicate literal limit.
    var keep = String("keep") * 65
    var drop = String("drop") * 65
    # Keep the layout, string lengths, predicates, aliases and row count
    # identical. Only the proportion of selected rows changes.
    var source = Series("v", Column[Int64]([9, -5, 2, 8]))
    var dense = DataFrame(
        [
            Series(
                "tag",
                Column[String](
                    [keep.copy(), drop.copy(), keep.copy(), keep.copy()]
                ),
            ),
            source.copy(),
        ]
    )
    var sparse = DataFrame(
        [
            Series(
                "tag",
                Column[String](
                    [drop.copy(), keep.copy(), drop.copy(), drop.copy()]
                ),
            ),
            source.copy(),
        ]
    )
    var outputs: List[Expr] = [
        col("v").max().alias("maximum"),
        col("v").count().alias("n"),
    ]
    var a = dense.lazy().filter(col("tag") == keep).select_exprs(outputs)
    var b = sparse.lazy().filter(col("tag") == keep).select_exprs(outputs)
    var a_key = retained_key(a._optimized())
    var b_key = retained_key(b._optimized())
    assert_true(":density=6" in a_key)
    assert_true(":density=2" in b_key)
    assert_equal(a_key.replace(":density=6", ":density=2"), b_key)
    # Price one plan at a time. The other must stay on CPU, including
    # immediately after a successful device result on the same context.
    for price_dense in [True, False]:
        var path = (
            "build/test-retained-density-" + String(Int(price_dense)) + ".json"
        )
        var priced = a.copy() if price_dense else b.copy()
        _calibrate(path, 2e7, 1.0, priced, min_rows=4, max_rows=4)
        var env = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
        for matches_price in [True, False, True]:
            var use_dense = price_dense == matches_price
            var query = a.copy() if use_dense else b.copy()
            var expected = query.collect(engine="cpu")
            assert_equal(
                expected.item(0, "n").int64(), Int64(3 if use_dense else 1)
            )
            assert_equal(
                "; on metal:0" in query.explain(engine="auto"), matches_price
            )
            var result = query.profile(engine="auto")
            assert_true(result[0].equals(expected))
            var launches = Int64(0)
            var completed = Int64(0)
            for row in range(result[1].height()):
                launches += result[1].item(row, "gpu_launches").int64()
                completed += (
                    result[1].item(row, "gpu_completed_launches").int64()
                )
            assert_equal(launches, completed)
            assert_equal(completed > 0, matches_price)
        _ = env^
