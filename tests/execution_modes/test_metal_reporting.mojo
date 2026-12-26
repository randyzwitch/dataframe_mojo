"""Observed device launches, CPU fallbacks and host phase timings."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_true, assert_false
from std.memory import ArcPointer
from dataframe import Column, DataFrame, Expr, Series, col
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.logical_reduce import (
    plan_packed_logical,
    execute_packed_logical,
)
from tests.support.metal_outcomes import require_metal


def _device_row(report: DataFrame, status: String) raises -> Int:
    var found = -1
    for row in range(report.height()):
        if report.item(row, "device_status").string() == status:
            assert_equal(found, -1)
            found = row
    assert_true(found >= 0, String(report))
    assert_equal(
        report.item(found, "pipeline").int64(),
        report.item(found, "node").int64(),
    )
    return found


# requires: metal
def test_metal_reports_completed_launches_and_independent_queries() raises:
    var runtime = require_metal()
    var query = (
        DataFrame([Series("v", Column[Int64]([1, 2, 3, 4]))])
        .lazy()
        .select(col("v").sum())
    )
    var previous_id = Int64(-1)
    var previous_launches = Int64(-1)
    for _ in range(2):
        var observed = query.profile(accelerator=runtime)
        assert_equal(observed[0].item().int64(), Int64(10))
        ref report = observed[1]
        var row = _device_row(report, "completed")
        var launches = report.item(row, "gpu_launches").int64()
        assert_true(launches > 0)
        assert_equal(
            report.item(row, "gpu_completed_launches").int64(), launches
        )
        assert_equal(report.item(row, "result_device").string(), "metal")
        assert_equal(
            report.item(row, "phase_timing_kind").string(), "host_wall"
        )
        assert_equal(report.item(row, "fallback_reason").string(), "")
        for phase in [
            "context_wall_ms",
            "input_wall_ms",
            "device_work_wall_ms",
            "finish_wall_ms",
            "synchronize_wall_ms",
        ]:
            assert_true(report.item(row, phase).float64() >= 0)
        var id = report.item(row, "query_id").int64()
        assert_true(id != previous_id)
        if previous_launches >= 0:
            assert_equal(launches, previous_launches)
        previous_id = id
        previous_launches = launches


# requires: metal
def test_metal_empty_copied_logical_inputs_report_no_launches() raises:
    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series("b", Column[Bool](List[Bool]())),
            Series("n", Column[Int32](List[Int32]())),
        ]
    )
    var outputs: List[Expr] = [
        col("b").any().alias("any"),
        col("b").all().alias("all"),
        col("n").count().alias("count"),
        col("n").len().alias("len"),
    ]
    var query = frame.lazy().select_exprs(outputs)
    var expected = DataFrame(
        [
            Series("any", Column[Bool]([False])),
            Series("all", Column[Bool]([True])),
            Series("count", Column[Int64]([0])),
            Series("len", Column[Int64]([0])),
        ]
    )
    for zero_copy in [False, True]:
        var observation = ArcPointer(DeviceObservation())
        query._plan._device_observation = observation
        var result = execute_packed_logical(
            query, plan_packed_logical(query).value(), zero_copy
        )
        assert_true(result[0].equals(expected))
        assert_equal(observation[].launches.load(), Int64(0))
        assert_equal(observation[].completed_launches.load(), Int64(0))
    var observed = query.profile(accelerator=runtime)
    assert_true(observed[0].equals(expected))
    var row = _device_row(observed[1], "no_device_work")
    assert_equal(observed[1].item(row, "gpu_launches").int64(), Int64(0))
    assert_equal(observed[1].item(row, "result_device").string(), "host")


# requires: metal
def test_metal_reports_unsupported_cpu_and_selected_cpu_producers() raises:
    var runtime = require_metal()
    var unsupported = (
        DataFrame([Series("v", Column[Float64]([1]))])
        .lazy()
        .select(col("v").log(10.0).floor())
    )
    var cpu = unsupported.profile(accelerator=runtime)
    var row = _device_row(cpu[1], "cpu_fallback")
    assert_equal(cpu[0].item().float64(), Float64(0))
    assert_equal(
        cpu[1].item(row, "fallback_reason").string(),
        "unsupported_operator_or_dtype",
    )
    assert_equal(cpu[1].item(row, "gpu_launches").int64(), Int64(0))
    assert_equal(cpu[1].item(row, "phase_timing_kind").string(), "unavailable")
    # Preserve the CPU selection reporting control with oversized literals.
    var label = String("keep") * 65
    var frame = DataFrame(
        [
            Series(
                "label", Column[String]([label.copy(), "drop", label.copy()])
            ),
            Series("v", Column[Int64]([1, 2, 3])),
        ]
    )
    for keep in [label.copy(), String("z") * 257]:
        var query = (
            frame.lazy().filter(col("label") == keep).select(col("v").sum())
        )
        var observed = query.profile(accelerator=runtime, optimize=False)
        assert_equal(
            observed[0].item().int64(), Int64(4 if keep == label else 0)
        )
        ref report = observed[1]
        var selected = _device_row(
            report, "completed" if keep == label else "no_device_work"
        )
        assert_equal(
            report.item(selected, "algorithm").string(), "handoff selections"
        )
        var producer = False
        for r in range(report.height()):
            if report.item(r, "operator").string().startswith("FILTER"):
                producer = True
                assert_equal(report.item(r, "result_device").string(), "cpu")
                assert_equal(report.item(r, "gpu_launches").int64(), Int64(0))
        assert_true(producer)


# requires: metal
def test_metal_adjudication_preserves_discarded_gpu_attempt() raises:
    var runtime = require_metal()
    var query = (
        DataFrame([Series("v", Column[Float32]([Float32.max_finite]))])
        .lazy()
        .select((col("v") * 2).sum())
    )
    var observed = query.profile(accelerator=runtime)
    assert_true(observed[0].equals(query.collect(engine="cpu")))
    ref report = observed[1]
    var discarded_gpu = False
    var cpu_result = False
    for row in range(report.height()):
        var launches = report.item(row, "gpu_launches").int64()
        if launches > 0:
            discarded_gpu = True
            assert_true(not report.item(row, "result_used").bool())
            assert_equal(
                report.item(row, "execution_attempt").int64(), Int64(0)
            )
            assert_equal(
                report.item(row, "gpu_completed_launches").int64(), launches
            )
        if report.item(row, "execution_attempt").int64() == 1:
            cpu_result = True
            assert_true(report.item(row, "result_used").bool())
            assert_equal(report.item(row, "result_device").string(), "cpu")
            assert_equal(launches, Int64(0))
            assert_equal(
                report.item(row, "fallback_reason").string(),
                "data_fault_adjudication",
            )
    assert_true(discarded_gpu)
    assert_true(cpu_result)


# requires: metal
def test_metal_public_memory_limit_survives_lowering_and_is_query_local() raises:
    from std.testing import assert_raises
    from dataframe.execution_report import ExecutionReport
    from dataframe_metal.metal import MetalRuntime

    var query = (
        DataFrame(
            [
                Series("k", Column[Int32]([0, 1, 0, 1])),
                Series("v", Column[Int32]([2, 3, 5, 7])),
            ]
        )
        .lazy()
        .with_columns([(col("v") + 1).alias("x")])
        .group_by("k", maintain_order=True)
        .agg(col("x").sum().alias("total"))
    )
    var expected = query.collect(engine="cpu")
    var unlimited = MetalRuntime(memory_limit_bytes=-1)
    for limit in [0, 1]:
        var limited = MetalRuntime(memory_limit_bytes=limit)
        with assert_raises(contains="memory budget before submission"):
            _ = query.collect(accelerator=limited)
        # Keep the failed dispatch's own observations accessible after the
        # public error. The same runtime entry executes the normalized query.
        var report = ArcPointer(ExecutionReport())
        with assert_raises(contains="memory budget before submission"):
            _ = limited._run(query, report)
        var failures = 0
        for record in report[].records:
            if record.device:
                ref observation = record.device.value()[]
                assert_equal(observation.launches.load(), Int64(0))
                assert_equal(observation.completed_launches.load(), Int64(0))
                if observation.status == "failed":
                    assert_true("memory budget" in observation.reason)
                    failures += 1
        assert_equal(failures, 1)
        var accepted = query.profile(accelerator=unlimited)
        assert_true(accepted[0].equals(expected))
        var row = _device_row(accepted[1], "completed")
        assert_true(accepted[1].item(row, "gpu_completed_launches").int64() > 0)
        assert_false(Bool(query._plan._device_memory_limit))


def test_metal_query_memory_limit_is_preserved_in_independent_regions() raises:
    from dataframe.lazy_api import _from_context
    from dataframe.planning.graph import plan_subplan
    from dataframe_metal.provider import _bind_default_memory_limit

    var source = DataFrame([Series("v", Column[Int32]([2, 3, 5, 7]))])
    var ordinary = source.lazy().select(col("v").sum())
    var automatic = ordinary.copy()
    automatic._plan.prepare_default_device_memory_limit()
    # An already resolved default applies identically to every region sharing
    # this request. Other queries do not share that settings cell.
    _ = automatic._plan._default_device_memory_limit.value()[].value.store(17)
    var region = _from_context(automatic._plan.with_input(source))
    _bind_default_memory_limit(region)
    assert_equal(region._plan.device_memory_limit(), 17)
    for explicit in [-1, 0, 1, 100]:
        var query = automatic.copy()
        query._plan._device_memory_limit = explicit
        var sub = _from_context(
            plan_subplan(query._plan, len(query._plan._nodes) - 1)
        )
        _bind_default_memory_limit(sub)
        assert_equal(sub._plan.device_memory_limit(), explicit)
        assert_equal(
            sub._plan.with_input(source).device_memory_limit(), explicit
        )
    assert_false(Bool(ordinary._plan._device_memory_limit))
    assert_false(Bool(ordinary._plan._default_device_memory_limit))
