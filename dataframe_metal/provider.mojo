"""The Metal provider: the thirteen provider functions over the Metal runtime.

The root `dataframe_provider` package re-exports this module, so a plain
`-I .` build uses it. `-I providers/cpu -I .` replaces it with the CPU-only
provider.

The provider surface is thirteen functions whose signatures mention only core
types. Calibration is backend-specific and is imported from the backend.
Presence checks do not open a driver. CPU collection never initializes Metal.
"""
from dataframe.devices import (
    DeviceInfo,
    MEMORY_UNIFIED,
    PipelineFeatures,
    TransferModel,
)
from dataframe.execution_settings import (
    DEVICE_MEMORY_BUDGET_REASON,
    is_device_memory_budget_error,
)
from dataframe.frame import DataFrame
from dataframe.planning.graph import plan_resident_probe
from dataframe.placement import calibration_path
from dataframe.lazy import LazyFrame
from .metal import (
    MetalRuntime,
    default_runtime,
    metal_installed,
    configured_device_memory_limit,
)
from . import handoff
from .calibration import (
    measured_costs,
    record_warm_region,
    retained_may_improve,
)
from .retained_placement import (
    retained_key,
    retained_supports,
)
from .accelerator.faults import is_data_fault
from .accelerator.gpu.identity import runtime_build_id
from dataframe.json.value import json_quote
from std.os import getenv
from std.time import perf_counter_ns
from std.memory import ArcPointer
from dataframe.execution_observation import DeviceObservation


def installed() -> Bool:
    return metal_installed()


def _runtime() raises -> MetalRuntime:
    return default_runtime()


def execute(plan: LazyFrame) raises -> Tuple[DataFrame, DataFrame]:
    if installed():
        return _runtime().execute(plan)
    raise Error(
        "Accelerator provider is not installed; use the optional GPU package or accelerator=runtime"
    )


def describe(plan: LazyFrame) -> String:
    if installed():
        try:
            return _runtime().describe(plan)
        except error:
            return "ENGINE accel: " + String(error) + "\n"
    return "ENGINE accel: Accelerator provider is not installed; use the optional GPU package or accelerator=runtime\n"


def execute_profiled(plan: LazyFrame) raises -> Tuple[DataFrame, DataFrame]:
    if installed():
        return _runtime().execute_profiled(plan)
    return execute(plan)


def handoff_supports(region: LazyFrame) -> Bool:
    """Whether Metal runs `region`, a node the CPU executor offers with its
    input already computed; decided from the region's plan and types."""
    if not installed():
        return False
    return handoff.supports(region)


def _bind_default_memory_limit(mut region: LazyFrame) raises:
    if region._plan._device_memory_limit:
        return
    if region._plan._default_device_memory_limit:
        ref value = region._plan._default_device_memory_limit.value()[].value
        var current = value.load()
        if current == -2:
            var configured = Int64(configured_device_memory_limit())
            if value.compare_exchange(current, configured):
                current = configured
            else:
                current = value.load()
        region._plan._device_memory_limit = Int(current)
    else:
        region._plan._device_memory_limit = configured_device_memory_limit()


def handoff_execute(region: LazyFrame) raises -> DataFrame:
    if region._plan._device_memory_limit:
        return _execute_region(region, automatic=False)
    var bound = region.copy()
    _bind_default_memory_limit(bound)
    return _execute_region(bound, automatic=False)


def _execute_region(region: LazyFrame, *, automatic: Bool) raises -> DataFrame:
    """Run an accepted region on Metal."""
    var start = Int(perf_counter_ns()) if automatic else 0
    var path = calibration_path()
    if not path:
        return handoff.execute(region, allow_budget_fallback=automatic)
    var measured = region.copy()
    if not measured._plan._device_observation:
        measured._plan._device_observation = ArcPointer(DeviceObservation())
    ref observation = measured._plan._device_observation.value()[]
    var previous = observation.completed_launches.load()
    var result = handoff.execute(measured, allow_budget_fallback=automatic)
    var generation = observation.context_generation.load()
    if (
        generation > 0
        and observation.completed_launches.load() > previous
        and observation.status != "cpu_fallback"
    ):
        # Placement accounting is optional, including on forced execution.
        # An unreadable calibration must not invalidate a successful collect.
        try:
            # This key and scope bookkeeping are work the CPU route avoids.
            # Include them in the automatic observation; exclude trace output.
            var key = handoff.layout_key(region)
            var rows = _pipeline_input_rows(region) if automatic else 0
            var end = Int(perf_counter_ns()) if automatic else 0
            record_warm_region(
                path,
                key,
                Int(generation),
                rows,
                end - start,
                end,
            )
        except:
            pass
    return result^


def handoff_estimate(region: LazyFrame, rows: Int) -> Tuple[String, Float64]:
    """The region's calibration key and Metal's measured cost for `rows`
    input rows, in nanoseconds; -1 when there is none."""
    if not installed():
        return (String(), Float64(-1))
    return handoff.estimate(region, rows)


def devices() -> List[DeviceInfo]:
    """The default Apple GPU when Metal can run here; no device is opened.
    Unified memory is shared with the CPU, so there is no planner budget."""
    var result = List[DeviceInfo]()
    if installed():
        result.append(DeviceInfo("metal", 0, "Apple GPU", MEMORY_UNIFIED, -1))
    return result^


def transfer_model(device: Int) -> TransferModel:
    """The GPU reads host buffers in place (`wrap_host_memory`); start-up is
    not measured yet."""
    if not installed() or device != 0:
        return TransferModel.unmeasured()
    return TransferModel.shared_memory()


def pipeline_supports(pipeline: LazyFrame, device: Int) -> Bool:
    """Whether Metal runs `pipeline`: the operators hand-off accepts, as a
    plan over the pipeline's inputs."""
    if device != 0:
        return False
    try:
        if pipeline._plan._retained_reduction:
            if not installed():
                return False
            ref offer = pipeline._plan._retained_reduction.value()[]
            if offer.streaming_probe_slot >= 0:
                ref probe = pipeline._plan._frames[offer.streaming_probe_slot]
                ref nodes = pipeline._plan._nodes
                if probe.width() and not retained_may_improve(
                    probe.height(),
                    probe._columns[0].n_chunks(),
                    len(nodes[len(nodes) - 1].exprs),
                ):
                    return False
            return retained_supports(pipeline)
        return handoff_supports(pipeline)
    except:
        return False


def _pipeline_input_rows(pipeline: LazyFrame) -> Int:
    if pipeline._plan._retained_reduction:
        return plan_resident_probe(pipeline._plan)[1]
    return pipeline._plan._frames[
        pipeline._plan._nodes[0].source_slot()
    ].height()


def pipeline_costs(
    pipeline: LazyFrame, device: Int, features: PipelineFeatures
) -> Tuple[Float64, Float64]:
    """Metal's measured nanoseconds for the pipeline's input rows; -1 when
    there is no measurement."""
    if not installed() or device != 0 or features.input_rows < 0:
        return (Float64(-1), Float64(-1))
    # A schema-only input cannot prove its physical layout. The pipeline
    # planner preserves actual in-memory scans; defer unknown inputs to CPU.
    var frame_rows = _pipeline_input_rows(pipeline)
    if frame_rows != features.input_rows:
        return (Float64(-1), Float64(-1))
    try:
        if pipeline._plan._retained_reduction:
            var key = retained_key(pipeline)
            if not key:
                return (Float64(-1), Float64(-1))
            pipeline._plan._retained_reduction.value()[].key = key.copy()
            return measured_costs(
                key,
                features.input_rows,
                features.collect_request,
                features.cpu_executor,
            )
        # The handoff matcher preserves logical moment operations while
        # normalizing their physical inputs for the same validated profile.
        var costs = handoff.estimate_costs(
            pipeline,
            features.input_rows,
            features.collect_request,
            features.cpu_executor,
        )
        return (costs[1], costs[2])
    except:
        return (Float64(-1), Float64(-1))


def pipeline_estimate(
    pipeline: LazyFrame, device: Int, features: PipelineFeatures
) -> Float64:
    return pipeline_costs(pipeline, device, features)[1]


def run_pipeline(pipeline: LazyFrame, device: Int) raises -> DataFrame:
    if not installed():
        raise Error("Metal is not available here; no device runs pipelines")
    if device != 0:
        raise Error("Metal runs pipelines on device 0 only")
    var observed_pipeline = pipeline.copy()
    _bind_default_memory_limit(observed_pipeline)
    if not observed_pipeline._plan._device_observation and getenv(
        "DATAFRAME_METAL_PLACEMENT_TRACE"
    ):
        observed_pipeline._plan._device_observation = ArcPointer(
            DeviceObservation()
        )
        observed_pipeline._plan._device_observation.value()[].begin()
    var observed = observed_pipeline._plan._device_observation
    try:
        var result = _execute_region(observed_pipeline, automatic=True)
        if observed:
            observed.value()[].complete()
        var used_cpu = (
            observed
            and observed.value()[].reason == DEVICE_MEMORY_BUDGET_REASON
        )
        _trace_placement(
            observed_pipeline, "cpu-budget" if used_cpu else "metal"
        )
        return result^
    except error:
        var budget = is_device_memory_budget_error(error)
        if (
            not budget and not is_data_fault(error)
        ) or pipeline._plan._retained_reduction:
            if observed:
                observed.value()[].failed(String(error))
            raise error^
        if observed:
            observed.value()[].cpu(
                DEVICE_MEMORY_BUDGET_REASON if budget else "data_fault_adjudication"
            )
        var result = observed_pipeline.collect(engine="cpu")
        _trace_placement(
            observed_pipeline, "cpu-budget" if budget else "cpu-adjudication"
        )
        return result^


def _trace_placement(pipeline: LazyFrame, engine: String) raises:
    var path = getenv("DATAFRAME_METAL_PLACEMENT_TRACE")
    if not path:
        return
    var key = handoff.layout_key(pipeline)
    var rows = _pipeline_input_rows(pipeline)
    var observed = pipeline._plan._device_observation
    var actual = engine
    if observed:
        actual = observed.value()[].result_device
    var record = (
        '{"engine":'
        + json_quote(engine)
        + ',"result_device":'
        + json_quote(actual)
        + ',"key":'
        + json_quote(key)
        + ',"rows":'
        + String(rows)
        + ',"runtime_build_id":'
        + json_quote(runtime_build_id())
        + ',"gpu_launches":'
        + String(observed.value()[].launches.load() if observed else 0)
        + ',"gpu_completed_launches":'
        + String(
            observed.value()[].completed_launches.load() if observed else 0
        )
        + ',"device_status":'
        + json_quote(observed.value()[].status if observed else "unverified")
        + ',"fallback_reason":'
        + json_quote(observed.value()[].reason if observed else "")
        + "}\n"
    )
    with open(path, "a") as target:
        target.write(record)
