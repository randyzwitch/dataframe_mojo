"""Apple Metal execution through Mojo kernels inside the dataframe library.

Apple silicon shares memory between the CPU and the GPU, so Metal runs
inside the CPU executor: `execute` runs the plan on the CPU with each node
offered to Metal (`LazyFrame._with_handoff`), and Metal runs the regions it
supports (`handoff.mojo`) on the columns the CPU computed below them. The
rest of the query stays on the CPU; `describe` and profiles say which nodes
Metal ran (docs/dev/apple-metal.md). Construction, import and explanation do not
initialize a device.
"""
from std.os import getenv

from dataframe.storage.column import Column
from dataframe.execution_settings import ExecutionSettings
from dataframe.frame import DataFrame
from dataframe.lazy import AcceleratorBackend, LazyFrame
from dataframe.series import Series
from dataframe.frame import concat
from dataframe.execution_report import (
    ExecutionReport,
    execution_trace_path,
    trace_execution,
)
from std.memory import ArcPointer
from .accelerator.faults import is_data_fault, DATA_FAULT
from .accelerator.gpu.query_scope import DeviceService
from .accelerator.gpu.target import METAL_TARGET


comptime UNSUPPORTED = "Metal unsupported [rebuild]: "


def configured_device_memory_limit() raises -> Int:
    var setting = getenv("DATAFRAME_ACCEL_MEMORY_LIMIT")
    if not setting:
        return -1
    var limit = Int(setting)
    if limit < 0:
        raise Error("DATAFRAME_ACCEL_MEMORY_LIMIT must be nonnegative")
    return limit


def default_runtime() raises -> MetalRuntime:
    """The runtime the default provider uses, configured from the environment."""
    var device = 0
    var configured_device = getenv("DATAFRAME_ACCEL_DEVICE")
    if configured_device:
        device = Int(configured_device)
        if device < 0:
            raise Error("DATAFRAME_ACCEL_DEVICE must be nonnegative")
    return MetalRuntime(
        device, memory_limit_bytes=configured_device_memory_limit()
    )


def metal_installed() -> Bool:
    """Whether this target supports Mojo Metal; no device is initialized."""
    from .accelerator.gpu.identity import available

    return available()


def _unsupported(query: LazyFrame) -> String:
    """Why automatic placement does not hand Metal the whole `query`."""
    _ = query
    return (
        UNSUPPORTED
        + "Metal never runs a whole plan; the CPU executor places each node"
        " Metal supports by measured cost when DATAFRAME_HANDOFF_CALIBRATION"
        ' names a calibration, and engine="accel" hands every one over'
    )


struct MetalRuntime(AcceleratorBackend):
    """Apple Metal provider with Mojo-owned kernels, buffers and query lifetime."""

    var _device: Int
    var _budget: Int
    var _device_service: DeviceService
    var _execution_settings: ExecutionSettings

    def __init__(
        out self, device_id: Int = 0, *, memory_limit_bytes: Int = -1
    ) raises:
        if device_id < 0 or memory_limit_bytes < -1:
            raise Error(
                "Metal requires nonnegative device_id and memory_limit_bytes"
                " >= -1"
            )
        self._device = device_id
        self._budget = memory_limit_bytes
        self._execution_settings = ExecutionSettings(True, True, 65536)
        self._device_service = DeviceService(device_id)

    @staticmethod
    def device_count() raises -> Int:
        from .accelerator.gpu.identity import device_count

        return device_count()

    def execute(self, query: LazyFrame) raises -> Tuple[DataFrame, DataFrame]:
        return self._execute(query, False)

    def execute_profiled(
        self, query: LazyFrame
    ) raises -> Tuple[DataFrame, DataFrame]:
        return self._execute(query, True)

    def describe(self, query: LazyFrame) -> String:
        """Which nodes Metal runs; the CPU runs the rest."""
        from .selection_reduce import selection_supports

        try:
            var offered = query._with_handoff()
            offered._plan._selection_supports = selection_supports
            var nodes = offered._handoff_nodes()
            if len(nodes) == 0:
                return (
                    "ENGINE accel: CPU executor; Metal supports no node of"
                    " this plan (unsupported)\n"
                )
            var text = "ENGINE accel: CPU executor; Metal runs:\n"
            for label in nodes:
                text += "  HANDOFF metal: " + label + "\n"
            return text^
        except error:
            return "ENGINE accel: " + String(error) + "\n"

    def _execute(
        self, query: LazyFrame, profiling: Bool
    ) raises -> Tuple[DataFrame, DataFrame]:
        comptime if METAL_TARGET:
            var configured = self._configured(query)
            var report = Optional[ArcPointer[ExecutionReport]]()
            if profiling or execution_trace_path():
                report = ArcPointer(ExecutionReport())
            var fault: String
            try:
                var result = configured._run(query, report)
                if report:
                    trace_execution(result[1])
                return result^
            except error:
                if not is_data_fault(error):
                    if report:
                        trace_execution(report.value()[].frame(), "failed")
                    raise error^
                fault = String(error)
            var result = configured._adjudicate(query, profiling, fault, report)
            if report:
                trace_execution(result[1], "cpu_adjudication")
            return result^
        else:
            raise Error(
                "Mojo Metal execution requires an Apple Metal compilation"
                " target; " + self.describe(query)
            )

    def _run(
        self, query: LazyFrame, report: Optional[ArcPointer[ExecutionReport]]
    ) raises -> Tuple[DataFrame, DataFrame]:
        """Run `query` on the CPU executor, handing Metal the nodes it
        supports."""
        var settings = self._execution_settings.copy()
        from .handoff import supports

        # This entire region is already a valid device program. CPU CSE
        # would materialize its repeated arithmetic or predicate intermediates
        # as input columns, preventing the fused scan. Other plans retain CPU
        # optimization.
        from .region_plan import normalize_region
        from .composition_plan import plan_composition
        from .predicate_plan import plan_predicates
        from .group_plan import plan_grouped
        from .moment_plan import plan_moments, moment_execution_region

        var optimize = settings.optimize
        var offered = query.copy()
        # The executor offers join aggregation after join optimization.
        if supports(
            query,
            allow_join_group=False,
            allow_join_filter_sum=not settings.streaming,
        ):
            # Every accepted region is already a complete device program.
            # This also covers logical, ordered and distinct reductions,
            # whose repeated values CPU CSE could otherwise materialize.
            optimize = False
            var moments = plan_moments(query)
            if moments:
                offered = moment_execution_region(moments.value())
                optimize = False
            else:
                var normalized = normalize_region(query)
                if normalized:
                    if (
                        plan_composition(normalized.value())
                        or plan_predicates(normalized.value())
                        or plan_grouped(normalized.value())
                    ):
                        offered = normalized.take()
                        optimize = False
        var plan = offered._with_handoff()
        from .selection_reduce import selection_supports, selection_execute

        from .integral_partials import combine_integrals

        plan._plan._integral_combine = combine_integrals
        plan._plan._selection_supports = selection_supports
        plan._plan._selection_execute = selection_execute
        plan._plan._device_memory_limit = self._budget
        plan._plan._report = report
        var result = plan.collect(
            engine="cpu",
            optimize=optimize,
            streaming=settings.streaming,
            batch_size=settings.batch_size,
        )
        return (
            result^,
            report.value()[].frame() if report else DataFrame(List[Series]()),
        )

    def _adjudicate(
        self,
        query: LazyFrame,
        profiling: Bool,
        fault: String,
        attempted: Optional[ArcPointer[ExecutionReport]],
    ) raises -> Tuple[DataFrame, DataFrame]:
        """Decide a query whose kernels observed a data fault on the CPU.

        Metal evaluates every checked value, including values the CPU
        executor never computes (rows a head or filter prunes first), and
        does not reproduce the CPU's evaluation order. The CPU therefore
        decides the outcome: the error it raises, or its result when the
        faulting values are never evaluated. The report says so, and a CPU
        error keeps its message first, then names the Metal fault.
        """
        try:
            return self._decide_on_cpu(query, profiling, attempted)
        except cpu_error:
            var message = String(cpu_error)
            var observed = fault.replace(DATA_FAULT, "")
            if observed in message:
                raise cpu_error^
            raise Error(message + " [Metal data fault: " + observed + "]")

    def _decide_on_cpu(
        self,
        query: LazyFrame,
        profiling: Bool,
        attempted: Optional[ArcPointer[ExecutionReport]],
    ) raises -> Tuple[DataFrame, DataFrame]:
        var settings = self._execution_settings.copy()
        if not profiling and not attempted:
            var result = query.collect(
                engine="cpu",
                optimize=settings.optimize,
                streaming=settings.streaming,
                batch_size=settings.batch_size,
            )
            return (
                result^,
                DataFrame(
                    [Series("fault_adjudication", Column[String](["cpu"]))]
                ),
            )
        var cpu_plan = query.copy()
        var cpu_report = ArcPointer(ExecutionReport())
        cpu_plan._plan._report = cpu_report
        var cpu_result: DataFrame
        try:
            cpu_result = cpu_plan.collect(
                engine="cpu",
                optimize=settings.optimize,
                streaming=settings.streaming,
                batch_size=settings.batch_size,
            )
        except error:
            trace_execution(
                self._adjudication_report(cpu_report[].frame(), attempted),
                "cpu_adjudication_failed",
            )
            raise error^
        return (
            cpu_result^,
            self._adjudication_report(cpu_report[].frame(), attempted),
        )

    def _adjudication_report(
        self,
        var report: DataFrame,
        attempted: Optional[ArcPointer[ExecutionReport]],
    ) raises -> DataFrame:
        if attempted:
            var discarded = attempted.value()[].frame()
            discarded = discarded.with_column(
                Series(
                    "result_used",
                    Column[Bool](
                        List[Bool](length=discarded.height(), fill=False)
                    ),
                )
            )
            report = report.with_column(
                Series(
                    "execution_attempt",
                    Column[Int64](List[Int64](length=report.height(), fill=1)),
                )
            )
            report = report.with_column(
                Series(
                    "query_id",
                    Column[Int64](
                        List[Int64](
                            length=report.height(),
                            fill=Int64(attempted.value()[].query_id),
                        )
                    ),
                )
            )
            report = report.with_column(
                Series(
                    "fallback_reason",
                    Column[String](
                        List[String](
                            length=report.height(),
                            fill="data_fault_adjudication",
                        )
                    ),
                )
            )
            report = report.with_column(
                Series(
                    "device_status",
                    Column[String](
                        List[String](
                            length=report.height(), fill="cpu_fallback"
                        )
                    ),
                )
            )
            report = concat([discarded^, report^])
        var marker = Series(
            "fault_adjudication",
            Column[String](List[String](length=report.height(), fill="cpu")),
        )
        return report.with_column(marker^)

    def _configured(self, query: LazyFrame) -> Self:
        var configured = self.copy()
        if query._plan._accelerator_settings:
            configured._execution_settings = (
                query._plan._accelerator_settings.value().copy()
            )
        return configured^
