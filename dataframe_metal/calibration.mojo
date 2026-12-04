"""Versioned, context-free validation of measured automatic placement costs.

Unidentified source builds and legacy profiles deliberately have no measured
cost. CPU and Metal models must also match the CPU's path cache: overwriting
an existing filename can never combine a new GPU model with an old CPU one.
"""
from std.math import isfinite
from std.atomic import Atomic
from std.time import perf_counter_ns
from std.collections import Dict
from std.ffi import _get_global
from std.memory import Pointer
from std.memory.alloc import Layout, alloc
from std.memory import bitcast
from dataframe import DataType, LazyFrame, Series
from dataframe.devices import CPUExecutorChoice
from std.memory import ArcPointer
from dataframe.storage.string import StringColumn
from dataframe.expr import COL, LEN, LIT_INT, LIT_FLOAT
from dataframe.lazy import AGG
from dataframe.json.value import JsonValue, json_quote
from dataframe.parallel import configured_workers
from dataframe.planning.device_placement import plan_pipeline_cuts
from dataframe.planning.model import JOIN, SCAN_FRAME
from dataframe.placement import calibration_path, load_costs, LinearCost
from .accelerator.gpu.identity import hardware, runtime_build_id
from .accelerator.gpu.erased_input import single_native_span
from .accelerator.gpu.query_scope import shared_service
from .dictionary_properties import dictionary_layout
from .group_key_format import KEY_TYPES

comptime SCHEMA_VERSION = 2


def retained_output_prefix(outputs: Int) -> String:
    return "retained_reduction:v3:outputs=" + String(outputs) + ":plan"


def identity_json() raises -> String:
    var facts = hardware()
    return (
        '{"runtime_build_id":'
        + json_quote(runtime_build_id())
        + ',"device":'
        + json_quote(facts.device)
        + ',"host":'
        + json_quote(facts.host)
        + ',"workers":'
        + String(configured_workers())
        + "}"
    )


def _numeric_bitmap(series: Series) raises -> Bool:
    comptime for i in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[i]
        comptime if D != DType.bool:
            if series.dtype() == DataType.of(D):
                var column = series.numeric[D]()
                return len(column._bits[]) != 0
    raise Error("Unsupported Metal calibration layout")


def _chunk_layout_prefix(chunks: Int) -> String:
    return ":" + String(chunks) + ":span="


def shape_keys(
    region: LazyFrame, operator: String
) raises -> Tuple[String, String]:
    """Physical layout and output work, independent of user column names."""
    var names = List[String]()
    for node in region._plan._nodes:
        if node.kind == AGG:
            for name in node.group_keys():
                if name not in names:
                    names.append(name.copy())
        for expression in node.exprs:
            if (
                operator.startswith("dictionary_grouped:packed:v2:")
                and len(expression._nodes) == 2
                and expression._nodes[1].op == LEN
            ):
                # The fused dictionary scan takes row counts from the group.
                continue
            for value in expression._nodes:
                if value.op == COL and value.text not in names:
                    names.append(value.text.copy())
    var frame = region._plan._frames[
        region._plan._nodes[0].source_slot()
    ].copy()
    var key = operator + ":layout_v2"
    # Literal bounds and arithmetic constants influence selectivity, overflow
    # and exact-bin retries. Do not borrow costs from a different query shape.
    for node in region._plan._nodes:
        if node.kind == AGG:
            # CPU grouping may skip first-occurrence ordering when it is not
            # requested. Its measured cost is a different physical workload.
            key += ":group_order=" + String(Int(node.maintain_order))
        for expression in node.exprs:
            for value in expression._nodes:
                if value.op == LIT_INT:
                    key += ":int=" + String(value.integer)
                elif value.op == LIT_FLOAT:
                    key += ":float=" + String(
                        bitcast[DType.uint64](value.floating)
                    )

    var family = key.copy()
    var use_code_spans = (
        operator.startswith("dictionary_single_sum:dense:")
        or operator.startswith("dictionary_pair_sum:sparse:")
        or operator.startswith("dictionary_grouped:packed:v2:")
    )
    for name in names:
        var series = frame.column(name)
        key += (
            _chunk_layout_prefix(series.n_chunks())
            + String(Int(single_native_span(series)))
            + "["
        )
        var bitmap_kinds = 0
        for chunk in series.chunks():
            # Ratios generalize across calibrated row scales, while uneven
            # chunk geometry must not borrow a balanced layout's timings.
            key += (
                String(
                    (len(chunk) * 16 + len(series) // 2) // max(1, len(series))
                )
                + "/"
            )
            var bitmap: Bool
            if (
                chunk.dtype() == DataType.STRING
                and chunk._data.isa[StringColumn]()
            ):
                bitmap = len(chunk._data[StringColumn]._bits[]) != 0
            elif chunk.dtype() == DataType.BOOL:
                # Packed Bool storage always owns a validity bitmap. The
                # native input maps it only when this window contains nulls.
                bitmap = chunk.null_count() > 0
            else:
                bitmap = _numeric_bitmap(chunk)
            key += String(Int(bitmap)) + ","
            bitmap_kinds |= 1 << Int(bitmap)
        key += "]"
        if use_code_spans and series.dtype() == DataType.STRING:
            key += dictionary_layout(series)
        # Keep input types and the presence of validity bitmaps in the CPU
        # comparison. Only chunk geometry and native-span mapping may vary.
        family += ":" + series.dtype().name() + "/" + String(bitmap_kinds)
    var outputs = ":outputs=" + String(
        len(region._plan._nodes[len(region._plan._nodes) - 1].exprs)
    )
    return (key + outputs, family + outputs)


def shape_key(region: LazyFrame, operator: String) raises -> String:
    return shape_keys(region, operator)[0]


def _number(value: JsonValue) raises -> Float64:
    return Float64(value.canonical())


def _model(entry: JsonValue, engine: String) raises -> LinearCost:
    var model = entry.get(engine)
    var fixed = _number(model.get("fixed_ns"))
    var row = _number(model.get("row_ns"))
    if not isfinite(fixed) or not isfinite(row) or fixed < 0 or row < 0:
        raise Error("Calibration costs must be finite and nonnegative")
    return LinearCost(fixed, row)


def validate_identity(profile: JsonValue, current: JsonValue) raises -> String:
    if profile.get("schema_version").canonical() != String(SCHEMA_VERSION):
        return "unsupported or legacy calibration schema"
    var build = current.get("runtime_build_id").string()
    if (
        not build.startswith("dataframe-mojo-metal-v2;cpu=")
        or "development" in build
    ):
        return "CPU and Metal builds have no calibration identity"
    var saved = profile.get("identity")
    for field in ["runtime_build_id", "device", "host", "workers"]:
        if saved.get(field).canonical() != current.get(field).canonical():
            return "calibration identity mismatch: " + field
    return String()


def pipeline_key(region: LazyFrame) raises -> String:
    var optimized = region._optimized()
    var units = plan_pipeline_cuts(optimized._plan)
    if len(units) == 1:
        return units[0].key.copy()
    # A two-frame join has one bookkeeping cut for the resident build
    # scan. The captured full collect includes that scan; selecting the sink
    # key does not remove or price any cut in the automatic planner.
    if len(units) == 2:
        ref sink = units[1]
        ref build = units[0]
        ref terminal = optimized._plan._nodes[len(optimized._plan._nodes) - 1]
        if (
            terminal.kind == JOIN
            and terminal.left >= 0
            and terminal.right >= 0
            and optimized._plan._nodes[terminal.left].kind == SCAN_FRAME
            and optimized._plan._nodes[terminal.right].kind == SCAN_FRAME
            and sink.source == terminal.left
            and sink.sink == sink.top
            and build.source == terminal.right
            and build.top == build.source
            and len(build.children) == 0
            and len(sink.children) == 1
            and sink.children[0] == 0
        ):
            return sink.key.copy()
    raise Error("Metal calibration requires one supported pipeline")


struct _SustainedCost(Copyable, Movable):
    """A temporary lower bound from recent successful warm automatic work."""

    # Four consecutive observations must agree before a noisy sample can
    # change placement. Expire the evidence when its execution conditions
    # may have changed; a cold, unsupported or unmeasured path stays ineligible.
    comptime SAMPLES = 4
    comptime LIFETIME_NS = 1_000_000_000

    var count: Int
    var minimum: Float64
    var floor_ratio: Float64
    var last_ns: Int
    var refreshed_ns: Int

    def __init__(out self):
        self.count = 0
        self.minimum = 0
        self.floor_ratio = 0
        self.last_ns = 0
        self.refreshed_ns = 0

    def observe(mut self, elapsed_ns: Int, fitted_ns: Float64, now: Int):
        if elapsed_ns <= 0 or fitted_ns <= 0 or not isfinite(fitted_ns):
            return
        if now < self.last_ns:
            # Concurrent completions may acquire the profile lock out of order.
            return
        if now - self.last_ns >= Self.LIFETIME_NS:
            self.count = 0
        var ratio = Float64(elapsed_ns) / fitted_ns
        self.minimum = ratio if self.count == 0 else min(self.minimum, ratio)
        self.last_ns = now
        self.count += 1
        if self.count == Self.SAMPLES:
            # Discount even the fastest observation by 10% to avoid switching
            # engines when their predicted times are within ordinary jitter.
            self.floor_ratio = self.minimum * 0.9
            self.refreshed_ns = now
            self.count = 0

    def estimate(self, fitted_ns: Float64, now: Int) -> Float64:
        if (
            self.floor_ratio > 1
            and 0 <= now - self.refreshed_ns < Self.LIFETIME_NS
        ):
            return fitted_ns * self.floor_ratio
        return fitted_ns


@fieldwise_init
struct RegionCost(Copyable, Movable):
    var cpu: LinearCost
    var materialized: Optional[LinearCost]
    var accel: LinearCost
    var pipeline: String
    var cpu_key: String
    var first: Float64
    var last: Float64
    var startup_ns: Float64
    var prior_savings_ns: Float64
    var warm_generation: Int
    var sustained: _SustainedCost

    def may_improve_streaming(self, rows: Int) -> Bool:
        if not (self.first <= Float64(rows) <= self.last):
            return False
        var cpu = self.cpu.ns(rows)
        # Startup and sustained-use charges only add to the warm GPU fit.
        return self.accel.ns(rows) <= cpu or (
            self.materialized and self.materialized.value().ns(rows) <= cpu
        )


struct _ProfileCache(Movable):
    var lock: Atomic[Int64]
    var path: String
    var text: String
    var identity: String
    var regions: Dict[String, RegionCost]
    var materialized_ranges: Dict[String, Tuple[Int, Int]]
    var valid: Bool
    var last_probe_rows: Int
    var last_probe_chunks: Int
    var last_outputs: Int
    var retained_possible: Bool

    def __init__(out self):
        self.lock = Atomic[Int64](0)
        self.path = String()
        self.text = String()
        self.identity = String()
        self.regions = Dict[String, RegionCost]()
        self.materialized_ranges = Dict[String, Tuple[Int, Int]]()
        self.valid = False
        self.last_probe_rows = -1
        self.last_probe_chunks = -1
        self.last_outputs = -1
        self.retained_possible = True


def _profile_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var slot = alloc(Layout[_ProfileCache].single()).unsafe_leak()
    slot.unsafe_write(_ProfileCache())
    return Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=Int(slot))


def _profile_keep(address: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    pass


def _profile_cache() -> Pointer[_ProfileCache, MutAnyOrigin]:
    var address = _get_global[
        "DATAFRAME_METAL_CALIBRATION_PROFILE_V2", _profile_init, _profile_keep
    ]()
    return Pointer[_ProfileCache, MutAnyOrigin](
        unsafe_from_address=Int(address.value())
    )


def _snapshot(
    path: String, text: String, key: String, family: String, rows: Int
) raises -> Tuple[String, Optional[RegionCost], Bool]:
    ref cache = _profile_cache()[]
    var unlocked = Int64(0)
    while not cache.lock.compare_exchange(unlocked, 1):
        unlocked = 0
    try:
        if cache.path != path:
            cache.path = path.copy()
            cache.text = text.copy()
            cache.valid = False
            cache.last_probe_rows = -1
            cache.regions = Dict[String, RegionCost]()
            cache.materialized_ranges = Dict[String, Tuple[Int, Int]]()
            var profile = JsonValue(text)
            if profile.get("schema_version").canonical() == String(
                SCHEMA_VERSION
            ):
                cache.identity = profile.get("identity").canonical()
                var regions = profile.get("regions")
                var operators = profile.get("operators")
                for name in regions.keys():
                    var entry = regions.get(name)
                    var first = _number(entry.get("min_rows"))
                    var last = _number(entry.get("max_rows"))
                    if (
                        not isfinite(first)
                        or not isfinite(last)
                        or first < 1
                        or last < first
                    ):
                        raise Error("Invalid measured Metal row range")
                    var cpu = _model(entry, "cpu")
                    var materialized = Optional[LinearCost]()
                    if entry.has("cpu_materialized"):
                        materialized = _model(entry, "cpu_materialized")
                    var accel = _model(entry, "accel")
                    var pipeline = entry.get("pipeline_key").string()
                    var cpu_key = entry.get("cpu_key").string() if entry.has(
                        "cpu_key"
                    ) else pipeline.copy()
                    if cpu_key != name and cpu_key != pipeline:
                        raise Error(
                            "Metal CPU model has a different region key"
                        )
                    var reference = _model(operators.get(cpu_key), "cpu")
                    if (
                        not pipeline.startswith("pipeline:")
                        or reference.fixed_ns != cpu.fixed_ns
                        or reference.row_ns != cpu.row_ns
                    ):
                        raise Error(
                            "Metal region does not match its CPU pipeline model"
                        )
                    var startup = Float64(0)
                    if entry.has("startup_ns"):
                        startup = _number(entry.get("startup_ns"))
                        if not isfinite(startup) or startup < 0:
                            raise Error("Invalid measured Metal startup cost")
                    cache.regions[name] = RegionCost(
                        cpu^,
                        materialized^,
                        accel^,
                        pipeline^,
                        cpu_key^,
                        first,
                        last,
                        startup,
                        0,
                        0,
                        _SustainedCost(),
                    )
                if profile.has("materialized_cpu_ranges"):
                    var ranges = profile.get("materialized_cpu_ranges")
                    for name in ranges.keys():
                        var bounds = ranges.get(name)
                        var first = Int(bounds.get("min_rows").canonical())
                        var last = Int(bounds.get("max_rows").canonical())
                        if first < 1 or last < first:
                            raise Error("Invalid CPU executor row range")
                        cache.materialized_ranges[name] = (first, last)
                cache.valid = True
        # File bytes are checked on every call, while JSON is parsed once.
        # An overwritten cached path cannot mix new GPU and old CPU models.
        var result: Tuple[String, Optional[RegionCost], Bool]
        if cache.valid and cache.text == text:
            var exact = cache.regions.get(key)
            var prefer_materialized = False
            if not exact and family:
                var bounds = cache.materialized_ranges.get(family)
                if bounds:
                    prefer_materialized = (
                        bounds.value()[0] <= rows <= bounds.value()[1]
                    )
            result = (cache.identity.copy(), exact^, prefer_materialized)
        else:
            result = (String(), Optional[RegionCost](), False)
        cache.lock.store(0)
        return result^
    except error:
        cache.lock.store(0)
        raise error^


def retained_may_improve(rows: Int, chunks: Int, outputs: Int) -> Bool:
    """Skip matching a physical layout only when every possible retained
    model leaves the existing streaming CPU collect cheaper at this size."""
    var path = calibration_path()
    ref cache = _profile_cache()[]
    var unlocked = Int64(0)
    while not cache.lock.compare_exchange(unlocked, 1):
        unlocked = 0
    var possible = True
    if cache.valid and cache.path == path:
        if (
            rows != cache.last_probe_rows
            or chunks != cache.last_probe_chunks
            or outputs != cache.last_outputs
        ):
            # Every retained key includes shape_keys for all probe columns.
            # A token elsewhere in the key can only request a full comparison.
            var required = _chunk_layout_prefix(chunks) if chunks else String()
            var prefix = retained_output_prefix(outputs)
            cache.retained_possible = False
            for item in cache.regions.items():
                if (
                    item.key.startswith(prefix)
                    and item.value.may_improve_streaming(rows)
                    and (not chunks or required in item.key)
                ):
                    cache.retained_possible = True
                    break
            cache.last_probe_rows = rows
            cache.last_probe_chunks = chunks
            cache.last_outputs = outputs
        possible = cache.retained_possible
    cache.lock.store(0)
    return possible


def _runtime_cost(
    path: String,
    key: String,
    fitted: Float64,
    startup: Float64,
    savings: Float64,
    collect_request: Bool,
) raises -> Float64:
    var generation = shared_service().reusable_generation()
    ref cache = _profile_cache()[]
    var unlocked = Int64(0)
    while not cache.lock.compare_exchange(unlocked, 1):
        unlocked = 0
    var remaining = startup
    var running = fitted
    if cache.path == path and cache.valid and key in cache.regions:
        ref entry = cache.regions[key]
        remaining = max(Float64(0), startup - entry.prior_savings_ns)
        if generation > 0 and generation == entry.warm_generation:
            remaining = 0
            if entry.sustained.floor_ratio > 1:
                running = entry.sustained.estimate(
                    fitted, Int(perf_counter_ns())
                )
        elif collect_request:
            # Repeated CPU collects supply evidence that the one-time cost
            # can be recovered. Charge the current request before crediting
            # its saving, so a first request always faces the full cost.
            entry.prior_savings_ns = min(
                startup, entry.prior_savings_ns + max(Float64(0), savings)
            )
    cache.lock.store(0)
    return running + remaining


def record_warm_region(
    path: String,
    key: String,
    generation: Int,
    rows: Int = 0,
    elapsed_ns: Int = 0,
    now: Int = 0,
) raises:
    ref cache = _profile_cache()[]
    var unlocked = Int64(0)
    while not cache.lock.compare_exchange(unlocked, 1):
        unlocked = 0
    var loaded = cache.path == path
    cache.lock.store(0)
    if not loaded:
        # A forced collect may precede the first automatic placement. Limit
        # warm entries to the layouts in the configured calibration.
        var text: String
        with open(path, "r") as source:
            text = source.read()
        _ = _snapshot(path, text, key, "", 0)
    unlocked = 0
    while not cache.lock.compare_exchange(unlocked, 1):
        unlocked = 0
    if cache.valid and cache.path == path and key in cache.regions:
        ref entry = cache.regions[key]
        # A delayed provider completion may refer to a replaced context.
        if generation >= entry.warm_generation:
            if entry.warm_generation != generation:
                entry.sustained = _SustainedCost()
            elif elapsed_ns > 0 and entry.first <= Float64(rows) <= entry.last:
                entry.sustained.observe(elapsed_ns, entry.accel.ns(rows), now)
            entry.warm_generation = generation
            entry.prior_savings_ns = 0
    cache.lock.store(0)


def measured_costs(
    key: String,
    rows: Int,
    collect_request: Bool = False,
    cpu_executor: Optional[ArcPointer[CPUExecutorChoice]] = None,
    family: String = "",
) raises -> Tuple[Float64, Float64]:
    var path = calibration_path()
    if not path:
        return (Float64(-1), Float64(-1))
    var text: String
    with open(path, "r") as source:
        text = source.read()
    var snapshot = _snapshot(path, text, key, family, rows)
    if not snapshot[1] and not snapshot[2]:
        return (Float64(-1), Float64(-1))
    var current = JsonValue(identity_json())
    var saved = JsonValue('{"schema_version":2,"identity":' + snapshot[0] + "}")
    if validate_identity(saved, current):
        return (Float64(-1), Float64(-1))
    if not snapshot[1]:
        if cpu_executor:
            cpu_executor.value()[].materialized = snapshot[2]
        return (Float64(-1), Float64(-1))
    var entry = snapshot[1].value().copy()
    if Float64(rows) < entry.first or Float64(rows) > entry.last:
        return (Float64(-1), Float64(-1))
    var cpu_models = load_costs("cpu")
    var cached_cpu = cpu_models.get(entry.cpu_key)
    if not cached_cpu:
        return (Float64(-1), Float64(-1))
    if (
        cached_cpu.value().fixed_ns != entry.cpu.fixed_ns
        or cached_cpu.value().row_ns != entry.cpu.row_ns
    ):
        return (Float64(-1), Float64(-1))
    var cpu_ns = entry.cpu.ns(rows)
    if cpu_executor and entry.materialized:
        var alt_ns = entry.materialized.value().ns(rows)
        ref choice = cpu_executor.value()[]
        if isfinite(alt_ns) and (
            not choice.streaming_allowed or alt_ns < cpu_ns
        ):
            choice.materialized = True
            cpu_ns = alt_ns
    var accel_ns = entry.accel.ns(rows)
    if not isfinite(cpu_ns) or not isfinite(accel_ns):
        return (Float64(-1), Float64(-1))
    if entry.startup_ns > 0 or entry.sustained.floor_ratio > 1:
        accel_ns = _runtime_cost(
            path,
            key,
            accel_ns,
            entry.startup_ns,
            cpu_ns - accel_ns,
            collect_request,
        )
    return (cpu_ns, accel_ns)


def measured_cost(key: String, rows: Int) raises -> Float64:
    return measured_costs(key, rows)[1]


def calibration_status() -> String:
    """Explain a missing or mismatched profile without creating a GPU context."""
    try:
        var path = calibration_path()
        if not path:
            return "no Metal calibration configured"
        var text = String()
        with open(path, "r") as source:
            text = source.read()
        var reason = validate_identity(
            JsonValue(text), JsonValue(identity_json())
        )
        return reason if reason else String(
            "Metal calibration identity matches"
        )
    except error:
        return "invalid Metal calibration: " + String(error)
