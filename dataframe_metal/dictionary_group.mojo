"""Group UTF-8 labels with the native integer scan, reusing stored codes."""
from std.memory import ArcPointer, bitcast
from std.time import perf_counter_ns
from dataframe import Column, DataFrame, DataType, LazyFrame, Series, col
from dataframe.dtype import CategoricalDictionary
from .accelerator.faults import data_fault
from dataframe.expr import COL, COUNT, LEN, MAX, MEAN, MIN, SUM
from dataframe.lazy import AGG, FILTER, SCAN_FRAME
from dataframe.storage.buffer import _Buffer
from dataframe.storage.string import StringColumn
from .accelerator.gpu.reduction_inputs import HandoffTimings
from .group_layout import GENERAL_GROUP_LIMIT
from .group_reduce import execute_grouped
from .group_properties import sample_group_tuples
from .dictionary_locality import dictionary_tuple_locality
from .multi_plan import MAX_FIELDS, ReductionOutput
from .dictionary_pair_reduce import execute_dictionary_sum
from .dictionary_projection import project_dictionary
from .dictionary_domain import DictionaryCodeMap, group_dictionary_domain
from .filter_plan import FilterSum, _predicate
from .predicate_program import _range


@fieldwise_init
struct DictionaryGroup(Copyable, Movable):
    var keys: List[String]
    var inputs: List[String]
    var single_sum: Bool
    var dictionaries: List[DataType]

    var maps: List[ArcPointer[DictionaryCodeMap]]
    var predicate: Optional[FilterSum]

    def needs_encoding(self) -> Bool:
        # Plain String marks a key whose labels are discovered only at
        # execution. Planning never scans the payload to build an index.
        for dtype in self.dictionaries:
            if dtype == DataType.STRING:
                return True
        return False

    def dense_dictionary(self, rows: Int) -> Bool:
        if self.needs_encoding():
            return False
        if rows <= 0 or rows >= Int(Int32.max):
            return False
        if len(self.keys) == 1:
            return True
        var left = len(self.dictionaries[0].dictionary()[]) + 1
        var right = len(self.dictionaries[1].dictionary()[]) + 1
        return left * right <= GENERAL_GROUP_LIMIT

    def grouped_key(self, region: LazyFrame) raises -> String:
        # Aliases do not affect cost. Reused input bindings share GPU state.
        ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
        # Only the fully encoded route can sample code spans in calibration.
        var identity = String(
            "utf8_grouped:packed:v1:" if self.needs_encoding() else "dictionary_grouped:packed:v2:"
        )
        if self.maps:
            identity += ":translated"
            for mapping in self.maps:
                identity += (
                    ":spans"
                    + String(len(mapping[].ends))
                    + ":entries"
                    + String(len(mapping[].values))
                )
        var names = self.keys.copy()
        for name in self.inputs:
            if name not in self.keys:
                names.append(name.copy())
        var sizes = List[Int]()
        for i in range(len(self.dictionaries)):
            ref labels = self.dictionaries[i]
            if labels == DataType.STRING:
                identity += ":utf8:v1:chunks" + String(
                    frame.column(self.keys[i]).n_chunks()
                )
                continue
            sizes.append(len(labels.dictionary()[]))
            identity += ":labels" + String(len(labels.dictionary()[]))
        if self.predicate:
            ref p = self.predicate.value()
            if p.filter_column not in names:
                names.append(p.filter_column.copy())
            identity += (
                ":range:v1:input"
                + String(names.index(p.filter_column))
                + ":"
                + p.filter_dtype.name()
            )
            if p.filter_dtype == DataType.FLOAT32:
                identity += (
                    ":"
                    + String(bitcast[DType.uint32](p.low_float))
                    + ":"
                    + String(bitcast[DType.uint32](p.high_float))
                    + ":"
                    + String(p.inclusive)
                )
            else:
                identity += ":" + String(p.low) + ":" + String(p.high)
        for expr in region._plan._nodes[len(region._plan._nodes) - 1].exprs:
            ref leaf = expr._nodes[0]
            ref aggregate = expr._nodes[1]
            if aggregate.op == LEN:
                identity += ":rows"
                continue
            identity += (
                ":input"
                + String(names.index(leaf.text))
                + ":"
                + frame.column(leaf.text).dtype().name()
                + ":op"
                + String(aggregate.op)
                + ":min_count"
                + String(aggregate.min_count)
            )
        if self.needs_encoding():
            return identity^
        var codes = List[Series]()
        for key in self.keys:
            codes.append(_signed_group_codes(frame.column(key)))
        var frame_codes = DataFrame(codes^)
        identity += sample_group_tuples(
            frame_codes, self.keys, sizes, self.maps
        ).key()
        if 0 < frame.height() < Int(Int32.max):
            identity += dictionary_tuple_locality(
                frame_codes, self.keys, sizes, self.maps
            )
        return identity^


def plan_dictionary_group(
    region: LazyFrame,
) raises -> Optional[DictionaryGroup]:
    var last = len(region._plan._nodes) - 1
    if last < 1 or region._plan._nodes[0].kind != SCAN_FRAME:
        return None
    ref root = region._plan._nodes[last]
    ref keys = root.group_keys()
    if (
        root.kind != AGG
        or root.left != last - 1
        or len(keys) == 0
        or len(keys) > 2
        or not root.exprs
        or (len(keys) == 2 and keys[0] == keys[1])
    ):
        return None
    ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
    var predicate = Optional[FilterSum]()
    for i in range(1, last):
        ref node = region._plan._nodes[i]
        if (
            node.kind != FILTER
            or node.left != i - 1
            or len(node.exprs) != 1
            or frame.height() >= Int(Int32.max)
        ):
            return None
        ref expression = node.exprs[0]
        var at = len(expression._nodes) - 1
        if at < 0:
            return None
        if i == 1:
            predicate = _range(expression, at, frame)
            if not predicate:
                return None
        elif not _predicate(predicate.value(), expression, at):
            return None
    var inputs = List[String]()
    var names = List[String]()
    for expression in root.exprs:
        if (
            len(expression._nodes) != 2
            or expression._name in keys
            or expression._name in names
        ):
            return None
        ref leaf = expression._nodes[0]
        ref aggregate = expression._nodes[1]
        if (
            leaf.op != COL
            or aggregate.left != 0
            or aggregate.op not in [COUNT, LEN, SUM, MEAN, MIN, MAX]
            or leaf.text not in frame.columns()
        ):
            return None
        if aggregate.op != LEN:
            var dtype = frame.column(leaf.text).dtype()
            if dtype not in [DataType.INT32, DataType.INT64] and not (
                (
                    dtype == DataType.FLOAT32
                    and aggregate.op in [COUNT, MIN, MAX]
                )
                or (aggregate.op == COUNT and leaf.text in keys)
            ):
                return None
            if leaf.text not in keys and leaf.text not in inputs:
                inputs.append(leaf.text.copy())
                if len(inputs) > MAX_FIELDS:
                    return None
        names.append(expression._name.copy())
    var dictionaries = List[DataType]()
    var maps = List[ArcPointer[DictionaryCodeMap]]()
    var bindings = List[Optional[ArcPointer[DictionaryCodeMap]]]()
    var translated = False
    var raw = 0
    for key in keys:
        if key not in frame.columns():
            return None
        var source = frame.column(key)
        var dictionary = group_dictionary_domain(source)
        if not dictionary:
            if source.dtype() != DataType.STRING or frame.height() >= Int(
                Int32.max
            ):
                return None
            # A mix of plain and dictionary spans needs one common set
            # of label IDs. Leave wholly encoded domain checks intact.
            # The CPU offers a zero-row schema first. Tentatively accept
            # a String column there, then validate the actual chunks when
            # the materialized frame is offered again.
            var plain = not len(source)
            for part in source.chunks():
                if not len(part):
                    continue
                if not part._data.isa[StringColumn]():
                    return None
                ref column = part._data[StringColumn]
                if (
                    column._bits.repeats()
                    or column._offsets.repeats()
                    or column._bytes.repeats()
                ):
                    return None
                plain = plain or not column._codes
            if not plain:
                return None
            raw += 1
            var limit = region._plan.device_memory_limit()
            if limit >= 0 and frame.height() * 4 * raw > limit:
                return None
            dictionaries.append(DataType.STRING)
            bindings.append(None)
            continue
        var domain = dictionary.take()
        dictionaries.append(domain[0])
        translated = translated or Bool(domain[1])
        bindings.append(domain[1].copy())
    if translated:
        for binding in bindings:
            maps.append(
                binding.value() if binding else ArcPointer(DictionaryCodeMap())
            )
    if len(maps) == 2 and len(maps[0][].values) + len(maps[1][].values) >= Int(
        UInt32.max
    ):
        # The lookup offset occupies the low 32 bits of a device descriptor.
        return None
    return DictionaryGroup(
        keys.copy(),
        inputs^,
        not predicate
        and len(root.exprs) == 1
        and root.exprs[0]._nodes[1].op == SUM,
        dictionaries^,
        maps^,
        predicate^,
    )


def _signed_group_codes(source: Series) raises -> Series:
    # Every valid code indexes a dictionary smaller than GENERAL_GROUP_LIMIT.
    # Its UInt32 bits are already the Int32 key the grouped scan expects.
    var parts = List[Series]()
    for chunk in source._joined_windows().chunks():
        ref strings = chunk._data[StringColumn]
        ref codes = strings._codes.value()[].codes
        var data = _Buffer[Int32].borrowed(
            Int(codes.unsafe_ptr()), len(codes), codes._shared_owner()
        )
        parts.append(
            Series(
                source.name(),
                Column[Int32]._from_buffers(
                    data, strings._bits, strings._offset, len(strings)
                ),
            )
        )
    return Series._from_chunks(parts)


def _encode_group_labels(source: Series) raises -> Tuple[Series, DataType]:
    """Assign one ID per distinct UTF-8 label across all source chunks."""
    var labels = CategoricalDictionary()
    var ids = Dict[String, Int32]()
    var codes = List[Int32](capacity=len(source))
    var valid = List[Bool](capacity=len(source))
    for part in source.chunks():
        if not len(part):
            continue
        ref column = part._data[StringColumn]
        for row in range(len(column)):
            var present = column.is_valid(row)
            valid.append(present)
            if not present:
                codes.append(0)
                continue
            # Full byte equality resolves collisions, including embedded
            # zeros and different Unicode normalization forms.
            var label = String(column._get(row))
            var code = ids.get(label, Int32(-1))
            if code < 0:
                # The remaining packed code is reserved for null keys.
                if len(labels) + 1 >= GENERAL_GROUP_LIMIT:
                    raise data_fault("UTF-8 group key exceeds 65535 labels")
                code = Int32(len(labels))
                labels.append(label)
                ids[label^] = code
            codes.append(code)
    return (
        Series(source.name(), Column[Int32](codes^, valid)),
        DataType.categorical(labels^, distinct=True),
    )


def execute_dictionary_group(
    region: LazyFrame, offered: DictionaryGroup, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var started = Int(perf_counter_ns())
    var plan = offered.copy()
    ref source = region._plan._frames[region._plan._nodes[0].source_slot()]
    ref root = region._plan._nodes[len(region._plan._nodes) - 1]
    var inputs = List[Series]()
    for i in range(len(plan.keys)):
        var key = source.column(plan.keys[i])
        if plan.dictionaries[i] == DataType.STRING:
            var codes, dtype = _encode_group_labels(key)
            plan.dictionaries[i] = dtype
            inputs.append(codes^)
        else:
            inputs.append(_signed_group_codes(key))
    for name in plan.inputs:
        if name not in plan.keys:
            inputs.append(source.column(name))
    var frame = DataFrame(inputs^)
    var reduced: Tuple[DataFrame, HandoffTimings]
    var preparation = Int(perf_counter_ns()) - started
    ref expr = root.exprs[0]
    var output = ReductionOutput(
        0, expr._name.copy(), SUM, expr._nodes[1].min_count
    )
    if frame.height() == 0 or frame.height() >= Int(Int32.max):
        # The integer grouped reducer shares scans and state between outputs.
        # Dictionary code views retain the original key validity and offsets.
        var expressions = root.exprs.copy()
        for i in range(len(expressions)):
            if expressions[i]._nodes[1].op == LEN:
                # Any existing column has the same row count. Keep LEN-only
                # operands out of the lowered frame and its physical bindings.
                expressions[i] = (
                    col(plan.keys[0]).len().alias(root.exprs[i]._name)
                )
        var lowered = (
            LazyFrame(_context=region._plan.with_input(frame))
            .group_by(plan.keys, maintain_order=root.maintain_order)
            .agg(expressions)
        )
        lowered._plan._device_memory_limit = region._plan._device_memory_limit
        lowered._plan._device_observation = region._plan._device_observation
        preparation = Int(perf_counter_ns()) - started
        reduced = execute_grouped(lowered, zero_copy)
    elif not plan.single_sum or plan.maps:
        var projection = project_dictionary(plan.keys, frame, root.exprs)
        if plan.predicate:
            ref name = plan.predicate.value().filter_column
            if name not in frame.columns():
                frame = frame.with_column(source.column(name))
        var left_labels = len(plan.dictionaries[0].dictionary()[])
        var observation = region._plan._device_observation
        preparation = Int(perf_counter_ns()) - started
        if len(plan.keys) == 1:
            reduced = execute_dictionary_sum[True, False, True](
                frame,
                output,
                observation,
                left_labels,
                0,
                zero_copy,
                projection^,
                plan.maps,
                plan.predicate,
                budget=region._plan.device_memory_limit(),
            )
        else:
            var right_labels = len(plan.dictionaries[1].dictionary()[])
            if plan.dense_dictionary(frame.height()):
                reduced = execute_dictionary_sum[False, False, True](
                    frame,
                    output,
                    observation,
                    left_labels,
                    right_labels,
                    zero_copy,
                    projection^,
                    plan.maps,
                    plan.predicate,
                    budget=region._plan.device_memory_limit(),
                )
            else:
                reduced = execute_dictionary_sum[False, True, True](
                    frame,
                    output,
                    observation,
                    left_labels,
                    right_labels,
                    zero_copy,
                    projection^,
                    plan.maps,
                    plan.predicate,
                    budget=region._plan.device_memory_limit(),
                )
    elif plan.dense_dictionary(frame.height()) and len(plan.keys) == 1:
        reduced = execute_dictionary_sum[True](
            frame,
            output,
            region._plan._device_observation,
            len(plan.dictionaries[0].dictionary()[]),
            0,
            zero_copy,
            budget=region._plan.device_memory_limit(),
        )
    elif plan.dense_dictionary(frame.height()):
        reduced = execute_dictionary_sum[False](
            frame,
            output,
            region._plan._device_observation,
            len(plan.dictionaries[0].dictionary()[]),
            len(plan.dictionaries[1].dictionary()[]),
            zero_copy,
            budget=region._plan.device_memory_limit(),
        )
    else:
        reduced = execute_dictionary_sum[False, True](
            frame,
            output,
            region._plan._device_observation,
            len(plan.dictionaries[0].dictionary()[]),
            len(plan.dictionaries[1].dictionary()[]),
            zero_copy,
            budget=region._plan.device_memory_limit(),
        )
    started = Int(perf_counter_ns())
    var result = reduced[0].copy()
    for i in range(len(plan.keys)):
        var labels = (
            result.column(plan.keys[i])
            .cast(DataType.UINT32)
            .with_dtype(plan.dictionaries[i])
            .cast(DataType.STRING)
        )
        result = result.with_column(labels^)
    var timings = reduced[1].copy()
    timings.upload_ns += preparation
    timings.finish_ns += Int(perf_counter_ns()) - started
    return (result^, timings^)
