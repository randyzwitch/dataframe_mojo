"""Native group/predicate labels for arbitrary fragmented selection payloads."""
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import ArcPointer
from dataframe import DataFrame
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from .dictionary_window_metadata import (
    append_window_values,
    window_map_layout,
    write_window_maps,
)
from .accelerator.gpu.erased_input import single_native_span
from .accelerator.gpu.numeric_view import NumericView
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.selection_labels import select_slots
from .accelerator.gpu.mixed_ordered import initialize_mixed_numeric
from .mixed_ordered_plan import MixedNumeric
from .mixed_ordered_metadata import pack_mixed_numeric
from .group_keys import GroupKeys, tuple_descriptor
from .group_layout import GROUP_CAPACITY_FAULT
from .predicate_program import PredicateProgram
from .value_program_metadata import predicate_words, write_predicate


def has_fragmented_selection_inputs(
    frame: DataFrame, inputs: List[String], keys: Optional[GroupKeys]
) raises -> Bool:
    """Whether any bound selection input needs independently mapped windows."""
    if not frame.height():
        return False
    var names = inputs.copy()
    if keys:
        names.extend(keys.value().names.copy())
    for name in names:
        var column = frame.column(name)
        if column.is_chunked() and not single_native_span(column):
            return True
    return False


def label_segments[
    translated_keys: Bool = False, mixed_numeric: Bool = False
](
    ctx: DeviceContext,
    scope: Scope,
    predicate: PredicateProgram,
    keys: Optional[GroupKeys],
    names: List[String],
    segments: List[List[NumericView]],
    capacity: Int,
    labels: DeviceBuffer[DType.uint32],
    empty: DeviceBuffer[DType.uint8],
    mut numeric_result: List[UInt32],
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
    numeric: MixedNumeric = MixedNumeric(),
) raises -> Bool:
    var key_slots = List[Int]()
    if keys:
        for name in keys.value().names:
            key_slots.append(names.index(name))
    var predicate_end = 16 + predicate_words(predicate)
    var base_width = predicate_end
    var numeric_words = 0
    comptime if mixed_numeric:
        base_width += 4 + 2 * len(numeric.fields)
        numeric_words = capacity * numeric.stride
    var width = base_width
    var total_words = width * len(segments)
    comptime if translated_keys:
        if len(mappings) != len(key_slots):
            raise Error("Metal segmented dictionary keys lack their maps")
        var layout = window_map_layout(base_width, len(segments), mappings)
        width = layout[0]
        total_words = layout[1]
    var record_words = 3 + capacity * (2 + 2 * len(key_slots))
    var reservation = _NativeReservation(
        scope, 4 * (record_words + numeric_words) + 8 * total_words
    )
    var words = List[UInt64](capacity=total_words)
    var base = 0
    for segment in segments:
        var rows = segment[0].rows
        var meta = List[UInt64](length=predicate_end, fill=0)
        meta[0] = UInt64(rows)
        meta[1] = UInt64(base)
        meta[3] = UInt64(capacity)
        meta[4] = UInt64(min(65536, capacity // 2))
        meta[11] = UInt64(len(key_slots))
        for i in range(len(key_slots)):
            ref k = segment[key_slots[i]]
            meta[12 + i] = tuple_descriptor(
                keys.value().dtypes[i],
                k.tag,
                k.nullable,
                k.bit_offset,
                k.value_bit_offset,
                k.rows,
            )
        write_predicate(meta, 16, predicate, segment)
        comptime if mixed_numeric:
            _ = pack_mixed_numeric(
                meta, numeric, segment, capacity, record_words
            )
        if len(meta) != base_width:
            raise Error(
                "Metal segmented label metadata width does not match its descriptors"
            )
        meta.resize(width, 0)
        comptime if translated_keys:
            write_window_maps(
                meta,
                mappings,
                base,
                rows,
                base_width,
                width * len(segments) - len(words),
            )
        words.extend(meta^)
        base += rows
    comptime if translated_keys:
        append_window_values(words, mappings)
    var records = ctx.enqueue_create_buffer[DType.uint32](
        record_words + numeric_words
    )
    var metadata = ctx.enqueue_create_buffer[DType.uint64](len(words))
    var status = List[UInt32](length=3, fill=0)
    var accumulated = List[UInt32](length=numeric_words, fill=0)
    try:
        ctx.enqueue_copy(metadata, words.unsafe_ptr())
        ctx.enqueue_memset(records, UInt32(0))
        comptime if mixed_numeric:
            if numeric.float_words:
                ctx.enqueue_function[initialize_mixed_numeric](
                    records.create_sub_buffer[DType.uint32](
                        record_words, numeric_words
                    ),
                    UInt32(numeric_words),
                    UInt32(numeric.stride),
                    UInt32(numeric.float_words),
                    grid_dim=(numeric_words + 255) // 256,
                    block_dim=256,
                )
                scope.record_launches(1)
        for i in range(len(segments)):
            ref seg = segments[i]
            var inputs = seg.copy()
            var bound_keys = List[NumericView]()
            for slot in key_slots:
                bound_keys.append(seg[slot].copy())
            var dummy = NumericView(empty.copy(), empty.copy(), 0, 0, 0, False)
            while len(inputs) < 9:
                inputs.append(dummy.copy())
            while len(bound_keys) < 4:
                bound_keys.append(dummy.copy())
            ctx.enqueue_function[
                select_slots[
                    translated_keys=translated_keys, mixed_numeric=mixed_numeric
                ]
            ](
                inputs[0].values,
                inputs[1].values,
                inputs[2].values,
                inputs[3].values,
                inputs[4].values,
                inputs[5].values,
                inputs[6].values,
                inputs[7].values,
                inputs[0].bits,
                inputs[1].bits,
                inputs[2].bits,
                inputs[3].bits,
                inputs[4].bits,
                inputs[5].bits,
                inputs[6].bits,
                inputs[7].bits,
                inputs[8].values,
                inputs[8].bits,
                bound_keys[0].values,
                bound_keys[1].values,
                bound_keys[2].values,
                bound_keys[3].values,
                bound_keys[0].bits,
                bound_keys[1].bits,
                bound_keys[2].bits,
                bound_keys[3].bits,
                metadata.create_sub_buffer[DType.uint64](
                    i * width,
                    len(words) - i * width if translated_keys else width,
                ),
                records,
                labels,
                grid_dim=(seg[0].rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
        ctx.enqueue_copy(
            status.unsafe_ptr(), records.create_sub_buffer[DType.uint32](0, 3)
        )
        comptime if mixed_numeric:
            ctx.enqueue_copy(
                accumulated.unsafe_ptr(),
                records.create_sub_buffer[DType.uint32](
                    record_words, numeric_words
                ),
            )
        scope.synchronize()
        scope.record_download(12 + 4 * numeric_words)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (status^, accumulated^, words^, records^, metadata^, reservation^)
        raise error^
    _ = (words^, records^, metadata^, reservation^)
    if status[2] != UInt32(len(segments)):
        raise Error("Metal segmented selection labels did not complete")
    if status[1] & GROUP_CAPACITY_FAULT:
        return False
    comptime if mixed_numeric:
        numeric_result = accumulated^
    return True
