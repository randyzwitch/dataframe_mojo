"""Native group/predicate labels for arbitrary fragmented selection payloads."""
from max.gpu.host import DeviceBuffer, DeviceContext
from dataframe import DataType
from .accelerator.gpu.numeric_view import NumericView
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.selection_labels import select_slots
from .group_keys import GroupKeys
from .group_layout import GROUP_CAPACITY_FAULT
from .predicate_program import PredicateProgram
from .value_program_metadata import predicate_words, write_predicate


def label_segments(
    ctx: DeviceContext,
    scope: Scope,
    predicate: PredicateProgram,
    keys: Optional[GroupKeys],
    names: List[String],
    segments: List[List[NumericView]],
    capacity: Int,
    labels: DeviceBuffer[DType.uint32],
    empty: DeviceBuffer[DType.uint8],
) raises -> Bool:
    var key_slots = List[Int]()
    if keys:
        for name in keys.value().names:
            key_slots.append(names.index(name))
    var width = 16 + predicate_words(predicate)
    var words = List[UInt64]()
    var base = 0
    for segment in segments:
        var rows = segment[0].rows
        var meta = List[UInt64](length=width, fill=0)
        meta[0] = UInt64(rows)
        meta[1] = UInt64(base)
        meta[3] = UInt64(capacity)
        meta[4] = UInt64(min(65536, capacity // 2))
        meta[11] = UInt64(len(key_slots))
        for i in range(len(key_slots)):
            ref k = segment[key_slots[i]]
            if (
                k.tag not in [0, 1]
                or k.bit_offset < 0
                or k.bit_offset + k.rows > Int(UInt32.max)
            ):
                raise Error(
                    "Metal segmented tuple key is not a matching native view"
                )
            meta[12 + i] = (
                UInt64(k.tag)
                | (UInt64(k.nullable) << 1)
                | (UInt64(k.bit_offset) << 2)
            )
        write_predicate(meta, 16, predicate, segment)
        words.extend(meta)
        base += rows
    var record_words = 3 + capacity * (2 + 2 * len(key_slots))
    var reservation = _NativeReservation(
        scope, 4 * record_words + 8 * len(words)
    )
    var records = ctx.enqueue_create_buffer[DType.uint32](record_words)
    var metadata = ctx.enqueue_create_buffer[DType.uint64](len(words))
    var status = List[UInt32](length=3, fill=0)
    try:
        ctx.enqueue_copy(metadata, words.unsafe_ptr())
        ctx.enqueue_memset(records, UInt32(0))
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
            ctx.enqueue_function[select_slots](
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
                metadata.create_sub_buffer[DType.uint64](i * width, width),
                records,
                labels,
                grid_dim=(seg[0].rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches(1)
        ctx.enqueue_copy(
            status.unsafe_ptr(), records.create_sub_buffer[DType.uint32](0, 3)
        )
        scope.synchronize()
        scope.record_download(12)
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (status^, words^, records^, metadata^, reservation^)
        raise error^
    _ = (words^, records^, metadata^, reservation^)
    if status[2] != UInt32(len(segments)):
        raise Error("Metal segmented selection labels did not complete")
    return not Bool(status[1] & GROUP_CAPACITY_FAULT)
