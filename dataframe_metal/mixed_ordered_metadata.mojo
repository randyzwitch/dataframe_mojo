"""Extend ordered metadata with aligned numeric descriptors and a disjoint state tail."""
from .mixed_ordered_plan import MixedNumeric
from .accelerator.gpu.erased_input import NumericView
from .ordered_plan import ordered_tag


def pack_mixed_numeric(
    mut words: List[UInt64],
    numeric: MixedNumeric,
    inputs: List[NumericView],
    slots: Int,
    start: Int,
) raises -> Int:
    if not numeric.fields:
        return 0
    words[9] = UInt64(len(words))
    words[10] = UInt64(start)
    words.append(UInt64(len(numeric.fields)))
    var size = slots * numeric.stride
    words.append(UInt64(size))
    words.append(UInt64(numeric.stride))
    words.append(UInt64(numeric.float_words))
    for i in range(len(numeric.fields)):
        var slot = numeric.slots[i]
        ref value = inputs[slot]
        if (
            value.tag != ordered_tag(numeric.fields[i].dtype)
            or value.rows != Int(words[0])
            or value.bit_offset < 0
            or value.bit_offset > Int(UInt32.max) - value.rows
        ):
            raise Error(
                "Metal mixed input does not match its bound native view"
            )
        words.append(UInt64(slot) | (UInt64(numeric.offsets[i]) << 32))
        words.append(
            UInt64(value.tag)
            | (UInt64(value.nullable) << 2)
            | (UInt64(numeric.fields[i].needs_sum) << 3)
            | (UInt64(value.bit_offset) << 32)
        )
    return size
