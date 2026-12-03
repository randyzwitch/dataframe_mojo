"""Bounded cardinality hints for placement, never for the exact GPU answer."""
from .group_keys import sample_key_word
from dataframe.hash_bits import _splitmix64 as _mix
from std.bit import next_power_of_two
from std.memory import ArcPointer, bitcast
from dataframe.storage.dictionary_domain import DictionaryCodeMap
from dataframe import DataFrame, DataType
from .distinct_plan import DistinctPlan
from .accelerator.gpu.distinct_value import distinct_canonical
from .ordered_plan import ordered_tag


def cardinality_key(
    plan: DistinctPlan,
    frame: DataFrame,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
) raises -> String:
    # Sampling is a cost hint. Exhausted GPU tables always retry/fallback;
    # neither a sample nor its fingerprints determine any distinct count.
    var samples = min(frame.height(), 4096)
    if samples == 0:
        return ":distinct_cardinality=empty"
    var sets = List[Dict[UInt64, Bool]]()
    for _ in plan.fields:
        sets.append(Dict[UInt64, Bool]())
    var state = UInt64(0x51A7D153)
    for i in range(samples):
        state = state * 6364136223846793005 + 1442695040888963407
        var row = Int((state >> 16) % UInt64(frame.height()))
        if i < min(16, samples):
            row = i
        elif i >= samples - 16:
            row = frame.height() - (samples - i)
        var group = UInt64(0xCBF29CE484222325)
        if plan.keys:
            for key in range(len(plan.keys.value().names)):
                var value = frame.item(row, plan.keys.value().names[key])
                var bits = UInt64(0xD1B54A32D192ED03)
                if not value.is_null():
                    var integer = sample_key_word(
                        value, plan.keys.value().dtypes[key]
                    )
                    if mappings and mappings[key][].values:
                        ref mapping = mappings[key][]
                        var span = mapping.span(row)
                        var local = mapping.descriptors[span]
                        if integer < 0 or integer >= Int64(local >> 32):
                            raise Error(
                                "Dictionary code exceeds its local domain"
                            )
                        var start = Int(UInt32(local))
                        if start:
                            integer = Int64(
                                mapping.values[start - 1 + Int(integer)]
                            )
                    bits = bitcast[DType.uint64](integer) ^ 0xA24BAED4963EE407
                group = _mix(group ^ _mix(bits))
        for field in range(len(plan.fields)):
            ref definition = plan.fields[field]
            var value = frame.item(row, definition.column)
            var bits = UInt64(0)
            var present = not value.is_null()
            if present:
                if definition.dtype == DataType.INT64:
                    bits = bitcast[DType.uint64](value.int64())
                elif definition.dtype == DataType.FLOAT64:
                    bits = bitcast[DType.uint64](value.float64())
                elif definition.dtype == DataType.INT32:
                    bits = UInt64(bitcast[DType.uint32](value.int32()))
                elif definition.dtype == DataType.FLOAT32:
                    bits = UInt64(bitcast[DType.uint32](value.float32()))
                else:
                    bits = UInt64(value.bool())
                bits = distinct_canonical(
                    bits, UInt32(ordered_tag(definition.dtype))
                )
            var fingerprint = _mix(
                group
                ^ _mix(bits)
                ^ (
                    UInt64(0xA24BAED4963EE407) if present else UInt64(
                        0xD1B54A32D192ED03
                    )
                )
            )
            sets[field][fingerprint] = True
    var result = String()
    for values in sets:
        var count = len(values)
        if samples >= 256 and count * 4 >= samples * 3:
            result += ":distinct_cardinality=uncertain"
        else:
            var bucket = next_power_of_two(count)
            result += ":distinct_cardinality=" + String(bucket)
    return result^
