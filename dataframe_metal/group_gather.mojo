"""Recover first-seen group keys from the native input chunks."""
from dataframe import DataFrame, Series
from .group_finish import gather_native_key
from .group_keys import GroupKeys


def gather_group_keys(
    frame: DataFrame, keys: GroupKeys, first: List[UInt32], slots: List[Int]
) raises -> List[Series]:
    return gather_group_keys(frame, keys, Span(first), slots)


def gather_group_keys(
    frame: DataFrame, keys: GroupKeys, first: Span[UInt32, _], slots: List[Int]
) raises -> List[Series]:
    var indices = List[Int](capacity=len(slots))
    for slot in slots:
        indices.append(Int(first[slot]))
    var answer = List[Series](capacity=len(keys.names))
    for i in range(len(keys.names)):
        var source = frame.column(keys.names[i])
        answer.append(gather_native_key(source, indices))
    return answer^
