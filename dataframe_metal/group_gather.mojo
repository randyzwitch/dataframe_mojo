"""Recover first-seen group keys from the native input chunks."""
from dataframe import DataFrame, DataType, Series, StringColumn
from dataframe.storage.string import StringBuilder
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
        if source.dtype() == DataType.STRING:
            # Tickets are sorted by first occurrence. Read only the winning
            # labels, from their original dictionary owner and validity window.
            var labels = StringBuilder(len(indices))
            var at = 0
            var start = 0
            for part in source.chunks():
                var end = start + len(part)
                ref strings = part._data[StringColumn]
                while at < len(indices) and indices[at] < end:
                    labels._append_row(strings, indices[at] - start)
                    at += 1
                start = end
            if at != len(indices):
                raise Error("Dictionary group ticket exceeds its source")
            answer.append(Series(source.name(), labels^.finish()))
        else:
            answer.append(gather_native_key(source, indices))
    return answer^
