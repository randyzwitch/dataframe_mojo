"""Internal comparison of owned Arrow C field metadata (arbitrary bytes)."""
from dataframe.storage.endian import read_scalar
from std.sys import Endian
from std.memory import ArcPointer


def _length(data: List[UInt8], mut at: Int) -> Int:
    var result = read_scalar[DType.uint32, Endian.little](Span(data), at)
    at += 4
    return Int(result)


def _entries(data: List[UInt8]) -> List[List[UInt8]]:
    var at = 0
    var count = _length(data, at)
    var result = List[List[UInt8]](capacity=count)
    for _ in range(count):
        var start = at
        var size = _length(data, at)
        at += size
        size = _length(data, at)
        at += size
        var entry = List[UInt8](capacity=at - start)
        for i in range(start, at):
            entry.append(data[i])
        result.append(entry^)
    return result^


def _equal_metadata(left: List[UInt8], right: List[UInt8]) -> Bool:
    # Pair order is not significant; duplicate pairs retain their multiplicity.
    if len(left) != len(right):
        return False
    var a = _entries(left)
    var b = _entries(right)
    if len(a) != len(b):
        return False
    var used = List[Bool](length=len(b), fill=False)
    for entry in a:
        var found = False
        for j in range(len(b)):
            if used[j] or len(entry) != len(b[j]):
                continue
            var equal = True
            for k in range(len(entry)):
                if entry[k] != b[j][k]:
                    equal = False
                    break
            if equal:
                used[j] = True
                found = True
                break
        if not found:
            return False
    return True


def _key_is(entry: List[UInt8], key: String) -> Bool:
    var pos = 0
    var size = _length(entry, pos)
    if size != key.byte_length():
        return False
    for i in range(size):
        if entry[pos + i] != key.as_bytes()[i]:
            return False
    return True


def _has_key(data: List[UInt8], key: String) -> Bool:
    for entry in _entries(data):
        if _key_is(entry, key):
            return True
    return False


def _has_extension_name(data: List[UInt8]) -> Bool:
    for entry in _entries(data):
        if _key_is(entry, "ARROW:extension:name"):
            return True
    return False


def _without_extensions(
    data: Optional[ArcPointer[List[UInt8]]],
) -> Optional[ArcPointer[List[UInt8]]]:
    return _without_keys(
        data, ["ARROW:extension:name", "ARROW:extension:metadata"]
    )


def _without_keys(
    data: Optional[ArcPointer[List[UInt8]]], keys: List[String]
) -> Optional[ArcPointer[List[UInt8]]]:
    """The metadata without the entries under `keys`; None when nothing
    is left."""
    if not data:
        return None
    var result = List[UInt8](length=4, fill=0)
    var count = 0
    for entry in _entries(data.value()[]):
        var dropped = False
        for key in keys:
            dropped = dropped or _key_is(entry, key)
        if dropped:
            continue
        result.extend(entry.copy())
        count += 1
    if count == 0:
        return None
    var bytes = UInt32(count).as_bytes[endian=Endian.little]()
    for i in range(4):
        result[i] = bytes[i]
    return ArcPointer(result^)


def _append_metadata(mut target: List[UInt8], extra: List[UInt8]):
    var pos = 0
    var count = _length(target, pos)
    pos = 0
    count += _length(extra, pos)
    var bytes = UInt32(count).as_bytes[endian=Endian.little]()
    for i in range(4):
        target[i] = bytes[i]
    for i in range(4, len(extra)):
        target.append(extra[i])
