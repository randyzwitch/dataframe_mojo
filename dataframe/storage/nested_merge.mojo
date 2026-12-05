"""Concatenate nested Arrow arrays once per level, including sliced children.

Gather child arrays first
and merge each child once. Repeated binary append recopies earlier batches.
"""
from dataframe.storage.column import Column, _append_validity
from dataframe.dtype import DataType, CategoricalDictionary, CODE_DTYPES
from dataframe.storage.nested import ListColumn, StructColumn
from dataframe.series import Series


def _child(parts: List[Series]) raises -> Series:
    if parts[0].dtype().is_categorical():
        var same = True
        for part in parts:
            if part.dtype() != parts[0].dtype():
                same = False
                break
        if not same:
            # Build the complete dictionary before remapping any codes.
            # Binary unions would repeatedly remap all earlier children.
            var dictionary = CategoricalDictionary()
            var seen = Dict[String, UInt32]()
            var length = 0
            for part in parts:
                parts[0]._check_metadata(part)
                length += len(part)
                var labels = part.dtype().dictionary()
                for i in range(len(labels[])):
                    var label = String(labels[].get(i))
                    if label not in seen:
                        if len(dictionary) > Int(UInt32.max):
                            raise Error(
                                "Categorical dictionary exceeds UInt32 codes"
                            )
                        seen[label] = UInt32(len(dictionary))
                        dictionary.append(label)
            var target = DataType.categorical(dictionary^, distinct=True)
            var codes = List[UInt32](capacity=length)
            var bits = List[UInt8](capacity=(length + 7) // 8)
            var rows = 0
            for part in parts:
                var flat = part.rechunk() if part.is_chunked() else part.copy()
                var labels = part.dtype().dictionary()
                var mapping = List[UInt32](capacity=len(labels[]))
                for i in range(len(labels[])):
                    mapping.append(seen[String(labels[].get(i))])
                comptime for k in range(len(CODE_DTYPES)):
                    comptime C = CODE_DTYPES[k]
                    if flat._data.isa[Column[Scalar[C]]]():
                        rows = _append_codes(
                            codes,
                            bits,
                            rows,
                            flat._data[Column[Scalar[C]]],
                            mapping,
                        )
            var result = Series(
                parts[0].name(), Column[UInt32](values=codes^, bits=bits^)
            ).with_dtype(target)
            result._field_metadata = parts[0]._field_metadata
            return result^
    return Series._from_chunks(parts).rechunk()


def _append_codes[
    C: DType
](
    mut codes: List[UInt32],
    mut bits: List[UInt8],
    rows: Int,
    column: Column[Scalar[C]],
    mapping: List[UInt32],
) -> Int:
    """Append one part's codes, stored at any code width, renumbered into
    the merged dictionary; returns the new row count."""
    for row in range(len(column)):
        codes.append(
            mapping[Int(column._get(row))] if column._valid(row) else UInt32(0)
        )
    _append_validity(bits, rows, column._bits[], column._offset, len(column))
    return rows + len(column)


def concatenate_nested(parts: List[Series]) raises -> Series:
    var length = 0
    for part in parts:
        length += len(part)
    var bits = List[UInt8](capacity=(length + 7) // 8)
    var rows = 0
    if parts[0].dtype().is_struct():
        var fields = List[Series]()
        var count = parts[0]._data[StructColumn].field_count()
        for i in range(count):
            var children = List[Series](capacity=len(parts))
            for part in parts:
                children.append(part._data[StructColumn].field(i))
            fields.append(_child(children))
        for part in parts:
            ref column = part._data[StructColumn]
            _append_validity(
                bits, rows, column._bits[], column._offset, len(column)
            )
            rows += len(column)
        return Series(
            parts[0].name(), StructColumn(fields^, bits^, length=length)
        )
    var offsets = List[Int64](capacity=length + 1)
    offsets.append(0)
    var children = List[Series](capacity=len(parts))
    var total = Int64(0)
    for part in parts:
        ref column = part._data[ListColumn]
        var begin = column._start(0)
        var end = column._start(len(column))
        children.append(column.child().slice(begin, end - begin))
        for row in range(len(column)):
            var size = Int64(column._physical_count(row))
            if size > Int64.max - total:
                raise Error("Concatenated list child length overflows")
            total += size
            offsets.append(total)
        _append_validity(
            bits, rows, column._bits[], column._offset, len(column)
        )
        rows += len(column)
    var child = _child(children)
    var result = Series(parts[0].name(), ListColumn(offsets^, child^, bits^))
    if result.dtype() != parts[0].dtype():
        # An array keeps its width: every part held it already.
        return result.with_dtype(parts[0].dtype())
    return result^
