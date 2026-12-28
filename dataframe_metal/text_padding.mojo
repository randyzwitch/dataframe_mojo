"""Checked assembly of bounded Metal string padding results."""
from dataframe import Series, StringColumn
from dataframe.text.bytes import _Bytes
from dataframe.storage.column import _copy_validity
from .accelerator.gpu.query_scope import checked_add, checked_mul


def assemble_padding(
    column: StringColumn,
    name: String,
    start: Int,
    descriptors: List[Int64],
    fill: String,
    at_end: Bool,
    width: Int,
) raises -> Series:
    var rows = len(descriptors)
    var source = _Bytes(column)
    var unit = fill.as_bytes()
    var ends = List[Int64](capacity=rows + 1)
    ends.append(0)
    var total = 0
    for i in range(rows):
        if column._valid(start + i):
            var row = source.get(start + i)
            var missing = Int(descriptors[i] >> 1)
            var sign = Int(descriptors[i] & 1)
            if missing < 0 or missing > width or sign > len(row):
                raise Error("Invalid Metal padding descriptor")
            var added = checked_mul(missing, len(unit))
            total = checked_add(total, checked_add(len(row), added))
        ends.append(Int64(total))
    var bytes = List[UInt8](capacity=total)
    for i in range(rows):
        if not column._valid(start + i):
            continue
        var row = source.get(start + i)
        var prefix = len(row) if at_end else Int(descriptors[i] & 1)
        bytes.extend(row[:prefix])
        for _ in range(Int(descriptors[i] >> 1)):
            bytes.extend(unit)
        bytes.extend(row[prefix : len(row)])
    var bits = _copy_validity(
        column._bits[], column.validity_offset() + start, rows
    )
    return Series(
        name,
        StringColumn(bytes=bytes^, offsets=ends^, bits=bits^, length=rows),
    )
