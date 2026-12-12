"""Buffered JSON table writers with prepared chunk and nested-column cursors."""
from ..frame import DataFrame
from dataframe.json.decode import validate_json_dtype
from dataframe.json.value import json_quote
from dataframe.json.encode import JsonNode, prepare_json, emit_json


def _write(
    frame: DataFrame, path: String, array: Bool, buffer_size: Int
) raises:
    if buffer_size <= 0:
        raise Error("JSON buffer_size must be positive")
    var nodes = List[JsonNode]()
    var roots = List[Int]()
    var names = List[String]()
    for column in frame._columns:
        validate_json_dtype(column.dtype(), io=True)
        names.append(json_quote(column.name()) + ":")
        roots.append(prepare_json(nodes, column))
    with open(path, "w") as file:
        var buffer = List[UInt8](capacity=buffer_size)
        if array:
            buffer.append(91)
        for row in range(frame.height()):
            if array and row:
                buffer.append(44)
            buffer.append(123)
            for i in range(len(roots)):
                if i:
                    buffer.append(44)
                buffer.extend(names[i].as_bytes())
                emit_json(nodes, roots[i], row, buffer)
            buffer.append(125)
            if not array:
                buffer.append(10)
            if len(buffer) >= buffer_size:
                file.write(String(unsafe_from_utf8=buffer))
                buffer.clear()
        if array:
            buffer.append(93)
        if len(buffer):
            file.write(String(unsafe_from_utf8=buffer))


def write_ndjson(
    frame: DataFrame, path: String, *, buffer_size: Int = 65536
) raises:
    """Write UTF-8 objects, one per line, with bounded output buffering.

    Nested lists/structs retain nulls. Finite floats round-trip exactly;
    nonfinite floats become null. Temporal values are ISO 8601 strings,
    decimals exact strings, and binary/geometry bytes padded base64 strings.
    An explicit read schema restores logical dtypes that JSON cannot encode.
    """
    _write(frame, path, False, buffer_size)


def write_json(
    frame: DataFrame, path: String, *, buffer_size: Int = 65536
) raises:
    """Write a JSON array of objects using the same wire forms as NDJSON."""
    _write(frame, path, True, buffer_size)
