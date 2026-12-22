"""Minimal C ABI used by the Arrow SQL notebook."""
from std.collections import Dict
from std.memory import Allocation, Layout, Pointer, alloc, dealloc
from dataframe import DataFrame, import_arrow, export_arrow, sql


@export
def import_batch(array: Int, schema: Int, copy: Int) abi("C") -> Int:
    try:
        var frame = import_arrow(array, schema, copy=Bool(copy))
        var handle = alloc(Layout[DataFrame](length=1)).unsafe_leak()
        handle.unsafe_write(frame^)
        return Int(handle)
    except error:
        print("Arrow import:", error)
        return 0


@export
def query_batch(
    handle: Int, query: Int, array: Int, schema: Int
) abi("C") -> Int:
    try:
        var frame = Pointer[DataFrame, MutAnyOrigin](unsafe_from_address=handle)
        var text = String(
            unsafe_from_utf8_ptr=Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=query
            )
        )
        var tables = Dict[String, DataFrame]()
        tables["sales"] = frame[].copy()
        var answer = sql(text, tables).collect(engine="cpu")
        export_arrow(answer, array, schema)
        return 0
    except error:
        print("SQL query:", error)
        return 1


@export
def release_batch(handle: Int) abi("C"):
    var pointer = Pointer[DataFrame, MutUntrackedOrigin](
        unsafe_from_address=handle
    )
    _ = pointer.unsafe_take_pointee()
    dealloc(
        Allocation[DataFrame](
            unsafe_owned_ptr=pointer, layout=Layout[DataFrame](length=1)
        )
    )
