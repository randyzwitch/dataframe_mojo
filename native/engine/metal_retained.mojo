"""Native entry points for metal retained."""
from dataframe._native import function_address
from dataframe_metal.retained_placement import (
    _ExecuteRetainedEntry,
    _native_execute_retained,
)


@export
def dataframe_export_execute_retained() abi("C") -> Int:
    var entry: _ExecuteRetainedEntry = _native_execute_retained
    return function_address(entry)
