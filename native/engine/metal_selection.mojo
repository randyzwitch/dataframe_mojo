"""Native entry points for metal selection."""
from dataframe._native import function_address
from dataframe_metal.handoff import _ExecuteTimedEntry, _impl_execute_timed


@export
def dataframe_export_execute_timed() abi("C") -> Int:
    var entry: _ExecuteTimedEntry = _impl_execute_timed
    return function_address(entry)
