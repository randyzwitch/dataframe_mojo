"""Native entry points for metal composition."""
from dataframe._native import function_address
from dataframe_metal.composition_reduce import (
    _ExecuteCompositionEntry,
    _impl_execute_composition,
)


@export
def dataframe_export_execute_composition() abi("C") -> Int:
    var entry: _ExecuteCompositionEntry = _impl_execute_composition
    return function_address(entry)
