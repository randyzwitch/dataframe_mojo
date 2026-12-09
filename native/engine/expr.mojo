"""Native entry points for expr."""
from dataframe._native import function_address
from dataframe.execution import _EvaluateEntry, _native_evaluate


@export
def dataframe_export_evaluate() abi("C") -> Int:
    var entry: _EvaluateEntry = _native_evaluate
    return function_address(entry)
