"""Native entry points for metal group."""
from dataframe._native import function_address
from dataframe_metal.group_reduce import (
    _ExecuteGroupedEntry,
    _impl_execute_grouped,
)
from dataframe_metal.fractional_mean_reduce import (
    _ExecuteFractionalMeansEntry,
    _impl_execute_fractional_means,
)


@export
def dataframe_export_execute_grouped() abi("C") -> Int:
    var entry: _ExecuteGroupedEntry = _impl_execute_grouped
    return function_address(entry)


@export
def dataframe_export_execute_fractional_means() abi("C") -> Int:
    var entry: _ExecuteFractionalMeansEntry = _impl_execute_fractional_means
    return function_address(entry)
