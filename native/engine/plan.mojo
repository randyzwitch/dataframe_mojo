"""Native entry points for plan."""
from dataframe._native import function_address
from dataframe.lazy_api import _CollectEntry, _native_collect
from dataframe.lazy_api import _NewContextEntry, _impl_new_context


@export
def dataframe_export_collect() abi("C") -> Int:
    var entry: _CollectEntry = _native_collect
    return function_address(entry)


@export
def dataframe_export_new_context() abi("C") -> Int:
    var entry: _NewContextEntry = _impl_new_context
    return function_address(entry)
