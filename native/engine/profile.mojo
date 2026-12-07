"""Native entry points for profile."""
from dataframe._native import function_address
from dataframe.lazy_api import _ProfileEntry, _native_profile


@export
def dataframe_export_profile() abi("C") -> Int:
    var entry: _ProfileEntry = _native_profile
    return function_address(entry)
