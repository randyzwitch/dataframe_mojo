"""Native entry points for casts."""
from dataframe._native import function_address
from dataframe.kernels.cast import _CastSeriesEntry, _impl_cast_series


@export
def dataframe_export_cast_series() abi("C") -> Int:
    var entry: _CastSeriesEntry = _impl_cast_series
    return function_address(entry)
