"""Native entry points for metal reductions."""
from dataframe._native import function_address
from dataframe_metal.handoff import (
    _ExecuteOnDeviceEntry,
    _impl_execute_on_device,
)


@export
def dataframe_export_execute_on_device() abi("C") -> Int:
    var entry: _ExecuteOnDeviceEntry = _impl_execute_on_device
    return function_address(entry)
