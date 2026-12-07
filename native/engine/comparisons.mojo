"""Precompile the width-eight comparisons kernels."""
from dataframe._native import function_address
from dataframe.kernels.binary import (
    _impl_binary,
    _BinaryKernel,
    _COMPARISONS_OPS,
)


@export
def dataframe_export_comparisons(op: Int) abi("C") -> Int:
    comptime for i in range(len(_COMPARISONS_OPS)):
        if op == _COMPARISONS_OPS[i]:
            var target: _BinaryKernel = _impl_binary[_COMPARISONS_OPS[i], 8]
            return function_address(target)
    # Callers select from the same compile-time list.
    return 0
