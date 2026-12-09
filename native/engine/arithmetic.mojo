"""Precompile the width-eight arithmetic kernels."""
from dataframe._native import function_address
from dataframe.kernels.binary import (
    _impl_binary,
    _BinaryKernel,
    _ARITHMETIC_OPS,
)


@export
def dataframe_export_arithmetic(op: Int) abi("C") -> Int:
    comptime for i in range(len(_ARITHMETIC_OPS)):
        if op == _ARITHMETIC_OPS[i]:
            var target: _BinaryKernel = _impl_binary[_ARITHMETIC_OPS[i], 8]
            return function_address(target)
    # Callers select from the same compile-time list.
    return 0
