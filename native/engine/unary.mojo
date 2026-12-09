"""Precompile the width-eight unary kernels."""
from dataframe._native import function_address
from dataframe.kernels.binary import _impl_unary, _UnaryKernel, _UNARY_OPS


@export
def dataframe_export_unary(op: Int) abi("C") -> Int:
    comptime for i in range(len(_UNARY_OPS)):
        if op == _UNARY_OPS[i]:
            var target: _UnaryKernel = _impl_unary[_UNARY_OPS[i], 8]
            return function_address(target)
    # Callers select from the same compile-time list.
    return 0
