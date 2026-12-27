"""Materialize one checked Float32 expression per row."""
from max.gpu import global_idx
from std.memory import Pointer, bitcast
from .multi_reduce import Bytes
from .expression_value import expression_value


def materialize_expression(
    program: Pointer[UInt64, UntrackedOrigin[mut=False]],
    count: UInt32,
    rows: UInt32,
    values: Bytes,
    validity: Bytes,
    output: Pointer[Float32, MutUntrackedOrigin],
    status: Pointer[UInt8, MutUntrackedOrigin],
):
    var row = Int(global_idx.x)
    if row < Int(rows):
        var empty = Bytes.unsafe_dangling()
        var result = expression_value[True](
            program,
            Int(count),
            0,
            row,
            UInt32(2),
            True,
            values,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            validity,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
        )
        output[unsafe_offset=row] = bitcast[DType.float32](UInt32(result[0]))
        status[unsafe_offset=row] = UInt8(2) if result[2] else UInt8(result[1])
