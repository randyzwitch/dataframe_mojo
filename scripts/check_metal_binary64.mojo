"""Compare production binary64 Metal projections with exact rational fixtures."""
from std.sys import argv
from std.testing import assert_equal, assert_true
from dataframe.expr import ADD, SUB, MUL, DIV
from dataframe_metal.accelerator.gpu.double_projection import project_binary64
from dataframe_metal.accelerator.gpu.query_scope import Scope


def main() raises:
    var args = argv()
    var left = List[UInt64]()
    var right = List[UInt64]()
    var expected = List[UInt64]()
    with open(args[1], "r") as source:
        for line in source.read().split("\n"):
            if not line:
                continue
            var parts = line.split(",")
            assert_equal(len(parts), 6)
            left.append(UInt64(Int(parts[0])))
            right.append(UInt64(Int(parts[1])))
            for i in range(2, 6):
                expected.append(UInt64(Int(parts[i])))
    var n = len(left)
    assert_true(n > 0)
    var scope = Scope()
    var ctx = scope.context()
    var a = ctx.enqueue_create_buffer[DType.uint64](n)
    var b = ctx.enqueue_create_buffer[DType.uint64](n)
    var output = ctx.enqueue_create_buffer[DType.uint64](n)
    var actual = List[UInt64](length=n, fill=0)
    ctx.enqueue_copy(a, left.unsafe_ptr())
    ctx.enqueue_copy(b, right.unsafe_ptr())
    var ops = [ADD, SUB, MUL, DIV]
    for i in range(len(ops)):
        ctx.enqueue_function[project_binary64](
            a,
            b,
            UInt32(n),
            Int32(ops[i]),
            output,
            grid_dim=(n + 255) // 256,
            block_dim=256,
        )
        ctx.enqueue_copy(actual.unsafe_ptr(), output)
        scope.synchronize()
        for j in range(n):
            var want = expected[j * 4 + i]
            if want == 0x7FF0000000000001:
                assert_true(actual[j] & 0x7FFFFFFFFFFFFFFF > 0x7FF0000000000000)
            else:
                assert_equal(
                    actual[j],
                    want,
                    String("fixture ", j, ", operation ", ops[i]),
                )
    print("Metal binary64 exact oracle passed", n * 4, "answers")
