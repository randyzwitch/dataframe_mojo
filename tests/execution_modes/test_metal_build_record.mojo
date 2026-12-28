"""Pack projected Float32 features with optional field renaming."""
# contract-group: execution.backends
from std.testing import assert_true
from dataframe import Column, DataFrame, Series, col, as_struct
from dataframe_metal.build_record import record_fields, execute_record


# requires: metal
def test_metal_build_record() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var x = Series("x", Column[Float32]([1, -2, 3], [True, False, True]))
    var frame = DataFrame([x.copy()])
    var pack = as_struct(
        [col("x").abs().alias("a"), (col("x") * 2.0).alias("b")]
    )
    for expr in [pack.copy(), pack.struct().rename_fields(["u", "v"])]:
        var query = frame.lazy().select(expr.alias("record"))
        assert_true(len(record_fields(query)) == 2)
        var expected = query.collect(engine="cpu")
        assert_true(execute_record(query, False)[0].equals(expected))
        var routed = query.profile(accelerator=require_metal())
        assert_true(routed[0].equals(expected))
        ref report = routed[1]
        var last = report.height() - 1
        assert_true(report.item(last, "result_used").bool())
        assert_true(report.item(last, "result_device").string() == "metal")
        assert_true(report.item(last, "gpu_completed_launches").int64() >= 2)
        var blank = DataFrame([x.slice(0, 0)])
        var empty = blank.lazy().select(expr)
        assert_true(
            execute_record(empty, False)[0].equals(empty.collect(engine="cpu"))
        )
    var plain = as_struct([col("x"), col("x").abs().alias("b")])
    assert_true(not len(record_fields(frame.lazy().select(plain))))
