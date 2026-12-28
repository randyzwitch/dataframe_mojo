# contract-group: execution.backends
from std.testing import assert_true, assert_equal
from dataframe import Column, Series, DataFrame, ListColumn, DataType, col, lit
from dataframe_metal.list_positions import (
    plan_list_position,
    execute_list_position,
)


# requires: metal
def test_metal_list_text_membership() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var rows: List[Series] = [
        Series("item", Column[String](["skip", "skip", "skip"])),
        Series("item", Column[String](["é", "", "é"])),
        Series("item", Column[String](["é", "", "e"], [False, True, True])),
        Series("item", Column[String](["é", "", "é"])),
    ]
    var source = Series(
        "x",
        ListColumn.from_lists(rows, DataType.STRING, [True, True, True, False]),
    )
    for array in [False, True]:
        var values = source.cast(
            DataType.array(DataType.STRING, 3)
        ) if array else source.copy()
        var frame = DataFrame([values^]).slice(1, 3)
        for probe in ["é", ""]:
            var has = (
                col("x")
                .arr()
                .contains(lit(probe)) if array else col("x")
                .list()
                .contains(lit(probe))
            )
            var count = (
                col("x")
                .arr()
                .count_matches(lit(probe)) if array else col("x")
                .list()
                .count_matches(lit(probe))
            )
            for expr in [has^, count^]:
                var query = frame.lazy().select(expr.alias("result"))
                assert_true(Bool(plan_list_position(query)))
                var direct = execute_list_position(query)[0].copy()
                assert_true(direct.item(2, "result").is_null())
                if direct.column("result").dtype() == DataType.BOOL:
                    assert_true(direct.item(0, "result").bool())
                    assert_equal(direct.item(1, "result").bool(), probe == "")
                else:
                    assert_equal(
                        direct.item(0, "result").uint32(),
                        UInt32(1 if probe == "" else 2),
                    )
                    assert_equal(
                        direct.item(1, "result").uint32(),
                        UInt32(1 if probe == "" else 0),
                    )
                var expected = query.collect(engine="cpu")
                assert_true(direct.equals(expected))
                var routed = query.profile(accelerator=runtime)
                assert_true(routed[0].equals(expected))
                assert_true(
                    routed[1].item(routed[1].height() - 1, "result_used").bool()
                )
                assert_true(expected.item(2, "result").is_null())
                ref report = routed[1]
                assert_true(
                    report.item(report.height() - 1, "result_device").string()
                    == "metal"
                )
                assert_true(
                    report.item(
                        report.height() - 1, "gpu_completed_launches"
                    ).int64()
                    > 0
                )
                var blank = frame.slice(0, 0)
                var empty = blank.lazy().select(expr.alias("result"))
                assert_true(
                    execute_list_position(empty)[0].equals(
                        empty.collect(engine="cpu")
                    )
                )
        assert_true(
            not plan_list_position(
                frame.lazy().select(col("x").list().contains(col("x")))
            )
        )
        assert_true(
            not plan_list_position(
                frame.lazy().select(
                    col("x").list().contains(lit(String("a") * 257))
                )
            )
        )
