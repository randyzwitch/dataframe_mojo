"""Stable row filters on native windows and shared row-ticket gathering."""
# contract-group: execution.backends
from std.memory import ArcPointer
from std.testing import assert_equal, assert_false, assert_raises, assert_true
from dataframe import Column, DataFrame, DataType, Series, col, lit
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.row_filter_plan import (
    plan_row_filter,
    row_filter_layout_keys,
)
from dataframe_metal.row_selection import gather_row_tickets


def _ticks(dtype: DataType) raises -> DataFrame:
    return DataFrame(
        [
            Series("id", Column[Int32]([0, 1, 2, 3])),
            Series(
                "t",
                Column[Int64](
                    [99, 0, 3, 2, 1], [True, True, False, True, True]
                ),
            )
            .slice(1, 4)
            .with_dtype(dtype),
        ]
    )


def test_metal_row_filter_accepts_only_exactly_typed_temporal_literals() raises:
    var frame = _ticks(DataType.datetime("ms", "UTC"))
    for invalid in [
        lit(Int64(1)),
        lit(Int64(1), DataType.datetime("us", "UTC")),
        lit(Int64(1), DataType.datetime("ms", "America/New_York")),
        lit(Int64(1), DataType.DATE),
    ]:
        assert_false(
            Bool(plan_row_filter(frame.lazy().filter(col("t") >= invalid)))
        )


# requires: metal
def test_metal_row_filter_executes_typed_temporal_literal_with_nulls() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.row_filter_reduce import execute_row_filter

    _ = require_metal()
    for dtype in [
        DataType.DATE,
        DataType.datetime("ms", "UTC"),
        DataType.duration("ms"),
        DataType.TIME,
    ]:
        var frame = _ticks(dtype)
        var bound = lit(Int64(1), dtype)
        var query = frame.lazy().filter(col("t") >= bound)
        assert_true(Bool(plan_row_filter(query)))
        var expected = frame.take([2, 3])
        for mapped in [True, False]:
            assert_true(execute_row_filter(query, mapped)[0].equals(expected))
        var negated = frame.lazy().filter(~(col("t") >= bound))
        assert_true(execute_row_filter(negated)[0].equals(frame.take([0])))


def test_metal_row_filter_admission_and_result_work() raises:
    var first = DataFrame(
        [
            Series("v", Column[Int32]([1, 2, 3])),
            Series("s", Column[String](["abc", "def", "ghi"])),
        ]
    )
    var second = DataFrame(
        [
            Series("v", Column[Int32]([-1, -2, -3])),
            Series("s", Column[String](["abc", "def", "ghi"])),
        ]
    )
    var third = DataFrame(
        [
            Series("v", Column[Int32]([1, 2, 3])),
            Series(
                "s",
                Column[String](
                    [
                        "a long string to gather",
                        "another value to gather",
                        "a payload over sixteen bytes",
                    ]
                ),
            ),
        ]
    )
    var q = first.lazy().filter(col("v") > 0)
    var named = q.select_exprs(
        [col("s").alias("label"), col("v").alias("value")]
    )
    var p = plan_row_filter(named)
    assert_true(Bool(p))
    assert_equal(p.value().sources, [String("s"), String("v")])
    assert_equal(p.value().outputs, [String("label"), String("value")])
    var layout = row_filter_layout_keys(q)
    assert_true(Bool(layout[0]))
    assert_false(
        layout[0]
        == row_filter_layout_keys(second.lazy().filter(col("v") > 0))[0]
    )
    assert_false(
        layout[0]
        == row_filter_layout_keys(third.lazy().filter(col("v") > 0))[0]
    )
    assert_false(Bool(plan_row_filter(q.select(col("v").sum()))))
    assert_false(Bool(plan_row_filter(q.select(col("v") + 1))))
    assert_false(Bool(plan_row_filter(first.lazy().select(["s"]))))
    assert_false(Bool(plan_row_filter(first.lazy().filter(col("s").is_null()))))
    var retained = q.copy()
    retained._plan._nodes[0].set_scan_projection(["v"])
    var reference = first.select(["v"]).lazy().filter(col("v") > 0)
    assert_true(Bool(plan_row_filter(retained)))
    assert_equal(
        row_filter_layout_keys(retained), row_filter_layout_keys(reference)
    )
    # Direct handoff cannot bypass scan semantics by reading backing columns.
    var projected = q.copy()
    projected._plan._nodes[0].set_scan_projection(["s"])
    assert_false(Bool(plan_row_filter(projected)))
    var failed = q.copy()
    failed._plan._nodes[0].source_failure = "failed test source"
    assert_false(Bool(plan_row_filter(failed)))


def test_metal_row_filter_declines_repeating_predicate_validity() raises:
    from dataframe.storage.boolean import BoolColumn
    from dataframe.storage.buffer import _Buffer

    var ids = Column[Int32]([1, 0, 7, 2, 3, 5, 8, 9, 4])
    var mask = BoolColumn(
        [True, False, True, False, False, False, True, True, False]
    )
    var nulls = _Buffer[UInt8].repeating(UInt8(0), 2)
    var partial = Column[Int32]._from_buffers(ids._data, nulls, 0, 9)
    var partial_bool = BoolColumn._from_buffers(mask._data, nulls, 0, 9)
    assert_false(partial.is_constant())
    assert_false(partial_bool.is_constant())
    var frame = DataFrame(
        [Series("id", ids^), Series("n", partial^), Series("b", partial_bool^)]
    )
    ref bitmap = nulls[].repeat.value()[]
    assert_false(bitmap.is_filled())
    for pred in [col("n") > 0, col("id") == col("n"), col("b")]:
        var q = frame.lazy().filter(pred)
        assert_false(Bool(plan_row_filter(q)))
        assert_false(Bool(row_filter_layout_keys(q)[0]))
        assert_false(bitmap.is_filled())
    # The compact bitmap is admissible on a host-only output column.
    var output_only = frame.lazy().filter(col("id") > 3).select(["n", "b"])
    assert_true(Bool(plan_row_filter(output_only)))
    assert_true(Bool(row_filter_layout_keys(output_only)[0]))
    assert_false(bitmap.is_filled())


def test_metal_row_filter_bounds_window_metadata_without_large_buffers() raises:
    from dataframe_metal.row_filter_reduce import _predicate_window_fits

    # Zero-column frames can express the row limit without allocating values.
    var limit = Int(Int32.max)
    var below = DataFrame(List[Series](), height=limit - 1)
    var full = DataFrame(List[Series](), height=limit)
    assert_true(Bool(plan_row_filter(below.lazy().filter(lit(True)))))
    assert_false(Bool(plan_row_filter(full.lazy().filter(lit(True)))))
    # A second row at (max - 1) is valid. Starting one bit later wraps _valid.
    var last = Int(UInt32.max)
    var bytes = (last + 1) // 8
    assert_true(_predicate_window_fits(2, 1, True, last - 1, 0, 16, bytes))
    assert_false(_predicate_window_fits(2, 1, True, last, 0, 16, bytes))
    assert_false(_predicate_window_fits(2, 1, True, last - 1, 0, 16, bytes - 1))
    assert_false(_predicate_window_fits(2, 1, True, 0, 0, 15, 1))
    assert_true(_predicate_window_fits(2, 3, False, 0, 7, 2, 0))
    assert_false(_predicate_window_fits(2, 3, False, 0, 7, 1, 0))
    assert_false(_predicate_window_fits(2, 3, False, 0, 8, 2, 0))


def test_metal_gather_layout_does_not_expand_repeating_string_views() raises:
    from dataframe.storage.string import StringColumn
    from dataframe_metal.row_selection_layout import gather_layout

    for label in [
        String("x"),
        String("long external payload that exceeds the inline extent"),
    ]:
        var col = Series("s", Column[String]([label.copy()]))._broadcast(
            1_000_003
        )
        ref string = col._data[StringColumn]
        assert_true(string.is_constant())
        ref held = string._view_storage.value()._views[].repeat.value()[]
        assert_false(held.is_filled())
        var frame = DataFrame([col.copy()])
        assert_true(Bool(gather_layout(frame, frame.columns())[0]))
        assert_false(held.is_filled())


def test_metal_row_tickets_restore_arbitrary_output_order_and_validate_bounds() raises:
    var frame = DataFrame(
        [
            Series("v", Column[Int32]([10, 20, 30])),
            Series("s", Column[String](["a", "b", "c"])),
        ]
    )
    var all_rows: List[UInt32] = [0, 1, 2]
    var selected = gather_row_tickets(frame, all_rows, True)
    assert_true(selected.equals(frame))
    for name in frame.columns():
        assert_true(selected.column(name)._same_view_as(frame.column(name)))
    var ranked: List[UInt32] = [2, 0, 1]
    assert_true(
        gather_row_tickets(frame, ranked, False).equals(frame.take([2, 0, 1]))
    )
    with assert_raises(contains="bounds or order"):
        _ = gather_row_tickets(frame, ranked, True)
    with assert_raises(contains="bounds or order"):
        _ = gather_row_tickets(frame, [UInt32(3)], False)


def test_metal_row_tickets_gather_chunked_and_nullable_payloads() raises:
    from tests.support.group_strategy_reference import ScopedEnvironment

    var workers = ScopedEnvironment("DATAFRAME_THREADS", "4")
    var numbers = List[Int64]()
    var valid = List[Bool]()
    var labels = List[String]()
    var bits = List[Bool]()
    var ranked = List[UInt32]()
    var expected = List[Int]()
    var rows = 70_003
    for i in range(rows):
        numbers.append(Int64(i))
        valid.append(i % 11 != 0)
        labels.append("row-" + String(i % 19))
        bits.append(i % 2 != 0)
        var row = (rows - 1 - i) // 2
        ranked.append(UInt32(row))
        expected.append(row)
    var n = Series("n", Column[Int64](numbers^, valid))
    var s = Series("s", Column[String](labels^, valid))
    var b = Series("b", Column[Bool](bits^, valid))
    var frame = DataFrame(
        [
            Series._from_chunks(
                [n.slice(0, 19517), n.slice(19517, rows - 19517)]
            ),
            Series._from_chunks([s.slice(0, 23), s.slice(23, rows - 23)]),
            b^,
        ]
    )
    assert_true(
        gather_row_tickets(frame, ranked, False).equals(frame.take(expected))
    )
    var sparse: List[UInt32] = [UInt32(rows - 1), 24, 0, 24]
    assert_true(
        gather_row_tickets(frame, sparse, False).equals(
            frame.take([rows - 1, 24, 0, 24])
        )
    )
    var ordered = List[UInt32]()
    var kept = List[Int]()
    for row in range(19521):
        ordered.append(UInt32(row))
        kept.append(row)
    var selected = gather_row_tickets(frame, ordered, True)
    assert_true(selected.equals(frame.take(kept)))
    assert_true(
        selected.column("n").chunks()[0]._same_view_as(n.slice(0, 19517))
    )
    assert_equal(gather_row_tickets(frame, List[UInt32](), True).height(), 0)
    var no_columns = DataFrame(List[Series](), height=5)
    assert_equal(
        gather_row_tickets(no_columns, [UInt32(3), 1], False).height(), 2
    )
    with assert_raises(contains="bounds or order"):
        _ = gather_row_tickets(frame, [UInt32(1), 1], True)
    _ = workers^


# requires: metal
def test_metal_row_filter_preserves_tickets_across_nullable_windows() raises:
    from tests.support.metal_outcomes import require_metal
    from tests.execution_modes.test_metal_float64_selection import _chunks
    from dataframe_metal.row_filter_reduce import execute_row_filter

    _ = require_metal()
    var n = 1037
    var a = List[Int32]()
    var b = List[Int64]()
    var av = List[Bool]()
    var bv = List[Bool]()
    var id = List[Int64]()
    var s = List[String]()
    var sv = List[Bool]()
    var keep = List[Int]()
    var projected_keep = List[Int]()
    for i in range(n):
        a.append(Int32(i % 7))
        b.append(Int64(i % 11))
        av.append(i % 17 != 0)
        bv.append(i % 13 != 0)
        id.append(Int64(i))
        s.append("payload-" + String(i % 19))
        sv.append(i % 5 != 0)
        if i % 7 >= 3 and av[i]:
            projected_keep.append(i)
        if i % 7 >= 3 and i % 11 < 7 and av[i] and bv[i]:
            keep.append(i)
    var frame = DataFrame(
        [
            _chunks[DType.int32]("a", a, av, 291),
            _chunks[DType.int64]("b", b, bv, 516),
            Series("id", Column[Int64](id^)),
            Series("s", Column[String](s^, sv)),
        ]
    )
    var q = (
        frame.lazy()
        .filter(col("a") >= 3)
        .filter(col("b") < 7)
        .select_exprs([col("s").alias("label"), col("id")])
    )
    var expected = DataFrame(
        [frame.column("s").rename("label"), frame.column("id")]
    ).take(keep)
    assert_true(q.collect(engine="cpu").equals(expected))
    from dataframe_metal.value_program_metadata import predicate_words

    var width = 2 + predicate_words(plan_row_filter(q).value().predicate)
    for mapped in [True, False]:
        var obs = ArcPointer(DeviceObservation())
        q._plan._device_observation = obs
        var gpu = execute_row_filter(q, mapped)
        assert_true(gpu[0].equals(expected))
        assert_true(obs[].launches.load() >= 3)
        assert_equal(obs[].completed_launches.load(), obs[].launches.load())
        assert_equal(
            obs[].download_bytes.load(),
            Int64(4 * ((n + 255) // 256 + len(keep))),
        )
        # Retained independent windows only upload descriptors and prefix offsets.
        var metadata = Int64(
            8 * width * (3 if mapped else 1) + 4 * ((n + 255) // 256)
        )
        if mapped:
            assert_equal(obs[].upload_bytes.load(), metadata)
        else:
            assert_true(obs[].upload_bytes.load() >= metadata + Int64(n * 12))

    var projected = frame.lazy().filter(col("a") >= 3)
    projected._plan._nodes[0].set_scan_projection(["id", "a"])
    var projected_expected = frame.select(["id", "a"]).take(projected_keep)
    assert_true(Bool(plan_row_filter(projected)))
    for mapped in [True, False]:
        assert_true(
            execute_row_filter(projected, mapped)[0].equals(projected_expected)
        )


# requires: metal
def test_metal_row_filter_all_none_and_empty_preserve_payload_schema() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.row_filter_reduce import execute_row_filter

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("i", Column[Int32]([2, 0, 5], [True, False, True])),
            Series("v", Column[String](["red", "green", "blue"])),
        ]
    )
    for expr in [lit(True), lit(False), col("i").is_null(), col("i") > 99]:
        var q = frame.lazy().filter(expr)
        var cpu = q.collect(engine="cpu")
        var gpu = execute_row_filter(q)
        assert_true(gpu[0].equals(cpu))
        var empty = frame.clear().lazy().filter(expr)
        assert_true(execute_row_filter(empty)[0].equals(frame.clear()))


# requires: metal
def test_metal_filter_device_offsets_and_budget() raises:
    from dataframe_metal.accelerator.gpu.query_scope import Scope
    from dataframe_metal.row_selection import compact_row_flags

    # A partial final block, with the first and last row selected.
    var rows = 65537
    var flags = List[UInt32](length=rows, fill=0)
    var expected = List[UInt32]()
    for i in range(0, rows, 8):
        flags[i] = UInt32(7)
        expected.append(UInt32(i))
    var blocks = (rows + 255) // 256
    for tight in [False, True]:
        var stats = ArcPointer(DeviceObservation())
        var budget = 4 * (blocks + len(expected)) if tight else -1
        var scope = Scope(budget=budget, observation=stats)
        var ctx = scope.context()
        var device = ctx.enqueue_create_buffer[DType.uint32](rows)
        ctx.enqueue_copy(device, flags.unsafe_ptr())
        ctx.synchronize()
        var tickets = compact_row_flags(
            ctx, scope, device, rows, device_scan=True
        )
        assert_equal(tickets, expected)
        assert_equal(scope.info()[0], 0)
        assert_equal(stats[].waits.load(), Int64(2))
        assert_equal(
            stats[].upload_bytes.load(), Int64(4 * blocks if tight else 0)
        )
        assert_equal(
            stats[].download_bytes.load(),
            Int64(4 * len(expected) + (4 * blocks if tight else 8)),
        )


# requires: metal
def test_metal_packed_filter_word_boundaries() raises:
    from dataframe_metal.row_filter_reduce import execute_row_filter
    from tests.support.metal_outcomes import require_metal
    from tests.execution_modes.test_metal_float64_selection import _chunks

    _ = require_metal()
    for n in [31, 32, 33, 255, 256, 257, 511, 513]:
        var ids = List[Int64]()
        var valid = List[Bool]()
        var expected = List[Int]()
        for i in range(n):
            ids.append(Int64(i))
            valid.append(i % 9 != 0)
            if valid[i] and i >= 2 and i < n - 1:
                expected.append(i)
        var frame = DataFrame(
            [
                _chunks[DType.int64]("a", ids, valid, 3),
                _chunks[DType.int64]("b", ids, valid, n - 2),
            ]
        )
        var q = frame.lazy().filter(col("a") >= 2).filter(col("b") < (n - 1))
        assert_true(
            execute_row_filter(q, packed=True)[0].equals(frame.take(expected))
        )

    var dense = DataFrame(
        [Series("v", Column[Int64](List[Int64](length=65537, fill=1)))]
    )
    var selected = dense.lazy().filter(col("v") > 0)
    var obs = ArcPointer(DeviceObservation())
    selected._plan._device_observation = obs
    assert_true(
        execute_row_filter(selected, False, packed=True)[0].equals(dense)
    )
    selected._plan._device_memory_limit = Int(obs[].peak_reserved_bytes.load())
    assert_true(execute_row_filter(selected, False)[0].equals(dense))
    from std.testing import assert_raises

    with assert_raises():
        _ = execute_row_filter(selected, False, packed=False)


# requires: metal
def test_metal_row_filter_bounds_predicate_windows_under_device_budget() raises:
    from tests.support.metal_outcomes import require_metal
    from dataframe_metal.row_filter_reduce import execute_row_filter

    _ = require_metal()
    var values = List[Int64]()
    var valid = List[Bool]()
    var payload = List[String]()
    var expected = List[Int]()
    for i in range(5_003):
        values.append(Int64(i % 23))
        valid.append(i % 11 != 0)
        payload.append("row-" + String(i))
        if valid[i] and values[i] >= 9:
            expected.append(i)
    var frame = DataFrame(
        [
            Series("x", Column[Int64](values^, valid)),
            Series("payload", Column[String](payload^)),
        ]
    )
    var query = frame.lazy().filter(col("x") >= 9).select(["payload"])
    var result = DataFrame([frame.column("payload")]).take(expected)
    for mapped in [False, True]:
        var obs = ArcPointer(DeviceObservation())
        query._plan._device_observation = obs
        query._plan._device_memory_limit = 8192
        var actual, _ = execute_row_filter(query, mapped)
        assert_true(actual.equals(result))
        assert_true(0 < obs[].peak_reserved_bytes.load() <= 8192)
    query._plan._device_memory_limit = 2
    with assert_raises(contains="memory budget"):
        _ = execute_row_filter(query, False)


# requires: metal
def test_metal_dictionary_label_predicates_preserve_rows_and_nulls() raises:
    from dataframe import DataType, Expr, StringColumn
    from dataframe.storage.string import StringCodes
    from dataframe.dtype import CategoricalDictionary
    from dataframe.categorical import decode
    from dataframe_metal.row_filter_reduce import execute_row_filter
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var labels = CategoricalDictionary()
    labels.append("élan")
    labels.append("beta")
    labels.append("éclair")
    labels.append("élan")
    var dtype = DataType.categorical(labels^)
    var codes = Series(
        "k",
        Column[UInt32](
            [UInt32(2), 1, 3, 0, 2, 1], [True, True, True, False, True, True]
        ),
    ).with_dtype(dtype)
    var ids = Series("id", Column[Int32]([1, 2, 3, 4, 5]))
    for category in [True, False]:
        var key = codes.copy() if category else decode(codes)
        if not category:
            var raw = (
                DataFrame([key.copy()])
                .lazy()
                .filter(col("k").str().starts_with("é"))
            )
            assert_false(Bool(plan_row_filter(raw)))
            key._data[StringColumn]._codes = ArcPointer(
                StringCodes(codes._data[Column[UInt32]]._data, dtype)
            )
        var frame = DataFrame([key.slice(1, 5), ids.copy()])
        var expressions = List[Expr]()
        if category:
            expressions.append(col("k").cat().starts_with("é"))
            expressions.append(~col("k").cat().ends_with("a"))
            expressions.append(col("k").cat().starts_with("missing"))
        else:
            expressions.append(col("k").str().starts_with("é"))
            expressions.append(~col("k").str().ends_with("a"))
            expressions.append(col("k").str().contains("cl", literal=True))
            assert_false(
                Bool(
                    plan_row_filter(
                        frame.lazy().filter(col("k").str().contains("a.*"))
                    )
                )
            )
        for pred in expressions:
            var q = frame.lazy().filter(pred)
            var expected = q.collect(engine="cpu")
            assert_true(Bool(plan_row_filter(q)))
            var observed = ArcPointer(DeviceObservation())
            q._plan._device_observation = observed
            for mapped in [True, False]:
                assert_true(execute_row_filter(q, mapped)[0].equals(expected))
            assert_true(observed[].completed_launches.load() > 0)
            assert_true(
                Bool(plan_row_filter(frame.clear().lazy().filter(pred)))
            )
            var routed = q.profile(accelerator=runtime)
            ref report = routed[1]
            var last = report.height() - 1
            assert_true(report.item(last, "result_used").bool())
            assert_true(report.item(last, "result_device").string() == "metal")
            assert_true(report.item(last, "gpu_completed_launches").int64() > 0)
            assert_true(q.collect(accelerator=runtime).equals(expected))

    # A window must slice the physical codes at the same logical row as
    # the payload. Combine a label predicate with an ordinary numeric filter.
    var many = List[UInt32]()
    var valid = List[Bool]()
    var sequence = List[Int32]()
    var kept = List[Int]()
    for i in range(4097):
        many.append(UInt32(i % 3))
        valid.append(i % 11 != 0)
        sequence.append(Int32(i))
        if i >= 17 and valid[i] and i % 3 != 1:
            kept.append(i)
    var large = DataFrame(
        [
            Series("k", Column[UInt32](many^, valid)).with_dtype(dtype),
            Series("id", Column[Int32](sequence^)),
        ]
    )
    var mixed = (
        large.lazy()
        .filter(col("k").cat().starts_with("é"))
        .filter(col("id") >= 17)
    )
    mixed._plan._device_memory_limit = 8192
    assert_true(execute_row_filter(mixed, True)[0].equals(large.take(kept)))


# requires: metal
def test_metal_lazy_drop_nans_preserves_nulls_and_uses_row_filter() raises:
    from tests.support.metal_outcomes import require_metal
    from std.memory import bitcast

    var nan_value = bitcast[DType.float32](UInt32(0x7FC0_0017))
    var source = DataFrame(
        [
            Series("id", Column[Int32]([0, 1, 2, 3, 4, 5])),
            Series(
                "x",
                Column[Float32](
                    [1, nan_value, 0, 4, 5, nan_value],
                    [True, True, True, False, True, True],
                ),
            ),
            Series(
                "y",
                Column[Float32](
                    [nan_value, 2, 3, 4, nan_value, 6],
                    [True, True, False, True, True, True],
                ),
            ),
        ]
    )
    var query = source.lazy().drop_nans()
    assert_true(Bool(plan_row_filter(query)))
    var expected = source.take([2, 3])
    assert_true(query.collect(engine="cpu").equals(expected))
    var runtime = require_metal()
    var actual = query.collect(accelerator=runtime)
    assert_true(actual.equals(expected))
    var profiled = query.profile(accelerator=runtime)
    assert_true(profiled[0].equals(expected))
    ref report = profiled[1]
    var last = report.height() - 1
    assert_true(report.item(last, "result_used").bool())
    assert_true(report.item(last, "result_device").string() == "metal")
    assert_true(report.item(last, "gpu_completed_launches").int64() > 0)

    var subset = source.lazy().drop_nans(["x"])
    assert_true(Bool(plan_row_filter(subset)))
    var subset_expected = source.take([0, 2, 3, 4])
    assert_true(subset.collect(accelerator=runtime).equals(subset_expected))
    var inverted = source.lazy().filter(
        ~col("x").is_not_nan().fill_null(lit(True))
    )
    assert_true(Bool(plan_row_filter(inverted)))
    assert_true(
        inverted.collect(accelerator=runtime).equals(source.take([1, 5]))
    )
