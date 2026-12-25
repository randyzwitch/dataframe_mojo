"""Rank original rows across independently owned sort keys and payload chunks."""
# contract-group: execution.backends
from std.memory import ArcPointer, bitcast
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, LazyFrame, Series
from dataframe.execution_observation import DeviceObservation
from dataframe_metal.general_sort_plan import SORT_DTYPES, plan_general_sort
from dataframe_metal.general_sort_reduce import execute_general_sort


# These type-erased entry points are shared by every physical-width fixture.
# Compile CPU collect and the full Metal execution graph once per test binary.
@no_inline
def _cpu_result(query: LazyFrame) raises -> DataFrame:
    return query.collect(engine="cpu")


@no_inline
def _rank(
    query: LazyFrame, expected: DataFrame, mapped: Bool = True
) raises -> DataFrame:
    var q = query.copy()
    var observation = ArcPointer(DeviceObservation())
    q._plan._device_observation = observation
    assert_true(Bool(plan_general_sort(q)))
    var actual = execute_general_sort(q, mapped)
    assert_true(actual[0].equals(expected))
    assert_equal(
        observation[].download_bytes.load(), Int64(expected.height() * 4)
    )
    if expected.height():
        assert_true(observation[].launches.load() > 0)
        assert_equal(
            observation[].completed_launches.load(),
            observation[].launches.load(),
        )
        if mapped:
            assert_equal(observation[].upload_bytes.load(), Int64(0))
        if mapped and expected.height() <= 128:
            var bounded = ArcPointer(DeviceObservation())
            q._plan._device_observation = bounded
            q._plan._device_memory_limit = 256
            assert_true(execute_general_sort(q, True)[0].equals(expected))
            assert_true(bounded[].peak_reserved_bytes.load() <= 256)
    return actual[0].copy()


def _float_order[
    D: DType, U: DType
](inf: UInt64, sign: UInt64, one: UInt64) raises:
    var quiet = ((inf ^ (inf - 1)) >> 2) + 1
    var raw: List[UInt64] = [
        sign | inf | 1,
        sign,
        sign | one,
        0,
        1,
        sign | inf,
        sign | 1,
        inf,
        inf | quiet | 7,
        one,
        one,
        sign | one,
        sign | inf | quiet | 3,
    ]
    var keys = List[Series]()
    var start = 0
    for end in [6, 13]:
        var values = List[Scalar[D]](length=3, fill=0)
        var valid = List[Bool](length=3, fill=True)
        for i in range(start, end):
            values.append(bitcast[D](raw[i].cast[U]()))
            valid.append(i != 2 and i != 10)
        keys.append(
            Series("f", Column[Scalar[D]](values^, valid^)).slice(
                3, end - start
            )
        )
        start = end
    var ids = List[Int32](capacity=len(raw))
    for i in range(len(raw)):
        ids.append(Int32(i))
    var frame = DataFrame(
        [Series._from_chunks(keys), Series("id", Column[Int32](ids^))]
    )
    for desc in [False, True]:
        var wanted: List[Int] = [5, 11, 6, 1, 3, 4, 9, 7, 0, 8, 12, 2, 10]
        if desc:
            wanted = [2, 10, 0, 8, 12, 7, 9, 4, 1, 3, 6, 11, 5]
        var q = frame.lazy().sort(
            ["f"], descending=desc, nulls_last=not desc, maintain_order=True
        )
        var expected = frame.take(wanted)
        assert_true(_cpu_result(q).equals(expected))
        var actual = _rank(q, expected)
        var values = actual.column("f").rechunk().numeric[D]()
        for i in range(len(wanted)):
            if wanted[i] != 2 and wanted[i] != 10:
                assert_equal(
                    bitcast[U](values._get(i)), raw[wanted[i]].cast[U]()
                )


# requires: metal
def test_metal_general_sort_ieee_classes_and_original_payload_bits() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    _float_order[DType.float16, DType.uint16](0x7C00, 0x8000, 0x3C00)
    _float_order[DType.float32, DType.uint32](
        0x7F800000, 0x80000000, 0x3F800000
    )
    _float_order[DType.float64, DType.uint64](
        0x7FF0000000000000, 0x8000000000000000, 0x3FF0000000000000
    )


# requires: metal
def test_metal_general_sort_signed_unsigned_limbs_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    comptime for t in range(len(SORT_DTYPES)):
        comptime D = SORT_DTYPES[t]
        comptime if D.is_integral():
            var a = Scalar[D].min
            var b = Scalar[D].max
            var vals: List[Scalar[D]] = [b, a + 1, b - 1, a, a + 2, b, a]
            var frame = DataFrame(
                [
                    Series(
                        "k",
                        Column[Scalar[D]](
                            vals^, [True, True, True, True, True, True, False]
                        ),
                    ),
                    Series("id", Column[Int32]([0, 1, 2, 3, 4, 5, 6])),
                ]
            )
            # The default puts nulls first. The two maxima stay in input order.
            var expected = frame.take([6, 3, 1, 4, 2, 0, 5])
            var q = frame.lazy().sort(["k"], maintain_order=True)
            assert_true(_cpu_result(q).equals(expected))
            _ = _rank(q, expected)
            _ = _rank(q, expected, False)
            var last = frame.lazy().sort(
                ["k"], maintain_order=True, nulls_last=True
            )
            var last_expected = frame.take([3, 1, 4, 2, 0, 5, 6])
            assert_true(_cpu_result(last).equals(last_expected))
            _ = _rank(last, last_expected)


# requires: metal
def test_metal_general_sort_temporal_physical_ticks_mixed_order_and_nulls() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var frame = DataFrame(
        [
            Series(
                "day_key",
                Column[Int64](
                    [3, -1, 2, 3, 0, 2, -1, 1],
                    [True, True, True, False, True, True, True, True],
                ),
            ).with_dtype(DataType.DATE),
            Series(
                "instant",
                Column[Int64](
                    [9, 2, 5, 1, 5, 8, 2, 0],
                    [True, True, True, True, True, False, True, True],
                ),
            ).with_dtype(DataType.datetime("ns", "UTC")),
            Series(
                "elapsed",
                Column[Int64](
                    [4, -2, 1, 4, 0, 1, -2, 3],
                    [True, True, True, True, True, True, False, True],
                ),
            ).with_dtype(DataType.duration("ms")),
            Series(
                "clock",
                Column[Int64](
                    [7, 3, 3, 1, 9, 7, 3, 1],
                    [True, True, True, True, False, True, True, True],
                ),
            ).with_dtype(DataType.TIME),
            Series("row_id", Column[Int32]([0, 1, 2, 3, 4, 5, 6, 7])),
        ]
    )
    var q = frame.lazy().sort(
        ["day_key", "instant", "elapsed", "clock"],
        descending=[False, True, False, True],
        nulls_last=[True, False, False, True],
        maintain_order=True,
    )
    var expected = _cpu_result(q)
    var actual = _rank(q, expected)
    assert_true(q.collect(accelerator=runtime).equals(expected))
    for name in ["day_key", "instant", "elapsed", "clock"]:
        var by_time = frame.lazy().sort(
            [name], nulls_last=True, maintain_order=True
        )
        _ = _rank(by_time, _cpu_result(by_time), False)
    assert_true(actual.column("day_key").dtype() == DataType.DATE)
    assert_true(
        actual.column("instant").dtype() == DataType.datetime("ns", "UTC")
    )
    assert_true(actual.column("elapsed").dtype() == DataType.duration("ms"))
    assert_true(actual.column("clock").dtype() == DataType.TIME)


# requires: metal
def test_metal_general_sort_fragmented_lexicographic_full_and_bounded() raises:
    from tests.support.metal_outcomes import require_metal

    var runtime = require_metal()
    var n = 2243
    var a = List[Series]()
    var b = List[Series]()
    var ids = List[Int32](capacity=n)
    var start = 0
    for end in [13, 1025, 1998, n]:
        var values = List[UInt64](length=3, fill=0)
        var valid = List[Bool](length=3, fill=True)
        for i in range(start, end):
            values.append(UInt64(i % 5) << 60)
            valid.append(i % 11 != 0)
            ids.append(Int32(i))
        a.append(
            Series("a", Column[UInt64](values^, valid^)).slice(3, end - start)
        )
        start = end
    start = 0
    for end in [129, 513, n]:
        var values = List[Int16](length=2, fill=0)
        var valid = List[Bool](length=2, fill=True)
        for i in range(start, end):
            values.append(Int16(i % 7 - 3))
            valid.append(i % 13 != 0)
        b.append(
            Series("b", Column[Int16](values^, valid^)).slice(2, end - start)
        )
        start = end
    var frame = DataFrame(
        [
            Series._from_chunks(a),
            Series._from_chunks(b),
            Series("id", Column[Int32](ids^)),
        ]
    )
    var q = frame.lazy().sort(
        ["a", "b"],
        descending=[True, False],
        nulls_last=[True, False],
        maintain_order=True,
    )
    # Enumerate the 6 primary and 8 secondary classes. Ticket order is the
    # independent tiebreaker within each product class.
    var ordered = List[Int](capacity=n)
    for x in range(6):
        for y in range(8):
            for i in range(n):
                var a_class = 5 if i % 11 == 0 else 4 - i % 5
                var b_class = 0 if i % 13 == 0 else 1 + i % 7
                if a_class == x and b_class == y:
                    ordered.append(i)
    var oracle = frame.take(ordered)
    assert_true(_cpu_result(q).equals(oracle))
    _ = _rank(q, oracle)
    for limit in [37, n]:
        var bounded = q.copy()
        bounded._plan._nodes[1].set_sort_limit(limit)
        bounded._plan._device_memory_limit = 8192
        var stats = ArcPointer(DeviceObservation())
        bounded._plan._device_observation = stats
        assert_true(
            execute_general_sort(bounded, True)[0].equals(
                oracle.slice(0, limit)
            )
        )
        assert_true(stats[].peak_reserved_bytes.load() <= 8192)
        assert_true(stats[].completed_launches.load() > 8)
    for limit in [1, 37, 129, 1025, 1537, n - 1, n + 31, 0]:
        var region = q.copy()
        region._plan._nodes[1].set_sort_limit(limit)
        _ = _rank(region, oracle.slice(0, min(n, limit)))
    var sliced = q.slice(19, 1500)
    var profile = sliced.profile(accelerator=runtime)
    assert_true(profile[0].equals(oracle.slice(19, 1500)))
    var found = 0
    for i in range(profile[1].height()):
        if profile[1].item(i, "operator").string().startswith("TOP_K "):
            assert_true(profile[1].item(i, "result_used").bool())
            assert_equal(profile[1].item(i, "result_device").string(), "metal")
            assert_equal(
                profile[1].item(i, "download_bytes").int64(), Int64(4 * 1519)
            )
            found += 1
    assert_equal(found, 1)


# requires: metal
def test_metal_general_sort_compact_owners_and_budget_before_submission() raises:
    from std.testing import assert_raises
    from dataframe.storage.buffer import _Buffer
    from dataframe_metal.topk_plan import plan_topk
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    for mode in range(3):
        var tail = Column[Int32]([1, 2, 3, 4], [True, False, True, True])
        if mode != 1:
            tail._data = _Buffer[Int32].repeating(Int32(7), 4)
        if mode != 0:
            tail._bits = _Buffer[UInt8].repeating(UInt8(0x55), 1)
        var frame = DataFrame(
            [
                Series._from_chunks(
                    [
                        Series("k", Column[Int32]([-1, 2])),
                        Series("k", tail.copy()),
                    ]
                )
            ]
        )
        # Only the isolated SORT node is offered to the provider.
        var offered = frame.lazy().sort(["k"])
        offered._plan._nodes[1].set_sort_limit(3)
        assert_true(not plan_general_sort(offered))
        assert_true(not plan_topk(offered))
        if mode != 1:
            assert_true(not tail._data[].repeat.value()[].is_filled())
        if mode != 0:
            assert_true(not tail._bits[].repeat.value()[].is_filled())
    var compact = Column[UInt64]._repeated(UInt64(42), 4097, True)
    var frame = DataFrame([Series("k", compact.copy())])
    var q = frame.lazy().sort(["k"])
    var stats = ArcPointer(DeviceObservation())
    q._plan._device_observation = stats
    q._plan._device_memory_limit = 1
    with assert_raises(contains="memory budget before submission"):
        _ = execute_general_sort(q, True)
    assert_equal(stats[].launches.load(), Int64(0))
    assert_true(not compact._data[].repeat.value()[].is_filled())
    q._plan._device_memory_limit = None
    var picked = q.copy()
    picked._plan._nodes[1].set_sort_limit(3)
    _ = _rank(picked, DataFrame([Series("k", Column[UInt64]([42, 42, 42]))]))
    assert_true(not compact._data[].repeat.value()[].is_filled())


# requires: metal
def test_metal_general_sort_gathers_nested_payload_and_preserves_empty_schema() raises:
    from dataframe import ListColumn, StringColumn
    from dataframe_metal.general_sort_plan import general_sort_layout_keys
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var left = Series(
        "items",
        ListColumn(
            [Int64(0), 2, 2],
            Series("item", Column[Int32]([11, 12])),
            [UInt8(0b01)],
        ),
    )
    var right = Series(
        "items",
        ListColumn(
            [Int64(0), 0, 1, 3],
            Series("item", Column[Int32]([31, 41, 42])),
        ),
    )
    var frame = DataFrame(
        [
            Series("k", Column[Int16]([2, 1, 4, 0, 3])),
            Series._from_chunks([left^, right^]),
            Series(
                "label", StringColumn(["two", "one", "four", "zero", "three"])
            ),
        ]
    )
    var q = frame.lazy().sort(["k"])
    var plan = plan_general_sort(q)
    assert_true(Bool(plan))
    # Generic takes support nested payloads. Automatic pricing only admits
    # gather geometries represented by the existing physical cost model.
    var keys = general_sort_layout_keys(q, plan.value())
    assert_equal(keys[0], "")
    assert_equal(keys[1], "")
    var wanted: List[Int] = [3, 1, 0, 4, 2]
    _ = _rank(q, frame.take(wanted))
    var empty = frame.clear()
    var empty_sorted = _rank(empty.lazy().sort(["k"]), empty)
    assert_true(
        empty_sorted.column("items").dtype() == frame.column("items").dtype()
    )


# requires: metal
def test_metal_general_sort_packed_boolean_offsets_classes_and_repeat_owners() raises:
    from dataframe.storage.boolean import BoolColumn
    from dataframe.storage.buffer import _Buffer
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var parts = List[Series]()
    var ids = List[Int32]()
    var base = 0
    for end in [9, 26, 47]:
        var offset = (base % 5) + 3
        var values = List[Bool](length=offset, fill=True)
        var valid = List[Bool](length=offset, fill=False)
        for i in range(base, end):
            values.append(i % 3 == 0)
            valid.append(i % 7 != 0)
            ids.append(Int32(i))
        parts.append(
            Series("b", BoolColumn(values^, valid^)).slice(offset, end - base)
        )
        base = end
    var frame = DataFrame(
        [Series._from_chunks(parts), Series("i", Column[Int32](ids^))]
    )
    for descending in [False, True]:
        for last in [False, True]:
            var expected = List[Int](capacity=47)
            for group in range(3):
                for i in range(47):
                    var rank = 2 if last else 0
                    if i % 7 != 0:
                        rank = Int((i % 3 == 0) != descending) + Int(not last)
                    if rank == group:
                        expected.append(i)
            var q = frame.lazy().sort(
                ["b"],
                descending=descending,
                nulls_last=last,
                maintain_order=True,
            )
            var wanted = frame.take(expected)
            assert_true(_cpu_result(q).equals(wanted))
            _ = _rank(q, wanted)
            _ = _rank(q, wanted, False)
    var repeated = BoolColumn._repeated(True, 1025, False)
    var constant = DataFrame([Series("b", repeated.copy())]).lazy().sort(["b"])
    constant._plan._nodes[1].set_sort_limit(3)
    _ = _rank(
        constant, DataFrame([Series("b", BoolColumn._repeated(True, 3, False))])
    )
    assert_true(not repeated._data[].repeat.value()[].is_filled())
    assert_true(not repeated._bits[].repeat.value()[].is_filled())
    for mode in range(3):
        var hybrid = BoolColumn([True, True, False], [False, True, True])
        if mode != 1:
            hybrid._data = _Buffer[UInt8].repeating(UInt8(0x55), 1)
        if mode != 0:
            hybrid._bits = _Buffer[UInt8].repeating(UInt8(0xFF), 1)
        var declined = (
            DataFrame([Series("b", hybrid.copy())]).lazy().sort(["b"])
        )
        assert_true(not plan_general_sort(declined))
        if mode != 1:
            assert_true(not hybrid._data[].repeat.value()[].is_filled())
        if mode != 0:
            assert_true(not hybrid._bits[].repeat.value()[].is_filled())


# requires: metal
def test_metal_sort_compact_rank_boundaries() raises:
    from tests.support.metal_outcomes import require_metal

    _ = require_metal()
    var frame = DataFrame(
        [
            Series("k", Column[UInt32]([UInt32.max, 0, 1, UInt32.max])),
            Series(
                "v", Column[Int16]([1, 0, 2, -1], [True, False, True, True])
            ),
        ]
    )
    var q = frame.lazy().sort(["k", "v"], maintain_order=True)
    var plan = plan_general_sort(q)
    assert_true(plan.value().compact)
    _ = _rank(q, frame.take([1, 2, 3, 0]))
    var prefix = q.copy()
    prefix._plan._nodes[1].set_sort_limit(3)
    _ = _rank(prefix, frame.take([1, 2, 3]), False)
    var descending = frame.lazy().sort(
        ["k", "v"], descending=True, maintain_order=True
    )
    _ = _rank(descending, frame.take([0, 3, 2, 1]))
    var nullable = DataFrame(
        [
            Series(
                "k", Column[UInt32]([UInt32.max, 0, 1], [True, True, False])
            ),
            Series("v", Column[Int16]([1, 0, 2])),
        ]
    )
    var wide = nullable.lazy().sort(["v", "k"], maintain_order=True)
    var fallback = plan_general_sort(wide)
    assert_true(not fallback.value().compact)
    _ = _rank(wide, nullable.take([1, 0, 2]))
