"""CPU grouping emits a canonical NaN and the first zero's sign at each key width."""
# contract-group: reduce.grouped
from std.memory import bitcast
from std.testing import assert_equal, assert_true
from dataframe import Column, DataFrame, Expr, Series, col, grouping_id


def _sliced_key[
    D: DType, U: DType
](
    name: String, raw: List[UInt64], valid: List[Bool], ends: List[Int]
) raises -> Series:
    var parts = List[Series]()
    var base = 0
    for part in range(len(ends)):
        var prefix = 3 + 2 * part
        var values = List[Scalar[D]](length=prefix, fill=0)
        var present = List[Bool](length=prefix, fill=False)
        for r in range(base, ends[part]):
            values.append(bitcast[D](raw[r].cast[U]()))
            present.append(valid[r])
        parts.append(
            Series(name.copy(), Column[Scalar[D]](values^, present)).slice(
                prefix, ends[part] - base
            )
        )
        base = ends[part]
    assert_equal(base, len(raw))
    return Series._from_chunks(parts)


def _group_contract[D: DType, U: DType, width: Int]() raises:
    comptime SIGN = UInt64(1) << UInt64(width - 1)
    comptime INF = UInt64(
        0x7C00 if width
        == 16 else 0x7F800000 if width
        == 32 else 0x7FF0000000000000
    )
    comptime QUIET = UInt64(1) << UInt64(
        9 if width == 16 else 22 if width == 32 else 51
    )
    for reversed_bits in [False, True]:
        var raw = List[UInt64]()
        var valid = List[Bool]()
        var payloads = List[Int32]()
        var bucket = List[Int32]()
        var keep = List[Int32]()
        for r in range(42):
            var cls = r % 7
            var pass_no = r // 7
            var alternate = (pass_no >= 2) != reversed_bits
            var word = SIGN if not alternate else UInt64(0)
            if cls == 1:
                # Opposite signs and payloads, one signaling and one quiet.
                word = (SIGN | INF | 3) if not alternate else (INF | QUIET | 5)
            elif cls == 2:
                word = UInt64(r)
            elif cls == 3:
                word = SIGN | 1
            elif cls == 4:
                word = 1
            elif cls == 5:
                word = INF
            elif cls == 6:
                word = SIGN | INF
            raw.append(word)
            valid.append(cls != 2)
            payloads.append(Int32(pass_no % 3))
            bucket.append(Int32(pass_no % 2))
            # Every group's original row is rejected by the aggregate filter;
            # one complete group has no selected rows.
            keep.append(Int32(pass_no >= 2 and cls != 2))
        var frame = DataFrame(
            [
                _sliced_key[D, U]("k", raw, valid, [10, 29, 42]),
                Series("b", Column[Int32](bucket.copy())),
                Series("v", Column[Int32](payloads.copy())),
                Series("p", Column[Int32](keep.copy())),
            ]
        )
        for mixed in [False, True]:
            var keys: List[String] = ["k"]
            if mixed:
                keys.append("b")
            var groups = 14 if mixed else 7
            var aliases: List[Expr] = [col("k").alias("original")]
            if mixed:
                aliases.append(col("b"))
            for mode in range(4):
                var aggs = List[Expr]()
                if mode == 0:
                    aggs.append(col("v").len().alias("rows"))
                    aggs.append(col("k").count().alias("nonnull"))
                elif mode == 1:
                    aggs.append(col("v").n_unique().alias("distinct"))
                elif mode == 2:
                    aggs.append(
                        col("v")
                        .filter(col("p") > 0)
                        .n_unique()
                        .alias("distinct")
                    )
                else:
                    # A grouped row-sequence expression uses group row lists.
                    # Their group keys are emitted by GroupBy._agg_table.
                    aggs.append(col("v").head(1).first().alias("first_value"))
                for route in range(3):
                    # The row-list control targets the eager virtual-key path.
                    if mode == 3 and route != 2:
                        continue
                    var actual: DataFrame
                    var output_key = String("k")
                    if route == 0:
                        actual = (
                            frame.lazy()
                            .group_by(keys, maintain_order=True)
                            .agg(aggs)
                            .collect(engine="cpu", batch_size=5)
                        )
                    elif route == 1:
                        actual = frame.group_by(keys, maintain_order=True).agg(
                            aggs, batch_size=5
                        )
                    else:
                        actual = frame.group_by(
                            aliases, maintain_order=True
                        ).agg(aggs, batch_size=5)
                        output_key = "original"
                    assert_equal(actual.height(), groups)
                    var key = actual.column(output_key).numeric[D]()
                    for i in range(groups):
                        # Block 0 contains the first seven classes for b=0;
                        # block 1 contains their first occurrences for b=1.
                        assert_equal(key.is_valid(i), valid[i])
                        if valid[i]:
                            var expected = (INF | QUIET) if i % 7 == 1 else raw[
                                i
                            ]
                            assert_equal(
                                UInt64(bitcast[U](key._get(i))), expected
                            )
                        if mixed:
                            assert_equal(actual.item(i, "b").int32(), bucket[i])
                        var n = Int64(0)
                        var seen = List[Bool](length=3, fill=False)
                        for r in range(42):
                            if r % 7 == i % 7 and (
                                not mixed or bucket[i] == bucket[r]
                            ):
                                n += 1
                                if mode != 2 or keep[r] != 0:
                                    seen[Int(payloads[r])] = True
                        if mode == 0:
                            assert_equal(actual.item(i, "rows").int64(), n)
                            assert_equal(
                                actual.item(i, "nonnull").int64(),
                                n if valid[i] else Int64(0),
                            )
                        elif mode == 3:
                            assert_equal(
                                actual.item(i, "first_value").int32(),
                                payloads[i],
                            )
                        else:
                            assert_equal(
                                actual.item(i, "distinct").int64(),
                                Int64(seen[0])
                                + Int64(seen[1])
                                + Int64(seen[2]),
                            )


def test_float_group_keys_retain_native_payloads_with_ordinary_and_distinct_aggregates() raises:
    _group_contract[DType.float16, DType.uint16, 16]()
    _group_contract[DType.float32, DType.uint32, 32]()
    _group_contract[DType.float64, DType.uint64, 64]()


def test_derived_grouping_sets_take_each_float_payload_from_the_earliest_parent() raises:
    var a = List[UInt64]()
    var b = List[UInt64]()
    var bucket = List[Int32]()
    var validity = List[Bool](length=24, fill=True)
    for r in range(24):
        # Each detail group first occurs in rows 0..7. Different detail
        # groups that collapse into the same subtotal have different payloads.
        var negative = r % 8 < 4 and r < 8
        a.append(
            (UInt64(0xFE13) if negative else UInt64(0x7C05)) if r
            % 2 else (UInt64(0x8000) if negative else UInt64(0))
        )
        b.append(
            (UInt64(0x7F800003) if negative else UInt64(0xFFC00017)) if (r // 2)
            % 2 else (UInt64(0) if negative else UInt64(0x80000000))
        )
        bucket.append(Int32((r // 4) % 2))
    var frame = DataFrame(
        [
            Series("bucket", Column[Int32](bucket^)),
            _sliced_key[DType.float16, DType.uint16](
                "a", a, validity, [5, 16, 24]
            ),
            _sliced_key[DType.float32, DType.uint32](
                "b", b, validity, [7, 19, 24]
            ),
        ]
    )
    var sets: List[List[String]] = [["bucket", "b", "a"], ["a", "b"], ["a"], []]
    var actual = (
        frame.lazy()
        .group_by_grouping_sets(sets)
        .agg(
            [
                col("bucket").len().alias("n"),
                grouping_id(["bucket", "b", "a"]).alias("gid"),
            ]
        )
        .collect(engine="cpu", batch_size=4)
    )
    var out_a = actual.column("a").numeric[DType.float16]()
    var out_b = actual.column("b").numeric[DType.float32]()
    var out_k = actual.column("bucket").int32()
    assert_equal(actual.height(), 15)
    var seen = List[Bool](length=15, fill=False)
    for i in range(actual.height()):
        var gid = actual.item(i, "gid").int64()
        assert_true(gid == 0 or gid == 4 or gid == 6 or gid == 7)
        assert_equal(out_k.is_valid(i), gid == 0)
        assert_equal(out_b.is_valid(i), gid == 0 or gid == 4)
        assert_equal(out_a.is_valid(i), gid != 7)
        var first = 0
        var offset = 14
        var count = Int64(24)
        if gid != 7:
            var aw = bitcast[DType.uint16](out_a._get(i))
            # The only nonzero magnitudes in the fixture are NaNs.
            first = Int((aw & 0x7FFF) != 0)
            offset = 12
            count = 12
            if gid == 0 or gid == 4:
                var bw = bitcast[DType.uint32](out_b._get(i))
                first += 2 * Int((bw & 0x7FFF_FFFF) != 0)
                offset = 8
                count = 6
                if gid == 0:
                    var k = Int(out_k._get(i))
                    assert_true(k == 0 or k == 1)
                    first += 4 * k
                    offset = 0
                    count = 3
                var expected_b = (
                    UInt64(0x7FC00000) if (first // 2) % 2 else b[first]
                )
                assert_equal(UInt64(bw), expected_b)
            var expected_a = UInt64(0x7E00) if first % 2 else a[first]
            assert_equal(UInt64(aw), expected_a)
        assert_true(not seen[offset + first])
        seen[offset + first] = True
        assert_equal(actual.item(i, "n").int64(), count)
    for present in seen:
        assert_true(present)


def test_parallel_morsels_preserve_earliest_float_group_bits() raises:
    comptime N = 131_131
    var raw = List[UInt64](capacity=N)
    var valid = List[Bool](length=N, fill=True)
    var buckets = List[Int32](capacity=N)
    var first = List[Int](length=514, fill=-1)
    var order = List[Int]()
    var counts = List[Int64](length=514, fill=0)
    for r in range(N):
        var g = r % 257 + (257 if r >= 65536 else 0)
        var original = first[g] < 0
        if original:
            first[g] = r
            order.append(g)
        counts[g] += 1
        buckets.append(Int32(g))
        if g % 2 == 0:
            raw.append(UInt64(0x80000000) if original else UInt64(0))
        else:
            raw.append(
                (UInt64(0x7F800001) + UInt64(g)) if original else UInt64(
                    0xFFC0FFFF
                )
            )
    var frame = DataFrame(
        [
            _sliced_key[DType.float32, DType.uint32](
                "key", raw, valid, [32007, 65539, 96117, N]
            ),
            Series("bucket", Column[Int32](buckets^)),
        ]
    )
    var actual = (
        frame.lazy()
        .group_by(["bucket", "key"], maintain_order=True)
        .agg(col("key").len().alias("n"))
        .collect(engine="cpu", batch_size=4096)
    )
    assert_equal(actual.height(), 514)
    var keys = actual.column("key").float32()
    var labels = actual.column("bucket").int32()
    var totals = actual.column("n").int64()
    for i in range(len(order)):
        var g = order[i]
        assert_equal(Int(labels._get(i)), g)
        assert_true(keys.is_valid(i))
        var expected = UInt64(0x7FC00000) if g % 2 else raw[first[g]]
        assert_equal(UInt64(bitcast[DType.uint32](keys._get(i))), expected)
        assert_equal(totals._get(i), counts[g])
