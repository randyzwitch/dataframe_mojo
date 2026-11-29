"""Dictionary calibration separates physical code spans and sampled tuples."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_false, assert_true
from dataframe import Column, DataFrame, DataType, Series, col
from dataframe_metal.dictionary_group import plan_dictionary_group
from dataframe_metal.dictionary_properties import dictionary_properties
from dataframe_metal.handoff import layout_keys, region_key
from tests.execution_modes.test_metal_dictionary_group import _coded_key


def test_metal_dictionary_layout_tracks_code_and_validity_spans() raises:
    var source = _coded_key(
        "l", ["a", "b"], [0, 1, 1, 0], [True, False, True, True]
    )
    var other = _coded_key(
        "l", ["a", "b"], [0, 1, 1, 0], [True, False, True, True]
    )
    var shared = Series._from_chunks([source.slice(0, 2), source.slice(2, 2)])
    var split = Series._from_chunks([source.slice(0, 2), other.slice(2, 2)])
    var frame = DataFrame(
        [shared^, source.renamed("r"), Series("v", Column[Int32]([1, 2, 3, 4]))]
    )
    var independent = frame.with_column(split^)
    var total = col("v").sum()
    var one = frame.lazy().group_by("l").agg([total.copy()])
    var two = independent.lazy().group_by("l").agg([total.copy()])
    var joined = layout_keys(one)
    var separate = layout_keys(two)
    assert_false(joined[0] == separate[0])
    assert_equal(joined[1], separate[1])
    assert_equal(
        dictionary_properties(frame, plan_dictionary_group(one).value()), ""
    )

    # The pre-existing dense-pair calibration sees the same logical layout.
    var names: List[String] = ["l", "r"]
    var old_plan = frame.lazy().group_by(names).agg([total.copy()])
    var old_other = independent.lazy().group_by(names).agg([total.copy()])
    var old_operator = (
        "dictionary_pair_sum:dense:v1:"
        + DataType.INT32.name()
        + ":labels2:labels2:min_count0"
    )
    assert_equal(region_key(old_plan), old_operator)
    var unchanged = layout_keys(old_plan)
    assert_equal(unchanged[0], layout_keys(old_other)[0])
    assert_false(String(":code_spans") in unchanged[0])
    assert_equal(
        dictionary_properties(frame, plan_dictionary_group(old_plan).value()),
        "",
    )


def test_metal_sparse_dictionary_calibration_samples_code_tuples() raises:
    var labels = List[String]()
    for i in range(256):
        labels.append(String(i))
    var left = _coded_key("l", labels, [0, 0, 0, 0], [True, True, True, True])
    var right = _coded_key("r", labels, [0, 0, 0, 0], [True, True, True, True])
    var frame = DataFrame(
        [left^, right^, Series("v", Column[Int32]([1, 2, 3, 4]))]
    )
    var names: List[String] = ["l", "r"]
    var plan = frame.lazy().group_by(names).agg([col("v").sum()])
    var matched = plan_dictionary_group(plan)
    assert_equal(
        dictionary_properties(frame, matched.value()),
        ":code_sample:v1:philox:groups1:hot8:null0",
    )
    var varied = frame.with_column(
        _coded_key("r", labels, [1, 2, 3, 1], [True, True, False, True])
    )
    assert_equal(
        dictionary_properties(varied, matched.value()),
        ":code_sample:v1:philox:groups4:hot4:null2",
    )


def test_single_dictionary_cost_identity_tracks_stripes_and_value_boundaries() raises:
    var labels = List[String]()
    for i in range(32):
        labels.append(String(i))
    var high = List[UInt32]()
    var low = List[UInt32]()
    var valid = List[Bool](length=1024, fill=True)
    var values = List[Int64]()
    for i in range(1024):
        # Both multisets have each key exactly 32 times.
        high.append(UInt32(i % 32))
        low.append(UInt32(i // 32))
        values.append(Int64((i // 32 + i % 32) % 32))
    var key = _coded_key("k", labels, high^, valid)
    var value = Series("v", Column[Int64](values^))
    var frame = DataFrame([key.copy(), value.copy()])
    var fast = frame.lazy().group_by("k").agg([col("v").sum()])
    var reordered = frame.with_column(_coded_key("k", labels, low^, valid))
    var slow = reordered.lazy().group_by("k").agg([col("v").sum()])
    var a = layout_keys(fast)
    var b = layout_keys(slow)
    assert_true(String(":kernel=striped") in a[0])
    assert_true(String(":kernel=striped") in a[1])
    assert_true(String(":kernel=direct") in b[0])
    assert_true(String(":kernel=direct") in b[1])
    # Shared slices still coalesce. Independent value spans prevent the
    # stride-32 reuse even though key codes, histogram and value rows match.
    var shared = List[Series]()
    var independent = List[Series]()
    for i in range(32):
        shared.append(value.slice(i * 32, 32))
        var block = List[Int64]()
        for j in range(32):
            block.append(Int64((i + j) % 32))
        independent.append(Series("v", Column[Int64](block^)))
    var joined = frame.with_column(Series._from_chunks(shared^))
    var split = frame.with_column(Series._from_chunks(independent^))
    var shared_query = joined.lazy().group_by("k").agg([col("v").sum()])
    var separate_query = split.lazy().group_by("k").agg([col("v").sum()])
    assert_true(String(":kernel=striped") in region_key(shared_query))
    assert_true(String(":kernel=direct") in region_key(separate_query))


def test_dictionary_histogram_matches_observed_tuple_samples() raises:
    from dataframe_metal.group_properties import sample_group_tuples

    var a = List[Int32]()
    var b = List[Int32]()
    var a_valid = List[Bool]()
    var b_valid = List[Bool]()
    for i in range(8801):
        a.append(Int32((i // 11 + i % 5) % 13))
        b.append(Int32((i // 19) % 7))
        a_valid.append(i % 9 != 0)
        b_valid.append(i % 13 != 0)
    var left = Series("a", Column[Int32](a^, a_valid^))
    var right = Series("b", Column[Int32](b^, b_valid^))
    for chunked in [False, True]:
        var frame = DataFrame([left.copy(), right.copy()])
        if chunked:
            frame = DataFrame(
                [
                    Series._from_chunks(
                        [left.slice(0, 71), left.slice(71, 8730)]
                    ),
                    Series._from_chunks(
                        [right.slice(0, 6153), right.slice(6153, 2648)]
                    ),
                ]
            )
        for keys in [1, 2]:
            var names: List[String] = ["a"]
            var sizes: List[Int] = [13]
            if keys == 2:
                names.append("b")
                sizes.append(7)
            var expected = sample_group_tuples(frame, names)
            for limit in [13, 3, 65535]:
                # Normal bounds, invalid codes, and bins larger than the sample.
                sizes[0] = limit
                var got = sample_group_tuples(frame, names, sizes)
                assert_equal(got.distinct, expected.distinct)
                assert_equal(got.hottest, expected.hottest)
                assert_equal(got.nulls, expected.nulls)
                assert_equal(got.key(), expected.key())
