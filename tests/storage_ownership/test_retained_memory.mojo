"""Budget accounting follows retained allocations, not the visible row count."""
# contract-group: storage.views
from std.memory import ArcPointer
from std.testing import assert_equal, assert_true
from dataframe import (
    BoolColumn,
    Column,
    DataFrame,
    DataType,
    ListColumn,
    Series,
    StringColumn,
    StructColumn,
    col,
)
from dataframe.storage.buffer import _Buffer
from dataframe.storage.retained import RetainedBuffers
from dataframe.storage.string_view import StringViewBuilder
from dataframe.planning.cost.sampling import _frame_bytes, _retain_frame
from tests.storage_ownership.test_device_residence import (
    FakeDevice,
    device_column,
    residence,
    values,
)


def test_retained_numeric_capacity_validity_and_shared_windows() raises:
    var values = List[Int64](capacity=1024)
    values.extend(List[Int64]([Int64(1), Int64(2), Int64(3)]))
    var expected = values.capacity() * 8
    var frame = DataFrame([Series("x", Column[Int64](values^))])
    assert_equal(_frame_bytes(frame), expected)
    assert_equal(_frame_bytes(frame.slice(1, 1)), expected)
    assert_equal(_frame_bytes(frame.slice(0, 0)), expected)
    var usage = RetainedBuffers()
    _retain_frame(frame, usage)
    _retain_frame(frame.slice(1, 1), usage)
    assert_equal(usage.bytes, expected)
    var boolean = DataFrame(
        [Series("b", BoolColumn(List[Bool]([True, False]), [True, False]))]
    )
    assert_true(_frame_bytes(boolean) >= 2)


def test_retained_buffer_windows_and_selection_keep_complete_owner() raises:
    var values = List[Int64](capacity=2048)
    values.extend(List[Int64]([Int64(1), Int64(2), Int64(3), Int64(4)]))
    var expected = values.capacity() * 8
    var source = _Buffer(values^)
    var window = source._window(1, 1)
    var usage = RetainedBuffers()
    usage.buffer(window)
    assert_equal(usage.bytes, expected)
    usage.buffer(source)
    assert_equal(usage.bytes, expected)
    var rows = List[Int](capacity=16)
    rows.append(1)
    var row_bytes = rows.capacity() * 8
    var selected = _Buffer.selecting(source, ArcPointer(rows^), 0, 0)
    usage.buffer(selected)
    assert_equal(usage.bytes, expected + row_bytes)
    var shared = List[UInt8](capacity=4096)
    shared.append(1)
    var shared_bytes = shared.capacity()
    var arc = ArcPointer(shared^)
    var wrapped = _Buffer(arc)
    usage.buffer(wrapped)
    usage.buffer(_Buffer(arc))
    assert_equal(usage.bytes, expected + row_bytes + shared_bytes)
    _ = window^
    _ = selected^
    _ = wrapped^
    _ = source^
    _ = arc^


def test_retained_long_text_and_views_include_payload_and_unused_backing_rows() raises:
    var long = String("é") * 10000
    var flat = DataFrame(
        [Series("s", StringColumn(List[String]([long, "tiny"])))]
    )
    assert_true(_frame_bytes(flat) >= 20000 + 4 + 24)
    assert_equal(_frame_bytes(flat.slice(1, 1)), _frame_bytes(flat))
    var builder = StringViewBuilder(2)
    builder.append(StringSpan(long))
    builder.append(StringSpan("tiny"))
    var viewed = DataFrame([Series("s", StringColumn(builder^.finish()))])
    assert_true(_frame_bytes(viewed) >= 20000 + 2 * 16)
    assert_equal(_frame_bytes(viewed.slice(1, 1)), _frame_bytes(viewed))
    var usage = RetainedBuffers()
    _retain_frame(viewed, usage)
    var expected = usage.bytes
    _retain_frame(viewed.slice(1, 1), usage)
    assert_equal(usage.bytes, expected)


def test_retained_nested_children_and_categorical_dictionary_are_counted() raises:
    var child = Series(
        "value", StringColumn(List[String]([String("x") * 80000, "small"]))
    )
    var lists = Series("items", ListColumn([0, 1, 2], child.copy()))
    var frame = DataFrame([Series("outer", StructColumn([lists^]))])
    assert_true(_frame_bytes(frame) >= 80000)
    assert_equal(_frame_bytes(frame.slice(1, 1)), _frame_bytes(frame))
    var category = child.cast(DataType.CATEGORICAL)
    var coded = DataFrame([category^])
    assert_true(_frame_bytes(coded) >= 80000)
    assert_equal(_frame_bytes(coded.slice(1, 1)), _frame_bytes(coded))


def test_retained_chunks_include_published_merge_cache() raises:
    var one = Series("x", Column[Int64]([1, 2]))
    var two = Series("x", Column[Int64]([3, 4]))
    var chunks = Series._from_chunks([one.copy(), two.copy()])
    var cold = _frame_bytes(DataFrame([chunks.copy()]))
    var merged = chunks.int64()
    assert_equal(
        merged.to_list(), List[Int64]([Int64(1), Int64(2), Int64(3), Int64(4)])
    )
    var warm = _frame_bytes(DataFrame([chunks.copy()]))
    assert_true(warm >= cold + 4 * 8)
    var usage = RetainedBuffers()
    _retain_frame(DataFrame([chunks.copy()]), usage)
    _retain_frame(DataFrame([one.copy()]), usage)
    _retain_frame(DataFrame([two.copy()]), usage)
    assert_equal(usage.bytes, warm)


def test_retained_device_accounting_never_materializes_host_data() raises:
    var device = ArcPointer(FakeDevice(values(1000)))
    var column = device_column(device)
    var frame = DataFrame([Series("x", column.copy())])
    assert_equal(_frame_bytes(frame), 8000)
    assert_equal(device[].copies.load(), Int64(0))
    _ = column._get(0)
    assert_equal(_frame_bytes(frame), 16000)
    assert_equal(device[].copies.load(), Int64(1))
    var unified = residence(device, Int(device[].data.unsafe_ptr()))
    var shared = _Buffer[Int64].on_device(1000, unified)
    var usage = RetainedBuffers()
    usage.buffer(shared)
    assert_equal(usage.bytes, 8000)
    assert_equal(device[].copies.load(), Int64(1))


def test_retained_pipeline_results_keep_about_their_rows() raises:
    """A pipeline's computed or filtered numeric column keeps about its own
    rows' storage, however many rows the morsels it came from held: room
    sized for a morsel that a filter then mostly emptied is not kept with
    the result, values or validity."""
    var n = 300000
    var keys = List[Int64](unsafe_uninit_length=n)
    var values = List[Int64](unsafe_uninit_length=n)
    var valid = List[Bool](length=n, fill=True)
    for i in range(n):
        keys[i] = Int64(i)
        values[i] = Int64(3 * i)
        if i % 7 == 0:
            valid[i] = False
    var frame = DataFrame(
        [
            Series("k", Column[Int64](keys^)),
            Series("x", Column[Int64](values^, valid)),
        ]
    )
    var kept = (col("k") % 100) == 0
    var doubled = (col("x") * 2).alias("y")
    var filtered = frame.filter(kept).select("x")
    var projected = (
        frame.lazy()
        .filter(kept.copy())
        .select_exprs([doubled.copy()])
        .collect()
    )
    var whole = frame.select_exprs([doubled.copy()])
    for result in [filtered.copy(), projected.copy(), whole.copy()]:
        var h = result.height()
        # Every row's value and bit, with room to spare up to twice that.
        assert_true(_frame_bytes(result) <= 2 * (8 * h + (h + 7) // 8) + 64)
    assert_equal(filtered.height(), 3000)
    assert_equal(projected.height(), 3000)
    assert_equal(whole.height(), n)
    var f = filtered.column("x").rechunk().int64()
    var p = projected.column("y").rechunk().int64()
    var w = whole.column("y").rechunk().int64()
    for r in range(3000):
        var i = 100 * r
        assert_equal(f.is_valid(r), i % 7 != 0)
        assert_equal(p.is_valid(r), i % 7 != 0)
        if i % 7 != 0:
            assert_equal(f._get(r), Int64(3 * i))
            assert_equal(p._get(r), Int64(6 * i))
    for i in range(0, n, 997):
        assert_equal(w.is_valid(i), i % 7 != 0)
        if i % 7 != 0:
            assert_equal(w._get(i), Int64(6 * i))
