"""Snapshots and nested aliases remain intact when append reassembly detaches."""
# contract-group: storage.views
# contract-group: storage.isolation
from std.testing import assert_equal, assert_false, assert_true
from dataframe import BoolColumn, Column, DataFrame, Series, StringColumn, col
from dataframe.storage.buffer import _Buffer
from tests.support.reference_model import generated_model, ReferenceTable
from tests.support.coverage_generators import frame_from_model
from tests.support.coverage_compare import assert_model


def test_null_free_columns_share_one_uncounted_empty_validity() raises:
    """Null-free columns of every type point at one empty bitmap that is
    never counted; giving one of them nulls writes a private bitmap and
    leaves the others null-free."""
    var a = Column[Int64]([Int64(1), 2, 3])
    var b = Column[Int64]([Int64(4), 5])
    var bools = BoolColumn([True, False])
    var text = StringColumn(["x", "y"])
    assert_true(a._bits.ptr() == b._bits.ptr())
    assert_true(a._bits.ptr() == bools._bits.ptr())
    assert_true(a._bits.ptr() == text._bits.ptr())
    var before = a._bits.count()
    var copies = List[Column[Int64]]()
    for _ in range(10):
        copies.append(a.copy())
    assert_equal(a._bits.count(), before)
    assert_true(a._bits.unshared())

    # Null-free appends keep the shared bitmap.
    var grown = a.copy()
    grown._append_column(b)
    assert_true(grown._bits.ptr() == b._bits.ptr())
    assert_equal(grown.null_count(), 0)

    # A null makes a private bitmap; the shared one stays empty.
    grown._append_column(Column[Int64]([Int64(9), 9], [True, False]))
    assert_false(grown._bits.ptr() == b._bits.ptr())
    assert_equal(grown.null_count(), 1)
    assert_true(grown.is_valid(5) and not grown.is_valid(6))
    assert_equal(len(a._bits[]), 0)
    assert_equal(a.null_count() + b.null_count() + copies[0].null_count(), 0)

    var more_bools = bools.copy()
    more_bools._append_column(BoolColumn([True], [False]))
    assert_equal(more_bools.null_count(), 1)
    assert_equal(bools.null_count(), 0)
    var more_text = text.copy()
    more_text._append_column(StringColumn(["z"], [False]))
    assert_equal(more_text.null_count(), 1)
    assert_equal(text.null_count(), 0)
    assert_equal(len(a._bits[]) + len(text._bits[]) + len(bools._bits[]), 0)

    # Writing through an empty buffer never writes the shared one.
    var empty = _Buffer[UInt8](List[UInt8]())
    var other = empty.copy()
    empty.writable().append(7)
    assert_equal(len(empty), 1)
    assert_equal(len(other), 0)
    assert_equal(len(_Buffer[Int64](List[Int64]())), 0)
    _ = copies^


def test_append_reassembly_preserves_nested_aliases() raises:
    for n in [1, 7, 8, 9, 63, 64, 65]:
        for mode in range(3):
            for offset in [0, 1, 7]:
                var model = generated_model(n, 3, mode)
                var extra = generated_model(9, 101, 1)
                var source = frame_from_model(model, offset)
                var alias = source.slice(1, n - 1).slice(0, n - 1)
                var right = frame_from_model(extra, 3)
                var i = source.column("i").int64()
                var f = source.column("f").float64()
                var s = source.column("s").string()
                var b = source.column("b").bool()
                assert_true(i._shares_buffers_with(source.column("i").int64()))
                i._append_column(right.column("i").int64())
                f._append_column(right.column("f").float64())
                s._append_column(right.column("s").string())
                b._append_column(right.column("b").bool())
                var appended = DataFrame(
                    [
                        Series("i", i^),
                        Series("f", f^),
                        Series("s", s^),
                        Series("b", b^),
                    ]
                )
                var rows = model.rows.copy()
                rows.extend(extra.rows.copy())
                assert_model(
                    appended, ReferenceTable(model.names.copy(), rows^)
                )
                assert_model(source, model)
                assert_model(alias, model.slice(1, n - 1))
                assert_model(right, extra)
                for name in source.columns():
                    assert_true(
                        source.column(name)._shares_buffers_with(
                            alias.column(name)
                        )
                    )


def test_payload_snapshot_and_unaligned_validity_are_separate_contracts() raises:
    var payloads = List[Int64]()
    var valid = List[Bool]()
    for row in range(100):
        payloads.append(Int64(1000 + row))
        valid.append(row % 3 != 1)
    var owner = Column[Int64](payloads.copy(), valid.copy())
    for offset in range(16):
        var view = owner.slice(offset, 65)
        assert_equal(view.validity_offset(), offset)
        assert_true(
            view.unsafe_values() == owner.unsafe_values().unsafe_offset(offset)
        )
        var raw = view.to_list()
        assert_equal(len(raw), 65)
        for row in range(65):
            assert_equal(raw[row], payloads[offset + row])
            assert_equal(view.is_valid(row), valid[offset + row])
            var bit = (
                Int(view.unsafe_validity()[unsafe_offset=(offset + row) // 8])
                >> ((offset + row) % 8)
            ) & 1
            assert_equal(bit != 0, valid[offset + row])
        # The owned snapshot is independent even though the view shares storage.
        raw[0] = -1
        assert_equal(view.to_list()[0], payloads[offset])


def test_streamed_row_local_steps_keep_untouched_columns_as_views() raises:
    # A lazy step that only adds a column runs over the frame in morsels;
    # the columns no step changed are collected as windows of the stored
    # columns, and adjacent windows join back into one view of each: the
    # result shares their buffers rather than copying them.
    var n = 300_000
    var ints = List[Int64](capacity=n)
    var valid = List[Bool](capacity=n)
    var floats = List[Float64](capacity=n)
    for row in range(n):
        ints.append(Int64(row))
        valid.append(row % 7 != 3)
        floats.append(Float64(row) * 0.5)
    var frame = DataFrame(
        [
            Series("i", Column[Int64](ints^, valid)),
            Series("f", Column[Float64](floats^)),
        ]
    )
    var result = (
        frame.lazy()
        .with_columns((col("f") * 2.0).alias("g"))
        .collect(engine="cpu")
    )
    assert_equal(result.height(), n)
    for name in ["i", "f"]:
        assert_true(not result.column(name).is_chunked())
        assert_true(
            result.column(name)._shares_buffers_with(frame.column(name))
        )
    for row in [0, 3, 2048, 150_001, n - 1]:
        assert_equal(result.item(row, "g").float64(), Float64(row) * 1.0)
        assert_equal(result.item(row, "i").is_null(), row % 7 == 3)
