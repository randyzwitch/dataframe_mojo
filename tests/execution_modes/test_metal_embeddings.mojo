"""End-to-end ranking of Arrow-compatible fixed-width embedding columns."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from std.math import nan, sqrt
from dataframe import (
    Column,
    DataFrame,
    DataType,
    FeatureMatrix,
    ListColumn,
    Series,
)
from dataframe_metal.embeddings import ResidentEmbeddings


def _vectors(var data: List[Float32], width: Int) raises -> Series:
    var offsets = List[Int64]()
    for row in range(len(data) // width + 1):
        offsets.append(Int64(row * width))
    var child = Series("value", Column[Float32](data^))
    return Series("vectors", ListColumn(offsets^, child^)).cast(
        DataType.array(DataType.FLOAT32, width)
    )


# requires: metal
def test_metal_resident_embedding_scores_and_mask() raises:
    var vectors = _vectors(
        [9, 9, 1, 0, 1, 0, 0, 1, -2, 0, 0, 0, 9, 9], 2
    ).slice(1, 5)
    var index = ResidentEmbeddings(vectors, zero_copy=False)
    assert_true(not index.is_zero_copy())
    var start = index.transfers()
    assert_equal(start[0], 40)
    var hits = index.search([1, 0, 0, 1], 6)
    assert_equal(
        hits.column("query").int64().to_list(),
        List[Int64]([Int64(0), 0, 0, 0, 1, 1, 1, 1]),
    )
    assert_equal(
        hits.column("row").int64().to_list(),
        List[Int64]([Int64(0), 1, 2, 3, 2, 0, 1, 3]),
    )
    assert_equal(
        hits.column("score").float32().to_list(),
        List[Float32]([Float32(1), 1, 0, -1, 1, 0, 0, 0]),
    )
    assert_equal(index.transfers()[3] - start[3], 1)
    assert_equal(index.transfers()[0] - start[0], 16)
    assert_equal(index.transfers()[1], 120)
    var dot = index.search(
        [-1, 0],
        3,
        metric="inner_product",
        mask=List[UInt8]([UInt8(1), 0, 1, 1, 0]),
    )
    assert_equal(
        dot.column("row").int64().to_list(), List[Int64]([Int64(3), 2, 0])
    )
    assert_equal(
        dot.column("score").float32().to_list(),
        List[Float32]([Float32(2), 0, -1]),
    )
    var distance = index.search([0, 0], 3, metric="distance")
    assert_equal(
        distance.column("row").int64().to_list(), List[Int64]([Int64(4), 0, 1])
    )
    assert_equal(
        distance.column("score").float32().to_list(),
        List[Float32]([Float32(0), 1, 1]),
    )
    assert_equal(index.search([0, 0], 1).height(), 0)
    assert_equal(
        index.search(
            [1, 1], 1, mask=List[UInt8]([UInt8(0), 0, 0, 0, 0])
        ).height(),
        0,
    )
    assert_equal(index.memory_info().live_reserved, 40)
    assert_true(index.memory_info().peak_reserved > 40)


# requires: metal
def test_metal_embedding_feature_matrix_shared_slice_and_copy() raises:
    var sliced = Series("x", Column[Float32]([99, 1, 0, 0, 1])).slice(1, 4)
    var shared = FeatureMatrix[DType.float32](DataFrame([sliced.copy()]))
    assert_true(shared.shares_input())
    var mapped = ResidentEmbeddings.from_matrix(shared)
    assert_true(mapped.is_zero_copy())
    assert_equal(mapped.transfers()[0], 0)
    var baseline = ResidentEmbeddings(
        _vectors([1, 0, 0, 1], 1), zero_copy=False
    )
    assert_true(
        mapped.search([1], 4, metric="inner_product").equals(
            baseline.search([1], 4, metric="inner_product")
        )
    )

    var copied = FeatureMatrix[DType.float32](
        DataFrame([sliced.copy()]), copy=True
    )
    assert_true(not copied.shares_input())
    var uploaded = ResidentEmbeddings.from_matrix(copied, zero_copy=False)
    assert_true(not uploaded.is_zero_copy())
    assert_true(uploaded.search([1], 4).equals(baseline.search([1], 4)))


# requires: metal
def test_metal_embedding_feature_matrix_row_major_validation() raises:
    var frame = DataFrame(
        [
            Series("a", Column[Float32]([1, 0, 0])),
            Series("b", Column[Float32]([0, 1, 0])),
        ]
    )
    var row_major = FeatureMatrix[DType.float32](frame)
    var index = ResidentEmbeddings.from_matrix(row_major)
    assert_equal(
        index.search([1, 0], 2).column("row").int64().value(0), Int64(0)
    )
    var column_major = FeatureMatrix[DType.float32](frame, order="F")
    with assert_raises(contains="row-major"):
        _ = ResidentEmbeddings.from_matrix(column_major)
    var missing = FeatureMatrix[DType.float32](
        DataFrame([Series("x", Column[Float32]([nan[DType.float32](), 1]))]),
        null_as_nan=True,
    )
    with assert_raises(contains="finite"):
        _ = ResidentEmbeddings.from_matrix(missing)
    var empty = FeatureMatrix[DType.float32](DataFrame(List[Series]()))
    with assert_raises(contains="dimensions"):
        _ = ResidentEmbeddings.from_matrix(empty)
    var too_large = FeatureMatrix[DType.float32](
        DataFrame([Series("x", Column[Float32]([1e7, 1]))])
    )
    with assert_raises(contains="magnitude"):
        _ = ResidentEmbeddings.from_matrix(too_large)


# requires: metal
def test_metal_embedding_merge_tails_and_stable_ties() raises:
    for width in [31, 32, 33]:
        var values = List[Float32](length=385 * width, fill=0)
        for i in range(385):
            values[i * width] = Float32(i % 128)
            values[i * width + 1] = 1
        var index = ResidentEmbeddings(_vectors(values^, width))
        var q = List[Float32](length=width, fill=0)
        q[0] = 1
        var hits = index.search(q, 128, metric="inner_product")
        var rows = hits.column("row").int64()
        for i in range(128):
            assert_equal(rows.value(i), Int64(127 - i // 3 + 128 * (i % 3)))
        var best = index.search(q, 1)
        assert_equal(best.column("row").int64().value(0), Int64(127))
        var expected = Float32(127) / sqrt(Float32(127 * 127 + 1))
        assert_true(
            abs(best.column("score").float32().value(0) - expected) < 1e-5
        )


# requires: metal
def test_metal_embedding_validation_and_budget_recovery() raises:
    var empty = ResidentEmbeddings(_vectors(List[Float32](), 2))
    assert_equal(empty.search([1, 2], 2).height(), 0)
    var vectors = _vectors([1, 2, 3, 4], 2)
    with assert_raises():
        _ = ResidentEmbeddings(vectors, memory_limit_bytes=15)
    with assert_raises():
        _ = ResidentEmbeddings(_vectors([1, nan[DType.float32]()], 2))
    with assert_raises():
        _ = ResidentEmbeddings(_vectors([1, 1e-9], 2))
    var index = ResidentEmbeddings(vectors, memory_limit_bytes=100)
    assert_true(not index.is_zero_copy())
    with assert_raises():
        _ = index.search([1], 1)
    with assert_raises():
        _ = index.search([1, 2], 0)
    with assert_raises():
        _ = index.search([1, 2], 129)
    with assert_raises():
        _ = index.search([1, 2], 1, metric="bad")
    with assert_raises():
        _ = index.search([1, 2], 1, mask=List[UInt8]([UInt8(1)]))
    with assert_raises():
        _ = index.search([1, 1e9], 1)
    with assert_raises():
        _ = index.search([1, 2], 2)
    assert_equal(index.memory_info().live_reserved, 16)
    assert_equal(index.search([1, 2], 1).height(), 1)


# requires: metal
def test_metal_embedding_chunks_and_invalid_children() raises:
    var first = _vectors([0, 1, 0, 2, 2, 3], 2).slice(1, 2)
    var second = _vectors([1, 1, 2, 2], 2)
    var index = ResidentEmbeddings(Series._from_chunks([first^, second^]))
    var hits = index.search([1, 1], 2, metric="inner_product")
    assert_equal(
        hits.column("row").int64().to_list(), List[Int64]([Int64(1), 3])
    )
    assert_equal(index.search(List[Float32](), 1).height(), 0)
    with assert_raises():
        _ = ResidentEmbeddings(Series("x", Column[Int32]([1, 2])))
    var child = Series("v", Column[Float32]([1, 2], [True, False]))
    var bad = Series("x", ListColumn([0, 2], child^)).cast(
        DataType.array(DataType.FLOAT32, 2)
    )
    with assert_raises():
        _ = ResidentEmbeddings(bad)


def _mapped_slice() raises -> ResidentEmbeddings:
    var vectors = _vectors(
        [
            7,
            9,
            8,
            1,
            0,
            0,
            0,
            2,
            0,
            0,
            0,
            -1,
            5,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            0,
            9,
            9,
            9,
        ],
        3,
    )
    return ResidentEmbeddings(vectors.slice(1, 6))


# requires: metal
def test_metal_embedding_mapping_lifetime() raises:
    var index = _mapped_slice()
    assert_true(index.is_zero_copy())
    assert_equal(index.transfers()[0], 0)
    var live = index.memory_info().mapped_input
    assert_true(live >= 72)
    var copy = ResidentEmbeddings(
        _vectors([1, 0, 0, 0, 2, 0, 0, 0, -1, 5, 1, 0, 0, 0, 0, 0, 1, 0], 3),
        zero_copy=False,
    )
    assert_equal(copy.transfers()[0], 72)
    var queries: List[Float32] = [1, 0, 0, 0, 1, 0]
    for metric in ["cosine", "distance", "inner_product"]:
        var mask: List[UInt8] = [1, 0, 1, 1, 1, 1]
        var expected = copy.search(queries, 6, metric=metric, mask=mask.copy())
        var actual = index.search(queries, 6, metric=metric, mask=mask.copy())
        assert_true(actual.equals(expected))
    assert_equal(index.memory_info().live_reserved, live)
    for at in [0, 15, 16, 17]:
        var data = List[Float32](length=18, fill=1)
        data[at] = nan[DType.float32]()
        with assert_raises():
            _ = ResidentEmbeddings(_vectors(data^, 3))
