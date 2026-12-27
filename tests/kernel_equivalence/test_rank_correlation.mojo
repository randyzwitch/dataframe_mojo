"""The Spearman matrix kernel, which ranks each column once per set of
rows, equals a correlation worked out pair by pair from a quadratic
average-rank model: ties, NaN, constant and all-null columns, every number
width, chunked columns, columns that share a validity mask and columns
that do not, with one tile of rankings and with many."""
# contract-group: table.frame_ops
from std.math import isnan
from std.testing import assert_almost_equal, assert_equal, assert_true
from dataframe import Column, DataFrame, DataType, Series, concat
from dataframe.kernels.rank_correlation import spearman_matrix
from tests.support.pair_reduction_reference import PairReference


struct _Model(Movable):
    """Columns as Float64 values and validity, beside the same data as
    series of different types and layouts."""

    var values: List[List[Float64]]
    var valid: List[List[Bool]]
    var series: List[Series]

    def __init__(out self):
        self.values = List[List[Float64]]()
        self.valid = List[List[Bool]]()
        self.series = List[Series]()

    def add(
        mut self, values: List[Float64], valid: List[Bool], kind: Int
    ) raises:
        """kind 0: Float64. 1: Float32. 2: Int64. 3: Int16. 4: Float64 in
        three chunks. The values must be exact in the kind's type."""
        var name = "c" + String(len(self.series))
        var series = Series(name, Column[Float64](values.copy(), valid.copy()))
        if kind == 1:
            series = series.cast(DataType.FLOAT32)
        elif kind == 2:
            series = series.cast(DataType.INT64)
        elif kind == 3:
            series = series.cast(DataType.INT16)
        elif kind == 4:
            var frame = DataFrame([series.copy()])
            var third = len(values) // 3
            series = concat(
                [
                    frame.head(third),
                    frame.slice(third, 1),
                    frame.slice(third + 1),
                ]
            ).column(name)
        self.series.append(series^)
        self.values.append(values.copy())
        self.valid.append(valid.copy())


def _check(model: _Model, scratch_bytes: Int) raises:
    var width = len(model.series)
    var rows = List[Int]()
    for i in range(len(model.values[0])):
        rows.append(i)
    var got = spearman_matrix(model.series, scratch_bytes)
    assert_equal(len(got), width * (width + 1) // 2)
    var at = 0
    for i in range(width):
        for j in range(i, width):
            var want = PairReference(
                model.values[i],
                model.values[j],
                model.valid[i],
                model.valid[j],
                rows,
            ).spearman
            var pair = String(i) + "," + String(j)
            if isnan(want):
                assert_true(isnan(got[at]), pair)
            else:
                assert_almost_equal(got[at], want, pair, atol=1e-12)
                if i == j:
                    assert_equal(got[at], 1.0, pair)
            at += 1


def _generated(rows: Int) raises -> _Model:
    var nan = Float64(0) / Float64(0)
    var model = _Model()
    var state = UInt64(0x9E3779B97F4A7C15)
    for c in range(14):
        var values = List[Float64]()
        var valid = List[Bool]()
        for i in range(rows):
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            # Few distinct values, so most ranks are tied averages.
            var x = Float64(Int(state % 23) - 11)
            if c >= 10:
                x = Float64(Int((state >> 8) % 20011) - 10000)
            var keep = True
            if c == 2 or c == 3 or c == 4:
                # One mask for three columns.
                keep = i % 5 != 1
            elif c == 5:
                # A subset of that mask's rows.
                keep = i % 5 != 1 and i % 7 != 3
            elif c == 6:
                keep = (state >> 40) % 4 != 0
            elif c == 7:
                keep = False
            elif c == 8:
                # A NaN in a row that columns 2 to 5 never read.
                if i == 6:
                    x = nan
            elif c == 9:
                x = 4.0
            elif c == 12:
                keep = (state >> 44) % 3 != 0
                if x == 0:
                    x = -0.0
            values.append(x)
            valid.append(keep)
        var kind = 0
        if c == 1 or c == 6:
            kind = 1
        elif c == 3 or c == 11:
            kind = 2
        elif c == 4:
            kind = 3
        elif c == 5 or c == 10:
            kind = 4
        model.add(values, valid, kind)
    return model^


def test_spearman_matrix_matches_pairwise_reference() raises:
    for rows in [0, 1, 2, 9, 67, 301]:
        var model = _generated(rows)
        _check(model, 128 * 1024 * 1024)


def test_spearman_matrix_in_tiles_matches_pairwise_reference() raises:
    var model = _generated(131)
    # One ranking a tile, two, and five: rankings are 4 bytes a row and
    # two tiles are held at once.
    _check(model, 1)
    _check(model, 2 * 8 * 131)
    _check(model, 5 * 8 * 131)


def test_spearman_matrix_reversed_and_equal_columns() raises:
    var up = List[Float64]()
    var down = List[Float64]()
    for i in range(1000):
        up.append(Float64(i // 3))
        down.append(Float64(-(i // 3)))
    var got = spearman_matrix(
        [
            Series("u", Column[Float64](up.copy())),
            Series("d", Column[Float64](down^)),
            Series("v", Column[Float64](up^)),
        ]
    )
    assert_equal(got, [1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
