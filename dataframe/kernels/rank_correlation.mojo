"""Spearman rank correlation of every pair of a table's columns.

Spearman's coefficient of two columns is Pearson's r of their average
ranks, taken over the rows where neither is null. A column's ranks depend
only on its own values and on which rows take part, so every pair that
shares one set of rows can reuse one ranking of each column: the columns
are grouped by validity mask, and for each pair of groups every member is
ranked once on the rows both groups hold.

A ranking is kept as one Int32 per row: twice the average rank minus
(rows + 1), which is twice the distance from the mean rank and always a
whole number. Rows outside the mask hold 0, so a pair's co-moment is a
plain dot product of two such arrays with no validity test, and scaling
both sides by two cancels in r.
"""
from std.bit import pop_count
from std.math import isnan, sqrt
from std.memory import Pointer
from dataframe.dtype import DataType
from dataframe.kernels.rank import _key, _pack
from dataframe.parallel import Job, run_jobs, worker_count
from dataframe.series import Series
from dataframe.storage.column import Column

# Rankings held at once, in bytes. A table wider than this allows is
# ranked a tile of columns at a time, and each tile is ranked again for
# every tile it is paired with: more sorting, but scratch memory that does
# not grow with the table's width.
comptime RANK_SCRATCH_BYTES = 128 * 1024 * 1024

# The largest row count a centered rank fits in Int32 for: its magnitude
# is below the number of ranked rows.
comptime MAX_RANKED_ROWS = 2147483647


def _floats(input: Series) raises -> Series:
    """The values as one contiguous Float64 column."""
    var series = input.rechunk() if input.is_chunked() else input.copy()
    if series.dtype() != DataType.FLOAT64:
        series = series.cast(DataType.FLOAT64)
    return series^


@always_inline
def _dot(
    a: Pointer[Int32, MutAnyOrigin], b: Pointer[Int32, MutAnyOrigin], rows: Int
) -> Float64:
    """The sum of a[i] * b[i] in Float64: a product of two centered ranks
    can pass Int64 once summed over millions of rows. Lanes are summed in
    a fixed order, so equal inputs give equal sums whichever pair they
    belong to (a column against a copy of itself gives exactly 1)."""
    var sums = SIMD[DType.float64, 8](0)
    var i = 0
    while i + 8 <= rows:
        sums += (
            a.unsafe_load[width=8](i).cast[DType.float64]()
            * b.unsafe_load[width=8](i).cast[DType.float64]()
        )
        i += 8
    var total = sums.reduce_add()
    while i < rows:
        total += Float64(a[unsafe_offset=i]) * Float64(b[unsafe_offset=i])
        i += 1
    return total


struct _MaskJob(Job):
    """One column's validity as 64-bit words, row 0 in bit 0 of word 0;
    empty when the column has no nulls."""

    var source: Series
    var words: List[UInt64]

    def __init__(out self, source: Series):
        self.source = source.copy()
        self.words = List[UInt64]()

    def run(mut self) raises:
        var series = _floats(self.source)
        ref column = series._data[Column[Float64]]
        if column.null_count() == 0:
            return
        var rows = len(column)
        var words = List[UInt64](length=(rows + 63) // 64, fill=0)
        for i in range(rows):
            if column._valid(i):
                words[i >> 6] |= UInt64(1) << UInt64(i & 63)
        self.words = words^


struct _RankJob(Job):
    """Rank one column over the rows of a mask (every row when the mask is
    empty): `centered[i]` is twice row i's average rank minus (ranked rows
    + 1), and 0 outside the mask. `moment` is the sum of their squares.
    `nan` is set, and the ranks left unwritten, when a ranked row holds
    NaN: every correlation with the column on these rows is then NaN."""

    var source: Series
    var column: Int
    # Address of the mask's words; the caller keeps them alive.
    var mask: Int
    var masked: Bool
    var count: Int
    var centered: List[Int32]
    var moment: Float64
    var nan: Bool

    def __init__(
        out self, source: Series, column: Int, mask: List[UInt64], count: Int
    ):
        self.source = source.copy()
        self.column = column
        self.mask = Int(mask.unsafe_ptr())
        self.masked = len(mask) > 0
        self.count = count
        self.centered = List[Int32]()
        self.moment = 0
        self.nan = False

    def run(mut self) raises:
        var series = _floats(self.source)
        ref column = series._data[Column[Float64]]
        var rows = len(column)
        var values = column._ptr()
        var mask = Pointer[UInt64, MutAnyOrigin](unsafe_from_address=self.mask)
        # Sorting (value key, row) as one integer orders the rows by value
        # and keeps each value's row beside it; equal values (-0.0 and 0.0
        # included) share a key, so a run of one key is one group of ties.
        var keyed = List[UInt128](capacity=self.count)
        for i in range(rows):
            if (
                self.masked
                and ((mask[unsafe_offset=i >> 6] >> UInt64(i & 63)) & 1) == 0
            ):
                continue
            var value = values[unsafe_offset=i]
            if isnan(value):
                self.nan = True
                return
            keyed.append(_pack(_key(value, False), i))
        sort(keyed)
        var centered = List[Int32](length=rows, fill=0)
        var out = centered.unsafe_ptr()
        var ranked = len(keyed)
        var first = 0
        while first < ranked:
            var key = keyed[first] >> 64
            var last = first + 1
            while last < ranked and (keyed[last] >> 64) == key:
                last += 1
            # Sorted positions first..last-1 are ranks first+1..last, whose
            # average doubled is first + last + 1; the mean rank doubled
            # is ranked + 1.
            var value = Int32(first + last - ranked)
            for k in range(first, last):
                out[unsafe_offset=Int(keyed[k] & UInt128(UInt64.max))] = value
            first = last
        self.moment = _dot(out, out, rows)
        self.centered = centered^
        _ = series^


struct _PairJob(Job):
    """One ranked column against several others: Pearson's r of each pair
    of centered ranks, NaN when either side holds a NaN or is constant
    (fewer than two rows included)."""

    var rows: Int
    var left: Int
    var left_moment: Float64
    var left_nan: Bool
    var rights: List[Int]
    var right_moments: List[Float64]
    var right_nans: List[Bool]
    # Where each result goes in the caller's output.
    var targets: List[Int]
    var results: List[Float64]

    def __init__(
        out self, rows: Int, left: Int, left_moment: Float64, left_nan: Bool
    ):
        self.rows = rows
        self.left = left
        self.left_moment = left_moment
        self.left_nan = left_nan
        self.rights = List[Int]()
        self.right_moments = List[Float64]()
        self.right_nans = List[Bool]()
        self.targets = List[Int]()
        self.results = List[Float64]()

    def run(mut self) raises:
        var left = Pointer[Int32, MutAnyOrigin](unsafe_from_address=self.left)
        for k in range(len(self.rights)):
            var product = self.left_moment * self.right_moments[k]
            if self.left_nan or self.right_nans[k] or product == 0:
                self.results.append(Float64(0) / Float64(0))
                continue
            var right = Pointer[Int32, MutAnyOrigin](
                unsafe_from_address=self.rights[k]
            )
            self.results.append(_dot(left, right, self.rows) / sqrt(product))


def _run[J: Job](mut jobs: List[J], rows: Int) raises:
    """Run the jobs, each a pass or more over `rows` rows, on as many
    threads as that many rows in all would be given."""
    if len(jobs) > 1 and worker_count(rows * len(jobs)) > 1:
        run_jobs(jobs)
    else:
        for j in range(len(jobs)):
            jobs[j].run()


def _rank(
    columns: List[Series],
    members: List[Int],
    first: Int,
    last: Int,
    mask: List[UInt64],
    count: Int,
    rows: Int,
) raises -> List[_RankJob]:
    """The rankings of columns members[first:last] on the mask's rows."""
    var jobs = List[_RankJob](capacity=last - first)
    for k in range(first, last):
        jobs.append(_RankJob(columns[members[k]], members[k], mask, count))
    _run(jobs, rows)
    return jobs^


def _correlate(
    left: List[_RankJob],
    right: List[_RankJob],
    triangle: Bool,
    width: Int,
    rows: Int,
    mut out: List[Float64],
) raises:
    """Write r of every (left, right) pair to its place in the upper
    triangle `out` of a `width` column matrix. With `triangle`, the two
    lists are one list and each unordered pair is computed once, a column
    with itself included."""
    var jobs = List[_PairJob](capacity=len(left))
    for a in range(len(left)):
        var job = _PairJob(
            rows,
            Int(left[a].centered.unsafe_ptr()),
            left[a].moment,
            left[a].nan,
        )
        for b in range(a if triangle else 0, len(right)):
            var i = min(left[a].column, right[b].column)
            var j = max(left[a].column, right[b].column)
            job.rights.append(Int(right[b].centered.unsafe_ptr()))
            job.right_moments.append(right[b].moment)
            job.right_nans.append(right[b].nan)
            # Row i of the upper triangle starts after rows 0..i-1, which
            # hold width, width - 1, ... entries.
            job.targets.append(i * width - i * (i - 1) // 2 + (j - i))
        jobs.append(job^)
    _run(jobs, rows * max(1, len(right)))
    for j in range(len(jobs)):
        for k in range(len(jobs[j].targets)):
            out[jobs[j].targets[k]] = jobs[j].results[k]


def spearman_matrix(
    columns: List[Series], scratch_bytes: Int = RANK_SCRATCH_BYTES
) raises -> List[Float64]:
    """Spearman's rank correlation of every pair of numeric columns of one
    length (at most `MAX_RANKED_ROWS` rows): the upper triangle of the
    matrix row by row, the diagonal included. Each pair uses the rows
    where neither column is null; ties take the average of the ranks they
    span; a NaN among a pair's rows, a constant side, or fewer than two
    rows gives NaN.

    Columns with the same validity mask are ranked once for all the pairs
    among them. Columns with different masks are ranked on the rows both
    masks hold, once for each pair of masks. At most `scratch_bytes` of
    rankings (and never fewer than two) are held at a time."""
    var width = len(columns)
    var out = List[Float64](
        length=width * (width + 1) // 2, fill=Float64(0) / Float64(0)
    )
    if width == 0:
        return out^
    var rows = len(columns[0])
    if rows > MAX_RANKED_ROWS:
        raise Error("spearman_matrix: too many rows to rank")

    # Group the columns by validity mask.
    var probes = List[_MaskJob](capacity=width)
    for column in columns:
        if len(column) != rows:
            raise Error("spearman_matrix: columns differ in length")
        probes.append(_MaskJob(column))
    _run(probes, rows)
    var masks = List[List[UInt64]]()
    var members = List[List[Int]]()
    for c in range(width):
        var found = -1
        for k in range(len(masks)):
            if masks[k] == probes[c].words:
                found = k
                break
        if found < 0:
            found = len(masks)
            masks.append(probes[c].words.copy())
            members.append(List[Int]())
        members[found].append(c)
    _ = probes^

    # Two tiles of rankings are held at once, 4 bytes a row each.
    var tile = max(1, scratch_bytes // (8 * max(rows, 1)))
    for a in range(len(masks)):
        for b in range(a, len(masks)):
            # The rows both groups hold. An empty mask holds every row.
            var mask = masks[a].copy()
            if a != b:
                if len(mask) == 0:
                    mask = masks[b].copy()
                elif len(masks[b]) > 0:
                    for w in range(len(mask)):
                        mask[w] &= masks[b][w]
            var count = rows
            if len(mask) > 0:
                count = 0
                for word in mask:
                    count += Int(pop_count(word))
            var lefts = len(members[a])
            var rights = len(members[b])
            for la in range(0, lefts, tile):
                var left = _rank(
                    columns,
                    members[a],
                    la,
                    min(lefts, la + tile),
                    mask,
                    count,
                    rows,
                )
                if a == b:
                    _correlate(left, left, True, width, rows, out)
                # Within one group, earlier tiles have already been paired
                # with this one.
                for lb in range(la + tile if a == b else 0, rights, tile):
                    var right = _rank(
                        columns,
                        members[b],
                        lb,
                        min(rights, lb + tile),
                        mask,
                        count,
                        rows,
                    )
                    _correlate(left, right, False, width, rows, out)
            _ = mask^
    return out^
