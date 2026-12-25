"""The sorted order of rows whose key is already in at most two sorted runs.

A column that is one sorted run followed by another (two sorted tables put
one after the other, as `merge_sorted` does) needs no sort: its order is the
merge of the two runs, which only compares keys. Sorting it the general way
would first encode every key into a sort record and carry each row's
position as the tie-breaker.

The work is two rounds of tasks. The first reads the key once and counts
the places where a row sorts before the row above it: none means the rows
are in order already, one is the boundary between two runs, and at two a
task stops reading, since the column then needs a real sort (`merged`
stays False and the caller sorts). `starts_in_runs` asks the same of the
first rows alone, before the key is made contiguous. The second round
merges. So that every thread has its own share, the longer run is cut
into equal pieces and a binary search finds, for each cut, the row of the
other run that the cut's key sends to the same place; each task then
merges one piece of both runs and writes the rows straight to its range
of the order.

Rows with equal keys keep their input order: a tie takes the first run's
row, and the cuts send equal keys of the two runs to the same side in that
order. That is the order a stable sort gives, so the result is the same
whether or not this path is taken.

The key is one column of a fixed-width number type (integers, floats, and
the temporal and decimal types stored as integers). Text, categories
(ordered by their labels, not their codes) and several keys compare through
the sort's key records and are left to it.
"""
from std.memory import Pointer

from dataframe.dtype import NUMERIC_DTYPES
from dataframe.kernels.binary import validity
from dataframe.parallel import Rounds, worker_count
from dataframe.series import Series
from dataframe.storage.column import Column

comptime _START = 0
comptime _SCAN = 1
comptime _MERGE = 2
comptime _DONE = 3


@always_inline
def _precedes[
    D: DType, plain: Bool
](
    a: Scalar[D],
    a_valid: Bool,
    b: Scalar[D],
    b_valid: Bool,
    descending: Bool,
    nulls_last: Bool,
) -> Bool:
    """Whether a row with key `a` sorts strictly before one with key `b`.
    Nulls go to the end `nulls_last` names whatever the direction; NaN is
    the largest value and equal to itself; -0.0 equals 0.0. `plain`: the
    column has no nulls, so the flags are not read."""
    comptime if not plain:
        if not (a_valid and b_valid):
            if a_valid == b_valid:
                return False
            return a_valid == nulls_last
    comptime if D.is_floating_point():
        var a_nan = a != a
        var b_nan = b != b
        if a_nan or b_nan:
            if a_nan and b_nan:
                return False
            return a_nan == descending
    return b < a if descending else a < b


def _descents[
    D: DType, plain: Bool
](
    values: Pointer[Scalar[D], MutAnyOrigin],
    valid: Pointer[Bool, MutAnyOrigin],
    lo: Int,
    hi: Int,
    descending: Bool,
    nulls_last: Bool,
) -> Tuple[Int, Int]:
    """Among rows [lo, hi), how many sort before the row above them (the
    count stops at two) and the first such row."""
    var count = 0
    var first = -1
    for i in range(max(lo, 1), hi):
        var a_valid = True
        var b_valid = True
        comptime if not plain:
            a_valid = valid[unsafe_offset=i]
            b_valid = valid[unsafe_offset=i - 1]
        if _precedes[D, plain](
            values[unsafe_offset=i],
            a_valid,
            values[unsafe_offset=i - 1],
            b_valid,
            descending,
            nulls_last,
        ):
            count += 1
            if count == 1:
                first = i
            else:
                break
    return (count, first)


def _bound[
    D: DType, plain: Bool
](
    values: Pointer[Scalar[D], MutAnyOrigin],
    valid: Pointer[Bool, MutAnyOrigin],
    lo: Int,
    hi: Int,
    pivot: Int,
    after_equal: Bool,
    descending: Bool,
    nulls_last: Bool,
) -> Int:
    """The first row of the sorted rows [lo, hi) that does not sort before
    row `pivot`, or with `after_equal` the first that sorts after it."""
    var pivot_valid = True
    comptime if not plain:
        pivot_valid = valid[unsafe_offset=pivot]
    var x = values[unsafe_offset=pivot]
    var low = lo
    var high = hi
    while low < high:
        var mid = low + (high - low) // 2
        var mid_valid = True
        comptime if not plain:
            mid_valid = valid[unsafe_offset=mid]
        var y = values[unsafe_offset=mid]
        var left: Bool
        if after_equal:
            left = not _precedes[D, plain](
                x, pivot_valid, y, mid_valid, descending, nulls_last
            )
        else:
            left = _precedes[D, plain](
                y, mid_valid, x, pivot_valid, descending, nulls_last
            )
        if left:
            low = mid + 1
        else:
            high = mid
    return low


def _merge_piece[
    D: DType, plain: Bool
](
    values: Pointer[Scalar[D], MutAnyOrigin],
    valid: Pointer[Bool, MutAnyOrigin],
    first: Int,
    first_end: Int,
    second: Int,
    second_end: Int,
    into: Pointer[Int, MutAnyOrigin],
    descending: Bool,
    nulls_last: Bool,
):
    """Rows [first, first_end) of the first run and [second, second_end)
    of the second, each sorted, merged into `into`. A tie takes the first
    run's row."""
    var i = first
    var j = second
    var k = 0
    while i < first_end and j < second_end:
        var i_valid = True
        var j_valid = True
        comptime if not plain:
            i_valid = valid[unsafe_offset=i]
            j_valid = valid[unsafe_offset=j]
        if _precedes[D, plain](
            values[unsafe_offset=j],
            j_valid,
            values[unsafe_offset=i],
            i_valid,
            descending,
            nulls_last,
        ):
            into[unsafe_offset=k] = j
            j += 1
        else:
            into[unsafe_offset=k] = i
            i += 1
        k += 1
    while i < first_end:
        into[unsafe_offset=k] = i
        i += 1
        k += 1
    while j < second_end:
        into[unsafe_offset=k] = j
        j += 1
        k += 1


def run_merge_key(key: Series) -> Bool:
    """Whether `key` is a column whose rows this module can compare: a
    fixed-width number type that sorts by its stored values."""
    if key.dtype().is_categorical() or key.dtype().is_nested():
        return False
    var chunk = key.chunks()[0].copy() if key.is_chunked() else key.copy()
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if chunk._data.isa[Column[Scalar[D]]]():
            return True
    return False


# Rows read by `starts_in_runs`.
comptime _HEAD = 1024


def starts_in_runs(
    key: Series, descending: Bool, nulls_last: Bool
) raises -> Bool:
    """Whether the first rows of `key` are at most two sorted runs. Rows in
    no order show it at once, so a False here spares the caller making the
    whole key contiguous only to learn it must sort."""
    var head = key.slice(0, min(len(key), _HEAD))
    var rounds = RunMergeRounds(
        head.rechunk() if head.is_chunked() else head.copy(),
        descending,
        nulls_last,
    )
    var tasks = rounds.next_round()
    for task in range(tasks):
        rounds.round_task(task)
    var count = 0
    for entry in rounds.found:
        count += entry[0]
    return count <= 1


struct RunMergeRounds(Movable, Rounds):
    """The sorted order of `key`'s rows when they are at most two sorted
    runs, as rounds of tasks (see the module docstring). Once no round is
    left, `merged` says whether they were, and `take_order` gives the
    order."""

    # One contiguous column, kept so the pointers below stay valid.
    var key: Series
    # Whether the key has no nulls; `valid` then holds one unread flag.
    var plain: Bool
    var valid: List[Bool]
    var descending: Bool
    var nulls_last: Bool
    var rows: Int
    var stage: Int
    # The scan's ranges, and per range its count and first place.
    var bounds: List[Int]
    var found: List[Tuple[Int, Int]]
    # Rows before `boundary` are the first run.
    var boundary: Int
    # By piece of the merge: its first row in each run. One entry more
    # than there are pieces.
    var first_cuts: List[Int]
    var second_cuts: List[Int]
    var merged: Bool
    var order: List[Int]

    def __init__(
        out self, key: Series, descending: Bool, nulls_last: Bool
    ) raises:
        """`key` must pass `run_merge_key` and be contiguous."""
        self.key = key.copy()
        self.plain = key.null_count() == 0
        self.valid = [True] if self.plain else validity(key)
        self.descending = descending
        self.nulls_last = nulls_last
        self.rows = len(key)
        self.stage = _START
        self.bounds = List[Int]()
        self.found = List[Tuple[Int, Int]]()
        self.boundary = 0
        self.first_cuts = List[Int]()
        self.second_cuts = List[Int]()
        self.merged = False
        self.order = List[Int]()

    def next_round(mut self) raises -> Int:
        var n = self.rows
        if self.stage == _START:
            var tasks = worker_count(n)
            for t in range(tasks + 1):
                self.bounds.append(n * t // tasks)
            self.found = List[Tuple[Int, Int]](length=tasks, fill=(0, -1))
            self.stage = _SCAN
            return tasks
        if self.stage == _SCAN:
            var count = 0
            self.boundary = n
            for entry in self.found:
                if entry[0] > 0 and count == 0:
                    self.boundary = entry[1]
                count += entry[0]
            if count > 1:
                self.stage = _DONE
                return 0
            self._cut()
            self.order = List[Int](unsafe_uninit_length=n)
            self.merged = True
            self.stage = _MERGE
            return len(self.first_cuts) - 1
        self.stage = _DONE
        return 0

    def _cut(mut self):
        """Split both runs into as many pieces as there are tasks: equal
        pieces of the longer run, and for each cut the row of the other
        run that belongs at the same place. A cut in the first run sends
        the second run's equal keys after it, and a cut in the second run
        sends the first run's equal keys before it, which keeps ties in
        input order."""
        var n = self.rows
        var m = self.boundary
        var pieces = worker_count(n)
        var cut_first = m >= n - m
        self.first_cuts.append(0)
        self.second_cuts.append(m)
        for p in range(1, pieces):
            var a: Int
            var b: Int
            if cut_first:
                a = m * p // pieces
                b = self._search(m, n, a, False) if a < m else n
            else:
                b = m + (n - m) * p // pieces
                a = self._search(0, m, b, True)
            # Cuts never go backwards: equal pivots give equal cuts.
            self.first_cuts.append(max(a, self.first_cuts[p - 1]))
            self.second_cuts.append(max(b, self.second_cuts[p - 1]))
        self.first_cuts.append(m)
        self.second_cuts.append(n)

    def _search(self, lo: Int, hi: Int, pivot: Int, after_equal: Bool) -> Int:
        var plain = self.plain
        var valid = Pointer[Bool, MutAnyOrigin](
            unsafe_from_address=Int(self.valid.unsafe_ptr())
        )
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if self.key._data.isa[Column[Scalar[D]]]():
                var values = self.key._data[Column[Scalar[D]]]._ptr()
                if plain:
                    return _bound[D, True](
                        values,
                        valid,
                        lo,
                        hi,
                        pivot,
                        after_equal,
                        self.descending,
                        self.nulls_last,
                    )
                return _bound[D, False](
                    values,
                    valid,
                    lo,
                    hi,
                    pivot,
                    after_equal,
                    self.descending,
                    self.nulls_last,
                )
        return lo

    def round_task(mut self, task: Int) raises:
        var plain = self.plain
        var valid = Pointer[Bool, MutAnyOrigin](
            unsafe_from_address=Int(self.valid.unsafe_ptr())
        )
        var descending = self.descending
        var nulls_last = self.nulls_last
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if self.key._data.isa[Column[Scalar[D]]]():
                var values = self.key._data[Column[Scalar[D]]]._ptr()
                if self.stage == _SCAN:
                    var lo = self.bounds[task]
                    var hi = self.bounds[task + 1]
                    if plain:
                        self.found[task] = _descents[D, True](
                            values, valid, lo, hi, descending, nulls_last
                        )
                    else:
                        self.found[task] = _descents[D, False](
                            values, valid, lo, hi, descending, nulls_last
                        )
                    return
                var first = self.first_cuts[task]
                var second = self.second_cuts[task]
                var into = Pointer[Int, MutAnyOrigin](
                    unsafe_from_address=Int(self.order.unsafe_ptr())
                    + 8 * (first + second - self.boundary)
                )
                if plain:
                    _merge_piece[D, True](
                        values,
                        valid,
                        first,
                        self.first_cuts[task + 1],
                        second,
                        self.second_cuts[task + 1],
                        into,
                        descending,
                        nulls_last,
                    )
                else:
                    _merge_piece[D, False](
                        values,
                        valid,
                        first,
                        self.first_cuts[task + 1],
                        second,
                        self.second_cuts[task + 1],
                        into,
                        descending,
                        nulls_last,
                    )
                return

    def take_order(mut self) -> List[Int]:
        """The rows in sorted order, moved out once no round is left."""
        var taken = List[Int]()
        swap(taken, self.order)
        return taken^
