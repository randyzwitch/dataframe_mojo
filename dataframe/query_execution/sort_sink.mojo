"""A sort of a whole input, or its first rows (a top-N), run as rounds of
tasks of the query's schedule rather than as one task that starts its
kernels' jobs.

The rounds are the key sort's (`SortRounds`: runs, merge boundaries,
merged partitions; or `TopNRounds`: a heap per range of rows, combined;
or, for one number key, `RunMergeRounds`, after a round that copies a
chunked key into one column) followed by the gather's (`GatherRounds`: chunked columns made
contiguous, then every column's rows gathered into sorted order, one
range of output rows a task). Each round needs only the one before it,
so a pipeline's finish runs them one after another. The gathered columns
may be fewer than the input's: a projection of columns above the sort
gathers only its own, so keys it drops are never copied.
"""
from std.collections import Optional

from dataframe.frame import DataFrame
from dataframe.kernels.gather import GatherRounds
from dataframe.parallel import Rounds, partitions, worker_count
from dataframe.series import ChunkMerge, Series
from dataframe.sorting.run_merge import (
    RunMergeRounds,
    run_merge_key,
    starts_in_runs,
)
from dataframe.sorting.sort import SortRounds, TopNRounds, top_n

# The round that ran last.
comptime _KEYS = 0
comptime _ROWS = 1
comptime _DONE = 2
# Before the key sort: reading the key for sorted runs (`RunMergeRounds`).
comptime _RUNS = 3
# Before that: copying a chunked key into one column (`ChunkMerge`), not
# started yet, then its round.
comptime _FLAT = 4
comptime _COPY = 5


struct SortSink(Movable, Rounds):
    """The rows of `input` sorted by key columns, all of them or the first
    `limit`, as rounds (see the module docstring); `take_result` once no
    round is left."""

    # The columns gathered into sorted order.
    var input: DataFrame
    var limit: Int
    # The rows of the result.
    var rows: Int
    # The key sort: a full sort, or (`top_n`) a top-N.
    var keys: List[SortRounds]
    var top: List[TopNRounds]
    # A single number key is first read for sorted runs: at most two are
    # merged with no sort. With more, the full sort is built from the
    # fields below.
    var runs: List[RunMergeRounds]
    var sort_keys: List[Series]
    var descending: List[Bool]
    var nulls_last: List[Bool]
    var maintain_order: Bool
    # A chunked key's copy into one column, by row ranges (`bounds`), and
    # the input column it replaces once copied ("" for none).
    var merge: List[ChunkMerge]
    var bounds: List[Int]
    var key_name: String
    var gather: List[GatherRounds]
    var stage: Int
    var result: DataFrame

    def __init__(
        out self,
        var input: DataFrame,
        by: List[String],
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool,
        limit: Int = -1,
        gathered: Optional[DataFrame] = None,
    ) raises:
        """`gathered`: the columns to gather, with `input`'s rows (none:
        every column of `input`)."""
        var keys = List[Series](capacity=len(by))
        for name in by:
            keys.append(input.column(name))
        self.limit = limit
        self.rows = 0
        self.keys = List[SortRounds]()
        self.top = List[TopNRounds]()
        self.runs = List[RunMergeRounds]()
        self.sort_keys = List[Series]()
        self.descending = descending.copy()
        self.nulls_last = nulls_last.copy()
        self.maintain_order = maintain_order
        self.stage = _KEYS
        self.merge = List[ChunkMerge]()
        self.bounds = List[Int]()
        self.gather = List[GatherRounds]()
        self.result = DataFrame(List[Series]())
        # Not with `gathered`: its columns are a projection's outputs, and
        # one with the key's name need not be the key.
        self.key_name = String("") if gathered else by[0]
        var height = input.height()
        var runs = (
            not top_n(height, limit)
            and len(keys) == 1
            and height > 1
            and run_merge_key(keys[0])
            and starts_in_runs(keys[0], descending[0], nulls_last[0])
        )
        # The runs are read from one contiguous column. A chunked key is
        # copied into one first, as a round of the schedule: every task
        # fills its own range of rows of a column allocated up front, so
        # the copy is split over the same threads as the rest of the sort.
        # (Copying it with `Series.rechunk` here would start that work as
        # jobs of its own, inside a task the schedule already runs.) A key
        # whose merged copy is already kept is read from that copy, and
        # one `ChunkMerge` cannot copy (constant chunks) takes the sort.
        var merge = Optional[ChunkMerge](None)
        if runs and keys[0].is_chunked():
            merge = ChunkMerge.of(keys[0])
            if not merge:
                runs = keys[0]._chunked.value()[].cache[].state.load() == 2
        if gathered:
            self.input = gathered.value().copy()
        else:
            self.input = input^
        if merge:
            self.bounds = partitions(height, worker_count(height), 64)
            self.merge.append(merge.take())
            self.stage = _FLAT
        elif runs:
            self._read_runs(keys[0].rechunk())
        elif top_n(height, limit):
            self.top.append(
                TopNRounds(keys, descending, nulls_last, maintain_order, limit)
            )
        else:
            self.keys.append(
                SortRounds(keys, descending, nulls_last, maintain_order)
            )

    def _read_runs(mut self, var flat: Series) raises:
        """Read the contiguous key `flat` for sorted runs. The gather gets
        the same column, so a chunked key is not made contiguous twice."""
        self.runs.append(
            RunMergeRounds(flat, self.descending[0], self.nulls_last[0])
        )
        if self.key_name != "":
            for c in range(self.input.width()):
                if self.input._columns[c].name() == self.key_name:
                    self.input._columns[c] = flat.copy()
        self.sort_keys.append(flat^)
        self.stage = _RUNS

    def next_round(mut self) raises -> Int:
        if self.stage == _FLAT:
            # The copy's one round: a task per range of rows. One range is
            # copied here.
            self.stage = _COPY
            var tasks = len(self.bounds) - 1
            if tasks > 1:
                return tasks
            self.merge[0].copy_rows(0, self.bounds[tasks])
        if self.stage == _COPY:
            self.bounds = List[Int]()
            var flat = self.merge[0].result()
            _ = self.merge.pop()
            self._read_runs(flat^)
        if self.stage == _RUNS:
            var tasks = self.runs[0].next_round()
            if tasks > 0:
                return tasks
            var merged = self.runs[0].merged
            var order = self.runs[0].take_order()
            _ = self.runs.pop()
            if merged:
                if self.limit >= 0 and self.limit < len(order):
                    order.shrink(self.limit)
                return self._gather_rows(order^)
            # More than two runs: sort.
            self.keys.append(
                SortRounds(
                    self.sort_keys,
                    self.descending,
                    self.nulls_last,
                    self.maintain_order,
                )
            )
            self.sort_keys = List[Series]()
            self.stage = _KEYS
        if self.stage == _KEYS:
            var order: List[Int]
            if len(self.top) > 0:
                var tasks = self.top[0].next_round()
                if tasks > 0:
                    return tasks
                order = self.top[0].take_order()
                _ = self.top.pop()
            else:
                var tasks = self.keys[0].next_round()
                if tasks > 0:
                    return tasks
                order = self.keys[0].take_order()
                _ = self.keys.pop()
                if self.limit >= 0 and self.limit < len(order):
                    order.shrink(self.limit)
            return self._gather_rows(order^)
        if self.stage == _ROWS:
            var tasks = self.gather[0].next_round()
            if tasks > 0:
                return tasks
            var height = self.rows
            self.result = DataFrame(self.gather[0].take_result(), height=height)
            _ = self.gather.pop()
            self.stage = _DONE
        return 0

    def _gather_rows(mut self, var order: List[Int]) raises -> Int:
        """Start gathering the input's rows in `order`: the tasks of the
        gather's first round, or 0 when the rows were gathered here."""
        var height = len(order)
        self.rows = height
        var workers = worker_count(height)
        var width = self.input.width()
        # As `DataFrame.take`: columns gather in parallel with rows to
        # split, or several columns of a medium height; else here.
        if width > 0 and (workers > 1 or (height >= 65536 and width >= 4)):
            self.gather.append(
                GatherRounds(self.input._columns, order^, workers)
            )
            self.stage = _ROWS
            return self.next_round()
        var columns = List[Series](capacity=width)
        for column in self.input._columns:
            columns.append(column.take(order))
        self.result = DataFrame(columns^, height=height)
        self.stage = _DONE
        return 0

    def round_task(mut self, task: Int) raises:
        if self.stage == _COPY:
            self.merge[0].copy_rows(self.bounds[task], self.bounds[task + 1])
        elif self.stage == _RUNS:
            self.runs[0].round_task(task)
        elif self.stage == _KEYS:
            if len(self.top) > 0:
                self.top[0].round_task(task)
            else:
                self.keys[0].round_task(task)
        elif self.stage == _ROWS:
            self.gather[0].round_task(task)

    def take_result(mut self) raises -> DataFrame:
        """The sorted rows, moved out once no round is left."""
        var taken = DataFrame(List[Series]())
        swap(taken, self.result)
        return taken^
