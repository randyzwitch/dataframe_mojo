"""A sort of a whole input, or its first rows (a top-N), run as rounds of
tasks of the query's schedule rather than as one task that starts its
kernels' jobs.

The rounds are the key sort's (`SortRounds`: runs, merge boundaries,
merged partitions; or `TopNRounds`: a heap per range of rows, combined)
followed by the gather's (`GatherRounds`: chunked columns made
contiguous, then every column's rows gathered into sorted order, one
range of output rows a task). Each round needs only the one before it,
so a pipeline's finish runs them one after another. The gathered columns
may be fewer than the input's: a projection of columns above the sort
gathers only its own, so keys it drops are never copied.
"""
from std.collections import Optional

from dataframe.frame import DataFrame
from dataframe.kernels.gather import GatherRounds
from dataframe.parallel import Rounds, worker_count
from dataframe.series import Series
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
        var flat = List[Series]()
        if top_n(input.height(), limit):
            self.top.append(
                TopNRounds(keys, descending, nulls_last, maintain_order, limit)
            )
        elif (
            len(keys) == 1
            and input.height() > 1
            and run_merge_key(keys[0])
            and starts_in_runs(keys[0], descending[0], nulls_last[0])
        ):
            # The key is read as one contiguous column; the gather below
            # gets the same column, so it is not made contiguous twice.
            flat.append(
                keys[0].rechunk() if keys[0].is_chunked() else keys[0].copy()
            )
            self.runs.append(
                RunMergeRounds(flat[0], descending[0], nulls_last[0])
            )
            self.sort_keys.append(flat[0].copy())
            self.stage = _RUNS
        else:
            self.keys.append(
                SortRounds(keys, descending, nulls_last, maintain_order)
            )
        if gathered:
            self.input = gathered.value().copy()
        else:
            self.input = input^
        # Not `gathered`: its columns are a projection's outputs, and one
        # with the key's name need not be the key.
        if len(flat) > 0 and not gathered:
            for c in range(self.input.width()):
                if self.input._columns[c].name() == by[0]:
                    self.input._columns[c] = flat[0].copy()
        self.gather = List[GatherRounds]()
        self.result = DataFrame(List[Series]())

    def next_round(mut self) raises -> Int:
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
        if self.stage == _RUNS:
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
