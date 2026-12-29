"""The reshapes that read their whole input, unpivot and pivot, run as
rounds of tasks of the query's schedule rather than as one task that runs
whole-frame kernels.

Unpivot puts every input row once per `on` column, those of the first
`on` column first: its output is ordered by `on` column, then by input
row. A morsel's rows would land in as many places as there are `on`
columns, between other morsels' rows, while the pipeline's sink keeps
each morsel's output together in morsel order. So unpivot takes its
whole input, and then needs no row-level decisions at all: each index
column is itself repeated once per `on` column, the value column is the
`on` columns one after another, and the variable column is each `on`
column's name repeated. Those columns are made of the input's own arrays
and copied into one array each as a round of tasks: a fixed-width column
by ranges of its rows, any other column whole, and the variable column
written by a task of its own.

A pivot's output has a column for each `on` value its rows hold and a row
for each index key, so nothing is known about the output until every row
has been read. Its work is a grouping: each cell, an index key and `on`
value, reduces its rows. The plan's executor gives the pivot its cells
from the parallel aggregate table (`pivot_cells_plan`), one row per cell
in order of first appearance, with a count of each cell's rows when no
aggregate function allows several. The sink then has one row per cell to
spread out:

- a round of tasks, a range of cells each, numbers the range's `on` values
  and splits its cells by the hash of their index keys.
- the serial step after it numbers the `on` values of all ranges together:
  there is one per output column, so few.
- a round of tasks, a hash part each, numbers the part's index keys. Parts
  share no key.
- the serial step after it puts the parts' keys in order of first appearance.
  A key's first cell holds its first row, so that is also the order of first
  appearance in the input. It then checks the names and picks the output
  columns.
- a round of tasks, a part each, writes for each `on` label the cell each
  row reads: no two cells share an index key and `on` value.
- a round of tasks gathers the columns, a column a task. Every values
  column was reduced in the same grouping, so each cell holds all of them:
  a values column's block of output columns reads the same cells as every
  other block, from its own column of the cells.
"""
from std.collections import Dict, Optional

from dataframe.frame import DataFrame
from dataframe.aggregation.state import _merge_ascending_runs
from dataframe.kernels.canonical_labels import canonical_labels
from dataframe.kernels.hashing import encode_rows
from dataframe.kernels.nested_keys import encode_nested_keys
from dataframe.kernels.partition import _hash_column, encode_bucket
from dataframe.parallel import (
    Rounds,
    partitions,
    round_width,
    run_rounds,
    worker_count,
)
from dataframe.planning.model import PIVOT, PlanNode, UNPIVOT
from dataframe.query_execution.operators import _pivoted
from dataframe.series import (
    ChunkMerge,
    ChunkMergeRound,
    Series,
    rechunk_here,
)
from dataframe.storage.string import StringBuilder

# The round that ran last.
comptime _START = 0
comptime _MERGE = 1
comptime _KEYS = 2
comptime _NUMBER = 3
comptime _FILL = 4
comptime _GATHER = 5
comptime _DONE = 6
comptime _KEY_MERGE = 7


def reshape_node(kind: Int) -> Bool:
    """Whether a plan node of `kind` runs as a `ReshapeSink`."""
    return kind == UNPIVOT or kind == PIVOT


def pivot_cell_rows_name(node: PlanNode) -> String:
    """A name for the count of each pivot cell's rows that no column the
    pivot reads has."""
    var name = String("__pivot_cell_rows")
    while name in node.names:
        name += "_"
    return name


struct _CellRange(Copyable, Movable):
    """A range of a pivot's cells: each one's `on` value as a number within
    the range (and each number's first cell), and, by hash part, the cells
    and the hashes of their index keys."""

    var start: Int
    var end: Int
    var on_ids: List[Int]
    var on_firsts: List[Int]
    # Each of the range's `on` numbers as the output column it belongs to
    # (-1: none).
    var outputs: List[Int]
    var cells: List[List[Int]]
    var hashes: List[List[UInt64]]

    def __init__(out self, start: Int, end: Int):
        self.start = start
        self.end = end
        self.on_ids = List[Int]()
        self.on_firsts = List[Int]()
        self.outputs = List[Int]()
        self.cells = List[List[Int]]()
        self.hashes = List[List[UInt64]]()

    def split(mut self, on: Series, keys: List[Series], part_bits: Int) raises:
        var n = self.end - self.start
        var encoded = encode_rows([on.slice(self.start, n)], nulls_equal=True)
        swap(self.on_ids, encoded.ids)
        swap(self.on_firsts, encoded.representatives)
        # No index: every cell has the one key, and the one hash.
        var hashes = List[UInt64](length=n, fill=0)
        for k in range(len(keys)):
            _hash_column(
                keys[k],
                self.start,
                self.end,
                Int(hashes.unsafe_ptr()),
                k == 0,
                self.start,
            )
        var parts = 1 << part_bits
        var counts = List[Int](length=parts, fill=0)
        for i in range(n):
            counts[Int((hashes[i] >> 1) >> UInt64(63 - part_bits))] += 1
        for p in range(parts):
            self.cells.append(List[Int](capacity=counts[p]))
            self.hashes.append(List[UInt64](capacity=counts[p]))
        for i in range(n):
            var p = Int((hashes[i] >> 1) >> UInt64(63 - part_bits))
            self.cells[p].append(self.start + i)
            self.hashes[p].append(hashes[i])


struct _KeyPart(Copyable, Movable):
    """A hash part of a pivot's index keys: its cells' keys numbered, each
    number's first cell, and then the output row each number is."""

    var ids: List[Int]
    var firsts: List[Int]
    var rows: List[Int]

    def __init__(out self):
        self.ids = List[Int]()
        self.firsts = List[Int]()
        self.rows = List[Int]()


struct ReshapeSink(Movable, Rounds):
    """Plan node `node` (`reshape_node`) over all rows of `input`, as
    rounds (see the module docstring); `take_result` once no round is
    left. A pivot's input is its cells (`PlanNode.pivot_cells`), or else
    its rows, which the pivot kernel reduces in the first step."""

    var input: DataFrame
    var node: PlanNode
    var stage: Int
    var height: Int
    var result: DataFrame
    # Unpivot: the output columns, those still in pieces, their merges by
    # row ranges (none: rechunked whole), and the round's pieces (merged
    # column, first row, end row; -1 for the whole column). The variable
    # column's names, written by the round's last task.
    var columns: List[Series]
    var merged: List[Int]
    var merges: List[Optional[ChunkMerge]]
    var pieces: List[Tuple[Int, Int, Int]]
    var names: List[String]
    var width: Int
    # Pivot: the index key columns, the cells by range and their keys by
    # hash part, each output row's first cell and each `on` value's, the
    # `on` labels, whether some cell has each, the cell each of their rows
    # reads (-1: none), the values columns, the output names after the
    # index, and the columns gathered.
    var keys: List[Series]
    # The round that makes chunked index keys one chunk each.
    var key_merging: ChunkMergeRound
    var part_bits: Int
    var ranges: List[_CellRange]
    var parts: List[_KeyPart]
    var row_firsts: List[Int]
    var column_firsts: List[Int]
    var labels: List[String]
    var present: List[Bool]
    var picks: List[List[Int]]
    var values: List[String]
    var spread_names: List[String]
    var gathered: List[Series]

    def __init__(out self, var input: DataFrame, node: PlanNode) raises:
        self.height = input.height()
        self.input = input^
        self.node = node.copy()
        self.stage = _START
        self.result = DataFrame(List[Series]())
        self.columns = List[Series]()
        self.merged = List[Int]()
        self.merges = List[Optional[ChunkMerge]]()
        self.pieces = List[Tuple[Int, Int, Int]]()
        self.names = List[String]()
        self.width = 0
        self.keys = List[Series]()
        self.key_merging = ChunkMergeRound()
        self.part_bits = 0
        self.ranges = List[_CellRange]()
        self.parts = List[_KeyPart]()
        self.row_firsts = List[Int]()
        self.column_firsts = List[Int]()
        self.labels = List[String]()
        self.present = List[Bool]()
        self.picks = List[List[Int]]()
        self.values = List[String]()
        self.spread_names = List[String]()
        self.gathered = List[Series]()

    def next_round(mut self) raises -> Int:
        if self.stage == _START:
            if self.node.kind == UNPIVOT:
                return self._unpivot()
            return self._pivot()
        if self.stage == _MERGE:
            self._merged()
            return 0
        if self.stage == _KEY_MERGE:
            return self._split()
        if self.stage == _KEYS:
            return self._number()
        if self.stage == _NUMBER:
            return self._spread()
        if self.stage == _FILL:
            return self._gather()
        if self.stage == _GATHER:
            self._gathered()
            return 0
        return 0

    def round_task(mut self, task: Int) raises:
        if self.stage == _MERGE:
            for p in range(task, len(self.pieces) + 1, self.width):
                if p == len(self.pieces):
                    self._variable()
                    continue
                var piece = self.pieces[p]
                var k = piece[0]
                if self.merges[k]:
                    self.merges[k].value().copy_rows(piece[1], piece[2])
                else:
                    var c = self.merged[k]
                    self.columns[c] = rechunk_here(self.columns[c])
        elif self.stage == _KEY_MERGE:
            self.key_merging.run_task(task)
        elif self.stage == _KEYS:
            var on = self.input.column(self.node.pivot_on())
            for r in range(task, len(self.ranges), self.width):
                self.ranges[r].split(on, self.keys, self.part_bits)
        elif self.stage == _NUMBER:
            for p in range(task, len(self.parts), self.width):
                var cells = List[Int]()
                var hashes = List[UInt64]()
                for r in range(len(self.ranges)):
                    cells.extend(Span(self.ranges[r].cells[p]))
                    hashes.extend(Span(self.ranges[r].hashes[p]))
                var ids = List[Int]()
                var firsts = List[Int]()
                encode_bucket(
                    self.keys,
                    Span(hashes),
                    Span(cells),
                    ids,
                    firsts,
                    exact_hashes=True,
                )
                swap(self.parts[p].ids, ids)
                swap(self.parts[p].firsts, firsts)
        elif self.stage == _FILL:
            for p in range(task, len(self.parts), self.width):
                self._fill(p)
        elif self.stage == _GATHER:
            var index = self._index()
            for c in range(task, len(self.gathered), self.width):
                if c < len(index):
                    self.gathered[c] = self.input.column(index[c]).take(
                        self.row_firsts
                    )
                else:
                    # Values column `v`'s block, `on` label `k`.
                    var v = (c - len(index)) // len(self.labels)
                    var k = (c - len(index)) % len(self.labels)
                    if self.present[k]:
                        self.gathered[c] = (
                            self.input.column(self.values[v])
                            .take_or_null(self.picks[k])
                            .rename(self.spread_names[c - len(index)])
                        )

    # Unpivot.

    def _unpivot(mut self) raises -> Int:
        """The output columns made of the input's arrays, and the round
        that copies them into one array each."""
        var index = self.node.unpivot_index().copy()
        var output = self.node.unpivot_output_names().copy()
        self.names = self.input._unpivot_on(
            self.node.unpivot_columns(), index, output[0], output[1]
        )
        var repeats = len(self.names)
        for name in index:
            var column = self.input.column(name)
            self.columns.append(
                Series._from_chunks(List[Series](length=repeats, fill=column))
            )
        # The variable column, written by the round's last task.
        self.columns.append(Series(output[0], StringBuilder().finish()))
        var values = List[Series](capacity=repeats)
        for name in self.names:
            values.append(self.input.column(name).rename(output[1]))
        self.columns.append(Series._from_chunks(values))
        for c in range(len(self.columns)):
            if not self.columns[c].is_chunked():
                continue
            var k = len(self.merged)
            self.merged.append(c)
            var merge = ChunkMerge.of(self.columns[c])
            if merge:
                var n = len(self.columns[c])
                var bounds = partitions(n, worker_count(n), 64)
                for w in range(len(bounds) - 1):
                    if bounds[w] < bounds[w + 1]:
                        self.pieces.append((k, bounds[w], bounds[w + 1]))
            else:
                self.pieces.append((k, 0, -1))
            self.merges.append(merge^)
        self.stage = _MERGE
        self.width = round_width(len(self.pieces) + 1)
        return self.width

    def _variable(mut self) raises:
        """Each `on` column's name once per input row, in `on` order."""
        var bytes = 0
        for name in self.names:
            bytes += name.byte_length() * self.height
        var builder = StringBuilder(self.height * len(self.names), bytes)
        for name in self.names:
            for _ in range(self.height):
                builder.append(name)
        var at = len(self.node.unpivot_index())
        self.columns[at] = Series(self.columns[at].name(), builder^.finish())

    def _merged(mut self) raises:
        for k in range(len(self.merged)):
            if self.merges[k]:
                self.columns[self.merged[k]] = self.merges[k].value().result()
        self.merges = List[Optional[ChunkMerge]]()
        self.pieces = List[Tuple[Int, Int, Int]]()
        var columns = List[Series]()
        swap(columns, self.columns)
        self.result = DataFrame(columns^, height=self.height * len(self.names))
        self.stage = _DONE

    # Pivot.

    def _index(self) -> List[String]:
        return List[String](
            self.node.pivot_columns()[: self.node.pivot_index_count()]
        )

    def _pivot(mut self) raises -> Int:
        """The round that numbers the cells' index keys and `on` values."""
        if not self.node.pivot_cells():
            # Rows, not cells: the kernel reduces and spreads them here.
            self.result = _pivoted(self.input, self.node)
            self.stage = _DONE
            return 0
        var counted = self.node.pivot_cell_rows()
        if counted.byte_length() > 0 and self.height > 0:
            var most = self.input.column(counted).max()
            if not most.is_null() and most.int64() > 1:
                raise Error(
                    "pivot found several rows for one cell; pass an"
                    " aggregate_function"
                )
        # The keys are read at any row: chunked index columns are copied
        # into one chunk each by a round of their own first.
        for name in self._index():
            _ = self.key_merging.add(self.input.column(name))
        self.stage = _KEY_MERGE
        self.width = self.key_merging.tasks()
        if self.width > 0:
            return self.width
        return self._split()

    def _split(mut self) raises -> Int:
        """The index keys, and the round that splits the cells' ranges by
        hash part."""
        for k in range(len(self._index())):
            var key = canonical_labels(self.key_merging.take(k))
            if key.dtype().is_nested():
                key = encode_nested_keys(key)
            self.keys.append(rechunk_here(key))
        self.key_merging = ChunkMergeRound()
        var workers = worker_count(self.height)
        var bounds = partitions(self.height, workers, 64)
        for r in range(len(bounds) - 1):
            self.ranges.append(_CellRange(bounds[r], bounds[r + 1]))
        while (1 << self.part_bits) < workers and len(self.keys) > 0:
            self.part_bits += 1
        self.parts = List[_KeyPart](length=1 << self.part_bits, fill=_KeyPart())
        self.stage = _KEYS
        self.width = round_width(len(self.ranges))
        return self.width

    def _number(mut self) raises -> Int:
        """The `on` values numbered over all ranges, in order of first
        appearance, and the round that numbers the index keys."""
        var firsts = List[Int]()
        for r in range(len(self.ranges)):
            for first in self.ranges[r].on_firsts:
                firsts.append(self.ranges[r].start + first)
        var on = self.input.column(self.node.pivot_on())
        var encoded = encode_rows([on.take(firsts)], nulls_equal=True)
        for first in encoded.representatives:
            self.column_firsts.append(firsts[first])
        var at = 0
        for r in range(len(self.ranges)):
            for _ in range(len(self.ranges[r].on_firsts)):
                self.ranges[r].outputs.append(encoded.ids[at])
                at += 1
        self.stage = _NUMBER
        self.width = round_width(len(self.parts))
        return self.width

    def _order_rows(mut self):
        """The output rows: every part's keys in order of first
        appearance."""
        var firsts = List[Int]()
        var runs: List[Int] = [0]
        for p in range(len(self.parts)):
            firsts.extend(Span(self.parts[p].firsts))
            runs.append(len(firsts))
            self.parts[p].rows = List[Int](
                length=len(self.parts[p].firsts), fill=0
            )
        if len(firsts) == 0:
            return
        var order = _merge_ascending_runs(firsts, runs)
        self.row_firsts = List[Int](capacity=len(order))
        var place = List[Int](length=len(order), fill=0)
        for row in range(len(order)):
            self.row_firsts.append(firsts[order[row]])
            place[order[row]] = row
        for p in range(len(self.parts)):
            for k in range(len(self.parts[p].rows)):
                self.parts[p].rows[k] = place[runs[p] + k]

    def _fill(mut self, p: Int):
        """The cells of part `p` in the output rows and columns that read
        them."""
        ref part = self.parts[p]
        var at = 0
        for r in range(len(self.ranges)):
            ref cells = self.ranges[r]
            for cell in cells.cells[p]:
                var c = cells.outputs[cells.on_ids[cell - cells.start]]
                if c >= 0:
                    self.picks[c].unsafe_ptr()[
                        unsafe_offset=part.rows[part.ids[at]]
                    ] = cell
                at += 1

    def _spread(mut self) raises -> Int:
        """The output rows and columns chosen and checked, and the round that
        finds the cell each output row reads in each column."""
        self._order_rows()
        var index = self._index()
        var on = self.input.column(self.node.pivot_on())
        var order = List[Int](capacity=len(self.column_firsts))
        for k in range(len(self.column_firsts)):
            order.append(k)
        if self.node.pivot_sorts_columns():
            # Sorted as `sort` orders values: nulls first.
            order = on.take(self.column_firsts).arg_sort(nulls_last=False)
        # Every `on` value's name, checked against the names before it
        # and, when the labels are the output names, the index.
        self.values = self.node.pivot_values()
        var taken = Dict[String, Bool]()
        if len(self.values) == 1:
            for name in index:
                taken[name] = True
        var named = Dict[String, Int]()
        var found = List[String](capacity=len(order))
        for k in order:
            var label = String(on.get(self.column_firsts[k]))
            if label in taken:
                raise Error("pivot column name collides: " + label)
            taken[label] = True
            named[label] = k
            found.append(label)
        if self.node.pivot_found():
            self.labels = found^
        else:
            self.labels = self.node.pivot_output_columns().copy()
        self.spread_names = self.node.pivot_names(self.labels)
        if len(self.values) > 1:
            var spread = Dict[String, Bool]()
            for name in index:
                spread[name] = True
            for name in self.spread_names:
                if name in spread:
                    raise Error("pivot column name collides: " + name)
                spread[name] = True
        # The output column of each `on` value's cells (-1: none), and the
        # cell each output row reads.
        var n_rows = len(self.row_firsts)
        var output = List[Int](length=len(self.column_firsts), fill=-1)
        self.present = List[Bool](length=len(self.labels), fill=False)
        self.picks = List[List[Int]](length=len(self.labels), fill=List[Int]())
        for c in range(len(self.labels)):
            var k = named.get(self.labels[c])
            if k:
                output[k.value()] = c
                self.present[c] = True
                self.picks[c] = List[Int](length=n_rows, fill=-1)
        for r in range(len(self.ranges)):
            for k in range(len(self.ranges[r].outputs)):
                self.ranges[r].outputs[k] = output[self.ranges[r].outputs[k]]
        self.stage = _FILL
        self.width = round_width(len(self.parts))
        return self.width

    def _gather(mut self) raises -> Int:
        """The round that gathers the output columns."""
        var index = self._index()
        var n_rows = len(self.row_firsts)
        self.ranges = List[_CellRange]()
        self.parts = List[_KeyPart]()
        # A name no cell has: nulls of the reduction's type.
        self.gathered = List[Series](
            capacity=len(index) + len(self.spread_names)
        )
        # Placeholders for the index columns, which their tasks replace.
        var first = self.input.column(self.values[0]).dtype()
        for name in index:
            self.gathered.append(Series.full_null(name, first, 0))
        for v in range(len(self.values)):
            var dtype = self.input.column(self.values[v]).dtype()
            for k in range(len(self.labels)):
                self.gathered.append(
                    Series.full_null(
                        self.spread_names[v * len(self.labels) + k],
                        dtype,
                        0 if self.present[k] else n_rows,
                    )
                )
        self.stage = _GATHER
        self.width = round_width(len(self.gathered))
        if self.width == 0:
            self._gathered()
            return 0
        return self.width

    def _gathered(mut self) raises:
        var columns = List[Series]()
        swap(columns, self.gathered)
        self.result = DataFrame(columns^, height=len(self.row_firsts))
        self.picks = List[List[Int]]()
        self.keys = List[Series]()
        self.stage = _DONE

    def take_result(mut self) raises -> DataFrame:
        """The output, moved out once no round is left."""
        var taken = DataFrame(List[Series]())
        swap(taken, self.result)
        return taken^


def reshape(var input: DataFrame, node: PlanNode) raises -> DataFrame:
    """Plan node `node` (`reshape_node`) over `input`, its rounds run
    here: for a node the plan's executor runs over its executed input,
    which may be inside a pipeline's task, where no schedule may start."""
    var sink = ReshapeSink(input^, node)
    run_rounds(sink)
    return sink.take_result()
