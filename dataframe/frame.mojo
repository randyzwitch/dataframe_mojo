"""An eager CPU dataframe with runtime schema and positional row semantics."""
from dataframe.time.windows import negate_period
from .dtype import DataType, NUMERIC_DTYPES
from .decimal import pow10
from std.collections import Dict, Optional
from std.memory import ArcPointer, Pointer
from dataframe.storage.boolean import BoolColumn, both_true, true_count
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn
from .series import Series
from .schema import Schema
from .io.arrow import ArrowArray, ArrowSchema
from dataframe.kernels.distinct_statistics import (
    TableStatistics,
    statistics_distinct,
    statistics_sample,
)
from dataframe.kernels.fused_compare import SelectionTree, fused_mask
from dataframe.fused_compare import fused_comparisons, selection_tree
from dataframe.table_scan import conjunction, scan_filtered
from dataframe.kernels.segment_statistics import compute_table_statistics
from .expr import (
    as_struct,
    corr as _pair_corr,
    Expr,
    all_predicates,
    concat_str,
    variadic_exprs,
    variadic_strings,
    MODE,
    VALUE_COUNTS,
    conjuncts,
    MIN,
    MAX,
    col,
    lit,
    null,
    any_horizontal,
    sum_horizontal,
    when,
    COL,
    is_expanding,
    LIT_INT,
    LIT_FLOAT,
    LIT_BOOL,
    LIT_STRING,
    LIT_NULL,
    GT,
    LT,
    GE,
    LE,
    EQ,
    NE,
    UNTYPED,
)
from .binding import bind, BoundExpr, ROWS, AGGREGATE
from .column_names import ColumnNames
from .promotion import common_type, promoted_operands
from dataframe.enum_order import order_enums
from dataframe.execution import WindowLayouts, evaluate
from dataframe.kernels.sampling import sample_size, sample_indices
from dataframe.kernels.mask_filter import filter_columns
from dataframe.kernels.gather import (
    _RechunkJob,
    take_parallel,
    take_sorted_chunked,
    true_rows,
    float_compare_rows,
    can_filter_aligned_chunks,
)
from .parallel import (
    Job,
    run_jobs,
    worker_count,
)
from dataframe.kernels.partition import (
    _hash_bytes,
    _mix,
    encode_partitioned,
)
from .join_type import (
    JOIN_CROSS,
    JOIN_INNER,
    join_code,
    join_type,
    check_join_validate,
    join_validate_code,
)
from dataframe.storage.nested import ListColumn, StructColumn
from .trace import trace_path
from .categorical import (
    recode,
    union_of,
)
from dataframe.sorting.sort import sort_rows
from .value import AnyValue
from .frame_iter import (
    NamedRowIterator,
    RowIterator,
    ColumnIterator,
    SliceIterator,
)
from .frame_udf import RowFunction, RowsFunction, map_rows as _map_rows
from .frame_size import frame_size
from dataframe.query_execution.asof_sink import asof_outputs
from dataframe.query_execution.reshape_sink import reshape
from dataframe.query_execution.time_window_sink import time_window_bound
from dataframe.kernels.hashing import (
    RowKeys,
    encode_rows,
)
from .groups import GroupIndices
from dataframe.kernels.top_k import top_k_mask
from dataframe.kernels.dummies import indicator_columns
from dataframe.kernels.rank_correlation import (
    MAX_RANKED_ROWS,
    spearman_matrix,
)
from dataframe.kernels.transpose import (
    fixed_width as _fixed_width,
    transpose_columns,
)
from dataframe.kernels.binary import validity
from .selector_expansion import expand, expand_all, selected_names
from dataframe.planning.expression_inputs import _references
from dataframe.planning.node_builders import _pivot_node
from .lazy import LazyFrame, _concat_plans
from .lazy_api import LazyTimeGroupBy, _asof_right_renames, _unused_name
from .display import render_frame, render_glimpse
from dataframe.aggregation.keys import (
    _KEY_SEP,
    _KEY_VALID,
    _expand_struct_keys,
    _group_keys,
    _key_parts,
    _key_prefix,
    _pack_struct_keys,
)
from dataframe.aggregation.expressions import (
    _bind_all,
    _column_names,
    _row_local,
    _stream_reductions,
)
from dataframe.aggregation.group_by import (
    GroupBy,
    GroupingSets,
    _EncodeJob,
    _encode_parallel,
    _reduce_column,
)
from dataframe.aggregation.state import (
    _FinishJob,
    _KeyIndex,
    _ReductionPlan,
    _StreamMergeJob,
    _StreamReduction,
    _encode_in_order,
    _equality_words,
    _finish_parts,
    _merge_ascending_runs,
    _table_input,
    _word_hash,
    table_frame,
    table_inputs,
    table_specs,
    table_supported,
)
from dataframe.joins.eager import (
    cross_join_frames,
    join_frames,
)
from dataframe.joins.hash_table import JoinHashTable


# Up to this many columns, names are checked pair by pair: no dictionary is
# built for a frame of a few columns, and frames are built for every step.
comptime _PAIRWISE_NAMES = 32


def _check_unique_names(columns: List[Series]) raises:
    """Raise on a repeated column name."""
    var n = len(columns)
    if n <= _PAIRWISE_NAMES:
        for i in range(1, n):
            ref name = columns[i]._name
            for j in range(i):
                if columns[j]._name == name:
                    raise Error("Duplicate column name: " + name)
        return
    # An open-addressing set of column indices, sized once for every name
    # and probed with the name's bytes: no name is copied, and each takes
    # one hash and one probe sequence.
    var capacity = 1
    while capacity < 2 * n:
        capacity <<= 1
    var mask = capacity - 1
    var slots = List[Int32](length=capacity, fill=-1)
    for i in range(n):
        ref name = columns[i]._name
        var bytes = Span[UInt8, ImmAnyOrigin](
            unsafe_ptr=Pointer[UInt8, ImmAnyOrigin](
                unsafe_from_address=Int(name.unsafe_ptr())
            ),
            length=name.byte_length(),
        )
        var slot = Int(_mix(_hash_bytes(bytes)) & UInt64(mask))
        while True:
            var held = Int(slots[slot])
            if held < 0:
                slots[slot] = Int32(i)
                break
            if columns[held]._name == name:
                raise Error("Duplicate column name: " + name)
            slot = (slot + 1) & mask


struct DataFrame(Copyable, Sized, Writable):
    """Own equal-length, uniquely named columns; transformations copy storage."""

    var _columns: List[Series]
    var _height: Int
    # A loaded table's distinct-count statistics, shared by its copies
    # (`read_parquet`, `read_csv`); none for a frame made any other way.
    var _statistics: Optional[ArcPointer[TableStatistics]]

    def __init__(
        out self, var columns: List[Series], *, height: Int = -1
    ) raises:
        if height < -1:
            raise Error("Height must be nonnegative or inferred")
        var inferred = 0
        if len(columns) > 0:
            inferred = len(columns[0])
        elif height >= 0:
            inferred = height
        if height >= 0 and inferred != height:
            raise Error("Explicit height does not match columns")
        for column in columns:
            if len(column) != inferred:
                raise Error("DataFrame columns must have equal lengths")
        _check_unique_names(columns)
        self._columns = columns^
        self._height = inferred
        self._statistics = None

    def _with_statistics(var self) -> Self:
        """Mark this as a loaded table so column distinct counts are
        estimated on first request and shared across copies."""
        self._statistics = Optional(ArcPointer(TableStatistics()))
        return self^

    def _with_storage_statistics(var self) raises -> Self:
        """Compute the segment statistics of every column's buffers, as a
        table is stored: scans of this
        table and of its windows check their filters against them."""
        compute_table_statistics(self._columns)
        return self^

    def _distinct_count(self, name: String) raises -> Int:
        """Column `name`'s estimated distinct count from the table's
        statistics, or -1 when this frame has none or no such column."""
        if not self._statistics:
            return -1
        for column in self._columns:
            if column.name() == name:
                return statistics_distinct(self._statistics.value(), column)
        return -1

    def _sampled(self, names: List[String], runs: Int, run: Int) raises -> Self:
        """The named columns' rows at `runs` evenly spaced runs of `run`
        rows. A loaded table keeps each column's merged runs with its
        statistics and reads them back; any other frame merges them
        again."""
        var columns = List[Series](capacity=len(names))
        for name in names:
            var column = self[name]
            if self._statistics:
                columns.append(
                    statistics_sample(
                        self._statistics.value(), column, runs, run
                    )
                )
            else:
                var parts = List[Series](capacity=runs)
                for k in range(runs):
                    parts.append(column.slice(k * (self._height // runs), run))
                columns.append(Series._from_chunks(parts).rechunk())
        return Self(columns^, height=runs * run)

    def rechunk(self) raises -> Self:
        """Return one contiguous array per column, copying only chunked
        data; chunked columns merge in parallel, one job each (a 159K-row
        join build with five string columns: 1 ms serial)."""
        var jobs = List[_RechunkJob]()
        var at = List[Int]()
        for c in range(self.width()):
            if self._columns[c].is_chunked():
                jobs.append(_RechunkJob(self._columns[c]))
                at.append(c)
        if len(jobs) > 1:
            run_jobs(jobs)
        elif len(jobs) == 1:
            jobs[0].run()
        var columns = List[Series](capacity=self.width())
        var next = 0
        for c in range(self.width()):
            if next < len(at) and at[next] == c:
                columns.append(jobs[next].result.copy())
                next += 1
            else:
                columns.append(self._columns[c].copy())
        return Self(columns^, height=self._height)

    def height(self) -> Int:
        return self._height

    def write_to(self, mut writer: Some[Writer]):
        writer.write(render_frame(self._columns, self._height, 10, 12, 32))

    def to_string(
        self,
        *,
        max_rows: Int = 10,
        max_columns: Int = 12,
        max_string_length: Int = 32,
    ) -> String:
        """Render a bounded table. Negative limits mean unlimited."""
        return render_frame(
            self._columns,
            self._height,
            max_rows,
            max_columns,
            max_string_length,
        )

    def glimpse(
        self, *, max_width: Int = 100, max_string_length: Int = 32
    ) -> String:
        """Transposed summary: one line per column with leading values."""
        return render_glimpse(
            self._columns, self._height, max_width, max_string_length
        )

    def width(self) -> Int:
        return len(self._columns)

    def schema(self) -> Schema:
        """Column names and dtypes, in order."""
        return Schema._unchecked(self.columns(), self.dtypes())

    def shape(self) -> Tuple[Int, Int]:
        return (self._height, self.width())

    def __len__(self) -> Int:
        return self._height

    def is_empty(self) -> Bool:
        return self._height == 0

    def columns(self) -> List[String]:
        var names = List[String](capacity=self.width())
        for column in self._columns:
            names.append(column.name())
        return names^

    def dtypes(self) -> List[DataType]:
        var types = List[DataType](capacity=self.width())
        for column in self._columns:
            types.append(column.dtype())
        return types^

    def _index(self, name: String) raises -> Int:
        for i in range(self.width()):
            if self._columns[i].name() == name:
                return i
        raise Error("Unknown column: " + name)

    def column(self, name: String) raises -> Series:
        """Return an owned copy. Column lookup is linear in the schema width."""
        return self._columns[self._index(name)].copy()

    def lazy(self) -> LazyFrame:
        """Start a lazy query over this frame; see LazyFrame."""
        return LazyFrame(self)

    def collect_schema(self) -> Schema:
        """Column names and dtypes, in order (as `schema`)."""
        return self.schema()

    def clone(self) -> Self:
        """A copy of this frame; columns share their immutable buffers."""
        return self.copy()

    def pipe[
        R: Copyable & Deinitable
    ](self, function: def(Self) raises thin -> R) raises -> R:
        """Call `function` on this frame and return its result."""
        return function(self.copy())

    def write_csv(
        self,
        *,
        has_header: Bool = True,
        separator: String = ",",
        quote_style: String = "necessary",
        null_value: String = "",
        line_terminator: String = "\n",
    ) raises -> String:
        """The frame as CSV text, as write_csv(file) would write it."""
        from .io.csv import to_csv_string

        return to_csv_string(
            self,
            has_header=has_header,
            separator=separator,
            quote_style=quote_style,
            null_value=null_value,
            line_terminator=line_terminator,
        )

    def write_csv(
        self,
        file: String,
        *,
        has_header: Bool = True,
        separator: String = ",",
        quote_style: String = "necessary",
        null_value: String = "",
        line_terminator: String = "\n",
        buffer_size: Int = 65536,
    ) raises:
        """Write a UTF-8 CSV file; see the write_csv function."""
        from .io.csv import write_csv

        write_csv(
            self,
            file,
            has_header=has_header,
            separator=separator,
            quote_style=quote_style,
            null_value=null_value,
            line_terminator=line_terminator,
            buffer_size=buffer_size,
        )

    def write_parquet(
        self,
        file: String,
        *,
        compression: String = "zstd",
        row_group_size: Int = 1_000_000,
        partition_by: List[String] = List[String](),
    ) raises:
        """Write a local Parquet file; see the write_parquet function."""
        from .io.parquet import write_parquet

        write_parquet(
            self,
            file,
            compression=compression,
            row_group_size=row_group_size,
            partition_by=partition_by,
        )

    @staticmethod
    def from_dict(
        data: Dict[String, Series], schema: Schema = Schema()
    ) raises -> Self:
        """See the from_dict function."""
        from .constructors import from_dict

        return from_dict(data, schema)

    @staticmethod
    def from_dicts(
        data: List[Dict[String, AnyValue]],
        schema: Schema = Schema(),
    ) raises -> Self:
        """See the from_dicts function."""
        from .constructors import from_dicts

        return from_dicts(data, schema)

    @staticmethod
    def from_arrow(
        mut array: ArrowArray, mut schema: ArrowSchema, *, copy: Bool = True
    ) raises -> Self:
        """See the from_arrow function."""
        from .io.arrow import import_arrow

        return import_arrow(array, schema, copy=copy)

    def to_arrow(self, mut array: ArrowArray, mut schema: ArrowSchema) raises:
        """Export as an Arrow C Data Interface record batch; see
        `export_arrow`. The consumer owns both structs afterwards and must
        call each `release` once."""
        from .io.arrow import export_arrow

        export_arrow(self, array, schema)

    def get_column(self, name: String) raises -> Series:
        return self.column(name)

    def __getitem__(self, name: String) raises -> Series:
        return self.column(name)

    def null_count(self) raises -> Self:
        """One row holding each column's null count as Int64."""
        var columns = List[Series](capacity=self.width())
        for column in self._columns:
            columns.append(
                Series(
                    column.name(), Column[Int64]([Int64(column.null_count())])
                )
            )
        return Self(columns^, height=1)

    def row(self, index: Int) raises -> List[AnyValue]:
        """Return one row as tagged values, in schema order."""
        if index < 0 or index >= self._height:
            raise Error("Row index out of bounds")
        var values = List[AnyValue](capacity=self.width())
        for column in self._columns:
            values.append(column.get(index))
        return values^

    def rows[
        named: Bool = False
    ](self) raises -> List[List[AnyValue]] where not named:
        """Materialize every row; intended for small frames and tests.
        `rows[named=True]()` gives each row as a name-to-value dictionary
        (a compile-time parameter, since it changes the result's type)."""
        var result = List[List[AnyValue]](capacity=self._height)
        for i in range(self._height):
            result.append(self.row(i))
        return result^

    def rows[
        named: Bool
    ](self) raises -> List[Dict[String, AnyValue]] where named:
        """Every row as a name-to-value dictionary, as `to_dicts`."""
        return self.to_dicts()

    def to_dict[
        as_series: Bool = True
    ](self) -> Dict[String, Series] where as_series:
        """Map column names to owned Series sharing their immutable buffers.
        `to_dict[as_series=False]()` maps them to lists of values instead
        (a compile-time parameter, since it changes the result's type)."""
        var result = Dict[String, Series]()
        for column in self._columns:
            result[column.name()] = column.copy()
        return result^

    def to_dict[
        as_series: Bool
    ](self) raises -> Dict[String, List[AnyValue]] where not as_series:
        """Map column names to their values as lists of tagged values."""
        var result = Dict[String, List[AnyValue]]()
        for column in self._columns:
            var values = List[AnyValue](capacity=self._height)
            for row in range(self._height):
                values.append(column.get(row))
            result[column.name()] = values^
        return result^

    def to_dicts(self) raises -> List[Dict[String, AnyValue]]:
        """Materialize every row as a name-to-value dictionary."""
        var result = List[Dict[String, AnyValue]](capacity=self._height)
        for row in range(self._height):
            var values = Dict[String, AnyValue]()
            for column in self._columns:
                values[column.name()] = column.get(row)
            result.append(values^)
        return result^

    def iter_rows[
        named: Bool = False
    ](self, *, buffer_size: Int = 512) -> RowIterator where not named:
        """Iterate owned row views, converting cells only when accessed.

        row[index] and row[name] return AnyValue and may raise a conversion
        error. row.to_list() materializes just that row. Views retain the
        source buffers, including after this frame or iterator is released.
        `iter_rows[named=True]()` yields name-to-value dictionaries instead.

        `buffer_size` is how many rows a row-at-a-time reader of columnar
        data would convert per batch. Views read the column buffers in
        place, so there is no batch to size and it changes nothing.
        """
        return RowIterator(self)

    def iter_rows[
        named: Bool
    ](self, *, buffer_size: Int = 512) raises -> NamedRowIterator where named:
        """Iterate rows as name-to-value dictionaries, converted up front
        (so a cell that cannot convert raises here). `buffer_size` changes
        nothing: every row is converted before the first is returned, so
        a conversion error cannot surface midway through the iteration."""
        return NamedRowIterator(self)

    def iter_columns(self) -> ColumnIterator:
        """Yield one owned Series at a time, sharing immutable buffers."""
        return ColumnIterator(self)

    def iter_slices(self, n: Int = 10000) raises -> SliceIterator:
        """Yield frames of at most n rows without materializing all slices.

        n must be positive. Each slice shares the input's column buffers;
        the final slice may be shorter, and an empty input yields none.
        """
        return SliceIterator(self, n)

    def estimated_size(self, unit: String = "b") raises -> Float64:
        """Estimate visible data-buffer bytes in b/kb/mb/gb/tb (powers of 1024).

        Includes validity, chunks, nested children, and foreign buffers;
        excludes capacity, object metadata, caches, and categorical mappings.
        Shared buffers may be counted more than once. Binary-view strings
        count visible non-null value bytes. Slices count their visible ranges,
        not retained allocations; this estimates data size rather than
        process memory usage.
        """
        return frame_size(self, unit)

    def item(self) raises -> AnyValue:
        """Return the only cell of a 1x1 dataframe."""
        if self._height != 1 or self.width() != 1:
            raise Error("item() requires a dataframe with exactly one cell")
        return self._columns[0].get(0)

    def item(self, row: Int, column: String) raises -> AnyValue:
        return self._columns[self._index(column)].get(row)

    def _shares_buffers_with(self, other: Self) -> Bool:
        """Whether both frames retain the same named Arrow buffers.

        Their visible windows and logical types may differ.
        """
        if self.width() != other.width() or self._height != other._height:
            return False
        for c in range(self.width()):
            if self._columns[c].name() != other._columns[c].name():
                return False
            if not self._columns[c]._shares_buffers_with(other._columns[c]):
                return False
        return True

    def _same_source_as(self, other: Self) -> Bool:
        """Whether one frame scan can replace the other without changing it."""
        if self.width() != other.width() or self._height != other._height:
            return False
        for c in range(self.width()):
            if self._columns[c].name() != other._columns[c].name():
                return False
            if not self._columns[c]._same_view_as(other._columns[c]):
                return False
        return True

    def equals(self, other: Self, *, null_equal: Bool = True) -> Bool:
        """Same names, dtypes, order, height, and cells (NaN equals NaN)."""
        if self._height != other._height or self.width() != other.width():
            return False
        for i in range(self.width()):
            if not self._columns[i].equals(
                other._columns[i], null_equal=null_equal, check_names=True
            ):
                return False
        return True

    def slice(self, offset: Int, length: Int = -1) raises -> Self:
        """Rows [offset, offset + length), clipped to the frame.

        A negative offset counts from the end. length=-1 takes all remaining
        rows; other negative lengths raise. The window is placed before it
        is clipped, so one that starts before the first row is shortened:
        slice(-5, 3) of a 1-row frame covers rows -4 to -2 and is empty.
        """
        if length < -1:
            raise Error("Slice length must be nonnegative")
        var start = offset
        if start < 0:
            start = self._height + start
        var end = self._height if length == -1 else start + length
        start = max(min(start, self._height), 0)
        end = max(min(end, self._height), start)
        var count = end - start
        var columns = List[Series](capacity=self.width())
        for column in self._columns:
            columns.append(column.slice(start, count))
        return Self(columns^, height=count)

    def head(self, n: Int = 5) raises -> Self:
        """First n rows; a negative n drops the last -n rows."""
        if n < 0:
            return self.slice(0, max(self._height + n, 0))
        return self.slice(0, n)

    def tail(self, n: Int = 5) raises -> Self:
        """Last n rows; a negative n drops the first -n rows."""
        return self._row_order(self.lazy().tail(n))

    def _tail_rows(self, n: Int) raises -> Self:
        """`tail` as a slice of this frame, with no plan."""
        if n < 0:
            return self.slice(min(-n, self._height))
        return self.slice(self._height - min(n, self._height))

    def _row_order(self, plan: LazyFrame) raises -> Self:
        """A one-node plan over this frame of an operation that places
        rows by their position (tail, reverse, shift, gather_every,
        with_row_index) or fills nulls by strategy, run through the same
        pipelines as `LazyFrame.collect`: its input is complete when the
        node's sink starts, which then splits the work by rows or columns
        as rounds of tasks (`RowOrderSink`)."""
        return plan._collect(optimize=False, streaming=True, batch_size=65536)

    def limit(self, n: Int = 5) raises -> Self:
        return self.head(n)

    def reverse(self) raises -> Self:
        """The rows in reverse order."""
        return self._row_order(self.lazy().reverse())

    def shift(
        self, n: Int = 1, *, fill_value: Optional[Expr] = None
    ) raises -> Self:
        """Every column's values moved n rows later (earlier when n is
        negative). Height and schema stay the
        same. The min(|n|, height) rows left empty at the start (or, for
        a negative n, the end) are null, or `fill_value` cast to each
        column's type. `fill_value` is a scalar expression evaluated
        against this frame: a literal, or a reduction such as
        `col("a").max()`."""
        if fill_value and self.width() > 0:
            if bind(fill_value.value(), self._columns).shape() == ROWS:
                raise Error("shift fill_value must be a scalar value")
        return self._row_order(self.lazy().shift(n, fill_value=fill_value))

    def vstack(self, other: Self) raises -> Self:
        """Append other's rows; schemas must match exactly."""
        return concat([self.copy(), other.copy()], how="vertical")

    def extend(mut self, other: Self) raises:
        """Append `other`'s rows to this frame in place.

        The schemas must match exactly: the same names in the same order,
        with the same types (categorical columns with different
        dictionaries are moved onto their union). Each column grows its own
        buffers, so a loop that appends many small frames keeps one
        contiguous column each instead of one chunk per call, as `vstack`
        would. A column whose buffers are shared with another frame is
        copied before it grows, so the other frame is not changed."""
        _check_same_schema("extend", self, other)
        if self.width() == 0:
            self._height += other._height
            return
        var frames = _shared_dictionaries(
            [self.copy(), other.copy()], "vertical"
        )
        for i in range(len(self._columns)):
            if frames[0]._columns[i].dtype() != self._columns[i].dtype():
                self._columns[i] = frames[0]._columns[i].copy()
            self._columns[i]._append_series(frames[1]._columns[i])
        self._height += other._height
        self._statistics = None

    def hash_rows(self, seed: Int = 0) raises -> Series:
        """One UInt64 hash per row over every column, never null, in a
        series named "".

        It is `as_struct([every column]).hash(seed)`: equal rows hash equal
        (every NaN alike, -0.0 as 0.0, a null as a value of its own), and
        different seeds give unrelated hashes. For finding rows that changed
        between two snapshots, surrogate keys and bucketing rows for
        sampling. Hash values are stable within one release of the library
        only."""
        if self.width() == 0:
            raise Error("hash_rows needs at least one column")
        var fields = List[Expr](capacity=self.width())
        for column in self._columns:
            fields.append(col(column.name()))
        var hashed = self.select(as_struct(fields).hash(seed).alias(""))
        return hashed._columns[0].copy()

    def corr(
        self, *, label: Optional[String] = None, method: String = "pearson"
    ) raises -> Self:
        """The correlation matrix of the columns, which must all be
        numeric (select them first, for example with `cs.numeric()`): one
        Float64 column per input column, and one row per input column in
        the same order. `label` names an added first column holding the
        input names; without it the rows are unnamed.

        Each pair uses the rows where neither column is null (pairwise
        complete, as pandas does). A NaN in those rows gives NaN, and so do
        a constant column and fewer than two rows. `method` is "pearson" or
        "spearman" (Pearson on average ranks; ties share the average of
        the ranks they span). Pearson pairs are aggregates of one `select`,
        so the whole matrix comes from one plan over the data. Spearman
        ranks each column once for all the columns that are null in the
        same rows, and once more for each different set of rows it is
        paired on."""
        if method != "pearson" and method != "spearman":
            raise Error(
                "corr: method must be 'pearson' or 'spearman', got '"
                + method
                + "'"
            )
        var names = self.columns()
        for column in self._columns:
            if not column.dtype().is_numeric():
                raise Error(
                    "corr: column "
                    + column.name()
                    + " is "
                    + column.dtype().name()
                    + "; select the numeric columns first"
                )
        var n = len(names)
        if label and label.value() in names:
            raise Error("corr: label collides with column: " + label.value())
        # Correlation is symmetric: compute the upper triangle once, the
        # diagonal included (a constant column's is NaN, not 1).
        var values = List[Float64]()
        if method == "spearman" and self._height <= MAX_RANKED_ROWS:
            # A column's ranks do not depend on the column it is paired
            # with, only on the rows the pair shares, so they are computed
            # per column and set of rows instead of per pair.
            values = spearman_matrix(self._columns)
        elif n > 0:
            var pairs = List[Expr]()
            for i in range(n):
                for j in range(i, n):
                    pairs.append(
                        _pair_corr(col(names[i]), col(names[j]), method).alias(
                            String(i) + "," + String(j)
                        )
                    )
            var row = self.select_exprs(pairs)
            for column in row._columns:
                var value = column.get(0)
                values.append(
                    Float64(
                        FloatLiteral.nan
                    ) if value.is_null() else value.float64()
                )
        var out = List[Series](capacity=n + 1)
        if label:
            out.append(Series(label.value(), Column[String](names.copy())))
        for j in range(n):
            var column = List[Float64](capacity=n)
            for i in range(n):
                var a = min(i, j)
                var b = max(i, j)
                # Index of (a, b) in the upper triangle, row by row.
                column.append(values[a * n - a * (a - 1) // 2 + (b - a)])
            out.append(Series(names[j], Column[Float64](column^)))
        return Self(out^, height=n)

    def merge_sorted(
        self, other: Self, key: String, *, maintain_order: Bool = False
    ) raises -> Self:
        """`merge_sorted` on one key column."""
        return self.merge_sorted(other, [key], maintain_order=maintain_order)

    def merge_sorted(
        self, other: Self, key: List[String], *, maintain_order: Bool = False
    ) raises -> Self:
        """Interleave two frames that are each sorted by `key` (ascending,
        nulls first) into one frame sorted by `key`, such as a new day of
        rows into a sorted history. The schemas must match exactly. Rows
        with equal keys keep this frame's rows first, each side in its
        own order. Input that is not sorted comes out sorted by `key`; see
        LazyFrame.merge_sorted for how it runs."""
        return self._row_order(
            self.lazy().merge_sorted(
                other.lazy(), key, maintain_order=maintain_order
            )
        )

    def update(
        self,
        other: Self,
        on: List[String] = List[String](),
        how: String = "left",
        *,
        include_nulls: Bool = False,
        maintain_order: String = "left",
    ) raises -> Self:
        """Overwrite values with `other`'s non-null values (pandas'
        `DataFrame.update`, SQL `UPDATE ... FROM`).

        Rows match on the `on` columns, or by position when `on` is empty.
        Every column of `other` that this frame also has, keys aside, is
        written; `other`'s other columns are ignored. A null in `other`
        leaves the value as it is unless `include_nulls`, when it writes
        the null too (only on matched rows). `how`: "left" keeps every row
        of this frame, "inner" only the matched ones, "full" adds `other`'s
        unmatched rows too. Null keys never match. A key repeated in
        `other` repeats the row, as a join does. A column whose types
        differ takes the type that holds both, as `coalesce` does.

        `maintain_order` ("left" by default, "right", "left_right",
        "right_left" or "none") orders the rows: "left" keeps this frame's
        order, then `other`'s unmatched rows in its order. It is a sort
        after the join, which "none" skips."""
        return (
            self.lazy()
            .update(
                other.lazy(),
                on,
                how,
                include_nulls=include_nulls,
                maintain_order=maintain_order,
            )
            ._collect(optimize=True, streaming=True, batch_size=65536)
        )

    def update(
        self,
        other: Self,
        on: String,
        how: String = "left",
        *,
        include_nulls: Bool = False,
        maintain_order: String = "left",
    ) raises -> Self:
        """`update` on one key column."""
        return self.update(
            other,
            [on],
            how,
            include_nulls=include_nulls,
            maintain_order=maintain_order,
        )

    def update(
        self,
        other: Self,
        *,
        left_on: List[String],
        right_on: List[String],
        how: String = "left",
        include_nulls: Bool = False,
        maintain_order: String = "left",
    ) raises -> Self:
        """`update` matching left_on[i] here to right_on[i] in `other`."""
        return (
            self.lazy()
            .update(
                other.lazy(),
                left_on=left_on,
                right_on=right_on,
                how=how,
                include_nulls=include_nulls,
                maintain_order=maintain_order,
            )
            ._collect(optimize=True, streaming=True, batch_size=65536)
        )

    def hstack(self, other: Self) raises -> Self:
        """Append other's columns; heights must match, names stay unique."""
        return concat([self.copy(), other.copy()], how="horizontal")

    def hstack(self, columns: List[Series]) raises -> Self:
        return self.hstack(Self(columns.copy(), height=self._height))

    def clear(self, n: Int = 0) raises -> Self:
        """The same schema with n rows of nulls (zero rows by default)."""
        if n < 0:
            raise Error("clear: n must be nonnegative")
        if n == 0:
            return self.slice(0, 0)
        var columns = List[Series](capacity=self.width())
        for column in self._columns:
            columns.append(Series.full_null(column.name(), column.dtype(), n))
        return Self(columns^, height=n)

    def drop(self, name: String, *, strict: Bool = True) raises -> Self:
        return self.drop([name], strict=strict)

    def drop(self, *names: String, strict: Bool = True) raises -> Self:
        """`drop` with the names as separate arguments."""
        return self.drop(variadic_strings(names), strict=strict)

    def drop(self, columns: Expr) raises -> Self:
        """Remove the columns a selector (or `col`) names."""
        return self.drop(selected_names(columns, self._columns))

    def drop(self, names: List[String], *, strict: Bool = True) raises -> Self:
        """Remove columns; every name must appear once, and exist unless
        strict=False, which ignores names this frame lacks."""
        var dropped = Dict[String, Bool]()
        for name in names:
            if strict:
                _ = self._index(name)
            if name in dropped:
                raise Error("Column listed twice in drop: " + name)
            dropped[name] = True
        var columns = List[Series]()
        for column in self._columns:
            if column.name() not in dropped:
                columns.append(column.copy())
        return Self(columns^, height=self._height)

    def rename(
        self, mapping: Dict[String, String], *, strict: Bool = True
    ) raises -> Self:
        """Rename columns by old name; all names are validated first. With
        strict=False, names this frame lacks are ignored."""
        if strict:
            for item in mapping.items():
                _ = self._index(item.key)
        var columns = List[Series](capacity=self.width())
        var seen = Dict[String, Bool]()
        for column in self._columns:
            var name = column.name()
            if name in mapping:
                name = mapping[name]
            if name in seen:
                raise Error("Rename produces duplicate column name: " + name)
            seen[name] = True
            columns.append(column.rename(name))
        return Self(columns^, height=self._height)

    def rename(
        self, function: def(String) raises thin -> String
    ) raises -> Self:
        """Rename every column using a Mojo function; reject duplicate outputs."""
        var mapping = Dict[String, String]()
        for name in self.columns():
            mapping[name] = function(name)
        return self.rename(mapping)

    def rename(self, function: def(String) thin -> String) raises -> Self:
        """Rename every column using a Mojo function; reject duplicate outputs."""
        var mapping = Dict[String, String]()
        for name in self.columns():
            mapping[name] = function(name)
        return self.rename(mapping)

    def map_rows(
        self, function: RowFunction, return_dtype: DataType
    ) raises -> Self:
        """Call a Mojo function on each row: `def(RowView) raises ->
        AnyValue`, giving one column named "map" of `return_dtype`.

        Each value must be null or of `return_dtype` (numeric, Bool or
        String). This is the slowest way to compute a column, one call and
        one AnyValue per row; prefer expressions, or `map_elements` on one
        column. Eager only, as in Polars.
        """
        return _map_rows(self, function, return_dtype)

    def map_rows(
        self, function: RowsFunction, return_dtypes: List[DataType]
    ) raises -> Self:
        """Call a Mojo function on each row: `def(RowView) raises ->
        List[AnyValue]`, giving one column per value, named "column_0",
        "column_1", ..., of `return_dtypes`."""
        return _map_rows(self, function, return_dtypes)

    def insert_column(self, index: Int, column: Series) raises -> Self:
        """Insert a column by position, returning a frame with shared buffers.

        Negative positions count from the end. Names must be unique and
        heights must match; a 0x0 frame takes its first column's height.
        """
        var position = index + self.width() if index < 0 else index
        if position < 0 or position > self.width():
            raise Error("Column insertion index out of bounds")
        var height = self._height
        if height == 0 and self.width() == 0:
            height = len(column)
        if len(column) != height:
            raise Error("Inserted column must match dataframe height")
        var columns = List[Series](capacity=self.width() + 1)
        for i in range(self.width() + 1):
            if i == position:
                columns.append(column.copy())
            if i < self.width():
                columns.append(self._columns[i].copy())
        return Self(columns^, height=height)

    def gather_every(self, n: Int, offset: Int = 0) raises -> Self:
        """Take every nth row from a nonnegative offset; n must be positive."""
        if n <= 0 or offset < 0:
            raise Error("gather_every needs positive n and nonnegative offset")
        return self._row_order(self.lazy().gather_every(n, offset))

    def upsample(
        self,
        time_column: String,
        *,
        every: String,
        group_by: List[String] = List[String](),
        maintain_order: Bool = False,
    ) raises -> Self:
        """Insert rows for missing time steps: one row per step of a
        regular grid from the first time through the last, every `every`
        ("1d", "6h", "1mo"; "2i" for an integer time column). With
        `group_by`, each group gets its own grid from its own first and
        last time.

        A grid time with an input row keeps that row; one without gets a
        new row holding the time, the group's keys and nulls elsewhere,
        ready for `forward_fill` or `interpolate`. Rows whose time is off
        the grid are left out; several rows at one time are all kept.
        Calendar steps count from the first time, as `offset_by` moves
        dates (Jan 31, Feb 29, Mar 31).

        The time column (Date, Datetime, Int32, Int64, UInt32 or UInt64)
        must be sorted ascending within each group, which is checked;
        leading nulls are left out. A Date column steps by whole days.
        Groups come out in order of first appearance, each in time order,
        so `maintain_order` is always met. Columns keep their order, except
        that without `group_by` the time column comes first.

        Runs as the lazy plan's upsample does: a plan of one upsample over
        this frame, whose sink maps the output rows to input rows and
        gathers the columns as rounds of tasks."""
        return self._row_order(
            self.lazy().upsample(
                time_column,
                every=every,
                group_by=group_by,
                maintain_order=maintain_order,
            )
        )

    def upsample(
        self,
        time_column: String,
        *,
        every: String,
        group_by: String,
        maintain_order: Bool = False,
    ) raises -> Self:
        return self.upsample(
            time_column,
            every=every,
            group_by=[group_by],
            maintain_order=maintain_order,
        )

    def with_row_index(
        self, name: String = "index", offset: Int64 = 0
    ) raises -> Self:
        """Prepend an Int64 row index starting at offset."""
        for column in self._columns:
            if column.name() == name:
                raise Error("Row index name collides with column: " + name)
        return self._row_order(self.lazy().with_row_index(name, offset))

    def with_row_index(
        self,
        name: String = "index",
        offset: Int64 = 0,
        *,
        order_by: List[String],
    ) raises -> Self:
        """Prepend each row's Int64 position in `order_by` order (ascending,
        nulls first, ties in input order), plus offset; rows stay where
        they are."""
        return self._row_order(
            self.lazy().with_row_index(name, offset, order_by=order_by)
        )

    def with_row_index(
        self, name: String = "index", offset: Int64 = 0, *, order_by: String
    ) raises -> Self:
        return self.with_row_index(name, offset, order_by=[order_by])

    def select(self, *names: String) raises -> Self:
        """`select` with the column names as separate arguments."""
        return self.select(variadic_strings(names))

    def select(self, names: List[String]) raises -> Self:
        var columns = List[Series](capacity=len(names))
        if len(names) == 1:
            # One name: one scan of the columns finds it.
            columns.append(self.column(names[0]))
            return Self(columns^, height=self._height)
        # Several names: found through one `ColumnNames`, so many names of
        # a wide frame cost its width plus the names asked for, not their
        # product.
        var positions = ColumnNames()
        for name in names:
            var at = positions.find(self._columns, name)
            if at < 0:
                raise Error("Unknown column: " + name)
            columns.append(self._columns[at].copy())
        return Self(columns^, height=self._height)

    def sample(
        self,
        n: Optional[Int] = None,
        *,
        fraction: Optional[Float64] = None,
        with_replacement: Bool = False,
        shuffle: Bool = False,
        seed: Optional[Int] = None,
    ) raises -> Self:
        """A random sample of rows: n of them, or floor(fraction * height),
        or one row when neither is given.

        Without replacement no row repeats and asking for more rows than the
        frame has raises. Rows keep their original order unless shuffle is
        set. A seed makes the sample reproducible across runs and
        platforms; without one the generator is seeded from the clock.
        The generator is SplitMix64.
        """
        var count = sample_size(self._height, n, fraction, with_replacement)
        return self.take(
            sample_indices(self._height, count, with_replacement, shuffle, seed)
        )

    def sum(self) raises -> Self:
        """Sum each numeric column; unsupported columns are null."""
        return self._reduce_frame("sum")

    def mean(self) raises -> Self:
        """Mean each numeric column; unsupported columns are null."""
        return self._reduce_frame("mean")

    def min(self) raises -> Self:
        """Minimum of each ordered column; nested columns are null."""
        return self._reduce_frame("min")

    def max(self) raises -> Self:
        """Maximum of each ordered column; nested columns are null."""
        return self._reduce_frame("max")

    def median(self) raises -> Self:
        """Median of each numeric column; unsupported columns are null."""
        return self._reduce_frame("median")

    def count(self) raises -> Self:
        """Count non-null values in every column, as UInt32."""
        return self._reduce_frame("count")

    def product(self) raises -> Self:
        """Product of each numeric column; unsupported columns are null."""
        return self._reduce_frame("product")

    def std(self, ddof: Int = 1) raises -> Self:
        """Column-wise standard deviation, with nonnegative ddof."""
        return self._reduce_frame("std", ddof=ddof)

    def var(self, ddof: Int = 1) raises -> Self:
        """Column-wise variance, with nonnegative ddof."""
        return self._reduce_frame("var", ddof=ddof)

    def quantile(
        self, quantile: Float64, interpolation: String = "nearest"
    ) raises -> Self:
        """Numeric column quantiles; interpolation defaults to nearest."""
        return self._reduce_frame(
            "quantile", quantile=quantile, interpolation=interpolation
        )

    def _reduce_frame(
        self,
        reduction: String,
        *,
        ddof: Int = 1,
        quantile: Float64 = 0.5,
        interpolation: String = "nearest",
    ) raises -> Self:
        var expressions = self._frame_reduction_exprs(
            reduction, ddof, quantile, interpolation
        )
        if len(expressions) == 0:
            return Self(List[Series](), height=1)
        return self._select_exprs(expressions)

    def _frame_reduction_exprs(
        self,
        reduction: String,
        ddof: Int,
        quantile: Float64,
        interpolation: String,
    ) raises -> List[Expr]:
        """Choose frame reductions from schema alone, shared with LazyFrame."""
        if (reduction == "std" or reduction == "var") and ddof < 0:
            raise Error("ddof must be nonnegative")
        if reduction == "quantile":
            if not (quantile >= 0 and quantile <= 1):
                raise Error("quantile must be between 0 and 1")
            if interpolation not in [
                String("linear"),
                "lower",
                "higher",
                "nearest",
                "midpoint",
                "equiprobable",
            ]:
                raise Error("Invalid quantile interpolation")
        var expressions = List[Expr](capacity=self.width())
        for column in self._columns:
            var dtype = column.dtype()
            var c = col(column.name())
            var numeric = dtype.is_numeric() or dtype == DataType.BOOL
            var expression: Expr
            if reduction == "count":
                expression = c.is_not_null().sum()
            elif reduction == "min" or reduction == "max":
                expression = (
                    null(dtype) if dtype.is_nested()
                    or dtype
                    == DataType.NULL else c.min() if reduction
                    == "min" else c.max()
                )
                if dtype.is_categorical():
                    expression = expression.cast(dtype)
            elif reduction == "sum":
                expression = (
                    c.sum() if numeric or dtype.is_duration() else null(dtype)
                )
            elif reduction == "product":
                expression = c.product() if numeric else null(DataType.NULL)
            elif reduction == "mean":
                expression = c.mean() if numeric else null(dtype)
            elif numeric:
                var input = (
                    c.cast(DataType.FLOAT64) if dtype == DataType.BOOL
                    or dtype.is_decimal() else c.copy()
                )
                if reduction == "std":
                    expression = input.std(ddof)
                elif reduction == "var":
                    expression = input.var(ddof)
                elif reduction == "median":
                    expression = input.median()
                else:
                    expression = input.quantile(quantile, interpolation)
            else:
                expression = null(dtype)
            if dtype == DataType.FLOAT32 and reduction in [
                String("mean"),
                "std",
                "var",
                "median",
                "quantile",
            ]:
                expression = expression.cast(DataType.FLOAT32)
            expressions.append(expression.alias(column.name()))
        return expressions^

    def describe(
        self,
        percentiles: List[Float64] = [0.25, 0.5, 0.75],
        interpolation: String = "nearest",
    ) raises -> Self:
        """Summary statistics per column.

        Rows: count, null_count, mean, std, min, one row per percentile in
        ascending order (labelled like "25%"), then max. Pass an empty list
        for no percentile rows. Numeric and Bool columns give Float64 (Bool
        mean is the share of true values; std and percentiles are null).
        String columns give String: counts, min and max. Temporal columns
        give String: counts, the mean (a datetime for Date columns), min,
        percentiles and max, formatted as a cast to String formats them.
        Nested columns give Float64 counts and nulls elsewhere. min and max
        skip NaN; mean and std propagate it.
        """
        var qs = _describe_percentiles(percentiles)
        var exprs = self._describe_exprs(qs, interpolation)
        var stats = self._select_exprs(exprs) if len(exprs) > 0 else Self(
            List[Series](), height=1
        )
        return self._described(qs, stats)

    def _describe_exprs(
        self, qs: List[Float64], interpolation: String
    ) -> List[Expr]:
        """The reductions `describe` computes, chosen from the column names
        and types alone, so LazyFrame.describe computes the same ones over
        its plan."""
        var exprs = List[Expr]()
        for i in range(self.width()):
            ref column = self._columns[i]
            var dtype = column.dtype()
            var c = col(column.name())
            var p = String(i) + "_"
            exprs.append(c.count().alias(p + "count"))
            exprs.append(c.null_count().alias(p + "null_count"))
            if dtype.is_numeric() or dtype == DataType.BOOL:
                var x = c.cast(DataType.FLOAT64)
                # min and max skip NaN unless every valid value is NaN, as
                # the min and max expressions do (#816).
                exprs.append(x.mean().alias(p + "mean"))
                exprs.append(x.min().alias(p + "min"))
                exprs.append(x.max().alias(p + "max"))
                if dtype.is_numeric():
                    exprs.append(x.std().alias(p + "std"))
                    for k in range(len(qs)):
                        exprs.append(
                            x.quantile(qs[k], interpolation).alias(
                                p + "q" + String(k)
                            )
                        )
            elif dtype.physical() == DataType.STRING:
                exprs.append(c.min().alias(p + "min"))
                exprs.append(c.max().alias(p + "max"))
            elif dtype.is_temporal():
                var x = c.cast(DataType.INT64)
                exprs.append(x.cast(DataType.FLOAT64).mean().alias(p + "mean"))
                exprs.append(x.min().alias(p + "min"))
                exprs.append(x.max().alias(p + "max"))
                for k in range(len(qs)):
                    exprs.append(
                        x.cast(DataType.FLOAT64)
                        .quantile(qs[k], interpolation)
                        .alias(p + "q" + String(k))
                    )
        return exprs^

    def _described(self, qs: List[Float64], stats: DataFrame) raises -> Self:
        """`describe`'s frame from the reductions `_describe_exprs` named,
        computed into one row of `stats`; only this frame's names and types
        are read."""
        var labels: List[String] = ["count", "null_count", "mean", "std", "min"]
        for q in qs:
            labels.append(_percent_label(q))
        labels.append("max")
        var rows = len(labels)
        var present = Dict[String, Bool]()
        for name in stats.columns():
            present[name] = True
        var columns = List[Series](capacity=self.width() + 1)
        columns.append(Series("statistic", Column[String](labels.copy())))
        for i in range(self.width()):
            ref column = self._columns[i]
            var dtype = column.dtype()
            var p = String(i) + "_"
            var count = stats.column(p + "count").get(0).int64()
            var nulls = stats.column(p + "null_count").get(0).int64()
            # Stat name for each output row: "count", ..., "q0", ..., "max".
            var keys: List[String] = ["count", "null_count", "mean", "std"]
            keys.append("min")
            for k in range(len(qs)):
                keys.append("q" + String(k))
            keys.append("max")
            if (
                dtype.is_numeric()
                or dtype == DataType.BOOL
                or dtype.is_nested()
            ):
                var values = List[Float64](capacity=rows)
                var valid = List[Bool](capacity=rows)
                for key in keys:
                    if key == "count":
                        values.append(Float64(count))
                        valid.append(True)
                    elif key == "null_count":
                        values.append(Float64(nulls))
                        valid.append(True)
                    elif (p + key) in present:
                        var value = stats.column(p + key).get(0)
                        valid.append(not value.is_null())
                        values.append(0 if value.is_null() else value.float64())
                    else:
                        values.append(0)
                        valid.append(False)
                columns.append(
                    Series(column.name(), Column[Float64](values^, valid))
                )
                continue
            var texts = List[String](capacity=rows)
            var valid = List[Bool](capacity=rows)
            if dtype.is_temporal():
                # Physical values for min, percentiles and max, formatted
                # together by one cast; the mean gets its own type.
                var ticks = List[Int64]()
                var ticks_valid = List[Bool]()
                for key in keys:
                    if key == "min" or key == "max" or key.startswith("q"):
                        var value = stats.column(p + key).get(0)
                        ticks_valid.append(not value.is_null())
                        ticks.append(
                            0 if value.is_null() else _round_ticks(
                                value.float64()
                            ) if key.startswith("q") else value.int64()
                        )
                var formatted = (
                    Series("", Column[Int64](ticks^, ticks_valid))
                    .with_dtype(dtype)
                    .cast(DataType.STRING)
                )
                var mean = stats.column(p + "mean").get(0)
                var mean_type = dtype
                var mean_ticks = Int64(0)
                if not mean.is_null():
                    var ticks_mean = mean.float64()
                    if dtype.is_date():
                        mean_type = DataType.datetime("us")
                        ticks_mean *= 86400000000.0
                    mean_ticks = _round_ticks(ticks_mean)
                var mean_text = (
                    Series(
                        "",
                        Column[Int64]([mean_ticks], [not mean.is_null()]),
                    )
                    .with_dtype(mean_type)
                    .cast(DataType.STRING)
                    .get(0)
                )
                var at = 0
                for key in keys:
                    if key == "count":
                        texts.append(String(count))
                        valid.append(True)
                    elif key == "null_count":
                        texts.append(String(nulls))
                        valid.append(True)
                    elif key == "mean":
                        valid.append(not mean_text.is_null())
                        texts.append(
                            "" if mean_text.is_null() else mean_text.string()
                        )
                    elif key == "std":
                        texts.append("")
                        valid.append(False)
                    else:
                        var value = formatted.get(at)
                        at += 1
                        valid.append(not value.is_null())
                        texts.append("" if value.is_null() else value.string())
            else:
                for key in keys:
                    if key == "count":
                        texts.append(String(count))
                        valid.append(True)
                    elif key == "null_count":
                        texts.append(String(nulls))
                        valid.append(True)
                    elif (p + key) in present:
                        var value = stats.column(p + key).get(0)
                        valid.append(not value.is_null())
                        # Binary min and max print as b"...", as values do.
                        texts.append(
                            "" if value.is_null() else (
                                String(
                                    value
                                ) if dtype._is_bytes() else value.string()
                            )
                        )
                    else:
                        texts.append("")
                        valid.append(False)
            columns.append(Series(column.name(), StringColumn(texts, valid)))
        return Self(columns^, height=rows)

    def gather(
        self, indices: List[Int], *, null_on_oob: Bool = False
    ) raises -> Self:
        """The rows at `indices`, in that order: a
        negative index counts from the end. An index out of range raises,
        or with null_on_oob=True gives a row of nulls."""
        return self._gather(indices, List[Bool](), null_on_oob)

    def _gather(
        self, indices: List[Int], valid: List[Bool], null_on_oob: Bool
    ) raises -> Self:
        """`gather`, where a false entry of `valid` (when given) is a null
        index, which gives a row of nulls."""
        var rows = List[Int](capacity=len(indices))
        var nulls = False
        for k in range(len(indices)):
            var index = indices[k]
            var row = index + self._height if index < 0 else index
            if len(valid) > 0 and not valid[k]:
                row = -1
            elif row < 0 or row >= self._height:
                if not null_on_oob:
                    raise Error(
                        "gather index "
                        + String(index)
                        + " is out of bounds for height "
                        + String(self._height)
                    )
                row = -1
            nulls = nulls or row < 0
            rows.append(row)
        if not nulls:
            return self.take(rows)
        var columns = List[Series](capacity=self.width())
        for column in self._columns:
            columns.append(column.take_or_null(rows))
        return Self(columns^, height=len(rows))

    def take(self, indices: List[Int]) raises -> Self:
        for i in indices:
            if i < 0 or i >= self._height:
                raise Error("Row index out of bounds")
        var workers = worker_count(len(indices))
        # At medium row counts, columns can run independently even when
        # there are too few rows to split each column across workers.
        if self.width() > 0 and (
            workers > 1 or (len(indices) >= 65536 and self.width() >= 4)
        ):
            return Self(
                take_parallel(self._columns, indices.copy(), workers),
                height=len(indices),
            )
        var columns = List[Series](capacity=self.width())
        for column in self._columns:
            columns.append(column.take(indices))
        return Self(columns^, height=len(indices))

    def filter(self, mask: Column[Bool]) raises -> Self:
        """Filter with a byte-per-value Boolean column (packed first)."""
        return self.filter(BoolColumn(mask))

    def filter(self, mask: BoolColumn) raises -> Self:
        """Keep true rows, dropping false and null mask entries, in input order.

        Fixed-width and Boolean columns are filtered from the mask's words
        directly (#376); string and nested columns from a list of rows.
        """
        if len(mask) != self._height:
            raise Error("Filter mask must match dataframe height")
        if _keeps_every_row(mask):
            # Nothing to drop (`is_not_null()` on a column without nulls):
            # the frame's columns are shared, not copied.
            return self.copy()
        var constants = 0
        for column in self._columns:
            if column.is_constant():
                constants += 1
        if constants > 0:
            # A constant keeps its value over the kept rows; only the other
            # columns are filtered.
            var others = List[Series](capacity=self.width() - constants)
            for column in self._columns:
                if not column.is_constant():
                    others.append(column.copy())
            var kept = Self(others^, height=self._height).filter(mask)
            var columns = List[Series](capacity=self.width())
            var next = 0
            for column in self._columns:
                if column.is_constant():
                    columns.append(column._constant_resized(kept._height))
                else:
                    columns.append(kept._columns[next].copy())
                    next += 1
            return Self(columns^, height=kept._height)
        var filtered = filter_columns(self._columns, mask)
        ref others = filtered[1]
        var count = filtered[2]
        var rest = List[Series]()
        if len(others) > 0:
            var subset = List[Series](capacity=len(others))
            for i in others:
                subset.append(self._columns[i].copy())
            rest = (
                Self(subset^, height=self._height)
                ._filter_rows(true_rows(mask))
                ._columns.copy()
            )
        var columns = List[Series](capacity=self.width())
        var next_fixed = 0
        var next_other = 0
        for i in range(self.width()):
            if next_other < len(others) and others[next_other] == i:
                columns.append(rest[next_other].copy())
                next_other += 1
            else:
                columns.append(filtered[0][next_fixed].copy())
                next_fixed += 1
        return Self(columns^, height=count)

    def explode(
        self,
        column: String,
        *,
        empty_as_null: Bool = True,
        keep_nulls: Bool = True,
    ) raises -> Self:
        return self.explode(
            [column], empty_as_null=empty_as_null, keep_nulls=keep_nulls
        )

    def explode(
        self,
        *columns: String,
        empty_as_null: Bool = True,
        keep_nulls: Bool = True,
    ) raises -> Self:
        """`explode` with the column names as separate arguments."""
        return self.explode(
            variadic_strings(columns),
            empty_as_null=empty_as_null,
            keep_nulls=keep_nulls,
        )

    def explode(
        self,
        columns: List[String],
        *,
        empty_as_null: Bool = True,
        keep_nulls: Bool = True,
    ) raises -> Self:
        """One output row per list element; other columns repeat. An empty
        list gives one row holding null, or no row with
        empty_as_null=False; a null list gives one null row, or no row with
        keep_nulls=False. Several columns explode together and must have
        the same element count in every row; the first column decides
        whether a row with an empty or null list is kept.

        Runs as the lazy plan's explode does: a plan of one explode over
        this frame, executed through the same pipelines as
        `LazyFrame.collect`, each morsel's rows exploded on its own worker
        and put back in input order by the pipeline's sink."""
        _ = self._explode_positions(columns)
        return (
            self.lazy()
            .explode(
                columns, empty_as_null=empty_as_null, keep_nulls=keep_nulls
            )
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def _explode_positions(self, columns: List[String]) raises -> List[Int]:
        """The positions of the list columns `explode` takes, checked."""
        if len(columns) == 0:
            raise Error("explode needs at least one column")
        var positions = List[Int](capacity=len(columns))
        for name in columns:
            var index = self._index(name)
            for p in positions:
                if p == index:
                    raise Error("explode: column listed twice: " + name)
            if not self._columns[index].dtype().is_list_like():
                raise Error(
                    "explode needs list columns; "
                    + name
                    + " is "
                    + self._columns[index].dtype().name()
                )
            positions.append(index)
        return positions^

    def _exploded(
        self, columns: List[String], first_row: Int = 0
    ) raises -> Self:
        """`explode` on the calling thread, with no plan: for a pipeline's
        explode step over one morsel, and for a node the plan's executor
        runs over its executed input. `first_row`: the input row this
        frame's first row is, which an error names rows from."""
        var positions = self._explode_positions(columns)
        var lists = List[ListColumn](capacity=len(columns))
        for p in positions:
            lists.append(self._columns[p].list_column())
        var repeat = List[Int]()
        var child_rows = List[List[Int]](capacity=len(lists))
        for _ in range(len(lists)):
            child_rows.append(List[Int]())
        for i in range(self._height):
            var count = lists[0].element_count(i)
            for k in range(1, len(lists)):
                if lists[k].element_count(i) != count:
                    raise Error(
                        "explode: columns have different element counts at"
                        " row " + String(first_row + i)
                    )
            if count == 0:
                repeat.append(i)
                for k in range(len(lists)):
                    child_rows[k].append(-1)
                continue
            for e in range(count):
                repeat.append(i)
                for k in range(len(lists)):
                    child_rows[k].append(lists[k]._start(i) + e)
        var out = List[Series](capacity=self.width())
        for c in range(self.width()):
            var exploded = -1
            for k in range(len(positions)):
                if positions[k] == c:
                    exploded = k
            if exploded < 0:
                out.append(self._columns[c].take(repeat))
            else:
                out.append(
                    lists[exploded]
                    .child()
                    .take_or_null(child_rows[exploded])
                    .rename(self._columns[c].name())
                )
        return Self(out^, height=len(repeat))

    def unnest(self, column: String) raises -> Self:
        """Replace a struct column with its fields as top-level columns, in
        its position. Field names must not clash with other columns.

        Runs as the lazy plan's unnest does. Without null structs the
        fields' columns are taken as they are; otherwise each morsel's rows
        are unnested on its own worker."""
        _ = self._unnest_position(column)
        return (
            self.lazy()
            .unnest(column)
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def _unnest_position(self, column: String) raises -> Int:
        """The position of the struct column `unnest` takes, checked."""
        var index = self._index(column)
        if not self._columns[index].dtype().is_struct():
            raise Error(
                "unnest needs a struct column; "
                + column
                + " is "
                + self._columns[index].dtype().name()
            )
        return index

    def _unnested(self, column: String) raises -> Self:
        """`unnest` on the calling thread, with no plan: for a pipeline's
        unnest step over one morsel, and for a node the plan's executor
        runs over its executed input."""
        var index = self._unnest_position(column)
        # Each chunk's fields, where they are.
        var structs = List[StructColumn]()
        for part in self._columns[index].chunks():
            structs.append(part.struct_column())
        var fields = structs[0].field_count()
        var out = List[Series](capacity=self.width() + fields)
        for c in range(self.width()):
            if c != index:
                out.append(self._columns[c].copy())
                continue
            for f in range(fields):
                var parts = List[Series](capacity=len(structs))
                for part in structs:
                    parts.append(_struct_field(part, f))
                var field = parts[0].copy() if len(
                    parts
                ) == 1 else Series._from_chunks(parts)
                for other in range(self.width()):
                    if (
                        other != index
                        and self._columns[other].name() == field.name()
                    ):
                        raise Error(
                            "unnest: field "
                            + field.name()
                            + " clashes with an existing column"
                        )
                out.append(field^)
        return Self(out^, height=self._height)

    def pack_struct(self, name: String, columns: List[String]) raises -> Self:
        """Add a struct column built from existing columns (kept as they
        are); unnest(name) gives them back."""
        var fields = List[Series](capacity=len(columns))
        for c in columns:
            fields.append(self.column(c))
        return self.with_column(Series(name, StructColumn(fields^)))

    def _filter_rows(self, var rows: List[Int]) raises -> Self:
        var max_chunks = 1
        for column in self._columns:
            max_chunks = max(max_chunks, column.n_chunks())
        # For tiny CSV ranges, chunk-local gathers cost more than a
        # single contiguous gather. Larger ranges repay that setup by avoiding
        # a full input rechunk before selecting the rows.
        if max_chunks > 1 and self._height // max_chunks >= 512:
            var count = len(rows)
            return Self(
                take_sorted_chunked(self._columns, rows^, worker_count(count)),
                height=count,
            )
        return self.take(rows)

    def with_column(self, var column: Series) raises -> Self:
        """Replace by name or append; the input dataframe is unchanged."""
        if len(column) != self._height:
            raise Error("New column must match dataframe height")
        var columns = self._columns.copy()
        for i in range(len(columns)):
            if columns[i].name() == column.name():
                columns[i] = column^
                return Self(columns^, height=self._height)
        columns.append(column^)
        return Self(columns^, height=self._height)

    def sort(
        self,
        by: String,
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Single-column sort. Nulls come first unless `nulls_last`; NaNs
        follow non-null numbers. Rows with equal keys come out in no
        particular order unless `maintain_order` keeps their input order."""
        return self.sort(
            [by], descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Lexicographic sort by several columns, one direction; equal keys
        in no particular order unless `maintain_order`."""
        return self._planned_sort(
            by,
            List[Bool](length=len(by), fill=descending),
            List[Bool](length=len(by), fill=nulls_last),
            maintain_order,
        )

    def sort(
        self,
        by: List[String],
        *,
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool = False,
    ) raises -> Self:
        """Per-column direction and null placement; list lengths match by.
        Equal keys in no particular order unless `maintain_order`."""
        return self._planned_sort(by, descending, nulls_last, maintain_order)

    def sort(
        self,
        by: String,
        *more_by: String,
        descending: Bool = False,
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, one direction."""
        var keys: List[String] = [by]
        keys.extend(variadic_strings(more_by))
        return self.sort(
            keys, descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: String,
        *more_by: String,
        descending: List[Bool],
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, with a
        direction per key."""
        var keys: List[String] = [by]
        keys.extend(variadic_strings(more_by))
        return self.sort(
            keys,
            descending=descending,
            nulls_last=List[Bool](length=len(keys), fill=nulls_last),
            maintain_order=maintain_order,
        )

    def sort(
        self,
        by: Expr,
        *more_by: Expr,
        descending: Bool = False,
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, one direction."""
        var keys: List[Expr] = [by.copy()]
        keys.extend(variadic_exprs(more_by))
        return self.sort(
            keys, descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: Expr,
        *more_by: Expr,
        descending: List[Bool],
        nulls_last: Bool = False,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by several keys given as separate arguments, with a
        direction per key."""
        var keys: List[Expr] = [by.copy()]
        keys.extend(variadic_exprs(more_by))
        return self.sort(
            keys,
            descending=descending,
            nulls_last=List[Bool](length=len(keys), fill=nulls_last),
            maintain_order=maintain_order,
        )

    def _planned_sort(
        self,
        by: List[String],
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool,
        limit: Int = -1,
        output: Optional[List[String]] = None,
    ) raises -> Self:
        """`sort` (or, with a nonnegative `limit`, its first `limit` rows)
        as the lazy plan's sort runs it: a plan of one sort over this
        frame, executed through the same pipelines as `LazyFrame.collect`,
        whose finish sorts the keys and gathers the rows in rounds of
        tasks. `output`: the columns the result keeps (none: every column);
        only those are gathered."""
        if len(by) == 0:
            raise Error("sort requires at least one column")
        if len(descending) != len(by) or len(nulls_last) != len(by):
            raise Error(
                "descending and nulls_last must have one entry per sort column"
            )
        for name in by:
            _ = self.column(name)
        var plan = self.lazy().sort(
            by,
            descending=descending,
            nulls_last=nulls_last,
            maintain_order=maintain_order,
        )
        if limit >= 0:
            plan._plan._nodes[len(plan._plan._nodes) - 1].set_sort_limit(limit)
        if output:
            plan = plan.select(output.value())
        return plan._collect(optimize=False, streaming=True, batch_size=65536)

    def _sorted(
        self,
        by: List[String],
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool,
    ) raises -> Self:
        """`sort` on the calling thread's kernels, with no plan: for a
        node the plan's executor runs over its executed input, and for
        sorts inside an expression, which may run once per group."""
        return self.take(
            self.arg_sort(
                by,
                descending=descending,
                nulls_last=nulls_last,
                maintain_order=maintain_order,
            )
        )

    def _sort_key_exprs(self, by: List[Expr]) raises -> List[Expr]:
        var expressions = expand_all(by, self._columns)
        var names = self.columns()
        for i in range(len(expressions)):
            var name = String("__dataframe_sort_key_") + String(i)
            while name in names:
                name += "_"
            names.append(name)
            expressions[i] = expressions[i].alias(name)
        return expressions^

    def sort(
        self,
        by: Expr,
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by an expression, evaluated once before sorting."""
        return self.sort(
            [by.copy()], descending, nulls_last, maintain_order=maintain_order
        )

    def sort(
        self,
        by: List[Expr],
        descending: Bool = False,
        nulls_last: Bool = False,
        *,
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by expression keys with common direction and null placement."""
        var keys = self._sort_key_exprs(by)
        return self._sort_by_keys(
            keys,
            List[Bool](length=len(keys), fill=descending),
            List[Bool](length=len(keys), fill=nulls_last),
            maintain_order,
        )

    def sort(
        self,
        by: List[Expr],
        *,
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool = False,
    ) raises -> Self:
        """Sort by expression keys with a direction and null placement each."""
        return self._sort_by_keys(
            self._sort_key_exprs(by), descending, nulls_last, maintain_order
        )

    def _sort_by_keys(
        self,
        keys: List[Expr],
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool,
    ) raises -> Self:
        if len(descending) != len(keys) or len(nulls_last) != len(keys):
            raise Error("sort needs one descending and nulls_last flag per key")
        if len(keys) == 0:
            return self.copy()
        var names = List[String](capacity=len(keys))
        for key in keys:
            names.append(key._name)
        # The keys are sorted as columns beside this frame's, which alone
        # are gathered into the result.
        return self._with_columns(keys)._planned_sort(
            names,
            descending,
            nulls_last,
            maintain_order,
            output=self.columns(),
        )

    def arg_sort(
        self,
        by: List[String],
        descending: Bool = False,
        nulls_last: Bool = True,
        *,
        maintain_order: Bool = False,
    ) raises -> List[Int]:
        return self.arg_sort(
            by,
            descending=List[Bool](length=len(by), fill=descending),
            nulls_last=List[Bool](length=len(by), fill=nulls_last),
            maintain_order=maintain_order,
        )

    def arg_sort(
        self,
        by: List[String],
        *,
        descending: List[Bool],
        nulls_last: List[Bool],
        maintain_order: Bool = False,
    ) raises -> List[Int]:
        """Return row indices ordered by normalized sort keys. Equal keys come in no particular order
        unless `maintain_order` keeps their input order."""
        return sort_rows(
            self._sort_columns(by),
            descending,
            nulls_last,
            maintain_order=maintain_order,
        )

    def _sort_columns(self, by: List[String]) raises -> List[Series]:
        var keys = List[Series](capacity=len(by))
        for name in by:
            keys.append(self.column(name))
        return keys^

    def top_k(
        self, k: Int, by: List[String], *, reverse: Bool = False
    ) raises -> Self:
        """The k rows with greatest values by `by` (ascending when
        `reverse=True`).

        Nulls rank last. A top-N heap over the full key, not a sort;
        equal keys keep input order.
        """
        if k < 0:
            raise Error("k must be nonnegative")
        var n = len(by)
        return self._planned_sort(
            by,
            List[Bool](length=n, fill=not reverse),
            List[Bool](length=n, fill=True),
            True,
            limit=k,
        )

    def top_k(
        self, k: Int, by: String, *, reverse: Bool = False
    ) raises -> Self:
        return self.top_k(k, [by], reverse=reverse)

    def bottom_k(
        self, k: Int, by: List[String], *, reverse: Bool = False
    ) raises -> Self:
        """The k rows that sort(by) would put first (sort(by,
        descending=True) with reverse=True); nulls rank last, and equal keys
        keep input order."""
        if k < 0:
            raise Error("k must be nonnegative")
        var n = len(by)
        return self._planned_sort(
            by,
            List[Bool](length=n, fill=reverse),
            List[Bool](length=n, fill=True),
            True,
            limit=k,
        )

    def _arg_sort_head(
        self,
        by: List[String],
        descending: List[Bool],
        nulls_last: List[Bool],
        k: Int,
        threads: Int = 0,
        *,
        maintain_order: Bool = True,
    ) raises -> List[Int]:
        """The first k rows of arg_sort(by, ...), in order: a top-N heap
        (`sort_rows` with a limit), or a full sort when the requested
        prefix is too large for the bounded-heap route. `threads` caps the sink's threads (0: the configured
        count); a streaming batch, already on a worker, passes 1."""
        if k < 0:
            raise Error("k must be nonnegative")
        return sort_rows(
            self._sort_columns(by),
            descending,
            nulls_last,
            maintain_order=maintain_order,
            limit=k,
            threads=threads,
        )

    def bottom_k(
        self, k: Int, by: String, *, reverse: Bool = False
    ) raises -> Self:
        return self.bottom_k(k, [by], reverse=reverse)

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: List[String] = List[String](),
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Optional[AnyValue] = None,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        """Match each left row to an ordered right key, optionally within `by`.

        Strategies are backward (last <=), forward (first >=), and nearest
        (ties prefer the later key and last duplicate). Null ordered keys
        and null group keys do not match. Inputs need not be sorted: a side
        whose keys are out of order within a group is matched through a
        stable (group, key) order with null keys last. Output keeps left row
        order.
        Keys must have the same integer, float, Date, Datetime or Duration
        dtype. Use `on`, or both `left_on` and `right_on`. Right keys with a
        different name are retained; common keys and `by` columns coalesce.
        Tolerance is a nonnegative number in key units or an AnyValue
        Duration (for temporal keys), and None means no limit. Numeric
        overloads accept plain integers/floats; AnyValue also retains an
        explicitly typed unsigned tolerance. `by` is a list of column names.
        `by_left` and `by_right` pair group columns named differently on
        each side (instead of `by`); the result keeps the left ones.
        """
        var left_key = left_on
        var right_key = right_on
        if on != "":
            if left_key != "" or right_key != "":
                raise Error("join_asof: use on or left_on/right_on, not both")
            left_key = on
            right_key = on
        if left_key == "" or right_key == "":
            raise Error("join_asof requires on or both left_on and right_on")
        if len(by_left) > 0 or len(by_right) > 0:
            var renames = _asof_right_renames(
                other.columns(), by, by_left, by_right, suffix
            )
            return self.join_asof(
                other.rename(renames),
                left_on=left_key,
                right_on=right_key,
                by=by_left,
                strategy=strategy,
                tolerance=tolerance,
                suffix=suffix,
                allow_exact_matches=allow_exact_matches,
            )
        # The request's errors, before any plan is made.
        _ = asof_outputs(
            self,
            other,
            left_key,
            right_key,
            by,
            strategy,
            tolerance,
            suffix,
        )
        # A plan of one as-of join over the two frames, run through the
        # same pipelines as `LazyFrame.collect` (`AsofSink`).
        return (
            self.lazy()
            .join_asof(
                other.lazy(),
                left_on=left_key,
                right_on=right_key,
                by=by,
                strategy=strategy,
                tolerance=tolerance,
                suffix=suffix,
                allow_exact_matches=allow_exact_matches,
            )
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: List[String] = List[String](),
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Int,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=by,
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=Optional(AnyValue(Int64(tolerance))),
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: List[String] = List[String](),
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Float64,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=by,
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=Optional(AnyValue(tolerance)),
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: String,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Optional[AnyValue] = None,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=[by],
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: String,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Int,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=[by],
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: String,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Float64,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=[by],
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: NoneType,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Optional[AnyValue] = None,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=List[String](),
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: NoneType,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Int,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=List[String](),
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join_asof(
        self,
        other: Self,
        on: String = "",
        *,
        left_on: String = "",
        right_on: String = "",
        by: NoneType,
        by_left: List[String] = List[String](),
        by_right: List[String] = List[String](),
        strategy: String = "backward",
        tolerance: Float64,
        suffix: String = "_right",
        allow_exact_matches: Bool = True,
    ) raises -> Self:
        return self.join_asof(
            other,
            on,
            left_on=left_on,
            right_on=right_on,
            by=List[String](),
            by_left=by_left,
            by_right=by_right,
            strategy=strategy,
            tolerance=tolerance,
            suffix=suffix,
            allow_exact_matches=allow_exact_matches,
        )

    def join(
        self,
        other: Self,
        on: String,
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) raises -> Self:
        return self.join(
            other,
            left_on=[on],
            right_on=[on],
            how=how,
            suffix=suffix,
            coalesce=coalesce,
            validate=validate,
        )

    def join(
        self,
        other: Self,
        on: List[String],
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) raises -> Self:
        return self.join(
            other,
            left_on=on,
            right_on=on,
            how=how,
            suffix=suffix,
            coalesce=coalesce,
            validate=validate,
        )

    def join(
        self,
        other: Self,
        *,
        left_on: List[String],
        right_on: List[String],
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) raises -> Self:
        """Hash join on key columns of any dtype; null keys never match.

        how: inner, left, right, full, semi, anti. The output's row order
        is unspecified: the join may
        build on either side. Sort the result when an order matters.
        Output: left columns, then right non-key columns, with suffix on
        names that collide with left names. Key columns keep left names and
        take whichever side is present; a right join instead keeps the right
        keys, among the right columns after the left's non-key columns. With coalesce=False (inner, left,
        right and full joins), the right keys are kept as columns of their
        own instead, after the left columns and suffixed where their names
        collide, and the left keys keep the left side's values: a left
        join's unmatched rows then have a null right key.
        Semi and anti joins output left columns only, so the flag does not
        apply to them.

        validate checks that join keys are unique where the join expects
        them to be: "1:m" the left input's, "m:1" the right input's, "1:1"
        both, and the default "m:m" checks nothing. A repeated key raises an
        error naming it. Rows with a null key never match, so they never
        count as repeats. It applies to inner, left, right and full joins.
        The right input's check comes free from the hash table the join
        builds over it; checking the left input builds a table of its keys.

        Runs as the lazy plan's join does: a plan of one join over the two
        frames, executed through the same pipelines as `LazyFrame.collect`
        (the right frame built into a hash table, the left probing it a
        morsel at a time).
        """
        var code = join_type(how)
        if code == JOIN_CROSS:
            raise Error(
                "A cross join takes no keys; use join(other, how='cross')"
            )
        if len(left_on) == 0 or len(left_on) != len(right_on):
            raise Error(
                "Join requires the same nonzero number of left and right keys"
            )
        check_join_validate(join_validate_code(validate), code)
        return (
            self.lazy()
            .join(
                other.lazy(),
                left_on=left_on,
                right_on=right_on,
                how=how,
                suffix=suffix,
                coalesce=coalesce,
                validate=validate,
            )
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def join(
        self,
        other: Self,
        *,
        left_on: List[Expr],
        right_on: List[Expr],
        how: String = "inner",
        suffix: String = "_right",
        coalesce: Bool = True,
        validate: String = "m:m",
    ) raises -> Self:
        """Join on key expressions, as
        `left.join(other, left_on=[col("email").str().to_lowercase()],
        right_on=[col("email").str().to_lowercase()])`: left_on[i],
        computed over this frame's rows, matches right_on[i], computed over
        `other`'s. Each key is computed once per side and the output keeps
        the inputs' columns, not the computed keys. When any key is more
        than a plain column, both sides' columns are all kept (the keys do
        not coalesce, so `coalesce` applies only to keys that are all
        plain columns); see `join` on key names for the rest.
        """
        var code = join_type(how)
        if code == JOIN_CROSS:
            raise Error(
                "A cross join takes no keys; use join(other, how='cross')"
            )
        check_join_validate(join_validate_code(validate), code)
        return (
            self.lazy()
            .join(
                other.lazy(),
                left_on=left_on,
                right_on=right_on,
                how=how,
                suffix=suffix,
                coalesce=coalesce,
                validate=validate,
            )
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def join_where(
        self, other: Self, predicates: List[Expr], suffix: String = "_right"
    ) raises -> Self:
        """Inner join on arbitrary predicates over both frames' columns:
        every pair of a left and a right row for which all predicates hold;
        see `LazyFrame.join_where`. Right columns whose names the left side
        has are named with `suffix`, in the predicates as in the output."""
        return (
            self.lazy()
            .join_where(other.lazy(), predicates, suffix=suffix)
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def _join_impl(
        self,
        other: Self,
        *,
        left_on: List[String],
        right_on: List[String],
        how: Int = JOIN_INNER,
        suffix: String = "_right",
        coalesce: Bool = True,
        keep_order: Bool = True,
        validate: Int = 0,
    ) raises -> Self:
        """`keep_order=False` lets an inner join emit its pairs in whatever
        order its probe produced them, for a caller whose consumers ignore
        row order (a lazy plan feeding an aggregation). `validate`: the
        join's validate bits (see join_type)."""
        if how == JOIN_CROSS:
            raise Error(
                "A cross join takes no keys; use join(other, how='cross')"
            )
        if len(left_on) == 0 or len(left_on) != len(right_on):
            raise Error(
                "Join requires the same nonzero number of left and right keys"
            )
        return join_frames(
            self,
            other,
            left_on=left_on,
            right_on=right_on,
            how=how,
            suffix=suffix,
            coalesce=coalesce,
            keep_order=keep_order,
            validate=validate,
        )

    def join(
        self, other: Self, *, how: String, suffix: String = "_right"
    ) raises -> Self:
        """Cross join: every left row paired with every right row, in an
        unspecified order.

        Right names that collide with left names gain the suffix.
        """
        _ = self._cross_names(other, how, suffix)
        # The plan's cross product: the right frame collected as the
        # build, the left's morsels paired with it chunk by chunk.
        return (
            self.lazy()
            .join(other.lazy(), how=how, suffix=suffix)
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def _cross_join(
        self, right: Self, how: String, suffix: String
    ) raises -> Self:
        """The cross join of two executed inputs, for a plan's executor."""
        return cross_join_frames(
            self,
            right,
            self._height * right._height,
            self._cross_names(right, how, suffix),
        )

    def _cross_names(
        self, right: Self, how: String, suffix: String
    ) raises -> List[String]:
        """The right columns' output names of a cross join, after checking
        its type, row count and names."""
        if join_code(how) != JOIN_CROSS:
            raise Error("Join how='" + how + "' requires key columns")
        var total = self._height * right._height
        if right._height != 0 and total // right._height != self._height:
            raise Error("Cross join row count overflows")
        var names = Dict[String, Bool]()
        for column in self._columns:
            names[column.name()] = True
        var left_names = names.copy()
        var right_names = List[String]()
        for column in right._columns:
            var name = column.name()
            if name in left_names:
                name += suffix
            if name in names:
                raise Error("Join output name collision: " + name)
            names[name] = True
            right_names.append(name)
        return right_names^

    def select(
        self, expression: Expr, *, batch_size: Int = 8192
    ) raises -> Self:
        return self.select_exprs([expression.copy()], batch_size=batch_size)

    def select(self, *exprs: Expr, batch_size: Int = 8192) raises -> Self:
        """`select_exprs` with the expressions as separate arguments."""
        return self.select_exprs(variadic_exprs(exprs), batch_size=batch_size)

    def select_exprs(
        self, expressions: List[Expr], *, batch_size: Int = 8192
    ) raises -> Self:
        """Evaluate against the original frame. Scalar-only output has one row.

        Runs as the lazy plan's select does: a plan of one projection over
        the columns the expressions read, executed through the same
        pipelines as `LazyFrame.collect`. Row-wise expressions run on each
        morsel, windows partitioned by keys and reductions over all rows run
        in their sinks' rounds, and the plan's executor evaluates the rest
        over the whole frame. `batch_size` is the plan's batch size.

        If any expression is row-valued, scalar results broadcast to height,
        including zero rows. An empty selection preserves the input height.
        """
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var expanded = expand_all(expressions, self._columns)
        _ = _bind_all(expanded, self._columns)
        if len(expanded) == 0 or len(self._columns) == 0:
            return self._select_exprs(expanded, batch_size)
        return (
            self._reading(expanded)
            .lazy()
            .select_exprs(expanded)
            ._collect(optimize=False, streaming=True, batch_size=batch_size)
        )

    def _reading(self, expressions: List[Expr]) raises -> Self:
        """This frame with only the columns `expressions` read (every column
        when one reads columns it does not name, and the first when they
        read none, which keeps the height): a pipeline cuts every column of
        its source into each morsel, read or not."""
        var reads = Dict[String, Bool]()
        for expression in expressions:
            var r = _references(expression)
            if not r:
                return self.copy()
            for name in r.value():
                reads[name] = True
        var columns = List[Series]()
        for column in self._columns:
            if column.name() in reads:
                columns.append(column.copy())
        if len(columns) == 0:
            columns.append(self._columns[0].copy())
        return Self(columns^, height=self._height)

    def _select_exprs(
        self, expressions: List[Expr], batch_size: Int = 8192
    ) raises -> Self:
        """`select_exprs` on the calling thread's kernels, with no plan: for
        a node the plan's executor runs over its executed input, and for
        callers that run inside a pipeline's task or once per group.

        Rows are evaluated in batches of `batch_size`. The default, as for
        with_columns, amortizes each expression node's fixed per-batch cost:
        with bitmap comparisons (#327) that cost dominated at 1024 rows.
        """
        var bound = _bind_all(expressions, self._columns)
        var has_rows = len(bound) == 0
        for expression in bound:
            has_rows = has_rows or expression.shape() == ROWS
        var height = self._height if has_rows else 1
        var columns = List[Series]()
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        # A top-level mode() yields one row per mode; scalar
        # siblings repeat, and row-valued siblings cannot align with it.
        var modes = List[String]()
        for expression in bound:
            ref nodes = expression.expr._nodes
            var top = nodes[len(nodes) - 1].op
            if top == MODE or top == VALUE_COUNTS:
                if has_rows:
                    raise Error(
                        "mode() and value_counts() cannot be selected with"
                        " row-valued expressions; their length differs"
                    )
                modes.append(expression.expr._name)
        # Window partitions laid out once per key set for all expressions,
        # as in with_columns.
        var layouts = WindowLayouts()
        for expression in bound:
            var result = evaluate(
                expression,
                self._columns,
                self._height,
                batch_size=batch_size,
                layouts=Int(Pointer(to=layouts)),
            )
            columns.append(result^)
        _ = layouts^
        var row_height = -1
        for k in range(len(bound)):
            if bound[k].shape() == ROWS:
                if row_height >= 0 and len(columns[k]) != row_height:
                    raise Error("Selected expressions have different lengths")
                row_height = len(columns[k])
        if row_height >= 0:
            height = row_height
        for k in range(len(bound)):
            if bound[k].shape() != ROWS and has_rows:
                columns[k] = columns[k]._broadcast(height)
        var frame = Self(columns^, height=height)
        if len(modes) > 0:
            # An empty input has no modes: zero rows, not one null row.
            var empty = frame._select_exprs([col(modes[0]).list().len()]).item()
            if empty.int64() == 0:
                return frame._exploded(modes).clear()
            return frame._exploded(modes)
        return frame^

    def with_columns(
        self, expression: Expr, *, batch_size: Int = 8192
    ) raises -> Self:
        return self.with_columns([expression.copy()], batch_size=batch_size)

    def with_columns(self, *exprs: Expr, batch_size: Int = 8192) raises -> Self:
        """`with_columns` with the expressions as separate arguments."""
        return self.with_columns(variadic_exprs(exprs), batch_size=batch_size)

    def with_columns(
        self, expressions: List[Expr], *, batch_size: Int = 8192
    ) raises -> Self:
        """All siblings see the original schema and data; aliases are outputs.

        Runs as the lazy plan's with_columns does: a plan of one projection
        over the columns the expressions read, executed through the same
        pipelines as `LazyFrame.collect` (see `select_exprs`). The columns it
        makes then replace this frame's of the same name or follow them;
        the others are this frame's as they are. `batch_size` is the plan's
        batch size.
        """
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var expanded = expand_all(expressions, self._columns)
        var bound = _bind_all(expanded, self._columns)
        if len(expanded) == 0 or len(self._columns) == 0:
            return self._with_columns(expanded, batch_size)
        var input = self._reading(expanded)
        var made = (
            input.lazy()
            .with_columns(expanded)
            ._collect(optimize=False, streaming=True, batch_size=batch_size)
        )
        var columns = self._columns.copy()
        var done = Dict[String, Bool]()
        # Each made column is looked up in the result and in this frame
        # by name: the positions of both lists' names, found once. A made
        # column replaces this frame's of its name or is appended, and
        # each name is handled once, so this frame's positions hold for
        # `columns` throughout.
        var made_at = ColumnNames()
        var own_at = ColumnNames()
        for expression in bound:
            var name = expression.expr._name
            if name in done:
                continue
            done[name] = True
            var at = made_at.find(made._columns, name)
            if at < 0:
                raise Error("Unknown column: " + name)
            var result = made._columns[at].copy()
            var replacement = own_at.find(self._columns, name)
            if replacement < 0:
                columns.append(result^)
            else:
                columns[replacement] = result^
        return Self(columns^, height=self._height)

    def _with_columns(
        self, expressions: List[Expr], batch_size: Int = 8192
    ) raises -> Self:
        """`with_columns` on the calling thread's kernels, with no plan: for
        a node the plan's executor runs over its executed input, and for
        callers that run inside a pipeline's task or once per group.

        The bounded default batch amortizes fused expression setup on large
        inputs.
        """
        var bound = _bind_all(expressions, self._columns)
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var columns = self._columns.copy()
        # Window partitions laid out once per key set for all expressions.
        var layouts = WindowLayouts()
        # Where this frame's names are, for the column each result
        # replaces. Output names are distinct (`_bind_all`), so a result
        # never replaces one appended before it, and this frame's
        # positions hold for `columns` throughout.
        var own_at = ColumnNames()
        for expression in bound:
            var result = evaluate(
                expression,
                self._columns,
                self._height,
                batch_size=batch_size,
                layouts=Int(Pointer(to=layouts)),
            )
            if expression.shape() != ROWS:
                result = result._broadcast(self._height)
            var replacement = own_at.find(self._columns, result.name())
            if replacement < 0:
                columns.append(result^)
            else:
                columns[replacement] = result^
        _ = layouts^
        return Self(columns^, height=self._height)

    def filter(
        self,
        *predicates: Expr,
        batch_size: Int = 8192,
        keep: List[String] = List[String](),
    ) raises -> Self:
        """The rows every predicate keeps (they are combined with `&`)."""
        return self.filter(
            all_predicates(variadic_exprs(predicates)),
            batch_size=batch_size,
            keep=keep,
        )

    def filter(
        self,
        predicate: Expr,
        *,
        batch_size: Int = 8192,
        keep: List[String] = List[String](),
    ) raises -> Self:
        """The rows `predicate` keeps. Given `keep`, only those columns are
        returned: the predicate still reads any column, but columns only it
        reads are never copied (a lazy filter whose later steps read fewer
        columns than it does).

        Runs as the lazy plan's filter does: a plan of one filter over the
        columns the result keeps and the predicate reads, executed through
        the same pipelines as `LazyFrame.collect`. A row-wise predicate
        narrows each morsel's selection, its table filters checked against
        the buffers' statistics first. A predicate holding windows or
        reductions over every row becomes a column computed below the
        filter, in the rounds of a sink of the plan's schedule, which the
        filter then reads row by row. `batch_size` is the plan's batch
        size.
        """
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        var predicates = expand(predicate, self._columns)
        if len(predicates) != 1:
            raise Error("A filter selector must match exactly one column")
        var bound = bind(predicates[0], self._columns)
        if bound.dtypes[len(bound.dtypes) - 1] != DataType.BOOL:
            raise Error("Filter expression must return Boolean values")
        if len(self._columns) == 0:
            return self._filter(predicate, batch_size, keep)
        var input = self.copy()
        if len(keep) > 0:
            for name in keep:
                _ = self._index(name)
            var wanted = predicates.copy()
            for name in keep:
                wanted.append(col(name))
            input = self._reading(wanted)
        var plan = input.lazy().filter(predicates[0])
        if len(keep) > 0:
            plan = plan.select(keep)
        return plan._collect(
            optimize=False, streaming=True, batch_size=batch_size
        )

    def _filter(
        self,
        predicate: Expr,
        batch_size: Int = 8192,
        keep: List[String] = List[String](),
        scan: Bool = True,
    ) raises -> Self:
        """`filter` on the calling thread's kernels, with no plan: for a
        node the plan's executor runs over its executed input, and for
        callers that run inside a pipeline's task or once per group.
        `scan` checks the parts that are table filters against the buffers'
        statistics first."""
        # A literal true keeps every row as it is (a filter whose parts an
        # ordered column answered leaves one behind).
        if (
            len(predicate._nodes) == 1
            and predicate._nodes[0].op == LIT_BOOL
            and predicate._nodes[0].integer != 0
        ):
            return self._kept(keep)
        var predicates = expand(predicate, self._columns)
        if len(predicates) != 1:
            raise Error("A filter selector must match exactly one column")
        var bound = bind(predicates[0], self._columns)
        if bound.dtypes[len(bound.dtypes) - 1] != DataType.BOOL:
            raise Error("Filter expression must return Boolean values")
        if batch_size <= 0:
            raise Error("batch_size must be positive")
        # A scan with table filters: vectors whose statistics rule every
        # row out are not read, and parts that keep every row of those
        # left are not evaluated.
        if scan and self._height > 0 and _row_local(predicates):
            var parts = conjuncts(predicates[0])
            var scanned = scan_filtered(self, parts)
            if scanned:
                trace_path("filter.table_filters")
                ref narrowed = scanned.value().frame
                ref rest = scanned.value().remaining
                if len(rest) == 0 or narrowed.height() == 0:
                    return narrowed._kept(keep)
                return narrowed._filter(
                    conjunction(rest), batch_size, keep, False
                )
        # Each partition's first k rows by ordinal rank: no rank computed.
        var top = top_k_mask(bound, self._columns, self._height)
        if top:
            trace_path("filter.top_k_per_partition")
            return self._kept(keep).filter(top.value())
        if len(bound.expr._nodes) == 3:
            ref node = bound.expr._nodes[2]
            if (
                (
                    node.op == GT
                    or node.op == LT
                    or node.op == GE
                    or node.op == LE
                    or node.op == EQ
                    or node.op == NE
                )
                and bound.expr._nodes[node.left].op == COL
                and bound.expr._nodes[node.right].op == LIT_FLOAT
                and self._columns[bound.sources[node.left]].dtype()
                == DataType.FLOAT64
            ):
                # Aligned chunks take the per-chunk path below instead.
                if not can_filter_aligned_chunks(self._columns):
                    return self._kept(keep)._filter_rows(
                        float_compare_rows(
                            self._columns[bound.sources[node.left]],
                            node.op,
                            bound.expr._nodes[node.right].floating,
                        )
                    )
        # Columns chunked at the same rows (Parquet row groups, a
        # partitioned group-by's buckets) filter chunk by chunk in parallel,
        # each chunk taking whichever path suits it, with no merge first.
        if (
            bound.shape() == ROWS
            and _row_local(predicates)
            and can_filter_aligned_chunks(self._columns)
        ):
            trace_path("filter.aligned_chunks")
            return self._filter_chunks(predicates[0], batch_size, keep)
        var parts = conjuncts(predicates[0])
        if (
            len(parts) > 1
            and self._height >= SELECTIVE_FILTER_ROWS
            and _row_local(parts)
        ):
            trace_path("filter.selective_and")
            return self._filter_selective(parts, batch_size, keep)
        var mask = self._predicate_mask(bound, batch_size)
        return self._kept(keep).filter(mask)

    def _selection(
        self, predicate: Expr, batch_size: Int, source_rows: Int = 0
    ) raises -> BoolColumn:
        """The rows `predicate` keeps, as a mask over this frame, chosen the
        way `filter` chooses its path (the table-filter scan aside: a
        pipeline's source has applied it already): a top-k per partition,
        selective conjuncts (the cheap parts first, strings only on the rows
        they kept, fused comparisons), or the predicate's own mask. A pipeline's morsel
        narrows its selection with this and copies nothing; it passes its
        source's height as `source_rows`, so the route is the one the
        whole source would take, however finely it is cut."""
        if (
            len(predicate._nodes) == 1
            and predicate._nodes[0].op == LIT_BOOL
            and predicate._nodes[0].integer != 0
        ):
            return _rows_mask(List[Int](), self._height, every=True)
        var predicates = expand(predicate, self._columns)
        if len(predicates) != 1:
            raise Error("A filter selector must match exactly one column")
        var bound = bind(predicates[0], self._columns)
        if bound.dtypes[len(bound.dtypes) - 1] != DataType.BOOL:
            raise Error("Filter expression must return Boolean values")
        var top = top_k_mask(bound, self._columns, self._height)
        if top:
            trace_path("filter.top_k_per_partition")
            return top.take()
        var parts = conjuncts(predicates[0])
        if (
            len(parts) > 1
            and max(self._height, source_rows) >= SELECTIVE_FILTER_ROWS
            and _row_local(parts)
        ):
            trace_path("filter.selective_and")
            return self._selective_mask(parts, batch_size)
        return self._predicate_mask(bound, batch_size)

    def _kept(self, keep: List[String]) raises -> Self:
        """This frame, or only the `keep` columns when given."""
        if len(keep) == 0:
            return self.copy()
        return self.select(keep)

    def _filter_chunks(
        self, predicate: Expr, batch_size: Int, keep: List[String]
    ) raises -> Self:
        """Filter each aligned chunk on its own, in parallel, and keep the
        surviving pieces as the output's chunks. The predicate must be
        row-local: a chunk sees only its own rows."""
        var chunks = self._columns[0].n_chunks()
        var jobs = List[_ChunkFilterJob](capacity=chunks)
        for i in range(chunks):
            var parts = List[Series](capacity=len(self._columns))
            for column in self._columns:
                parts.append(
                    Series(
                        column.name(),
                        column._chunked.value()[].arrays[i].copy(),
                        column.dtype(),
                    )
                )
            jobs.append(
                _ChunkFilterJob(Self(parts^), predicate, batch_size, keep)
            )
        run_jobs(jobs)
        var shape = self._kept(keep)
        var output = List[Series](capacity=len(shape._columns))
        for c in range(len(shape._columns)):
            var pieces = List[Series]()
            for i in range(len(jobs)):
                if jobs[i].result.height() > 0:
                    pieces.append(jobs[i].result._columns[c].copy())
            if len(pieces) == 0:
                output.append(shape._columns[c].slice(0, 0))
            elif len(pieces) == 1:
                output.append(pieces[0].copy())
            else:
                output.append(Series._from_chunks(pieces))
        return Self(output^)

    def _predicate_mask(
        self, bound: BoundExpr, batch_size: Int
    ) raises -> BoolColumn:
        var result = evaluate(
            bound, self._columns, self._height, batch_size=batch_size
        )
        if bound.shape() != ROWS:
            result = result._broadcast(self._height)
        return result.bool()

    def _filter_selective(
        self, parts: List[Expr], batch_size: Int, keep: List[String]
    ) raises -> Self:
        """Filter by the AND of row-local `parts` (`_selective_mask`)."""
        return self._kept(keep).filter(self._selective_mask(parts, batch_size))

    def _selective_mask(
        self, parts: List[Expr], batch_size: Int
    ) raises -> BoolColumn:
        """The mask of the AND of row-local `parts`, each evaluated only on rows
        kept by earlier parts, so a costly part (a string comparison) never runs
        on rows a cheap part already rejected.

        Parts reading only numbers run before parts reading strings, and
        otherwise in written order. Narrowing gathers the columns later parts
        read, a copy that pays only when the later parts then do much less work:
        when a part keeps at most an eighth of its rows, or half when a string
        comparison, far costlier per row than the gather, is still to come. Past
        that the remaining parts run together on the same rows and the masks
        combine, since cheap numeric parts cost less than the gather would. The
        fractions are empirical choices.

        Parts comparing a numeric column with a constant go first, all of
        them in one pass (`fused_comparisons`), as if they were one part.
        When every part still to run is an AND/OR of such comparisons and
        null tests (`selection_tree`), those parts read the source columns
        at the kept rows instead of a gathered copy.
        """
        var fused = fused_comparisons(self._columns, self._height, parts)
        var order = List[Int]()
        for late in [False, True]:
            for k in range(len(parts)):
                if fused.used[k]:
                    continue
                if _reads_strings(parts[k], self) == late:
                    order.append(k)
        var current = self.copy()
        var rows = List[Int]()
        var whole = True
        var k = 0
        var pending = len(fused.mask) > 0
        if pending:
            trace_path("filter.fused_compare")
        while pending or k < len(order):
            var mask: BoolColumn
            if pending:
                mask = fused_mask(fused.mask, self._height)
                pending = False
            else:
                mask = current._predicate_mask(
                    bind(parts[order[k]], current._columns), batch_size
                )
                k += 1
            if whole and k == len(order):
                return mask^
            if k < len(order):
                var strings = _reads_strings(parts[order[len(order) - 1]], self)
                var limit = current._height // (2 if strings else 8)
                if true_count(mask) > limit:
                    var rest = parts[order[k]].copy()
                    for j in range(k + 1, len(order)):
                        rest = rest & parts[order[j]]
                    var other = current._predicate_mask(
                        bind(rest, current._columns), batch_size
                    )
                    var both = both_true(mask, other)
                    if whole:
                        return both^
                    mask = both^
                    k = len(order)
            var kept = true_rows(mask)
            if not whole:
                for i in range(len(kept)):
                    kept[i] = rows[kept[i]]
            if k < len(order):
                # Later parts made of comparisons and null tests narrow the
                # kept rows in place, reading the source columns at those
                # rows: nothing is gathered.
                var trees = List[SelectionTree]()
                for j in range(k, len(order)):
                    var tree = selection_tree(parts[order[j]], self._columns)
                    if not tree:
                        break
                    trees.append(tree.take())
                if len(trees) == len(order) - k:
                    trace_path("filter.selection_tree")
                    for t in range(len(trees)):
                        kept = trees[t].select(kept)
                    return _rows_mask(kept, self._height)
                # Only the columns later parts read are carried forward.
                var names = List[String]()
                for j in range(k, len(order)):
                    for name in _column_names(parts[order[j]]):
                        if name not in names:
                            names.append(name)
                if len(names) == 0:
                    names.append(self._columns[0].name())
                current = self.select(names)._filter_rows(kept.copy())
            rows = kept^
            whole = False
        return _rows_mask(rows, self._height)

    def unpivot(
        self,
        on: Expr,
        index: List[String] = List[String](),
        *,
        variable_name: String = "variable",
        value_name: String = "value",
    ) raises -> Self:
        """Unpivot the columns a selector (or `col`) names; it must match
        at least one column."""
        return self.unpivot(
            _selected_on(on, self._columns),
            index,
            variable_name=variable_name,
            value_name=value_name,
        )

    def unpivot(
        self,
        on: List[String] = List[String](),
        index: List[String] = List[String](),
        *,
        variable_name: String = "variable",
        value_name: String = "value",
    ) raises -> Self:
        """Wide to long: one row per (input row, `on` column).

        `on` defaults to every non-index column; all `on` columns must share
        one dtype. Output rows follow `on` order, then input row order.

        Runs as the lazy plan's unpivot does: a plan of one unpivot over
        the columns it reads, executed through the same pipelines as
        `LazyFrame.collect`, whose sink takes the whole input and copies
        the output columns as rounds of tasks.
        """
        var columns_on = self._unpivot_on(on, index, variable_name, value_name)
        var read = index.copy()
        for name in columns_on:
            if name not in read:
                read.append(name)
        return (
            self.select(read)
            .lazy()
            .unpivot(
                columns_on,
                index,
                variable_name=variable_name,
                value_name=value_name,
            )
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def _unpivot_on(
        self,
        on: List[String],
        index: List[String],
        variable_name: String,
        value_name: String,
    ) raises -> List[String]:
        """The columns `unpivot` turns into rows (`on`, or every non-index
        column when it is empty), its arguments checked."""
        var index_set = Dict[String, Bool]()
        for name in index:
            _ = self._index(name)
            if name in index_set:
                raise Error("Column listed twice in index: " + name)
            index_set[name] = True
        var columns_on = on.copy()
        if len(columns_on) == 0:
            for column in self._columns:
                if column.name() not in index_set:
                    columns_on.append(column.name())
        if len(columns_on) == 0:
            raise Error("unpivot requires at least one value column")
        var dtype = self._columns[self._index(columns_on[0])].dtype()
        for name in columns_on:
            if name in index_set:
                raise Error("Column is both index and on: " + name)
            var actual = self._columns[self._index(name)].dtype()
            if actual != dtype:
                raise Error(
                    "unpivot columns must share one dtype; "
                    + name
                    + " is "
                    + actual.name()
                    + ", expected "
                    + dtype.name()
                )
        if (
            variable_name == value_name
            or variable_name in index_set
            or value_name in index_set
        ):
            raise Error(
                "unpivot output names must be distinct from each other and the"
                " index"
            )
        return columns_on^

    def pivot(
        self,
        on: List[String],
        *,
        index: List[String],
        values: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        """Long to wide: one row per distinct index key (first-appearance
        order), one column per distinct `on` value (first-appearance order
        unless sort_columns) and `values` column.

        Without aggregate_function, each (index, on) cell must hold at most
        one row. Otherwise it is one of first, last, sum, mean, min, max,
        count, len, or median. Missing cells are null. New column names are
        the `on` values' text, with null rendered as "null"; several `on`
        columns name a column `{a,b}`, strings quoted (`{"x",1}`). With
        several `values`, each column is prefixed with its value name and
        `separator` (`v_x`). `index` defaults to every column not in `on`
        or `values`, and `values` to every column not in `on` or `index`;
        at least one must be given.

        `maintain_order=False` would let the rows come in any order. The
        aggregate table below already gives its groups in first-appearance
        order, so that order is kept either way and the flag changes
        nothing.

        `margins=True` adds totals, as pandas `pivot_table` does: a column
        named `margins_name` after each values column's block, reducing
        every row of an index key, and a last row whose first index column
        reads `margins_name` (cast to String) and whose other index columns
        are null, reducing every row of an `on` value, and in the total
        column every row. Totals reduce the source rows with the same
        aggregate function (a mean of means would be wrong), so they need
        one, and an index.

        Runs as the lazy plan's pivot does: a plan over the columns it
        reads whose cells (index key and `on` value) are groups of the
        parallel aggregate table, in order of first appearance, every
        `values` column reduced in the same pass, and whose sink spreads
        them into one column per `values` column and `on` value.
        """
        return self._pivot_resolved(
            on,
            Optional(index.copy()),
            Optional(values.copy()),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: List[String],
        *,
        index: List[String],
        values: String,
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            on,
            Optional(index.copy()),
            Optional(List[String](length=1, fill=values)),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: List[String],
        *,
        index: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            on,
            Optional(index.copy()),
            None,
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: List[String],
        *,
        values: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            on,
            None,
            Optional(values.copy()),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: List[String],
        *,
        values: String,
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            on,
            None,
            Optional(List[String](length=1, fill=values)),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: String,
        *,
        index: List[String],
        values: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            [on],
            Optional(index.copy()),
            Optional(values.copy()),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: String,
        *,
        index: List[String],
        values: String,
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            [on],
            Optional(index.copy()),
            Optional(List[String](length=1, fill=values)),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: String,
        *,
        index: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            [on],
            Optional(index.copy()),
            None,
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: String,
        *,
        values: List[String],
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            [on],
            None,
            Optional(values.copy()),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def pivot(
        self,
        on: String,
        *,
        values: String,
        aggregate_function: String = "",
        maintain_order: Bool = True,
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        return self._pivot_resolved(
            [on],
            None,
            Optional(List[String](length=1, fill=values)),
            aggregate_function=aggregate_function,
            sort_columns=sort_columns,
            separator=separator,
            margins=margins,
            margins_name=margins_name,
        )

    def _pivot_resolved(
        self,
        on: List[String],
        index: Optional[List[String]],
        values: Optional[List[String]],
        aggregate_function: String = "",
        sort_columns: Bool = False,
        separator: String = "_",
        margins: Bool = False,
        margins_name: String = "All",
    ) raises -> Self:
        """`pivot` with `index` or `values` None where the call left it
        out."""
        var names = _pivot_names(self.columns(), on, index, values)
        var keys = names[0].copy()
        var value_names = names[1].copy()
        var frame = self.copy()
        var key = on[0]
        var labels = Optional[List[String]](None)
        if len(on) > 1:
            # One text key holding every `on` value; its labels in
            # first-appearance order (or sorted by the `on` values).
            for name in on:
                _ = self._index(name)
            key = _unused_name("__pivot_on", self.columns())
            frame = self.with_columns(
                _pivot_on_label(on, self.select(on).dtypes()).alias(key)
            )
            var found = frame.select(on + [key]).unique(
                on, keep="first", maintain_order=True
            )
            if sort_columns:
                found = found.sort(on, maintain_order=True)
            var listed = List[String](capacity=found.height())
            for row in range(found.height()):
                listed.append(found.item(row, key).string())
            labels = listed^
        if margins:
            var rolled = frame._pivot_rolled_margins(
                key,
                keys,
                value_names,
                aggregate_function,
                sort_columns,
                labels,
                separator,
                margins_name,
            )
            if rolled:
                return rolled.take()
        var wide = frame._pivot_one(
            key,
            keys,
            value_names,
            aggregate_function,
            sort_columns,
            labels,
            separator,
        )
        if not margins:
            return wide^
        return frame._pivot_margins(
            wide,
            key,
            keys,
            value_names,
            aggregate_function,
            separator,
            margins_name,
        )

    def _pivot_rolled_margins(
        self,
        on: String,
        index: List[String],
        values: List[String],
        aggregate_function: String,
        sort_columns: Bool,
        labels: Optional[List[String]],
        separator: String,
        margins_name: String,
    ) raises -> Optional[Self]:
        """`pivot` with its totals from one grouping of this frame's rows,
        or None where the totals need the rows themselves.

        The rows are grouped once, by index key and `on` value: the cells.
        A cell's sum, minimum, maximum, first value or row count is all a
        total needs of the cell's rows (the sum of a key's rows is the sum
        of its cells' sums). So the pivot spreads the cells out, and each total reduces the cells of its index key, of its
        `on` value, or all of them: as many values as there are cells,
        however many rows each cell had. The cells come in order of first
        appearance, so the first value of a key's first cell is its first
        row's.

        A median or a last value cannot be made from the cells' own:
        `_pivot_margins` reduces the rows for those. Nested keys are also
        left to it, and so is a mean: its total needs a sum and a count of
        every cell, not the cell's mean, and grouping those two measured
        slower than reducing the rows again for each total."""
        if aggregate_function not in [
            "sum",
            "min",
            "max",
            "len",
            "count",
            "first",
        ]:
            return None
        if len(index) == 0 or on in values:
            return None
        var aggs = self._pivot_checks(on, index, values, aggregate_function)
        var keys = index.copy()
        keys.append(on)
        for name in keys:
            if self._columns[self._index(name)].dtype().is_nested():
                return None
        # Each total's type is the reduction's over the rows.
        var dtypes = List[DataType](capacity=len(values))
        for v in range(len(values)):
            var bound = bind(aggs[v], self._columns)
            dtypes.append(bound.dtypes[len(bound.dtypes) - 1])
        var read = keys.copy()
        read.extend(values.copy())
        var reductions = List[Expr](capacity=len(values))
        var rollups = List[Expr](capacity=len(values))
        for v in range(len(values)):
            var value = values[v]
            reductions.append(aggs[v].alias(value))
            if aggregate_function in ["sum", "len", "count"]:
                rollups.append(col(value).sum())
            else:
                rollups.append(_pivot_aggregate(value, aggregate_function))
        var cells = (
            self.select(read)
            .lazy()
            .group_by(keys, maintain_order=True)
            .agg(reductions)
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )
        # The cells are reduced already: the pivot only spreads them out.
        var named = List[String]()
        if labels:
            named = labels.value().copy()
        var node = _pivot_node(
            index=index,
            on=on,
            values=values,
            output_columns=named,
            aggregate_function=aggregate_function,
            found=not labels,
            sort_columns=sort_columns,
            separator=separator,
        )
        if labels:
            var seen = Dict[String, Bool]()
            for name in index:
                seen[name] = True
            for name in node.pivot_names(named):
                if name in seen:
                    raise Error("pivot column name collides: " + name)
                seen[name] = True
        node.set_pivot_cells("")
        var wide = reshape(cells.copy(), node)
        var by_key = _rolled_totals(
            cells.group_by(index, maintain_order=True).agg(rollups),
            values,
            dtypes,
        )
        var by_on = _rolled_totals(
            cells.group_by([on], maintain_order=True).agg(rollups),
            values,
            dtypes,
        )
        var grand = _rolled_totals(cells.select_exprs(rollups), values, dtypes)
        # The total row's cells, by the name of the column each is under.
        var on_values = by_on.column(on)
        var last = Dict[String, Series]()
        for v in range(len(values)):
            var totals = by_on.column(values[v])
            for k in range(by_on.height()):
                var label = String(on_values.get(k))
                var name = label
                if len(values) > 1:
                    name = values[v] + separator + label
                last[name] = totals.slice(k, 1).rename(name)
        return Optional[Self](
            _pivot_with_totals(
                wide,
                index,
                values,
                separator,
                margins_name,
                by_key,
                grand,
                last,
            )
        )

    def _pivot_margins(
        self,
        wide: Self,
        on: String,
        index: List[String],
        values: List[String],
        aggregate_function: String,
        separator: String,
        margins_name: String,
    ) raises -> Self:
        """`wide`, this frame's pivot, with its totals (`pivot(margins=)`):
        each values column's total column reduces every row of an index
        key, and the total row every row of an `on` value, from this
        frame's rows. Both groupings keep first appearance, the order of
        `wide`'s rows and columns, so the parts line up by position."""
        if aggregate_function.byte_length() == 0:
            raise Error("pivot margins need an aggregate_function")
        if len(index) == 0:
            raise Error("pivot margins need at least one index column")
        var totals = List[Expr](capacity=len(values))
        for value in values:
            totals.append(_pivot_aggregate(value, aggregate_function))
        # The total column of each values column, in `wide`'s row order.
        var by_key = self.group_by(index, maintain_order=True).agg(totals)
        var grand = self.select_exprs(totals)
        # The total row's cells: every row of each `on` value.
        var by_on = self.pivot(
            on,
            index=List[String](),
            values=values,
            aggregate_function=aggregate_function,
            separator=separator,
        )
        var last = Dict[String, Series]()
        if by_on.height() == 1:
            for column in by_on._columns:
                last[column.name()] = column.copy()
        return _pivot_with_totals(
            wide, index, values, separator, margins_name, by_key, grand, last
        )

    def _pivot_one(
        self,
        on: String,
        index: List[String],
        values: List[String],
        aggregate_function: String,
        sort_columns: Bool,
        labels: Optional[List[String]],
        separator: String,
    ) raises -> Self:
        """`pivot` of one `on` column and every `values` column in one
        pass: with `labels`, the new columns are those names in that order
        (the plan's named pivot), else every `on` value found."""
        _ = self._pivot_checks(on, index, values, aggregate_function)
        var read = index.copy()
        read.append(on)
        for value in values:
            if value != on:
                read.append(value)
        var plan = self.select(read).lazy()
        if labels:
            plan = plan.pivot(
                [on],
                labels.value(),
                index=index,
                values=values,
                aggregate_function=aggregate_function,
                separator=separator,
            )
        else:
            plan = plan._pivot_found(
                on,
                index=index,
                values=values,
                aggregate_function=aggregate_function,
                sort_columns=sort_columns,
                separator=separator,
            )
        return plan._collect(optimize=False, streaming=True, batch_size=65536)

    def _pivot_checks(
        self,
        on: String,
        index: List[String],
        values: List[String],
        aggregate_function: String,
    ) raises -> List[Expr]:
        """The reduction `pivot` applies to each cell, one per values
        column, its arguments checked."""
        var seen = Dict[String, Bool]()
        for name in index:
            _ = self._index(name)
            if name in seen:
                raise Error("Column listed twice in index: " + name)
            seen[name] = True
        if on in seen:
            raise Error("pivot on/values columns cannot also be index columns")
        _ = self._index(on)
        var listed = Dict[String, Bool]()
        var aggs = List[Expr](capacity=len(values))
        for value in values:
            if value in seen:
                raise Error(
                    "pivot on/values columns cannot also be index columns"
                )
            if value in listed:
                raise Error("Column listed twice in values: " + value)
            listed[value] = True
            _ = self._index(value)
            # Extrema of an enum follow its declared categories.
            var agg = order_enums(
                _pivot_aggregate(value, aggregate_function), self._columns
            )
            _ = bind(agg, self._columns)
            aggs.append(agg^)
        return aggs^

    def _pivot_rows(
        self,
        on: String,
        index: List[String],
        values: List[String],
        aggregate_function: String,
        sort_columns: Bool,
        separator: String = "_",
    ) raises -> Self:
        """`pivot` on the calling thread, with no plan: for a node the
        plan's executor runs over its executed input. The cells are found
        once and every values column is reduced over them."""
        var aggs = self._pivot_checks(on, index, values, aggregate_function)
        var on_column = self._columns[self._index(on)].copy()
        # Row keys, column keys, and (row, column) cells.
        var row_ids = List[Int](length=self._height, fill=0)
        var row_reps = List[Int]()
        if len(index) > 0:
            var keys = List[Series]()
            for name in index:
                keys.append(self._columns[self._index(name)].copy())
            var encoded = encode_rows(keys, nulls_equal=True)
            row_ids = encoded.ids.copy()
            row_reps = encoded.representatives.copy()
        elif self._height > 0:
            row_reps.append(0)
        var column_keys = encode_rows([on_column.copy()], nulls_equal=True)
        var cell_keys = List[Series]()
        cell_keys.append(Series("row", Column[Int64](_as_int64(row_ids))))
        cell_keys.append(
            Series("column", Column[Int64](_as_int64(column_keys.ids)))
        )
        var cells = encode_rows(cell_keys, nulls_equal=True)
        if aggregate_function.byte_length() == 0:
            var counts = List[Int](length=cells.count(), fill=0)
            for id in cells.ids:
                counts[id] += 1
            for c in counts:
                if c > 1:
                    raise Error(
                        "pivot found several rows for one cell; pass an"
                        " aggregate_function"
                    )
        var aggregated = List[Series](capacity=len(aggs))
        for agg in aggs:
            aggregated.append(
                evaluate(
                    bind(agg, self._columns),
                    self._columns,
                    self._height,
                    batch_size=1024,
                    grouped=True,
                    groups=cells.ids,
                    group_count=cells.count(),
                )
            )
        var n_rows = len(row_reps)
        var n_cols = column_keys.count()
        var matrix = List[Int](length=n_rows * n_cols, fill=-1)
        for c in range(cells.count()):
            var rep = cells.representatives[c]
            matrix[row_ids[rep] * n_cols + column_keys.ids[rep]] = c
        var order = List[Int]()
        for k in range(n_cols):
            order.append(k)
        if sort_columns:
            # Sorted as `sort` orders values: nulls first.
            order = on_column.take(column_keys.representatives).arg_sort(
                nulls_last=False
            )
        var output = List[Series]()
        var names = Dict[String, Bool]()
        for name in index:
            output.append(self._columns[self._index(name)].take(row_reps))
            names[name] = True
        # Each `on` label, checked against the labels before it and, when
        # the labels are the output names, the index.
        var labels = List[String](capacity=n_cols)
        var label_names = Dict[String, Bool]()
        if len(values) == 1:
            label_names = names.copy()
        for k in order:
            var label = String(on_column.get(column_keys.representatives[k]))
            if label in label_names:
                raise Error("pivot column name collides: " + label)
            label_names[label] = True
            labels.append(label)
        var picks = List[List[Int]](capacity=n_cols)
        for k in order:
            var cell_of = List[Int](capacity=n_rows)
            for r in range(n_rows):
                cell_of.append(matrix[r * n_cols + k])
            picks.append(cell_of^)
        for v in range(len(values)):
            for k in range(len(labels)):
                var name = labels[k]
                if len(values) > 1:
                    name = values[v] + separator + labels[k]
                    if name in names:
                        raise Error("pivot column name collides: " + name)
                    names[name] = True
                output.append(aggregated[v].take_or_null(picks[k]).rename(name))
        return Self(output^, height=n_rows)

    def crosstab(
        self,
        index: String,
        columns: String,
        *,
        values: String = "",
        aggfunc: String = "",
        margins: Bool = False,
        margins_name: String = "All",
        dropna: Bool = True,
        normalize: String = "",
    ) raises -> Self:
        """A table of how often each pair of `index` and `columns` values
        occurs, as pandas `crosstab`: one row per `index` value and one
        column per `columns` value (named by its text), both sorted,
        nulls last. The first column is `index`; a pair no row has counts
        0.

        With `values` and `aggfunc` (both or neither: first, last, sum,
        mean, min, max, count, len or median), each cell reduces the
        pair's `values` instead, and a pair no row has is null.
        `dropna=True` leaves out rows whose `index` or `columns` value is
        null and, with `values`, rows and columns whose cells are all
        null. `margins` adds totals as `pivot(margins=True)` does.
        `normalize` divides the cells by their total: "all" by the sum of
        every cell, "index" by their row's sum, "columns" by their
        column's sum ("" leaves them). With margins it also divides the
        total column by its sum ("all", "columns") and the total row by its
        sum ("all", "index"), and drops the totals the division makes all
        ones: the total column for "index", the total row for "columns".
        Cells that divide 0 by 0 read 0.
        """
        if (values.byte_length() == 0) != (aggfunc.byte_length() == 0):
            raise Error("crosstab needs values and aggfunc together")
        if normalize not in ["", "all", "index", "columns"]:
            raise Error(
                'crosstab normalize must be "", "all", "index" or "columns"'
            )
        if index == columns:
            raise Error("crosstab index and columns must be different columns")
        var read: List[String] = [index, columns]
        if values.byte_length() > 0 and values not in read:
            read.append(values)
        var frame = self.select(read)
        if dropna:
            frame = frame.drop_nulls([index, columns])
        var value = values
        var function = aggfunc
        if values.byte_length() == 0:
            # Counting rows: any column will do, as `len` counts nulls too.
            value = _unused_name("__crosstab_rows", read)
            frame = frame.with_columns(lit(0).alias(value))
            function = "len"
        # Sorted by `index`, the rows' first appearance is sorted order.
        frame = frame.sort([index], nulls_last=True, maintain_order=True)
        var wide = frame.pivot(
            columns,
            index=[index],
            values=value,
            aggregate_function=function,
            sort_columns=True,
            margins=margins,
            margins_name=margins_name,
        )
        var labels = List[String](wide.columns()[1:])
        if margins:
            _ = labels.pop()
        if frame.column(columns).null_count() > 0:
            # Sorted with nulls first; a crosstab puts them last.
            var moved = List[String](labels[1:])
            moved.append(labels[0])
            labels = moved^
            var order: List[String] = [index]
            order.extend(labels.copy())
            if margins:
                order.append(margins_name)
            wide = wide.select(order)
        if values.byte_length() > 0 and dropna and len(labels) > 0:
            # As pandas: a row or column whose cells are all missing (no
            # pair, or a reduction that is null) is left out. Its rows
            # add nothing to the totals of a reduction that skips nulls,
            # the only kind that gives such a cell.
            var core_rows = wide.height() - 1 if margins else wide.height()
            var at = _unused_name("__crosstab_row", wide.columns())
            var present = List[Expr](capacity=len(labels))
            for name in labels:
                present.append(col(name).is_not_null())
            wide = (
                wide.with_row_index(at)
                .filter(any_horizontal(present) | (col(at) >= lit(core_rows)))
                .drop([at])
            )
            core_rows = wide.height() - 1 if margins else wide.height()
            var kept = List[String]()
            var filled = List[String]()
            # The labels as a set: each column's name is tested once.
            var is_label = Dict[String, Bool]()
            for name in labels:
                is_label[name] = True
            for name in wide.columns():
                if name in is_label:
                    var cells = wide.column(name).slice(0, core_rows)
                    if cells.null_count() == core_rows:
                        continue
                    filled.append(name)
                kept.append(name)
            if len(filled) == 0:
                # No cell has a value: nothing is left to total, so the
                # totals go too.
                return wide.select([index]).head(0)
            labels = filled^
            wide = wide.select(kept)
        if values.byte_length() == 0:
            var counts = List[Expr]()
            for name in List[String](wide.columns()[1:]):
                counts.append(
                    col(name).fill_null(lit(0)).cast(DataType.INT64).alias(name)
                )
            wide = wide.with_columns(counts)
        if normalize.byte_length() == 0 or len(labels) == 0:
            return wide^
        return wide._crosstab_normalized(
            labels, normalize, margins, margins_name
        )

    def _crosstab_normalized(
        self,
        labels: List[String],
        normalize: String,
        margins: Bool,
        margins_name: String,
    ) raises -> Self:
        """`crosstab`'s cells (`labels`, and its totals with `margins`)
        divided as its `normalize` says. The sums every cell divides by
        are computed once, as a scalar or a column, rather than inside
        each cell's expression."""
        var core_rows = self._height - 1 if margins else self._height
        var keep: List[String] = [self.columns()[0]]
        keep.extend(labels.copy())
        var cells = List[Expr](capacity=len(labels))
        for name in labels:
            cells.append(col(name).cast(DataType.FLOAT64))
        # Each row's sum, as a column of its own.
        var row_sum = _unused_name("__crosstab_row_sum", self.columns())
        var core = self.slice(0, core_rows).with_columns(
            [sum_horizontal(cells, ignore_nulls=True).alias(row_sum)]
        )
        var every = Float64(0)
        if normalize == "all":
            # Every cell's sum is the sum of the rows' sums: one column to
            # reduce, however many cells a row has.
            var total = core.select_exprs([col(row_sum).sum()]).item()
            every = 0.0 if total.is_null() else total.float64()
        var divided = List[Expr](capacity=len(labels) + 1)
        for k in range(len(labels)):
            var cell = cells[k].copy()
            if normalize == "all":
                cell = cell / lit(every)
            elif normalize == "columns":
                cell = cell / cell.copy().sum()
            else:
                cell = cell / col(row_sum)
            divided.append(_zero_if_missing(cell).alias(labels[k]))
        if margins and normalize != "index":
            var total = col(margins_name).cast(DataType.FLOAT64)
            divided.append(
                _zero_if_missing(total / total.copy().sum()).alias(margins_name)
            )
            keep.append(margins_name)
        core = core.with_columns(divided).select(keep)
        if not margins or normalize == "columns":
            return core^
        # The total row: each column's total over the sum of them, and in
        # the total column 1.
        var last = self.slice(core_rows, 1).with_columns(
            [sum_horizontal(cells, ignore_nulls=True).alias(row_sum)]
        )
        var shares = List[Expr](capacity=len(labels) + 1)
        for k in range(len(labels)):
            shares.append(
                _zero_if_missing(cells[k].copy() / col(row_sum)).alias(
                    labels[k]
                )
            )
        if normalize == "all":
            shares.append(lit(1.0).alias(margins_name))
        last = last.with_columns(shares).select(keep)
        return concat([core^, last^])

    def unstack(
        self,
        *,
        step: Int,
        how: String = "vertical",
        columns: List[String] = List[String](),
        fill_values: List[Expr] = List[Expr](),
    ) raises -> Self:
        """Long to wide by position, with no key lookup: each column is cut
        into pieces of `step` rows (`how="vertical"`: piece `k` is rows
        `k*step` on) or dealt into `step` columns (`"horizontal"`: column
        `k` is rows `k`, `k+step`, ...), named `{name}_{k}` with `k`
        zero-padded to the digits of the column count. `columns` limits
        it to those columns (all when empty). The last piece is filled to
        full length with nulls, or with `fill_values`, one per column, cast
        to the column's type. A frame with no rows gives no columns.
        """
        var frame = self.select(columns) if len(columns) > 0 else self.copy()
        return frame._unstacked(step, how, fill_values)

    def unstack(
        self,
        *,
        step: Int,
        how: String = "vertical",
        columns: List[String] = List[String](),
        fill_values: Expr,
    ) raises -> Self:
        """`unstack` filling every column with one value."""
        var frame = self.select(columns) if len(columns) > 0 else self.copy()
        return frame._unstacked(
            step, how, List[Expr](length=frame.width(), fill=fill_values)
        )

    def _unstacked(
        self, step: Int, how: String, fill_values: List[Expr]
    ) raises -> Self:
        """`unstack` of every column of this frame."""
        if step <= 0:
            raise Error("unstack step must be positive")
        if how != "vertical" and how != "horizontal":
            raise Error('unstack how must be "vertical" or "horizontal"')
        var n_rows = step
        var n_cols = (self._height + step - 1) // step
        if how == "horizontal":
            n_cols = step
            n_rows = (self._height + step - 1) // step
        if self._height == 0:
            return Self(List[Series]())
        var fill = n_rows * n_cols - self._height
        if fill > 0 and len(fill_values) > 0:
            if len(fill_values) != self.width():
                raise Error("unstack needs one fill value per column")
        var digits = String(n_cols).byte_length()
        var output = List[Series](capacity=self.width() * n_cols)
        for c in range(self.width()):
            var column = self._columns[c].copy()
            if fill > 0:
                var tail = Series.full_null(column.name(), column.dtype(), fill)
                if len(fill_values) > 0:
                    tail = tail.fill_null(fill_values[c].copy()).cast(
                        column.dtype()
                    )
                column = column.append(tail)
            for k in range(n_cols):
                var piece: Series
                if how == "vertical":
                    piece = column.slice(k * n_rows, n_rows)
                else:
                    var rows = List[Int](capacity=n_rows)
                    for r in range(n_rows):
                        rows.append(r * n_cols + k)
                    piece = column.take(rows)
                var number = String(k)
                while number.byte_length() < digits:
                    number = "0" + number.copy()
                output.append(piece.rename(column.name() + "_" + number))
        return Self(output^, height=n_rows)

    def to_dummies(
        self,
        *,
        separator: String = "_",
        drop_first: Bool = False,
        drop_nulls: Bool = False,
    ) raises -> Self:
        """`to_dummies` of every column."""
        return self.to_dummies(
            self.columns(),
            separator=separator,
            drop_first=drop_first,
            drop_nulls=drop_nulls,
        )

    def to_dummies(
        self,
        column: String,
        *,
        separator: String = "_",
        drop_first: Bool = False,
        drop_nulls: Bool = False,
    ) raises -> Self:
        return self.to_dummies(
            [column],
            separator=separator,
            drop_first=drop_first,
            drop_nulls=drop_nulls,
        )

    def to_dummies(
        self,
        columns: List[String],
        *,
        separator: String = "_",
        drop_first: Bool = False,
        drop_nulls: Bool = False,
    ) raises -> Self:
        """One-hot encode `columns`: each is replaced, in its position, by
        one UInt8 column per distinct value, holding 1 where the row has
        that value and 0 elsewhere. The new columns are named
        `{column}{separator}{value}` and come in byte order of those names
        (so 10 sorts before 2); a null value gets a `{column}{separator}null`
        column. Other columns are kept as they are; an empty `columns`
        list changes nothing.

        `drop_first` leaves out the column of each encoded column's first
        non-null value in row order, which removes the redundant column of
        a full encoding (useful for linear models); `drop_nulls` leaves out
        the null column. A new name equal to another column's raises.

        Equality is as for grouping: every NaN is one value and -0.0 equals
        0.0 (named after the first occurring of them). The schema depends
        on the values, so there is no lazy form; the output of a lazy query
        can be collected and encoded."""
        var encoded = Dict[String, Bool]()
        for name in columns:
            _ = self._index(name)
            encoded[name] = True
        var out = List[Series]()
        for column in self._columns:
            if column.name() not in encoded:
                out.append(column.copy())
                continue
            for dummy in indicator_columns(
                column, separator, drop_first, drop_nulls
            ):
                out.append(dummy.copy())
        return Self(out^, height=self._height)

    def transpose(
        self, *, include_header: Bool = False, header_name: String = "column"
    ) raises -> Self:
        """Rows become columns: input row r is output column `column_{r}`,
        whose cell c is input column c's cell r.

        Every column must hold one type. Numeric columns of different
        types are converted to the common type that holds all of their
        values first, as concat does (Int32 and Float64 give Float64, two
        decimals the decimal that holds both); any other mix (strings
        with numbers, booleans with numbers, UInt64 with a signed integer)
        raises, so cast the columns to one type first.

        With `include_header`, a first String column named `header_name`
        holds the input column names. The output's schema depends on the
        input's height, so there is no lazy form."""
        var names = List[String](capacity=self._height)
        for r in range(self._height):
            names.append("column_" + String(r))
        return self._transposed(self, names, include_header, header_name)

    def transpose(
        self,
        column_names: List[String],
        *,
        include_header: Bool = False,
        header_name: String = "column",
    ) raises -> Self:
        """`transpose` with the output columns named by `column_names`, one
        name per input row."""
        if len(column_names) != self._height:
            raise Error(
                "transpose: column_names has "
                + String(len(column_names))
                + " names for "
                + String(self._height)
                + " rows"
            )
        return self._transposed(self, column_names, include_header, header_name)

    def transpose(
        self,
        column_names: String,
        *,
        include_header: Bool = False,
        header_name: String = "column",
    ) raises -> Self:
        """`transpose` with the output columns named by the values of the
        String column `column_names`, which must hold no nulls and is not
        transposed itself."""
        var source = self._columns[self._index(column_names)].copy()
        if source.dtype() != DataType.STRING:
            raise Error(
                "transpose: column_names column must be String; "
                + column_names
                + " is "
                + source.dtype().name()
            )
        if source.null_count() > 0:
            raise Error("transpose: column_names column holds nulls")
        var names = List[String](capacity=self._height)
        for r in range(self._height):
            names.append(source.get(r).string())
        return self._transposed(
            self.drop([column_names]), names, include_header, header_name
        )

    @staticmethod
    def _transposed(
        frame: Self,
        names: List[String],
        include_header: Bool,
        header_name: String,
    ) raises -> Self:
        var output = List[Series]()
        if include_header:
            output.reserve(len(names) + 1)
            for name in names:
                if name == header_name:
                    raise Error(
                        "transpose: header_name is also an output column name: "
                        + name
                    )
            output.append(Series(header_name, StringColumn(frame.columns())))
        if frame.width() == 0:
            return Self(output^, height=0)
        var dtype = frame._columns[0].dtype()
        for column in frame._columns:
            var other = column.dtype()
            if other == dtype or other == DataType.NULL:
                continue
            if dtype == DataType.NULL:
                dtype = other
                continue
            var promoted = common_type(dtype, other)
            if not promoted:
                raise Error(
                    "transpose needs columns of one type; found "
                    + dtype.name()
                    + " and "
                    + other.name()
                    + " (cast the columns to one type first)"
                )
            dtype = promoted.value()
        # One type, contiguous; the stacked column (input columns one
        # after another) is only built for types read through a gather.
        var inputs = List[Series](capacity=frame.width())
        for column in frame._columns:
            var typed = column.cast(dtype) if column.dtype() != dtype else (
                column.copy()
            )
            inputs.append(typed.rechunk())
        var stacked = Series("", Column[Int64](List[Int64]()))
        if not _fixed_width(inputs[0]):
            var parts = List[Self](capacity=len(inputs))
            for column in inputs:
                parts.append(Self([column.rename("value")]))
            stacked = concat(parts, how="vertical")._columns[0].rechunk()
        var transposed = transpose_columns(inputs, stacked, names)
        if not include_header:
            return Self(transposed^, height=frame.width())
        output.extend(transposed^)
        return Self(output^, height=frame.width())

    def cast(
        self, columns: Expr, dtype: DataType, *, strict: Bool = True
    ) raises -> Self:
        """Cast the columns a selector (or `col`) names to `dtype`, in
        place of the originals."""
        var dtypes = Dict[String, DataType]()
        for name in selected_names(columns, self._columns):
            dtypes[name] = dtype
        return self.cast(dtypes, strict=strict)

    def cast(
        self, dtypes: Dict[String, DataType], *, strict: Bool = True
    ) raises -> Self:
        """Cast named columns in place of the originals; order is kept."""
        var casts = List[Expr]()
        for item in dtypes.items():
            _ = self._index(item.key)
            casts.append(col(item.key).cast(item.value, strict))
        return self._with_columns(casts)

    def cast(
        self, columns: Expr, dtype: String, *, strict: Bool = True
    ) raises -> Self:
        """Cast the columns a selector (or `col`) names to `dtype`, in
        place of the originals."""
        var dtypes = Dict[String, String]()
        for name in selected_names(columns, self._columns):
            dtypes[name] = dtype
        return self.cast(dtypes, strict=strict)

    def cast(
        self, dtypes: Dict[String, String], *, strict: Bool = True
    ) raises -> Self:
        """Cast named columns in place of the originals; order is kept."""
        var casts = List[Expr]()
        for item in dtypes.items():
            _ = self._index(item.key)
            casts.append(col(item.key).cast(item.value, strict))
        return self._with_columns(casts)

    def _subset_keys(self, subset: List[String]) raises -> List[Series]:
        var names = subset.copy() if len(subset) > 0 else self.columns()
        if len(names) == 0:
            raise Error("Row uniqueness requires at least one column")
        var seen = Dict[String, Bool]()
        var keys = List[Series](capacity=len(names))
        for name in names:
            if name in seen:
                raise Error("Column listed twice in subset: " + name)
            seen[name] = True
            keys.append(self._columns[self._index(name)].copy())
        # A list or struct key stays whole: `encode_rows` and the aggregate
        # table compare it by value.
        return keys^

    def _subset_row_keys(self, subset: List[String]) raises -> RowKeys:
        """Ids for subset's distinct rows, with each id's representative its
        first row. The numbering is first-occurrence on one worker; across
        workers a high-cardinality key encodes one hash bucket at a time,
        so ids are in no particular order."""
        var keys = self._subset_keys(subset)
        var workers = worker_count(self._height)
        if workers > 1:
            # The bucket scatter is stable, so a bucket's first row for a key
            # is the key's first row in the frame.
            return encode_partitioned(keys, workers, nulls_equal=True)
        return encode_rows(keys, nulls_equal=True)

    def _key_counts(
        self, subset: List[String]
    ) raises -> Tuple[List[Int], List[Int]]:
        var keys = self._subset_row_keys(subset)
        var counts = List[Int](length=keys.count(), fill=0)
        for id in keys.ids:
            counts[id] += 1
        return (keys.ids.copy(), counts^)

    def unique(
        self,
        subset: List[String] = List[String](),
        *,
        keep: String = "any",
        maintain_order: Bool = False,
        order_by: List[String] = List[String](),
    ) raises -> Self:
        """Drop duplicate rows compared on subset (default: every column).

        keep: any or first (first occurrence), last, or none (drop every
        duplicated row). Nulls equal nulls; NaN equals NaN; -0.0 equals 0.0.
        Output order is unspecified unless maintain_order=True, which keeps
        surviving rows in input order. With `order_by`, first and last
        are the first and last rows in that order (ascending, nulls first,
        ties in input order).

        Runs as the lazy plan's unique does: a grouping on the subset
        through the parallel aggregate table.
        """
        return (
            self.lazy()
            .unique(
                subset,
                keep=keep,
                maintain_order=maintain_order,
                order_by=order_by,
            )
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def unique(
        self,
        subset: List[String] = List[String](),
        *,
        keep: String = "any",
        maintain_order: Bool = False,
        order_by: String,
    ) raises -> Self:
        return self.unique(
            subset,
            keep=keep,
            maintain_order=maintain_order,
            order_by=[order_by],
        )

    def _first_rows(self) raises -> Self:
        """The first row of each set of equal rows (every column compared),
        in input order: a column's distinct values,
        found directly where one column's values are wanted (a
        value-level unique, which may run once per group)."""
        # Each key's first row is its id's representative. One worker
        # numbers ids by first occurrence, so those rows are already in
        # input order; bucketed ids are not, and the rows are put back in
        # input order by marking them.
        var encoded = self._subset_row_keys(List[String]())
        ref firsts = encoded.representatives
        var ordered = True
        for g in range(1, len(firsts)):
            if firsts[g] < firsts[g - 1]:
                ordered = False
                break
        if ordered:
            return self.take(firsts)
        var chosen = List[Bool](length=self._height, fill=False)
        for row in firsts:
            chosen[row] = True
        var rows = List[Int](capacity=len(firsts))
        for i in range(self._height):
            if chosen[i]:
                rows.append(i)
        return self.take(rows)

    def n_unique(self, subset: List[String] = List[String]()) raises -> Int:
        """Number of distinct rows on subset (default: every column)."""
        if self._height == 0:
            return 0
        return len(self._key_counts(subset)[1])

    def is_duplicated(
        self, subset: List[String] = List[String]()
    ) raises -> Series:
        """True for every row whose key occurs more than once."""
        var keyed = self._key_counts(subset)
        var flags = List[Bool](capacity=self._height)
        for id in keyed[0]:
            flags.append(keyed[1][id] > 1)
        return Series("is_duplicated", BoolColumn(flags))

    def is_unique(self, subset: List[String] = List[String]()) raises -> Series:
        """True for every row whose key occurs exactly once."""
        var keyed = self._key_counts(subset)
        var flags = List[Bool](capacity=self._height)
        for id in keyed[0]:
            flags.append(keyed[1][id] == 1)
        return Series("is_unique", BoolColumn(flags))

    def drop_nulls(self, subset: List[String] = List[String]()) raises -> Self:
        """Keep rows with no null in subset (default: every column)."""
        var names = subset.copy() if len(subset) > 0 else self.columns()
        var keep = List[Bool](length=self._height, fill=True)
        for name in names:
            ref column = self._columns[self._index(name)]
            var valid = validity(column)
            for i in range(self._height):
                keep[i] = keep[i] and valid[i]
        var rows = List[Int]()
        for i in range(self._height):
            if keep[i]:
                rows.append(i)
        return self.take(rows)

    def fill_null(self, value: Expr, subset: Expr) raises -> Self:
        """Fill nulls in the columns a selector (or `col`) names, as a
        listed subset fills. A selector matching nothing changes nothing."""
        var names = selected_names(subset, self._columns)
        if len(names) == 0:
            return self.copy()
        return self.fill_null(value, names)

    def fill_null(self, value: String, subset: Expr) raises -> Self:
        """Fill nulls in the selected string columns with a string."""
        return self.fill_null(lit(value), subset)

    def fill_null(
        self, value: String, subset: List[String] = List[String]()
    ) raises -> Self:
        """Fill nulls in string columns with a string."""
        return self.fill_null(lit(value), subset)

    def fill_null(
        self, value: Expr, subset: List[String] = List[String]()
    ) raises -> Self:
        """Fill nulls with a scalar value.

        Without subset, only columns whose dtype matches the value change.
        A listed subset column fills as `col(name).fill_null(value)` does:
        numeric types promote to the type that holds both, and other types
        must match. A bare number (`fill_null(0)`) is untyped: without a
        subset it fills every column whose type it keeps (an integer that
        fits: every numeric column; a float: every float column).
        """
        return self._with_columns(self._fill_null_exprs(value, subset))

    def fill_null(
        self,
        *,
        strategy: String,
        limit: Optional[Int] = None,
        subset: List[String] = List[String](),
    ) raises -> Self:
        """Fill nulls with forward/backward, min/max/mean, zero, or one.

        limit bounds each forward/backward null run. Integer means truncate
        toward zero, preserving dtype. Columns with no nulls are unchanged;
        all-null columns stay null for forward/backward/min/max/mean.
        """
        _ = self._fill_strategy_limit(strategy, limit, subset)
        return self._row_order(
            self.lazy().fill_null(strategy=strategy, limit=limit, subset=subset)
        )

    def _strategy_fills(
        self, strategy: String, run_limit: Int, subset: List[String]
    ) raises -> List[Expr]:
        """The expressions `fill_null(strategy=...)` replaces columns with
        (`_fill_strategy_limit` checked the arguments): none for a column
        with no nulls, or, unless filling with zero or one, one of only
        nulls."""
        var fills = List[Expr]()
        for column in self._columns:
            var name = column.name()
            if len(subset) > 0 and name not in subset:
                continue
            var nulls = column.null_count()
            if nulls == 0 or (
                nulls == len(column) and strategy not in [String("zero"), "one"]
            ):
                continue
            var dtype = column.dtype()
            var c = col(name)
            var expression: Expr
            if strategy == "forward":
                expression = c.forward_fill(run_limit)
            elif strategy == "backward":
                expression = c.backward_fill(run_limit)
            elif dtype.is_nested():
                raise Error(
                    "fill_null strategy "
                    + strategy
                    + " is not supported for "
                    + dtype.name()
                )
            elif strategy == "min" or strategy == "max":
                expression = c.fill_null(
                    c.min() if strategy == "min" else c.max()
                )
            elif strategy == "mean":
                if not dtype.is_numeric() and not dtype.is_temporal():
                    raise Error(
                        "fill_null mean is not supported for " + dtype.name()
                    )
                expression = c.fill_null(self._mean_fill(c, dtype))
            else:
                var value: Expr
                if dtype.physical() == DataType.STRING:
                    if strategy != "zero":
                        raise Error(
                            "fill_null one is not supported for " + dtype.name()
                        )
                    value = lit("").cast(dtype)
                elif (
                    dtype.is_numeric()
                    or dtype.is_temporal()
                    or dtype == DataType.BOOL
                ):
                    value = lit(Int64(1 if strategy == "one" else 0)).cast(
                        dtype
                    )
                else:
                    raise Error(
                        "fill_null "
                        + strategy
                        + " is not supported for "
                        + dtype.name()
                    )
                expression = c.fill_null(value)
            if dtype.is_categorical():
                expression = expression.cast(dtype)
            fills.append(expression.alias(name))
        return fills^

    def _fill_strategy_limit(
        self, strategy: String, limit: Optional[Int], subset: List[String]
    ) raises -> Int:
        if strategy not in [
            String("forward"),
            "backward",
            "min",
            "max",
            "mean",
            "zero",
            "one",
        ]:
            raise Error("Unknown fill_null strategy: " + strategy)
        if limit and (strategy != "forward" and strategy != "backward"):
            raise Error("limit is only valid for forward/backward fill")
        var run_limit = limit.value() if limit else -1
        if run_limit < -1 or (limit and run_limit < 0):
            raise Error("fill limit must be nonnegative")
        var seen = Dict[String, Bool]()
        for name in subset:
            _ = self._index(name)
            if name in seen:
                raise Error("Column listed twice in subset: " + name)
            seen[name] = True
        return run_limit

    def _mean_fill(self, c: Expr, dtype: DataType) raises -> Expr:
        var work = c.cast(DataType.INT64) if dtype.is_temporal() else c.copy()
        var mean = lit(self._select_exprs([work.mean()]).item().float64())
        if dtype.is_decimal():
            var scale = lit(Float64(pow10(dtype.scale())))
            return ((mean * scale).truncate() / scale).cast(dtype)
        var physical = DataType.INT64 if dtype.is_temporal() else dtype
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            comptime if D.is_integral():
                if physical == DataType.of(D):
                    var low = lit(Scalar[D].min)
                    var high = lit(Scalar[D].max)
                    var value = (
                        when(mean >= high.cast(DataType.FLOAT64))
                        .then(high)
                        .otherwise(
                            when(mean <= low.cast(DataType.FLOAT64))
                            .then(low)
                            .otherwise(mean.cast(physical))
                        )
                    )
                    return value.cast(dtype) if dtype.is_temporal() else value^
        return mean.cast(dtype)

    def fill_nan(self, value: Float64) raises -> Self:
        """Replace floating NaNs with a numeric scalar, preserving column dtypes."""
        return self.fill_nan(lit(value))

    def fill_nan(self, value: Expr) raises -> Self:
        """Replace NaNs in floating columns; nulls and other columns stay.

        value is cast to each floating dtype and may be a scalar or a
        row-valued expression.
        """
        return self._with_columns(self._fill_nan_exprs(value))

    def _fill_nan_exprs(self, value: Expr) -> List[Expr]:
        var expressions = List[Expr]()
        for column in self._columns:
            if column.dtype().is_float():
                expressions.append(
                    col(column.name())
                    .fill_nan(value.cast(column.dtype()))
                    .alias(column.name())
                )
        return expressions^

    def drop_nans(self, subset: List[String] = List[String]()) raises -> Self:
        """Remove rows with a NaN in subset's floating columns; keep nulls."""
        var predicate = self._drop_nan_predicate(subset)
        return self._filter(predicate.value()) if predicate else self.copy()

    def _drop_nan_predicate(
        self, subset: List[String]
    ) raises -> Optional[Expr]:
        for name in subset:
            _ = self._index(name)
        var predicate: Optional[Expr] = None
        for column in self._columns:
            if not column.dtype().is_float() or (
                len(subset) > 0 and column.name() not in subset
            ):
                continue
            var keep = col(column.name()).is_not_nan().fill_null(lit(True))
            predicate = predicate.value() & keep if predicate else keep^
        return predicate^

    def _fill_null_exprs(
        self, value: Expr, subset: List[String]
    ) raises -> List[Expr]:
        """`fill_null`'s per-column fills, chosen from the column names and
        types alone, so LazyFrame.fill_null makes the same choice from its
        input's schema."""
        var bound = bind(value, self._columns)
        if bound.shape() == ROWS:
            raise Error("fill_null on a dataframe requires a scalar value")
        var dtype = bound.dtypes[len(bound.dtypes) - 1]
        var names = List[String]()
        # Columns whose fill would widen their type and is cast back to it:
        # a decimal filled with an integer literal.
        var narrowed = List[Bool]()
        if _is_untyped(value):
            for column in self._columns:
                var name = column.name()
                if len(subset) > 0 and name not in subset:
                    continue
                if len(subset) > 0:
                    # A listed column promotes with the value, as in
                    # `col(name).fill_null(value)`; binding reports a type
                    # that does not promote.
                    names.append(name)
                    narrowed.append(False)
                    continue
                # Without a subset, a bare number fills the columns whose
                # type it keeps: every numeric column for an integer that
                # fits, every float column for a float.
                var fill: BoundExpr
                try:
                    fill = bind(col(name).fill_null(value), self._columns)
                except:
                    continue
                var result = fill.dtypes[len(fill.dtypes) - 1]
                if result == column.dtype():
                    names.append(name)
                    narrowed.append(False)
                elif column.dtype().is_decimal() and not dtype.is_float():
                    names.append(name)
                    narrowed.append(True)
        elif len(subset) > 0:
            for name in subset:
                var actual = self._columns[self._index(name)].dtype()
                var promotes = (
                    actual.is_decimal() and dtype.is_decimal()
                ) or Bool(promoted_operands(actual, dtype, False))
                if actual != dtype and not promotes:
                    raise Error(
                        "fill_null value is "
                        + dtype.name()
                        + " but column "
                        + name
                        + " is "
                        + actual.name()
                    )
                names.append(name)
                narrowed.append(False)
        else:
            for column in self._columns:
                if column.dtype() == dtype:
                    names.append(column.name())
                    narrowed.append(False)
        for name in subset:
            _ = self._index(name)  # unknown subset names raise
        var fills = List[Expr]()
        for k in range(len(names)):
            var fill = col(names[k]).fill_null(value)
            if narrowed[k]:
                fill = fill.cast(self._columns[self._index(names[k])].dtype())
            fills.append(fill^)
        return fills^

    def group_by_dynamic(
        self,
        index_column: String,
        every: String,
        period: Optional[String] = None,
        offset: Optional[String] = None,
        closed: String = "left",
        label: String = "left",
        group_by: List[String] = List[String](),
    ) raises -> TimeGroupBy:
        """Group temporal rows into calendar-aligned, possibly overlapping windows.

        The index need not be sorted: each group's rows are taken in stable
        index order. Groups appear in first-appearance order, and windows
        within a group in time order.
        """
        return TimeGroupBy(
            self.copy(),
            index_column,
            every,
            period.value() if period else every,
            offset.value() if offset else "0d",
            closed,
            label,
            group_by.copy(),
            False,
        )

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
        group_by: List[String] = List[String](),
    ) raises -> TimeGroupBy:
        """Aggregate a duration window for each temporal input row.

        The index need not be sorted: windows are formed from each group's
        rows in stable index order, and output rows keep input row order
        within each group.
        """
        return TimeGroupBy(
            self.copy(),
            index_column,
            "",
            period,
            offset.value() if offset else negate_period(period),
            closed,
            "datapoint",
            group_by.copy(),
            True,
        )

    def group_by_dynamic(
        self,
        index_column: String,
        every: String,
        period: Optional[String] = None,
        offset: Optional[String] = None,
        closed: String = "left",
        label: String = "left",
        *,
        group_by: String,
    ) raises -> TimeGroupBy:
        return self.group_by_dynamic(
            index_column,
            every,
            period,
            offset,
            closed,
            label,
            List[String]([group_by]),
        )

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
        *,
        group_by: String,
    ) raises -> TimeGroupBy:
        return self.rolling(
            index_column, period, offset, closed, List[String]([group_by])
        )

    def group_by_dynamic(
        self,
        index_column: String,
        every: String,
        period: Optional[String] = None,
        offset: Optional[String] = None,
        closed: String = "left",
        label: String = "left",
        *,
        group_by: NoneType,
    ) raises -> TimeGroupBy:
        return self.group_by_dynamic(
            index_column, every, period, offset, closed, label, List[String]()
        )

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
        *,
        group_by: NoneType,
    ) raises -> TimeGroupBy:
        return self.rolling(
            index_column, period, offset, closed, List[String]()
        )

    def group_by(
        self,
        key: String,
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) raises -> GroupBy:
        return self.group_by(
            [key], maintain_order=maintain_order, drop_null_keys=drop_null_keys
        )

    def group_by(
        self,
        *keys: String,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) raises -> GroupBy:
        """`group_by` with the key columns as separate arguments."""
        return self.group_by(
            variadic_strings(keys),
            maintain_order=maintain_order,
            drop_null_keys=drop_null_keys,
        )

    def group_by(
        self,
        *keys: Expr,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
        batch_size: Int = 1024,
    ) raises -> GroupBy:
        """`group_by` with computed keys as separate arguments."""
        return self.group_by(
            variadic_exprs(keys),
            maintain_order=maintain_order,
            drop_null_keys=drop_null_keys,
            batch_size=batch_size,
        )

    def group_by(
        self,
        keys: List[String],
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
    ) raises -> GroupBy:
        """Group by one or more columns of any dtype.

        Group output order is unspecified unless maintain_order=True, which
        guarantees first-occurrence order. Without it, order may differ between runs and thread counts; sort
        the result when the order matters. Null keys form their own groups,
        unless drop_null_keys=True, which drops every row with a null key
        first.
        """
        if len(keys) == 0:
            raise Error("group_by requires at least one key")
        if drop_null_keys:
            for key in keys:
                _ = self._index(key)
            return self.drop_nulls(keys).group_by(
                keys, maintain_order=maintain_order
            )
        var seen = Dict[String, Bool]()
        var columns = List[Series](capacity=len(keys))
        for key in keys:
            if key in seen:
                raise Error("Duplicate group_by key: " + key)
            seen[key] = True
            columns.append(self._columns[self._index(key)].copy())
        return GroupBy(self.copy(), _group_keys(columns), maintain_order)

    def group_by_rollup(self, keys: List[String]) -> GroupingSets:
        """Group by the rollup sets (k1, k2, ...), (k1, ..., k(n-1)),
        ..., (k1), and (). Finish with `agg`; see GroupingSets for the
        output. Runs the lazy plan."""
        return GroupingSets(self.lazy().group_by_rollup(keys))

    def group_by_cube(self, keys: List[String]) -> GroupingSets:
        """Every subset of the keys
        as a grouping set. Finish it with `agg`."""
        return GroupingSets(self.lazy().group_by_cube(keys))

    def group_by_grouping_sets(self, sets: List[List[String]]) -> GroupingSets:
        """One grouping
        per listed set, an empty set being the grand total. Finish it with
        `agg`."""
        return GroupingSets(self.lazy().group_by_grouping_sets(sets))

    def group_indices(self, key: String) raises -> GroupIndices:
        return self.group_indices([key])

    def group_indices(self, keys: List[String]) raises -> GroupIndices:
        """Which rows belong to which group, without aggregating them.

        For callers that want each group's rows rather than one summary row
        per group: `take(groups.rows(g))` builds a sub-frame, and
        `representative(g)` says where to read that group's key values.
        Groups are numbered in first-occurrence order, and null keys form
        their own group, as in `group_by`.
        """
        if len(keys) == 0:
            raise Error("group_indices requires at least one key")
        var seen = Dict[String, Bool]()
        var columns = List[Series](capacity=len(keys))
        for key in keys:
            if key in seen:
                raise Error("Duplicate group_indices key: " + key)
            seen[key] = True
            columns.append(self._columns[self._index(key)].copy())
        var encoded = encode_rows(_group_keys(columns), True)
        return GroupIndices(encoded.ids.copy(), encoded.representatives.copy())

    def group_by(
        self,
        keys: List[Expr],
        *,
        maintain_order: Bool = False,
        drop_null_keys: Bool = False,
        batch_size: Int = 1024,
    ) raises -> GroupBy:
        """Group by computed keys; each key is evaluated once and named by
        its output name. Aggregations still see the original columns.
        drop_null_keys=True drops every row where a key is null first."""
        if len(keys) == 0:
            raise Error("group_by requires at least one key")
        if drop_null_keys:
            return self.filter(_keys_not_null(keys)).group_by(
                keys, maintain_order=maintain_order, batch_size=batch_size
            )
        var bound = _bind_all(keys, self._columns)
        var columns = List[Series](capacity=len(keys))
        for expression in bound:
            if expression.shape() == AGGREGATE:
                raise Error("group_by keys must not be aggregates")
            var result = evaluate(
                expression, self._columns, self._height, batch_size=batch_size
            )
            if expression.shape() != ROWS:
                result = result._broadcast(self._height)
            columns.append(result^)
        return GroupBy(self.copy(), _group_keys(columns), maintain_order)


def _keys_not_null(keys: List[Expr]) -> Expr:
    """True where no group key is null: the rows `group_by` keeps with
    drop_null_keys=True."""
    var keep = keys[0].is_not_null()
    for k in range(1, len(keys)):
        keep = keep & keys[k].is_not_null()
    return keep^


def _struct_field(structs: StructColumn, f: Int) raises -> Series:
    """Field `f` of the rows, null where the struct is."""
    var field = structs.field(f)
    if structs.null_count() == 0:
        return field^
    var rows = List[Int](capacity=len(structs))
    for i in range(len(structs)):
        rows.append(i if structs._valid(i) else -1)
    return field.take_or_null(rows)


def _pivot_names(
    columns: List[String],
    on: List[String],
    index: Optional[List[String]],
    values: Optional[List[String]],
) raises -> Tuple[List[String], List[String]]:
    """`pivot`'s index and values columns: as given, or, when one is left
    out, every column the other arguments do not name."""
    if not index and not values:
        raise Error("pivot needs index, values, or both")
    if len(on) == 0:
        raise Error("pivot needs at least one on column")
    var keys = List[String]()
    var value_names = List[String]()
    if index:
        keys = index.value().copy()
    if values:
        value_names = values.value().copy()
    if not index:
        for name in columns:
            if name not in on and name not in value_names:
                keys.append(name)
    if not values:
        for name in columns:
            if name not in on and name not in keys:
                value_names.append(name)
    if len(value_names) == 0:
        raise Error("pivot has no values column")
    return (keys^, value_names^)


def _zero_if_missing(share: Expr) -> Expr:
    """`share`, a quotient, with 0 where it is null or NaN (0 divided by
    0), as `crosstab`'s normalized cells read."""
    return share.fill_nan(lit(0.0)).fill_null(lit(0.0))


def _pivot_on_label(on: List[String], dtypes: List[DataType]) raises -> Expr:
    """The column name `pivot` gives a cell of several `on` columns:
    `{a,b}` of each value's text, strings quoted and nulls as null."""
    var parts = List[Expr]()
    parts.append(lit("{"))
    for k in range(len(on)):
        if k > 0:
            parts.append(lit(","))
        var text = col(on[k]).cast(DataType.STRING)
        if dtypes[k] == DataType.STRING or dtypes[k].is_categorical():
            text = concat_str([lit('"'), text.copy(), lit('"')])
        parts.append(text.fill_null(lit("null")))
    parts.append(lit("}"))
    return concat_str(parts)


def _pivot_with_totals(
    wide: DataFrame,
    index: List[String],
    values: List[String],
    separator: String,
    margins_name: String,
    by_key: DataFrame,
    grand: DataFrame,
    last: Dict[String, Series],
) raises -> DataFrame:
    """`wide`, a pivot, with its totals put in place: after each values
    column's block of columns, its total of each index key (`by_key`, a
    column per values column, in `wide`'s row order), and a last row
    holding under each column the total of its `on` value (`last`, by
    column name; a column without one reads null) and under each total
    column the total of every row (`grand`)."""
    var per_block = (wide.width() - len(index)) // len(values)
    var names = wide.columns()
    var present = Dict[String, Bool]()
    for name in names:
        present[name] = True
    var body = List[Series]()
    var bottom = List[Series]()
    for k in range(len(index)):
        var key = wide.column(index[k])
        if k == 0:
            if key.dtype() != DataType.STRING:
                key = key.cast(DataType.STRING)
            bottom.append(Series(key.name(), Column[String]([margins_name])))
        else:
            bottom.append(Series.full_null(key.name(), key.dtype(), 1))
        body.append(key^)
    for v in range(len(values)):
        var total_name = margins_name
        if len(values) > 1:
            total_name = values[v] + separator + margins_name
        if total_name in present:
            raise Error("pivot column name collides: " + total_name)
        for c in range(per_block):
            var name = names[len(index) + v * per_block + c]
            var column = wide._columns[len(index) + v * per_block + c].copy()
            var total = last.get(name)
            if total:
                bottom.append(total.take())
            else:
                bottom.append(Series.full_null(name, column.dtype(), 1))
            body.append(column^)
        var reduced = by_key.column(values[v]).rename(total_name)
        body.append(reduced.head(wide.height()))
        bottom.append(grand.column(values[v]).rename(total_name))
    return concat(
        [
            DataFrame(body^, height=wide.height()),
            DataFrame(bottom^, height=1),
        ]
    )


def _rolled_totals(
    totals: DataFrame,
    values: List[String],
    dtypes: List[DataType],
) raises -> DataFrame:
    """`totals`, the cells of a pivot reduced again, with each values
    column as the reduction over the rows gives it: typed as `dtypes`
    (the sum of row counts is a row count)."""
    var columns = List[Series](capacity=totals.width())
    var made = Dict[String, Bool]()
    for v in range(len(values)):
        made[values[v]] = True
    for column in totals._columns:
        if column.name() in made:
            var at = 0
            for v in range(len(values)):
                if values[v] == column.name():
                    at = v
            if column.dtype() != dtypes[at]:
                columns.append(column.cast(dtypes[at]))
                continue
        columns.append(column.copy())
    return DataFrame(columns^, height=totals.height())


def _pivot_aggregate(values: String, aggregate_function: String) raises -> Expr:
    """The reduction `pivot` applies to each cell's `values` (first when
    no aggregate_function is given, which then allows one row a cell)."""
    var value = col(values)
    var function = (
        aggregate_function if aggregate_function.byte_length() > 0 else "first"
    )
    if function == "first":
        return value.first()
    if function == "last":
        return value.last()
    if function == "sum":
        return value.sum()
    if function == "mean":
        return value.mean()
    if function == "min":
        return value.min()
    if function == "max":
        return value.max()
    if function == "count":
        return value.count()
    if function == "len":
        return value.len()
    if function == "median":
        return value.median()
    raise Error(
        "aggregate_function must be first, last, sum, mean, min, max,"
        " count, len, or median"
    )


def _as_int64(values: List[Int]) -> List[Int64]:
    var out = List[Int64](capacity=len(values))
    for v in values:
        out.append(Int64(v))
    return out^


# aligned path won from 100k up (2.1 vs 3.8 ms; 4.7 vs 7.9 ms at 1M). The
# old 2,000,000 was chosen without a sweep and cost 1M-row filters 1.7x.
struct _ChunkFilterJob(Job):
    """Filter one aligned chunk's frame (`DataFrame._filter_chunks`)."""

    var frame: DataFrame
    var predicate: Expr
    var batch_size: Int
    var keep: List[String]
    var result: DataFrame

    def __init__(
        out self,
        var frame: DataFrame,
        predicate: Expr,
        batch_size: Int,
        keep: List[String],
    ) raises:
        self.frame = frame^
        self.predicate = predicate.copy()
        self.batch_size = batch_size
        self.keep = keep.copy()
        self.result = DataFrame(List[Series]())

    def run(mut self) raises:
        self.result = self.frame._filter(
            self.predicate, self.batch_size, self.keep
        )


def _shared_dictionaries(
    frames: List[DataFrame], how: String
) raises -> List[DataFrame]:
    """The frames with each categorical column, matched by position
    (vertical) or name (diagonal), on the union of its dictionaries, so the
    codes of every piece mean the same values (#106). Frames whose
    dictionaries already match are returned as they are."""
    var out = frames.copy()
    if how != "vertical" and how != "diagonal":
        return out^
    var names = List[String]()
    for frame in frames:
        for column in frame._columns:
            if column.dtype().is_categorical() and column.name() not in names:
                names.append(column.name())
    for name in names:
        var dtype = Optional[DataType]()
        var differ = False
        for frame in frames:
            if name not in frame.columns():
                continue
            var d = frame.column(name).dtype()
            if not d.is_categorical() or not d.has_dictionary():
                continue
            if not dtype:
                dtype = d
            elif not dtype.value() == d:
                differ = True
        if not differ or not dtype:
            continue
        for frame in frames:
            if name in frame.columns() and frame.column(name).dtype().is_enum():
                raise Error(
                    "cannot combine enums with different categories in"
                    " column " + name
                )
        var merged = dtype.value().dictionary()[].copy_values()
        for frame in frames:
            if name in frame.columns():
                var d = frame.column(name).dtype()
                if d.is_categorical() and d.has_dictionary():
                    merged = union_of(merged, d.dictionary()[])
        var target = DataType.categorical(merged^)
        for f in range(len(out)):
            if name in out[f].columns():
                var i = out[f]._index(name)
                if out[f]._columns[i].dtype().is_categorical():
                    out[f]._columns[i] = recode(out[f]._columns[i], target)
    return out^


def _check_same_schema(op: String, left: DataFrame, right: DataFrame) raises:
    """Raise unless both frames have the same column names in the same
    order with the same types. Categorical columns may differ in their
    dictionaries: combining them moves both onto the union."""
    var names = left.columns()
    var other = right.columns()
    if names != other:
        raise Error(
            op
            + ": schemas differ: columns ["
            + String(", ").join(names)
            + "] and ["
            + String(", ").join(other)
            + "]"
        )
    var types = left.dtypes()
    var other_types = right.dtypes()
    for i in range(len(names)):
        if types[i] != other_types[i] and not (
            types[i].is_categorical()
            and other_types[i].is_categorical()
            and not types[i].is_enum()
            and not other_types[i].is_enum()
        ):
            raise Error(
                op
                + ": column "
                + names[i]
                + " is "
                + types[i].name()
                + " here and "
                + other_types[i].name()
                + " in the other frame"
            )


def _concat_exact(frames: List[DataFrame]) raises -> DataFrame:
    """A vertical concat whose frames must also share column types, for
    reading several files as one table: a column typed differently in two
    files is a schema mismatch to report, as a multi-file scan does, not
    a reason to widen it."""
    if len(frames) > 0:
        var first = frames[0].schema().items()
        for f in range(1, len(frames)):
            var schema = frames[f].schema().items()
            for c in range(min(len(schema), len(first))):
                # Categoricals with their own dictionaries are moved onto
                # one by `concat`; any other type difference is a mismatch.
                if (
                    schema[c].name == first[c].name
                    and schema[c].dtype != first[c].dtype
                    and not (
                        schema[c].dtype.is_categorical()
                        and first[c].dtype.is_categorical()
                    )
                ):
                    raise Error(
                        "concat vertical: frame "
                        + String(f)
                        + " column "
                        + String(c)
                        + " is "
                        + schema[c].name
                        + ":"
                        + schema[c].dtype.name()
                        + ", expected "
                        + first[c].name
                        + ":"
                        + first[c].dtype.name()
                    )
    return concat(frames)


def concat(
    items: List[DataFrame], *, how: String = "vertical"
) raises -> DataFrame:
    """Combine frames: 'vertical', 'diagonal', or 'horizontal'.

    Vertical requires identical names and order. Diagonal unions columns by
    name in first-seen order and fills missing columns with nulls. A column
    whose numeric type differs between frames takes the type that holds
    every frame's values (Int32 and UInt32 stack as Int64, Int64 and
    Float32 as Float32, `decimal[10,2]` and Int64 as `decimal[21,2]`);
    other types must match. 'vertical_relaxed' and 'diagonal_relaxed' are
    the same as 'vertical' and 'diagonal'. Horizontal requires equal heights and
    unique names. All inputs are validated before any column is built.
    Categorical columns with different dictionaries are first moved onto
    the union of them.
    """
    if how == "vertical_relaxed" or how == "diagonal_relaxed":
        return concat(items, how=String(how[byte = 0 : how.find("_")]))
    var shared = _shared_dictionaries(items, how)
    if len(shared) == 0:
        raise Error("concat requires at least one dataframe")
    if how == "vertical":
        var first = shared[0].schema().items()
        # The type each column stacks as: numeric types that differ
        # between frames widen to one that holds them all.
        var targets = List[DataType](capacity=len(first))
        for field in first:
            targets.append(field.dtype)
        for f in range(1, len(shared)):
            var schema = shared[f].schema().items()
            for c in range(min(len(schema), len(first))):
                if schema[c].name != first[c].name:
                    continue
                var found = common_type(targets[c], schema[c].dtype)
                if found:
                    targets[c] = found.value()
        var height = 0
        for f in range(len(shared)):
            var schema = shared[f].schema().items()
            if len(schema) != len(first):
                raise Error(
                    "concat vertical: frame "
                    + String(f)
                    + " has "
                    + String(len(schema))
                    + " columns, expected "
                    + String(len(first))
                )
            for c in range(len(first)):
                if schema[c].name != first[c].name or not common_type(
                    targets[c], schema[c].dtype
                ):
                    raise Error(
                        "concat vertical: frame "
                        + String(f)
                        + " column "
                        + String(c)
                        + " is "
                        + schema[c].name
                        + ":"
                        + schema[c].dtype.name()
                        + ", expected "
                        + first[c].name
                        + ":"
                        + first[c].dtype.name()
                    )
            height += shared[f].height()
        # Stack owned column chunks without copying their value buffers:
        # append Arrow array references; keep the output multi-chunk.
        var columns = List[Series](capacity=len(first))
        for c in range(len(first)):
            var parts = List[Series](capacity=len(shared))
            for frame in shared:
                if frame._columns[c].dtype() != targets[c]:
                    parts.append(frame._columns[c].cast(targets[c]))
                else:
                    parts.append(frame._columns[c].copy())
            columns.append(Series._from_chunks(parts))
        return DataFrame(columns^, height=height)
    if how == "diagonal":
        var names = List[String]()
        var dtypes = Dict[String, DataType]()
        for f in range(len(shared)):
            for field in shared[f].schema().items():
                if field.name not in dtypes:
                    dtypes[field.name] = field.dtype
                    names.append(field.name)
                    continue
                var found = common_type(dtypes[field.name], field.dtype)
                if found:
                    dtypes[field.name] = found.value()
                else:
                    raise Error(
                        "concat diagonal: column "
                        + field.name
                        + " is "
                        + field.dtype.name()
                        + " in frame "
                        + String(f)
                        + ", expected "
                        + dtypes[field.name].name()
                    )
        var aligned = List[DataFrame](capacity=len(shared))
        for frame in shared:
            var columns = List[Series](capacity=len(names))
            for name in names:
                var found = -1
                for i in range(frame.width()):
                    if frame._columns[i].name() == name:
                        found = i
                        break
                if found >= 0:
                    columns.append(frame._columns[found].copy())
                else:
                    var missing = Series.full_null(
                        name, dtypes[name], frame.height()
                    )
                    for source in shared:
                        if name in source.columns():
                            missing._field_metadata = source.column(
                                name
                            )._field_metadata
                            break
                    columns.append(missing^)

            aligned.append(DataFrame(columns^, height=frame.height()))
        return concat(aligned, how="vertical")
    if how == "horizontal":
        var height = shared[0].height()
        var seen = Dict[String, Bool]()
        for f in range(len(shared)):
            if shared[f].height() != height:
                raise Error(
                    "concat horizontal: frame "
                    + String(f)
                    + " has height "
                    + String(shared[f].height())
                    + ", expected "
                    + String(height)
                )
            for column in shared[f]._columns:
                if column.name() in seen:
                    raise Error(
                        "concat horizontal: duplicate column "
                        + column.name()
                        + " in frame "
                        + String(f)
                    )
                seen[column.name()] = True
        var columns = List[Series]()
        for frame in shared:
            for column in frame._columns:
                columns.append(column.copy())
        return DataFrame(columns^, height=height)
    raise Error("concat how must be 'vertical', 'diagonal', or 'horizontal'")


def concat(
    items: List[LazyFrame], *, how: String = "vertical"
) raises -> LazyFrame:
    """Combine lazy plans into one plan, with the eager concat's results
    and errors for 'vertical', 'diagonal' and 'horizontal'.

    A diagonal concat is a vertical one over inputs each selected to
    the union of the columns (nulls filling those an
    input lacks), so filters and column selections above it reach every
    input, and a horizontal one is its own operator. The inputs' names and
    types are resolved here, as collect_schema resolves them.
    """
    return _concat_plans(items, how)


def _keeps_every_row(mask: BoolColumn) -> Bool:
    """Whether every row of a byte-aligned mask is a valid true, checked a
    byte (eight rows) at a time. Other masks answer False."""
    if mask._offset % 8 != 0:
        return False
    var n = mask._length
    var first = mask._offset // 8
    var values = mask._data[].unsafe_ptr().unsafe_offset(first)
    var has_bits = len(mask._bits[]) > 0
    var bits = mask._bits[].unsafe_ptr().unsafe_offset(first if has_bits else 0)
    var full = n // 8
    for k in range(full):
        var byte = values[unsafe_offset=k]
        if has_bits:
            byte &= bits[unsafe_offset=k]
        if byte != 255:
            return False
    var tail = n - 8 * full
    if tail > 0:
        var want = UInt8((1 << tail) - 1)
        var byte = values[unsafe_offset=full]
        if has_bits:
            byte &= bits[unsafe_offset=full]
        if byte & want != want:
            return False
    return True


def _is_untyped(value: Expr) -> Bool:
    """Whether an expression is built only from untyped numeric literals."""
    for node in value._nodes:
        if node.op == COL or is_expanding(node.op):
            return False
        if (
            node.op == LIT_INT or node.op == LIT_FLOAT
        ) and node.text != UNTYPED:
            return False
        if node.op == LIT_BOOL or node.op == LIT_STRING or node.op == LIT_NULL:
            return False
    return True


comptime SELECTIVE_FILTER_ROWS = 4096
"""Frames shorter than this evaluate an AND filter whole."""


def _rows_mask(
    rows: List[Int], height: Int, *, every: Bool = False
) raises -> BoolColumn:
    """A mask of `height` rows with the (ascending) `rows` set, or every
    row set."""
    var fill = UInt8(255) if every else UInt8(0)
    var values = List[UInt8](length=(height + 7) // 8, fill=fill)
    if every:
        var rest = height % 8
        if rest > 0:
            values[len(values) - 1] = UInt8((1 << rest) - 1)
    else:
        var bits = values.unsafe_ptr()
        for r in rows:
            bits[unsafe_offset=r >> 3] |= UInt8(1) << UInt8(r & 7)
    return BoolColumn(values=values^, bits=List[UInt8](), length=height)


def _reads_strings(expr: Expr, frame: DataFrame) raises -> Bool:
    for name in _column_names(expr):
        if frame.column(name).dtype().physical() == DataType.STRING:
            return True
    return False


def _round_ticks(value: Float64) -> Int64:
    """Nearest integer tick, halves away from zero."""
    return Int64(value + 0.5) if value >= 0 else -Int64(-value + 0.5)


def _describe_percentiles(percentiles: List[Float64]) raises -> List[Float64]:
    """describe()'s percentiles checked and in ascending order."""
    var qs = percentiles.copy()
    for q in qs:
        if not (q >= 0 and q <= 1):
            raise Error("describe() percentiles must lie in [0, 1]")
    sort(qs)
    return qs^


def _percent_label(q: Float64) -> String:
    """A percentile's row label as Python formats f"{q * 100:g}%": six
    significant digits, trailing zeros dropped (0.25 gives "25%")."""
    var value = q * 100
    if value == 0:
        return "0%"
    var decimals = 5
    var scale = value
    while scale >= 10:
        scale /= 10
        decimals -= 1
    while scale < 1:
        scale *= 10
        decimals += 1
    var scaled = value
    for _ in range(decimals):
        scaled *= 10
    var digits = Int(scaled + 0.5)
    while decimals > 0 and digits % 10 == 0:
        digits //= 10
        decimals -= 1
    var factor = 1
    for _ in range(decimals):
        factor *= 10
    if decimals == 0:
        return String(digits) + "%"
    var fraction = String(digits % factor)
    while fraction.byte_length() < decimals:
        fraction = "0" + fraction.copy()
    return String(digits // factor) + "." + fraction + "%"


@fieldwise_init
struct TimeGroupBy(Copyable):
    """A snapshot plus a duration grouping request, evaluated by agg.

    Each window is a range of its group's time-ordered rows. Counts, and
    sums, means, extremes, standard deviations and variances of numeric
    columns, and first and last values of any column, are read from those
    ranges, so their cost does not grow with
    how much windows overlap; other aggregations gather each window's rows
    and run the grouped reducers. Empty rolling windows are
    retained; empty dynamic windows are omitted.
    """

    var _frame: DataFrame
    var _index: String
    var _every: String
    var _period: String
    var _offset: String
    var _closed: String
    var _label: String
    var _by: List[String]
    var _rolling: Bool

    def agg(
        self, expression: Expr, *, batch_size: Int = 1024
    ) raises -> DataFrame:
        return self.agg([expression.copy()], batch_size=batch_size)

    def agg(
        self, *expressions: Expr, batch_size: Int = 1024
    ) raises -> DataFrame:
        """`agg` with the aggregations as separate arguments."""
        return self.agg(variadic_exprs(expressions), batch_size=batch_size)

    def agg(
        self, expressions: List[Expr], *, batch_size: Int = 1024
    ) raises -> DataFrame:
        """One row per window: the `group_by` keys, the index column (the
        window's label) and the aggregations.

        An expression that reduces a window's rows gives its one value. One
        that still has a value per row (`col("x")`, `col("x").cum_sum()`,
        `col("x") - col("x").mean()`) gives the list of them, in the
        window's time order; an empty rolling window gives an empty list.

        Runs as the lazy plan's time window does: a plan of one
        `group_by_dynamic` or `rolling` node over the columns it reads,
        executed through the same pipelines as `LazyFrame.collect`, whose
        finish lists the windows and aggregates them in rounds of tasks
        (`TimeWindowSink`)."""
        var plan = self._planned(self._frame).agg(
            expressions, batch_size=batch_size
        )
        # The request's errors, before the plan runs.
        _ = time_window_bound(
            self._frame, plan._plan._nodes[len(plan._plan._nodes) - 1]
        )
        # Only the columns the windows read are cut into the plan's
        # morsels.
        var reads = Dict[String, Bool]()
        reads[self._index] = True
        for name in self._by:
            reads[name] = True
        for expression in expressions:
            var r = _references(expression)
            if not r:
                return plan._collect(
                    optimize=False, streaming=True, batch_size=65536
                )
            for name in r.value():
                reads[name] = True
        var columns = List[Series]()
        for column in self._frame._columns:
            if column.name() in reads:
                columns.append(column.copy())
        var frame = DataFrame(columns^, height=self._frame.height())
        return (
            self._planned(frame)
            .agg(expressions, batch_size=batch_size)
            ._collect(optimize=False, streaming=True, batch_size=65536)
        )

    def _planned(self, frame: DataFrame) -> LazyTimeGroupBy:
        """This request as a lazy time grouping of `frame`."""
        if self._rolling:
            return frame.lazy().rolling(
                self._index,
                self._period,
                Optional(self._offset),
                self._closed,
                self._by,
            )
        return frame.lazy().group_by_dynamic(
            self._index,
            self._every,
            Optional(self._period),
            Optional(self._offset),
            self._closed,
            self._label,
            self._by,
        )


def _selected_on(on: Expr, columns: List[Series]) raises -> List[String]:
    """The columns an unpivot `on` selector names. An empty list would
    mean every non-index column, so a selector matching none raises."""
    var names = selected_names(on, columns)
    if len(names) == 0:
        raise Error("unpivot: the `on` selector matched no columns")
    return names^
