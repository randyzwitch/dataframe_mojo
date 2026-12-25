"""Whole-expression row operations, restarted within each aggregation group."""
from dataframe.expr import (
    EXPR_EXPLODE,
    EXPR_HIST,
    EXPR_SEARCH_SORTED,
    EXPR_RLE,
    EXPR_EXTEND_CONSTANT,
    EXPR_SAMPLE,
    SAMPLE_WITH_REPLACEMENT,
    SAMPLE_SHUFFLE,
    SAMPLE_SEEDED,
    SAMPLE_FRACTION,
    SAMPLE_PERMUTATION,
    Node,
    EXPR_FILTER,
    EXPR_SLICE,
    EXPR_GATHER,
    EXPR_GET,
    EXPR_SORT,
    EXPR_SORT_BY,
    EXPR_UNIQUE,
    EXPR_UNIQUE_COUNTS,
    EXPR_TOP_K,
    EXPR_BOTTOM_K,
    EXPR_TOP_K_BY,
    EXPR_BOTTOM_K_BY,
    EXPR_MAX_BY,
    EXPR_MIN_BY,
    EXPR_ARG_SORT,
    EXPR_REVERSE,
    MAP_BATCHES,
    MAP_ELEMENTS,
    split_names,
    SEP,
)
from dataframe.udf import (
    BATCH_ROLLING,
    BATCH_SCALAR,
    UDF_SCHEMA_ONLY,
    batch_result_dtype,
    call_batches,
    call_rolling,
    call_elements,
)
from dataframe.dtype import DataType
from dataframe.kernels.gather import take_rows
from dataframe.kernels.list_transforms import explode
from dataframe.kernels.histogram import histogram
from dataframe.kernels.runs import rle
from dataframe.kernels.sampling import sample_indices, sample_size
from dataframe.kernels.search_sorted import search_sorted
from std.collections import Optional
from dataframe.text.parse import parse_float64
from dataframe.series import Series, sort_indices
from dataframe.categorical import sort_ranks as categorical_sort_ranks
from dataframe.kernels.binary import validity
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column


def _position(index: Int, length: Int) raises -> Int:
    var at = index + length if index < 0 else index
    if at < 0 or at >= length:
        raise Error("Expression index out of bounds")
    return at


def _aligned(input: Series, n: Int) raises -> Series:
    var out = input._broadcast(n) if len(input) == 1 else input.copy()
    if len(out) != n:
        raise Error("Expression sequence operands have different lengths")
    return out^


def _order(
    keys: List[Series], descending: Bool, nulls_last: Bool
) raises -> List[Int]:
    var ranks = List[List[Int]](capacity=len(keys))
    for key in keys:
        var normalized = categorical_sort_ranks(
            key
        ) if key.dtype().is_categorical() else key.copy()
        ranks.append(normalized._sort_ranks(descending, nulls_last))
    return sort_indices(ranks)


def _by_keys(node: Node, by: Series) raises -> List[Series]:
    return _by_columns(node.text, by)


def _by_columns(text: String, by: Series) raises -> List[Series]:
    """The key columns a sort_by, max_by or min_by orders by: `by` itself,
    or with `text` "keys", the fields of the struct holding several."""
    if text != "keys":
        return [by.copy()]
    var fields = by.struct_column()
    var keys = List[Series](capacity=fields.field_count())
    for k in range(fields.field_count()):
        keys.append(fields.field(k))
    return keys^


def extreme_row(node: Node, input: Series, other: Series) raises -> Int:
    """The row of `input` a max_by or min_by picks: the one at the largest
    (smallest) non-null key of `other`, the first such row on ties; -1 when
    no key is valid."""
    var by = _aligned(other, len(input))
    var order = _order(_by_keys(node, by), node.op == EXPR_MAX_BY, True)
    var valid = validity(by)
    for row in order:
        if valid[row]:
            return row
    return -1


def extreme_rows(
    op: Int, text: String, by: Series, groups: List[Int], count: Int
) raises -> List[Int]:
    """For each of `count` groups, the row of `by` a max_by (`op`
    EXPR_MAX_BY) or min_by picks among the group's rows, `groups[r]` being
    row r's group and each group's rows in input order: the one at the
    group's largest (smallest) non-null key, the first such row on ties,
    as `extreme_row` picks over one group's rows; -1 for a group with no
    valid key. `text` is the reduction's (`_by_columns`). Each key column
    is ranked once over every row, as `extreme_row`'s sort ranks it, and
    a row beats the group's best so far only on strictly earlier ranks,
    so one pass over the rows picks every group's row."""
    var ranks = List[List[Int]]()
    for key in _by_columns(text, by):
        var normalized = categorical_sort_ranks(
            key
        ) if key.dtype().is_categorical() else key.copy()
        ranks.append(normalized._sort_ranks(op == EXPR_MAX_BY, True))
    var valid = validity(by)
    var best = List[Int](length=count, fill=-1)
    for r in range(len(by)):
        if not valid[r]:
            continue
        var g = groups[r]
        var held = best[g]
        if held < 0:
            best[g] = r
            continue
        for k in range(len(ranks)):
            var mine = ranks[k][r]
            var theirs = ranks[k][held]
            if mine != theirs:
                if mine < theirs:
                    best[g] = r
                break
    return best^


def call_function(node: Node, input: Series) raises -> Series:
    """A map_batches or map_elements node's function applied to `input`,
    named as the node's input expression (`input`'s own name when that was
    not known, under a selector)."""
    var named = input.rename(node.text) if node.text.byte_length() > 0 else (
        input.copy()
    )
    # Plans find their schemas by running on zero rows, so a function is
    # never called on none: its result is then empty values of its type.
    if (node.min_count & UDF_SCHEMA_ONLY) != 0 or len(named) == 0:
        # One value where the caller reads one (returns_scalar).
        var rows = 1 if (
            node.op == MAP_BATCHES and (node.min_count & BATCH_SCALAR) != 0
        ) else 0
        var dtype = node.dtypes[0].value() if node.dtypes[0] else (
            batch_result_dtype(
                node.integer, named.name(), named.dtype(), node.min_count
            )
        )
        return Series.full_null(named.name(), dtype, rows)
    if node.op == MAP_BATCHES and (node.min_count & BATCH_ROLLING) != 0:
        return call_rolling(
            node.integer, node.min_count, node.text2, named
        ).rename(named.name())
    if node.op == MAP_BATCHES:
        return call_batches(node.integer, node.min_count, named, node.dtypes[0])
    var argument = node.dtypes[1].value()
    if named.dtype() != argument:
        named = named.cast(argument)
    return call_elements(
        node.integer, Int64(Int(node.text2)), node.min_count, named
    ).rename(named.name())


def _sample(node: Node, input: Series) raises -> Series:
    """A sample or shuffle of one column or partition. The rows drawn
    depend on the seed and the row count only, never on threads."""
    var rows = _sample_rows(node, len(input), _sample_count(node, len(input)))
    return take_rows(input, rows^)


def _sample_count(node: Node, n: Int) raises -> Int:
    var flags = node.min_count
    var count = n
    if (flags & SAMPLE_PERMUTATION) == 0:
        count = sample_size(
            n,
            Optional[Int](Int(node.integer)) if node.integer
            >= 0 else Optional[Int](),
            Optional[Float64](node.floating) if (flags & SAMPLE_FRACTION)
            != 0 else Optional[Float64](),
            (flags & SAMPLE_WITH_REPLACEMENT) != 0,
        )
    return count


def _sample_rows(node: Node, n: Int, count: Int) raises -> List[Int]:
    var flags = node.min_count
    var seed = (
        Optional[Int](Int(node.text2)) if (flags & SAMPLE_SEEDED)
        != 0 else Optional[Int]()
    )
    return sample_indices(
        n,
        count,
        (flags & SAMPLE_WITH_REPLACEMENT) != 0,
        (flags & (SAMPLE_SHUFFLE | SAMPLE_PERMUTATION)) != 0,
        seed,
    )


def select_sequence(node: Node, input: Series, other: Series) raises -> Series:
    """Keep source metadata and nulls while selecting at this sequence boundary."""
    var n = len(input)
    if node.op == MAP_BATCHES or node.op == MAP_ELEMENTS:
        return call_function(node, input)
    if node.op == EXPR_SLICE:
        # The window [offset, offset + length) is placed, then clipped: one
        # that starts before the first value keeps only its overlap.
        var start = Int(node.integer)
        if start < 0:
            start = n + start
        var end = n if node.min_count == -1 else start + node.min_count
        start = max(min(start, n), 0)
        end = max(min(end, n), start)
        return input.slice(start, end - start)
    if node.op == EXPR_REVERSE:
        var rows = List[Int](unsafe_uninit_length=n)
        for row in range(n):
            rows[row] = n - 1 - row
        return take_rows(input, rows^)
    if node.op == EXPR_EXPLODE:
        # Each chunk explodes on its own, so a chunked input (batches of
        # rows onto one child) is never merged first.
        var parts = List[Series]()
        for chunk in input.chunks():
            parts.append(
                explode(
                    chunk.list_column(),
                    (node.integer & 1) != 0,
                    (node.integer & 2) != 0,
                )
            )
        return parts[0].copy() if len(parts) == 1 else Series._from_chunks(
            parts
        )
    if node.op == EXPR_UNIQUE:
        return input.unique(maintain_order=node.integer != 0)
    if node.op == EXPR_SEARCH_SORTED:
        return search_sorted(
            input, other, Int(node.integer), node.min_count != 0
        )
    if node.op == EXPR_RLE:
        return rle(input)
    if node.op == EXPR_EXTEND_CONSTANT:
        if len(other) != 1:
            raise Error("extend_constant needs a single value")
        var value = (
            other.cast(input.dtype()) if other.dtype()
            != input.dtype() else other.copy()
        )
        var tail = value._broadcast(Int(node.integer))
        if n == 0:
            return tail^
        return input.append(tail)
    if node.op == EXPR_SAMPLE:
        return _sample(node, input)
    if node.op == EXPR_HIST:
        var edges = List[Float64]()
        if node.text.byte_length() > 0:
            for part in node.text.split(SEP):
                edges.append(parse_float64(String(part)))
        return histogram(
            input,
            edges,
            (node.min_count & 2) != 0,
            Int(node.integer),
            (node.min_count & 1) != 0,
        )
    if node.op == EXPR_UNIQUE_COUNTS:
        # Renaming avoids collisions with the count output. This uses the
        # existing exact grouping equality, including null/NaN equivalence.
        return (
            input.rename("__value")
            .value_counts(sort=False, name="__count")
            .column("__count")
        )
    if node.op == EXPR_SORT or node.op == EXPR_ARG_SORT:
        var order = _order(
            [input.copy()], node.min_count != 0, node.integer != 0
        )
        if node.op == EXPR_ARG_SORT:
            var values = List[Int64](capacity=len(order))
            for row in order:
                values.append(Int64(row))
            return Series("", Column[Int64](values^))
        return take_rows(input, order^)
    if node.op in [
        EXPR_SORT_BY,
        EXPR_TOP_K_BY,
        EXPR_BOTTOM_K_BY,
        EXPR_MAX_BY,
        EXPR_MIN_BY,
    ]:
        if node.op == EXPR_MAX_BY or node.op == EXPR_MIN_BY:
            var row = extreme_row(node, input, other)
            if row >= 0:
                return input.take([row])
            return input.take_or_null([-1])
        var by = _aligned(other, n)
        var keys = _by_keys(node, by)
        var descending = (
            node.min_count
            != 0 if node.op
            == EXPR_SORT_BY else node.op
            in [EXPR_TOP_K_BY, EXPR_MAX_BY]
        )
        var nulls_last = node.integer != 0 if node.op == EXPR_SORT_BY else True
        var order = _order(keys, descending, nulls_last)
        if node.op == EXPR_SORT_BY:
            return take_rows(input, order^)
        var picks = List[Int](capacity=min(n, Int(node.integer)))
        for k in range(min(n, Int(node.integer))):
            picks.append(order[k])
        return take_rows(input, picks^)
    if node.op == EXPR_TOP_K or node.op == EXPR_BOTTOM_K:
        var order = _order([input.copy()], node.op == EXPR_TOP_K, True)
        var picks = List[Int](capacity=min(n, Int(node.integer)))
        for k in range(min(n, Int(node.integer))):
            picks.append(order[k])
        return take_rows(input, picks^)
    var picks = List[Int]()
    if node.op == EXPR_FILTER:
        var mask = _aligned(other, n)
        if mask.is_chunked():
            mask = mask.rechunk()
        ref values = mask._data[BoolColumn]
        for row in range(n):
            if values._valid(row) and values._get(row):
                picks.append(row)
    elif node.op == EXPR_GET:
        picks.append(_position(Int(node.integer), n))
    elif node.op == EXPR_GATHER:
        if node.right >= 0:
            var indices = other.cast(DataType.INT64).rechunk()
            ref values = indices._data[Column[Int64]]
            for row in range(len(indices)):
                picks.append(
                    _position(Int(values._get(row)), n) if values._valid(
                        row
                    ) else -1
                )
            return take_rows(input, picks^, True)
        if node.min_count > 0:
            for index in split_names(node.text):
                picks.append(_position(Int(index), n))
    else:
        raise Error("Unknown expression sequence operation")
    return take_rows(input, picks^)
