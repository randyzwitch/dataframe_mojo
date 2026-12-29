"""Bounded eager execution; expression nodes dispatch once per column batch.

Reductions are separate passes, not per-row callbacks or per-group dataframes.
The reference reduction schedule is serial; Float64 results may be reassociated
by future parallel implementations. Int64 sums use exact wide states and check final overflow.
"""
from dataframe._native import SHARED_ENGINE, linked
from dataframe.kernels.validity import _valid_lanes
from dataframe.storage.bitmap import _bitmap_word
from dataframe.kernels.bitmap_input import _BoolInput, _write_bitmap_byte
from dataframe.storage.buffer import _Buffer, _BufferData
from dataframe.kernels.binary import validity
from .dtype import DataType, NUMERIC_DTYPES, is_wide
from .identity_metadata import identity_column_source
from .expr import (
    CAT_LABELS,
    CAT_PHYSICAL,
    INT_IS_IN,
    is_replace,
    literal_int128,
)
from dataframe.text.binary_ops import (
    binary_decode,
    binary_encode,
    binary_get,
    binary_predicate,
    binary_size,
    binary_slice,
)
from .expr import (
    MAP_BATCHES,
    MAP_ELEMENTS,
    is_udf,
    Node,
    Expr,
    COL,
    RANK,
    _SCALAR_SOURCE,
    ROW_LEN,
    INT_RANGE,
    DROP_NULLS,
    DROP_NANS,
    is_drop,
    is_sequence,
    EXPR_FILTER,
    EXPR_ARG_SORT,
    EXPR_UNIQUE_COUNTS,
    EXPR_HIST,
    EXPR_SEARCH_SORTED,
    REPEAT_BY,
    SHIFT,
    _node,
    _set_node_children,
    reduces_no_rows,
    LIT_INT,
    LIT_FLOAT,
    LIT_BOOL,
    LIT_STRING,
    ADD,
    SUB,
    MUL,
    GT,
    EQ,
    EQ_MISSING,
    NE_MISSING,
    SUM,
    MEAN,
    COUNT,
    LEN,
    N_UNIQUE,
    MIN,
    MAX,
    STD,
    VAR,
    LT,
    GE,
    LE,
    NE,
    DIV,
    FLOORDIV,
    MOD,
    QUOTIENT,
    REMAINDER,
    POW,
    CLIP_LOW,
    CLIP_HIGH,
    NEG,
    ABS,
    SQRT,
    EXP,
    LOG,
    FLOOR,
    CEIL,
    ROUND,
    LIT_NULL,
    AND,
    OR,
    XOR,
    FILL_NULL,
    FILL_NAN,
    KEEP_NULLS,
    NOT,
    IS_NULL,
    IS_NOT_NULL,
    IS_NAN,
    IS_NOT_NAN,
    IS_FINITE,
    IS_INFINITE,
    WHEN,
    CUT,
    is_binary,
    is_unary,
    is_math,
    ARCTAN2,
    STR_CONCAT,
    CAST,
    OVER,
    OVER_GLOBAL,
    OVER_JOIN,
    OVER_EXPLODE,
    OVER_MAPPING_MASK,
    INTERPOLATE_BY,
    EWM_BY,
    RANGE_FRAME,
    ROLLING_AGG,
    is_rolling_by,
    is_dt_op,
    DT_OFFSET_BY,
    DT_TRUNCATE,
    join_names,
    split_names,
    subtree,
    is_window,
    is_reduction,
    is_pair_reduction,
    is_string_op,
    is_text_function,
    is_bin_op,
    BIN_CONTAINS,
    BIN_STARTS_WITH,
    BIN_ENDS_WITH,
    BIN_SIZE,
    BIN_SLICE,
    BIN_GET,
    BIN_ENCODE,
    is_nested_op,
    IMPLODE,
    MODE,
    VALUE_COUNTS,
    EXPR_GET,
    EXPR_MAX_BY,
    EXPR_MIN_BY,
    LIST_GET,
    LIST_CONCAT,
    LIST_COUNT_MATCHES,
    LIST_HAS,
    is_list_set,
    LIST_EVAL,
    ARR_FROM_LIST,
    LIST_PRODUCT,
    VECTOR_FOLD,
    STRUCT_PACK,
    STRUCT_FIELD,
    node_children,
    struct_pack_names,
    HORIZONTAL,
    HORIZONTAL_ARGS,
    horizontal_inputs,
)
from dataframe.kernels.horizontal import horizontal
from dataframe.kernels.truncated_division import truncated_division
from dataframe.kernels.bitwise import bitwise_binary, bitwise_unary
from .expr import is_bitwise, HASH, IS_CLOSE, _bits_float
from .expr import STR_MATCH_ROWS, STR_REPLACE_ROWS
from dataframe.kernels.value_hash import hash_values
from dataframe.kernels.closeness import is_close
from dataframe.kernels.repeat import repeat_by
from dataframe.text.kernels import (
    string_op,
    concat_strings,
    string_match_rows,
    string_replace_rows,
)
from dataframe.text.functions import text_function
from dataframe.kernels.binary import integer_is_in
from dataframe.kernels.replace import replace_values
from dataframe.kernels.list import nested_op
from dataframe.kernels.list_transforms import list_concat
from dataframe.kernels.list_reductions import list_match
from dataframe.kernels.list_sets import list_set
from dataframe.kernels.list_vector import (
    list_product,
    vector_fold,
)
from dataframe.list_arithmetic import list_arithmetic
from dataframe.list_eval import list_eval
from dataframe.rolling_agg import rolling_agg
from dataframe.storage.nested import ListColumn, StructColumn
from dataframe.kernels.cast import cast_series
from .categorical import (
    decode,
    encode,
    gather,
    recode,
)
from .binding import BoundExpr, bind, op_name, ROWS, AGGREGATE, SCALAR
from .window import window_op, interpolate_by_op, rolling_by_op, ewm_by_op
from .window_range import range_frame_op
from dataframe.kernels.fusion import fused
from dataframe.kernels.temporal import dt_op, temporal_binary
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import (
    Column,
    _append_bits,
    _copy_validity,
    _count_valid,
)
from dataframe.storage.string import StringColumn, StringBuilder
from dataframe.text.predicates import _flip
from .series import Series
from .sequence import call_function, extreme_row, select_sequence
from dataframe.kernels.binary import (
    binary,
    unary,
    choose,
    _choice_chunk_input,
    fit_mask,
    math_unary,
    arctan2_series,
)
from dataframe.aggregation.reducer import Reducer, _sum_bools, _variance_blocks
from dataframe.aggregation.ungrouped import distinct_count, distinct_counts
from dataframe.kernels.nested_keys import nested_key_supported
from .trace import trace_path
from .udf import BATCH_ELEMENTWISE
from .parallel import Job, Rounds, partitions, run_jobs, worker_count
from dataframe.kernels.group_rows import (
    GroupRows,
    ROW_INDEX,
    WIDE_ROW_INDEX,
    consecutive_group_rows,
    group_ids,
    group_rows_from_ids,
    write_by_groups,
)
from dataframe.storage.allocation import huge_uninit
from std.collections import Dict, Optional
from std.memory import ArcPointer, Pointer
from std.math import isnan
from std.utils.numerics import inf
from std.sys import size_of


# Rows below which a fused expression copies chunked Float64 sources into
# one contiguous buffer first. Swept on 2026-09-25 with the overall benchmark
# (32 threads, best of 7, two rounds, arithmetic_chain / nullable_compare):
# the copy won at 100k rows (0.68 vs 0.89 ms, 0.42 vs 0.56 ms) and chunk
# windows won from 250k up (1.24 vs 1.39 ms, 0.69 vs 1.09 ms), widening to
# 3-4x at 1M. The old 2,000,000 was chosen without a sweep and cost 1M-row
# expressions 3x.
comptime FUSED_CONTIGUOUS_ROWS = 200_000


def _implodes_codes(bound: BoundExpr, index: Int) -> Bool:
    """Whether node `index` implodes a categorical as it is stored: its
    lists hold the categorical, not its strings."""
    if bound.expr._nodes[index].op != IMPLODE:
        return False
    try:
        return bound.dtypes[index].inner().is_categorical()
    except:
        return False


def _reads_codes_only(bound: BoundExpr, column: Int) -> Bool:
    """Whether every node reading the column node at `column` reads only
    a categorical's codes (`cat().physical()`), so the column need not be
    decoded to its labels."""
    var read = False
    for j in range(len(bound.expr._nodes)):
        ref node = bound.expr._nodes[j]
        if node.left == column:
            if node.op != CAT_PHYSICAL and not _implodes_codes(bound, j):
                return False
            read = True
        elif node.right == column or node.extra == column:
            return False
    return read


def _numeric_literal(node: Node) raises -> Series:
    """A one-row column for an Int/Float literal of its tagged type."""
    if len(node.dtypes) == 0:
        if node.op == LIT_INT:
            return Series("", Column[Int64]([node.integer]))
        return Series("", Column[Float64]([node.floating]))
    var dtype = node.dtypes[0].value()
    if dtype == DataType.UINT128:
        return Series(
            "", Column[UInt128]([literal_int128(node).cast[DType.uint128]()])
        )
    if dtype == DataType.INT128 or (
        dtype.is_decimal() and dtype.decimal_width() == 128
    ):
        # Internal bound decimal literals carry the low word in integer and
        # the signed high word in text2, without floating conversion.
        var high = Int64(atol(node.text2)) if node.text2 else (
            Int64(-1) if node.integer < 0 else Int64(0)
        )
        var raw = (Int128(high) << 64) | Int128(
            node.integer.cast[DType.uint64]()
        )
        return Series("", Column[Int128]([raw])).with_dtype(dtype)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if dtype == DataType.of(D) or (
            (dtype.is_temporal() or dtype.is_decimal())
            and dtype.physical() == DataType.of(D)
        ):
            comptime if D.is_floating_point():
                return Series("", Column[Scalar[D]]([node.floating.cast[D]()]))
            else:
                var result = Series(
                    "", Column[Scalar[D]]([node.integer.cast[D]()])
                )
                if dtype.is_temporal() or dtype.is_decimal():
                    return result.with_dtype(dtype)
                return result^
    raise Error("Unsupported literal dtype " + node.text)


def _empty(dtype: DataType) raises -> Series:
    # Inside an expression a categorical is carried as its strings (#106).
    if dtype.is_categorical():
        return Series.full_null("", DataType.STRING, 0)
    return Series.full_null("", dtype, 0)


def _field_output(bound: BoundExpr, index: Int) -> Bool:
    """Seed Struct fields/direct List GET and primitive identity-cast chains."""
    var current = index
    while bound.expr._nodes[current].op == CAST:
        var child = bound.expr._nodes[current].left
        if (
            child < 0
            or bound.dtypes[current].is_nested()
            or bound.dtypes[current] != bound.dtypes[child]
        ):
            return False
        current = child
    ref node = bound.expr._nodes[current]
    if node.op == STRUCT_FIELD:
        return True
    return (
        node.op == LIST_GET
        and node.left >= 0
        and bound.expr._nodes[node.left].op == COL
        and not bound.dtypes[current].is_nested()
        and not bound.dtypes[current].is_categorical()
    )


def _empty_output(
    bound: BoundExpr, columns: List[Series], index: Int
) raises -> Series:
    """Seed Struct/field identity outputs without evaluating payloads.

    A dtype describes names and logical types, but does not contain Arrow
    application metadata. Follow only operations that preserve field owners;
    computed fields start with fresh metadata, as their evaluated kernels do.
    """
    ref node = bound.expr._nodes[index]
    if node.op == COL and bound.sources[index] >= 0:
        ref column = columns[bound.sources[index]]
        if column.dtype() == bound.dtypes[index]:
            return column.slice(0, 0).rename("")
    # Value selections preserve source field owners even when no partition
    # is evaluated. Position/count-generating sequences create fresh fields.
    if node.left >= 0 and bound.dtypes[index] == bound.dtypes[node.left]:
        if node.op == SHIFT or (
            is_sequence(node.op)
            and node.op
            not in [
                INT_RANGE,
                EXPR_ARG_SORT,
                EXPR_UNIQUE_COUNTS,
                EXPR_HIST,
                EXPR_SEARCH_SORTED,
            ]
        ):
            return _empty_output(bound, columns, node.left)
    if node.op == IMPLODE:
        var inner = bound.dtypes[index].inner()
        var child = Series.full_null(
            "item", inner, 0
        ) if inner.is_categorical() else _empty_output(
            bound, columns, node.left
        ).rename(
            "item"
        )
        return Series("", ListColumn([Int64(0)], child^))
    if node.op == CAST and bound.dtypes[index] == bound.dtypes[node.left]:
        return _empty_output(bound, columns, node.left)
    if (
        node.op == LIST_GET
        and node.left >= 0
        and bound.expr._nodes[node.left].op == COL
        and not bound.dtypes[index].is_nested()
        and not bound.dtypes[index].is_categorical()
    ):
        var parent = _empty_output(bound, columns, node.left)
        return parent.list_column().child().slice(0, 0).rename("")
    if node.op == STRUCT_FIELD:
        var parent = _empty_output(bound, columns, node.left)
        var field = parent.struct_column().field(node.text).rename("")
        return decode(field) if field.dtype().is_categorical() else field^
    if node.op == STRUCT_PACK:
        var names = struct_pack_names(node)
        var children = node_children(node)
        var fields = List[Series](capacity=len(children))
        for field in range(len(children)):
            var value = _empty_output(bound, columns, children[field])
            if bound.dtypes[children[field]].is_categorical():
                value = cast_series(
                    value, bound.dtypes[children[field]], True, 0, List[Bool]()
                )
            fields.append(value.rename(names[field]))
        return Series("", StructColumn(fields^))
    return _empty(bound.dtypes[index])


def _implode_state_origin(bound: BoundExpr, index: Int) -> Int:
    """Prepared IMPLODE state behind metadata-preserving identity aliases."""
    var current = index
    while bound.expr._nodes[current].op == CAST:
        var child = bound.expr._nodes[current].left
        if child < 0 or bound.dtypes[current] != bound.dtypes[child]:
            return -1
        current = child
    var state = current
    # OVER may already contain an aligned list state. Follow only its original
    # IMPLODE/identity ancestry, not unrelated List-valued computations.
    while bound.expr._nodes[current].op == OVER:
        current = bound.expr._nodes[current].left
        while bound.expr._nodes[current].op == CAST:
            var child = bound.expr._nodes[current].left
            if child < 0 or bound.dtypes[current] != bound.dtypes[child]:
                return -1
            current = child
    return state if bound.expr._nodes[current].op == IMPLODE else -1


def _output_seed(
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    index: Int,
) raises -> Series:
    """Retain prepared List child metadata without evaluating new payloads."""
    var state = _implode_state_origin(bound, index)
    if state >= 0 and states[state].dtype() == bound.dtypes[index]:
        return states[state].slice(0, 0).rename("")
    var source = identity_column_source(bound, index)
    if source >= 0 and columns[source].dtype() == bound.dtypes[index]:
        return columns[source].slice(0, 0).rename("")
    if bound.dtypes[index].is_struct() or _field_output(bound, index):
        return _empty_output(bound, columns, index)
    return _empty(bound.dtypes[index])


def _binary_op[
    width: Int
](op: Int, left: Series, right: Series, mask: List[Bool]) raises -> Series:
    """Map a runtime opcode to its compile-time specialized kernel. A
    constant operand (`Series.is_constant`) enters the kernel as its one
    value, as a literal does, so it is never written out; two constants
    make a constant."""
    var left_constant = left.is_constant() and len(left) > 1
    var right_constant = right.is_constant() and len(right) > 1
    if left_constant or right_constant:
        var n = max(len(left), len(right))
        var scalar_left = left_constant or len(left) == 1
        var scalar_right = right_constant or len(right) == 1
        if scalar_left and scalar_right:
            if len(mask) == 0:
                var one = _binary_kernel[width](
                    op,
                    left._constant_resized(1) if left_constant else left.copy(),
                    right._constant_resized(1) if right_constant else (
                        right.copy()
                    ),
                    mask,
                )
                return one._broadcast(n) if len(one) == 1 else one^
        elif left_constant and len(right) == len(left):
            return _binary_kernel[width](
                op, left._constant_resized(1), right, mask
            )
        elif right_constant and len(right) == len(left):
            return _binary_kernel[width](
                op, left, right._constant_resized(1), mask
            )
    return _binary_kernel[width](op, left, right, mask)


def _binary_kernel[
    width: Int
](op: Int, left: Series, right: Series, mask: List[Bool]) raises -> Series:
    """Map a runtime opcode to its compile-time specialized kernel."""
    if op == ADD:
        return binary[ADD, width](left, right, mask)
    if op == SUB:
        return binary[SUB, width](left, right, mask)
    if op == MUL:
        return binary[MUL, width](left, right, mask)
    if op == DIV:
        return binary[DIV, width](left, right, mask)
    if op == FLOORDIV:
        return binary[FLOORDIV, width](left, right, mask)
    if op == MOD:
        return binary[MOD, width](left, right, mask)
    if op == POW:
        return binary[POW, width](left, right, mask)
    if op == CLIP_LOW:
        return binary[CLIP_LOW, width](left, right, mask)
    if op == CLIP_HIGH:
        return binary[CLIP_HIGH, width](left, right, mask)
    if op == GT:
        return binary[GT, width](left, right, mask)
    if op == LT:
        return binary[LT, width](left, right, mask)
    if op == GE:
        return binary[GE, width](left, right, mask)
    if op == LE:
        return binary[LE, width](left, right, mask)
    if op == EQ:
        return binary[EQ, width](left, right, mask)
    if op == NE:
        return binary[NE, width](left, right, mask)
    if op == EQ_MISSING:
        return binary[EQ_MISSING, width](left, right, mask)
    if op == NE_MISSING:
        return binary[NE_MISSING, width](left, right, mask)
    if op == AND:
        return binary[AND, width](left, right, mask)
    if op == OR:
        return binary[OR, width](left, right, mask)
    if op == XOR:
        return binary[XOR, width](left, right, mask)
    if op == FILL_NULL:
        return binary[FILL_NULL, width](left, right, mask)
    if op == FILL_NAN:
        return binary[FILL_NAN, width](left, right, mask)
    if op == KEEP_NULLS:
        return binary[KEEP_NULLS, width](left, right, mask)
    raise Error("Unsupported binary expression node")


def _logical(values: Series, dtype: DataType) raises -> Series:
    """A kernel's output under its bound decimal type: decimal kernels tag
    their results with the physical storage type, and a cast to Float64
    must read the scale."""
    if dtype.is_decimal() and values.dtype() != dtype:
        return values.with_dtype(dtype)
    return values.copy()


def _unary_op[
    width: Int
](op: Int, input: Series, integer: Int64, mask: List[Bool]) raises -> Series:
    if op == NEG:
        return unary[NEG, width](input, integer, mask)
    if op == ABS:
        return unary[ABS, width](input, integer, mask)
    if op == SQRT:
        return unary[SQRT, width](input, integer, mask)
    if op == EXP:
        return unary[EXP, width](input, integer, mask)
    if op == LOG:
        return unary[LOG, width](input, integer, mask)
    if op == FLOOR:
        return unary[FLOOR, width](input, integer, mask)
    if op == CEIL:
        return unary[CEIL, width](input, integer, mask)
    if op == ROUND:
        return unary[ROUND, width](input, integer, mask)
    if op == NOT:
        return unary[NOT, width](input, integer, mask)
    if op == IS_NULL:
        return unary[IS_NULL, width](input, integer, mask)
    if op == IS_NOT_NULL:
        return unary[IS_NOT_NULL, width](input, integer, mask)
    if op == IS_NAN:
        return unary[IS_NAN, width](input, integer, mask)
    if op == IS_NOT_NAN:
        return unary[IS_NOT_NAN, width](input, integer, mask)
    if op == IS_FINITE:
        return unary[IS_FINITE, width](input, integer, mask)
    if op == IS_INFINITE:
        return unary[IS_INFINITE, width](input, integer, mask)
    raise Error("Unsupported unary expression node")


def _eval[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    index: Int,
    offset: Int,
    length: Int,
    grouped: Bool,
    mask: List[Bool],
) raises -> Series:
    """Evaluate one node for rows [offset, offset + length).

    Returns `length` values, or one value for scalar results that callers
    broadcast. Aggregate nodes read precomputed states instead of recursing.
    `mask` (empty means all rows) marks rows whose result can be observed;
    conditional branches narrow it so unselected rows never raise.
    """
    ref node = bound.expr._nodes[index]
    if node.op == _SCALAR_SOURCE:
        var value = columns[bound.sources[index]].copy()
        return (
            value.cast(bound.dtypes[index]) if value.dtype()
            != bound.dtypes[index] else value^
        )
    if node.op == COL:
        return columns[bound.sources[index]].slice(offset, length)
    if node.op == LIT_INT or node.op == LIT_FLOAT:
        return _numeric_literal(node)
    if node.op == LIT_BOOL:
        return Series("", BoolColumn([Bool(node.integer)]))
    if node.op == LIT_STRING:
        return Series("", StringColumn([node.text]))
    if node.op == LIT_NULL:
        var dtype = node.dtypes[0].value()
        return Series.full_null(
            "", DataType.STRING if dtype.is_categorical() else dtype, 1
        )
    if is_window(node.op) or node.op == OVER:
        return aggregates[index].slice(offset, length)
    if is_reduction(node.op):
        # One value per group; a constant's reduction is one value for
        # every group.
        if grouped and bound.shapes[index] != SCALAR:
            return aggregates[index].slice(offset, length)
        return aggregates[index].copy()
    if node.op == WHEN:
        return _conditional[width](
            bound, columns, aggregates, index, offset, length, grouped, mask
        )
    if node.op == STRUCT_PACK:
        return _pack_struct[width](
            bound, columns, aggregates, index, offset, length, grouped, mask
        )
    if is_replace(node.op):
        return _replace_batch[width](
            bound, columns, aggregates, index, offset, length, grouped, mask
        )
    if node.op == HORIZONTAL:
        return _horizontal[width](
            bound, columns, aggregates, index, offset, length, grouped, mask
        )
    if node.op == HORIZONTAL_ARGS:
        raise Error("horizontal inputs are evaluated by their reduction")
    if bound.fusible[index] and node.left >= 0:
        return fused[width](bound, columns, index, offset, length)
    if (
        (
            node.op == EQ
            or node.op == NE
            or node.op == LT
            or node.op == LE
            or node.op == GT
            or node.op == GE
        )
        and node.left >= 0
        and node.right >= 0
    ):
        # A comparison of a dictionary-coded String column with a string
        # literal, inside a batch (a streamed reduction's predicate):
        # compared once per dictionary value, then spread by code.
        var coded = _coded_compare[width](bound, columns, index, offset, length)
        if coded:
            return coded.take()
    var left = _eval[width](
        bound, columns, aggregates, node.left, offset, length, grouped, mask
    )
    if is_dt_op(node.op):
        return dt_op(
            node,
            left,
            bound.dtypes[node.left],
            fit_mask(mask, len(left)),
        )
    if node.op == CAST:
        # Categoricals are carried as strings inside an expression and
        # encoded once the whole result is assembled (see evaluate).
        if node.dtypes[0].value().is_categorical():
            var labels = cast_series(
                left,
                DataType.STRING,
                node.integer == 1,
                bound.first_row + offset if len(left) == length else 0,
                List[Bool](),
            )
            var target = node.dtypes[0].value()
            if target.has_dictionary():
                # A label the target's dictionary lacks (an enum's fixed
                # categories) raises when strict and is null otherwise.
                return decode(recode(labels, target, node.integer == 1))
            return labels^
        # Kernel outputs carry physical tags; restore the bound logical type.
        if (
            bound.dtypes[node.left] != left.dtype()
            and not bound.dtypes[node.left].is_categorical()
        ):
            left = left.with_dtype(bound.dtypes[node.left])
        var observed = fit_mask(mask, len(left))
        # A scalar input is observed if any row is; its offset is not a row.
        return cast_series(
            left,
            node.dtypes[0].value(),
            node.integer == 1,
            bound.first_row + offset if len(left) == length else 0,
            observed.copy() if len(observed) == len(left) else List[Bool](),
        )
    if node.op == INT_IS_IN:
        return integer_is_in(left, node.text)
    if node.op == CAT_PHYSICAL:
        ref categorical = node.dtypes[0].value()
        # The codes are the storage: the same buffers, retyped. A column
        # read as labels on this route takes their codes in the column's
        # dictionary, which binding recorded.
        var codes = left.copy() if left.dtype().is_categorical() else recode(
            left, categorical
        )
        return codes.with_dtype(codes.dtype().code_type())
    if node.op == CAT_LABELS:
        ref categorical = node.dtypes[0].value()
        var codes = cast_series(
            left, categorical.code_type(), True, 0, List[Bool]()
        )
        return decode(codes.with_dtype(categorical))
    if is_string_op(node.op):
        return string_op(node, left, bound._regex(index))
    if is_text_function(node.op):
        return text_function(node, left, bound._regex(index))
    if is_bin_op(node.op):
        if node.op == BIN_CONTAINS:
            return binary_predicate(left, 0, node.text)
        if node.op == BIN_STARTS_WITH:
            return binary_predicate(left, 1, node.text)
        if node.op == BIN_ENDS_WITH:
            return binary_predicate(left, 2, node.text)
        if node.op == BIN_SIZE:
            return binary_size(left, node.text)
        if node.op == BIN_SLICE:
            return binary_slice(left, Int(node.integer), node.min_count)
        if node.op == BIN_GET:
            return binary_get(left, Int(node.integer), node.min_count == 1)
        if node.op == BIN_ENCODE:
            return binary_encode(left, node.text == "hex")
        return binary_decode(left, node.text == "hex", node.integer == 1)
    if node.op == LIST_CONCAT or is_list_set(node.op):
        var operands = List[Series]()
        operands.append(left^)
        if node.right >= 0:
            operands.append(
                _eval[width](
                    bound,
                    columns,
                    aggregates,
                    node.right,
                    offset,
                    length,
                    grouped,
                    mask,
                )
            )
        if is_list_set(node.op):
            return list_set(operands, bound.dtypes[index], node.op)
        return list_concat(
            operands, bound.dtypes[index], whole_last=node.integer == 1
        )
    if node.op == LIST_EVAL:
        var value = list_eval(left, node, bound.dtypes[index])
        return decode(value) if value.dtype().is_categorical() else value^
    if node.op == LIST_COUNT_MATCHES or node.op == LIST_HAS:
        var item = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        return list_match(left, item, node.op)
    if node.op == ARR_FROM_LIST:
        return left.with_dtype(bound.dtypes[index])
    if node.op == LIST_PRODUCT or node.op == VECTOR_FOLD:
        var right = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        if node.op == LIST_PRODUCT:
            return list_product(
                left, right, bound.dtypes[index].inner(), "arr.dot"
            )
        return vector_fold(
            left,
            right,
            Int(node.integer),
            node.min_count == 1,
            bound.dtypes[index],
        )
    if is_nested_op(node.op):
        var value = nested_op(
            node, left, bound.dtypes[node.left], bound._regex(index)
        )
        return decode(value) if value.dtype().is_categorical() else value^
    if node.op == HASH:
        return hash_values(left, UInt64(node.integer))
    if node.op == REPEAT_BY:
        var counts = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        return repeat_by(
            left, counts, fit_mask(mask, max(len(left), len(counts)))
        )
    if node.op == STR_MATCH_ROWS or node.op == STR_REPLACE_ROWS:
        var other = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        if node.op == STR_MATCH_ROWS:
            return string_match_rows(left, other, Int(node.integer))
        return string_replace_rows(
            left, other, node.text, node.min_count == 1, Int(node.integer)
        )
    if node.op == IS_CLOSE:
        var other = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        return is_close(
            _logical(left, bound.dtypes[node.left]),
            _logical(other, bound.dtypes[node.right]),
            node.floating,
            _bits_float(node.text),
            node.integer != 0,
        )
    if is_bitwise(node.op):
        if node.right < 0:
            return bitwise_unary(node.op, left, fit_mask(mask, len(left)))
        var amounts = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        return bitwise_binary(node.op, left, amounts, mask)
    if node.right < 0:
        if is_math(node.op):
            return math_unary[width](
                node.op, _logical(left, bound.dtypes[node.left]), node.floating
            )
        return _unary_op[width](
            node.op,
            _logical(left, bound.dtypes[node.left]),
            node.integer,
            mask,
        )
    var right = _eval[width](
        bound, columns, aggregates, node.right, offset, length, grouped, mask
    )
    if node.op == STR_CONCAT:
        return concat_strings(left, right, node.text, node.integer == 1)
    if node.op == ARCTAN2:
        return arctan2_series(
            _logical(left, bound.dtypes[node.left]),
            _logical(right, bound.dtypes[node.right]),
            bound.dtypes[index],
        )
    var left_type = bound.dtypes[node.left]
    var right_type = bound.dtypes[node.right]
    # A fill picks whole lists, row by row; it is not arithmetic on their
    # elements.
    if bound.dtypes[index].is_list_like() and node.op != FILL_NULL:
        return list_arithmetic(
            node.op,
            _logical(left, left_type),
            _logical(right, right_type),
            mask,
        ).with_dtype(bound.dtypes[index])
    if (left_type.is_temporal() or right_type.is_temporal()) and (
        node.op == ADD
        or node.op == SUB
        or node.op == MUL
        or node.op == FLOORDIV
    ):
        return temporal_binary(
            node.op,
            left,
            right,
            left_type,
            right_type,
            bound.dtypes[index],
            mask,
        )
    if node.op == QUOTIENT or node.op == REMAINDER:
        return truncated_division(
            node.op,
            _logical(left, left_type),
            _logical(right, right_type),
            mask,
        )
    return _binary_op[width](node.op, left, right, mask)


def _replace_batch[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    index: Int,
    offset: Int,
    length: Int,
    grouped: Bool,
    mask: List[Bool],
) raises -> Series:
    """A REPLACE node's rows: a slice of the result `evaluate` made for
    every row before the batches (`_replace_rows`), or, for a caller that
    feeds batches itself, the node over this batch alone."""
    if index < len(aggregates) and len(aggregates[index]) >= max(
        1, offset + length
    ):
        return aggregates[index].slice(offset, length)
    ref node = bound.expr._nodes[index]
    var input = _eval[width](
        bound, columns, aggregates, node.left, offset, length, grouped, mask
    )
    var default = Optional[Series]()
    if node.right >= 0:
        var given = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            grouped,
            mask,
        )
        if len(input) == 1 and len(given) > 1:
            input = input._broadcast(len(given))
        default = given^
    return replace_values(
        node, input, bound.dtypes[node.left], bound.dtypes[index], default, 1
    )


def _replace_rows[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    grouped: Bool,
) raises -> Series:
    """A row-valued REPLACE node over every row at once, so that its old
    values are cast and hashed once and probed by every worker (#789)."""
    ref node = bound.expr._nodes[index]
    var input = _full[width](
        bound, columns, states, node.left, height, batch_size, grouped
    )
    var default = Optional[Series]()
    if node.right >= 0:
        if grouped or bound.shapes[node.right] == ROWS:
            default = _full[width](
                bound, columns, states, node.right, height, batch_size, grouped
            )
        else:
            default = _batch[width](
                bound, columns, states, node.right, 0, 1, False
            )
    return replace_values(
        node, input, bound.dtypes[node.left], bound.dtypes[index], default, 0
    )


def _pack_struct[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    index: Int,
    offset: Int,
    length: Int,
    grouped: Bool,
    mask: List[Bool],
) raises -> Series:
    """Evaluate every field of a STRUCT_PACK node and pack them; scalar
    fields broadcast to the batch."""
    ref node = bound.expr._nodes[index]
    var shape = bound.shapes[index]
    var size = (
        length if shape == ROWS or (grouped and shape == AGGREGATE) else 1
    )
    var names = struct_pack_names(node)
    var children = node_children(node)
    var fields = List[Series](capacity=len(children))
    for k in range(len(children)):
        var value = _eval[width](
            bound,
            columns,
            aggregates,
            children[k],
            offset,
            length,
            grouped,
            mask,
        )
        if len(value) != size:
            if len(value) != 1:
                raise Error("struct field length mismatch")
            value = value._broadcast(size)
        # Kernel outputs carry physical tags; restore the bound logical type.
        if value.dtype() != bound.dtypes[children[k]]:
            if bound.dtypes[children[k]].is_categorical():
                value = cast_series(
                    value, bound.dtypes[children[k]], True, 0, List[Bool]()
                )
            else:
                value = value.with_dtype(bound.dtypes[children[k]])
        fields.append(value.rename(names[k]))
    return Series("", StructColumn(fields^))


def _horizontal[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    index: Int,
    offset: Int,
    length: Int,
    grouped: Bool,
    mask: List[Bool],
) raises -> Series:
    """Evaluate a horizontal reduction's inputs and reduce them row-wise
    (see horizontal.mojo); one-row inputs broadcast."""
    ref node = bound.expr._nodes[index]
    var inputs = List[Series]()
    for child in horizontal_inputs(bound.expr._nodes, index):
        var value = _eval[width](
            bound, columns, aggregates, child, offset, length, grouped, mask
        )
        # Kernel outputs carry physical tags; restore the bound logical type.
        if value.dtype() != bound.dtypes[child]:
            value = value.with_dtype(bound.dtypes[child])
        inputs.append(value^)
    var result = horizontal(
        Int(node.integer),
        node.min_count != 0,
        inputs^,
        bound.dtypes[node.left],
        bound.dtypes[index],
        offset,
        length,
        mask,
    )
    if result.dtype() != bound.dtypes[index]:
        result = result.with_dtype(bound.dtypes[index])
    return result^


def _implode[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    node: Node,
    height: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    group_count: Int,
) raises -> Series:
    """One list per group (or one list of every row): the input rows in
    input order, nulls included. A bare categorical column is imploded as
    it is stored, codes and dictionary, as binding types it."""
    var input: Series
    var source = bound.sources[node.left]
    var kept = _reduction_input(bound, node)
    if (
        kept.is_categorical()
        and source >= 0
        and columns[source].dtype().is_categorical()
        and len(columns[source]) == height
    ):
        input = columns[source].copy()
    else:
        input = _full[width](
            bound,
            columns,
            states,
            node.left,
            height,
            batch_size,
            False,
        )
        if kept.is_categorical() and not input.dtype().is_categorical():
            # The column was decoded for another reader of it.
            input = cast_series(input, kept, True, 0, List[Bool]())
        elif input.dtype() != kept:
            input = input.with_dtype(kept)
    if not grouped:
        var offsets = List[Int64](capacity=2)
        offsets.append(0)
        offsets.append(Int64(height))
        return Series("", ListColumn(offsets^, input.rename("item")))
    var counts = List[Int](length=group_count, fill=0)
    for g in groups:
        counts[g] += 1
    var offsets = List[Int64](capacity=group_count + 1)
    var starts = List[Int](capacity=group_count)
    var total = 0
    offsets.append(0)
    for g in range(group_count):
        starts.append(total)
        total += counts[g]
        offsets.append(Int64(total))
    var order = List[Int](length=height, fill=0)
    for row in range(height):
        var g = groups[row]
        order[starts[g]] = row
        starts[g] += 1
    return Series("", ListColumn(offsets^, input.take(order).rename("item")))


@no_inline
def _conditional_bool_host(column: BoolColumn) -> Bool:
    if not column._data.on_host() or not column._bits.on_host():
        return False
    var offset = column._offset
    var count = len(column)
    if offset < 0 or count < 0:
        return False
    var required = offset // 8 + count // 8 + (offset % 8 + count % 8 + 7) // 8
    return required <= len(column._data[]) and (
        len(column._bits[]) == 0 or required <= len(column._bits[])
    )


@no_inline
def _conditional_original_host(
    input: Series, required: Int, broadcast_or_prefix: Bool
) -> Bool:
    # Never consult the cache. This also validates the exact boundaries
    # Series.slice would use, before _BoolInput traverses original arrays.
    if input.dtype() != DataType.BOOL or required < 0:
        return False
    var total = 0
    if input.is_chunked():
        ref chunks = input._chunked.value()[]
        if len(chunks.arrays) == 0 or len(chunks.arrays) != len(chunks.ends):
            return False
        for i in range(len(chunks.arrays)):
            ref array = chunks.arrays[i]
            if not array.isa[BoolColumn]():
                return False
            ref column = array[BoolColumn]
            if not _conditional_bool_host(column):
                return False
            var count = len(column)
            if count > Int.max - total:
                return False
            total += count
            if chunks.ends[i] != total:
                return False
    else:
        if not input._data.isa[BoolColumn]():
            return False
        ref column = input._data[BoolColumn]
        if not _conditional_bool_host(column):
            return False
        total = len(column)
    return (total == 1 or total >= required) if broadcast_or_prefix else (
        total == required
    )


@fieldwise_init
struct _ConditionalFlags(Copyable, Sized):
    # Flat columns own their two bitmap buffers directly. Only streamed
    # inputs retain a Series owner for every original physical array.
    var column: BoolColumn
    var actual_length: Int
    var owner: Optional[Series]
    var stream_mode: Bool

    def __len__(self) -> Int:
        return self.actual_length


def _conditional_flat_flags(input: Series) raises -> _ConditionalFlags:
    # Preserve extraction before branch evaluation, including zero rows.
    # Capture the adapted column length: a ready cache can differ from the
    # original arrays, and NORMAL preparation must use that actual cache.
    var column = input._data[BoolColumn].copy()
    var actual_length = len(column)
    return _ConditionalFlags(column^, actual_length, None, False)


def _conditional_stream_flags(input: Series) -> _ConditionalFlags:
    # Admission has checked all arrays. Read the original first array,
    # never a separate representative variant or a published merge.
    var column = (
        input._chunked.value()[]
        .arrays[0][BoolColumn]
        .copy() if input.is_chunked() else input._data[BoolColumn]
        .copy()
    )
    return _ConditionalFlags(column^, len(input), Optional(input.copy()), True)


@no_inline
def _prepare_conditional_flags(
    input: Series, required: Int
) raises -> _ConditionalFlags:
    if input.is_chunked():
        if input._chunked.value()[].cache[].state.load() == 2:
            return _conditional_flat_flags(input.rechunk())
        if _conditional_original_host(input, required, True):
            return _conditional_stream_flags(input)
    var legacy = input.rechunk() if input.is_chunked() else input.copy()
    return _conditional_flat_flags(legacy)


@no_inline
def _original_conditional_flags(
    input: Series, height: Int
) -> Optional[_ConditionalFlags]:
    # For _whole lookup only: ignore even a published cache and stream flat
    # originals too. A decline must run the original _rows evaluation.
    if not _conditional_original_host(input, height, False):
        return None
    return Optional(_conditional_stream_flags(input))


@no_inline
def _evaluated_whole_conditional_flags(
    input: Series, height: Int
) raises -> Optional[_ConditionalFlags]:
    # After ORIGINAL _rows has run: retain old merge-before-length/type-check
    # fallback. Do not send a non-Bool result to the normal typed extractor.
    if input.is_chunked():
        if input._chunked.value()[].cache[].state.load() != 2:
            if _conditional_original_host(input, height, False):
                return Optional(_conditional_stream_flags(input))
    var legacy = input.rechunk() if input.is_chunked() else input.copy()
    if len(legacy) != height or not legacy._data.isa[BoolColumn]():
        return None
    return Optional(_conditional_flat_flags(legacy))


def _selection_masks(
    flags: _ConditionalFlags,
    active: List[Bool],
    mut selected: List[Bool],
    mut then_mask: List[Bool],
    mut other_mask: List[Bool],
):
    if not flags.stream_mode:
        _selection_masks(flags.column, active, selected, then_mask, other_mask)
        return
    var source = _BoolInput(flags.owner.value())
    var size = len(selected)
    var out_selected = selected.unsafe_ptr()
    var out_then = then_mask.unsafe_ptr()
    var out_other = other_mask.unsafe_ptr()
    var observed = active.unsafe_ptr()
    var any_active = len(active) == 0
    if source.scalar:
        var take = source.column._valid(0) and source.column._get(0)
        for row in range(size):
            var seen = any_active or observed[unsafe_offset=row]
            out_selected[unsafe_offset=row] = take
            out_then[unsafe_offset=row] = seen and take
            out_other[unsafe_offset=row] = seen and not take
        return
    var row = 0
    while row < size:
        var span = source.available(size - row)
        var data = source.column._data[].unsafe_ptr()
        var valid = source.column._bits[].unsafe_ptr()
        var nulls = len(source.column._bits[]) > 0
        var bit = source.column._offset + source.row
        var relative = 0
        while relative < span:
            var at = bit + relative
            var byte = data[unsafe_offset=at >> 3]
            if nulls:
                byte &= valid[unsafe_offset=at >> 3]
            var word = Int(byte) >> (at & 7)
            var count = min(8 - (at & 7), span - relative)
            for lane in range(count):
                var out_row = row + relative + lane
                var take = (word >> lane) & 1 == 1
                var seen = any_active or observed[unsafe_offset=out_row]
                out_selected[unsafe_offset=out_row] = take
                out_then[unsafe_offset=out_row] = seen and take
                out_other[unsafe_offset=out_row] = seen and not take
            relative += count
        source.advance(span)
        row += span


@always_inline
def _conditional_truth_byte(
    data: Pointer[UInt8, _],
    data_bytes: Int,
    valid: Pointer[UInt8, _],
    valid_bytes: Int,
    bit: Int,
    scalar: Bool,
    scalar_truth: UInt8,
) -> UInt8:
    if scalar:
        return scalar_truth
    var truth = _byte_from(data, data_bytes, bit)
    if valid_bytes > 0:
        truth &= _byte_from(valid, valid_bytes, bit)
    return truth


def _and_validity(
    flags: _ConditionalFlags, bits: _BufferData[UInt8], base: Int, size: Int
) -> List[UInt8]:
    if not flags.stream_mode:
        return _and_validity(flags.column, bits, base, size)
    # Keep eager own-buffer host access before any zero-row shortcut.
    var own = bits.unsafe_ptr()
    var own_bytes = len(bits)
    var out = List[UInt8](length=(base + size + 7) // 8, fill=0)
    var source = _BoolInput(flags.owner.value())
    var scalar_truth = UInt8(0)
    if source.scalar and size > 0:
        if source.column._valid(0) and source.column._get(0):
            scalar_truth = 255
    var row = 0
    while row < size:
        var span = source.available(size - row)
        var data = source.column._data[].unsafe_ptr()
        var data_bytes = len(source.column._data[])
        var valid = source.column._bits[].unsafe_ptr()
        var valid_bytes = len(source.column._bits[])
        var bit = source.column._offset + source.row
        var relative = 0
        # A prior physical window may have written the prefix of this
        # destination byte. Complete only our nonoverlapping head bits.
        var head = min((8 - (base + row) % 8) % 8, span)
        if head > 0:
            var truth = _conditional_truth_byte(
                data,
                data_bytes,
                valid,
                valid_bytes,
                bit,
                source.scalar,
                scalar_truth,
            )
            if own_bytes > 0:
                truth &= _byte_from(own, own_bytes, base + row)
            _write_bitmap_byte(out, base + row, truth, head)
            relative = head
        # Complete destination bytes are fresh, not shared with a prior
        # window. Direct stores avoid a loop-carried masked OR.
        while relative + 8 <= span:
            var out_bit = base + row + relative
            var truth = _conditional_truth_byte(
                data,
                data_bytes,
                valid,
                valid_bytes,
                bit + relative,
                source.scalar,
                scalar_truth,
            )
            if own_bytes > 0:
                truth &= own[unsafe_offset=out_bit >> 3]
            out[out_bit >> 3] = truth
            relative += 8
        if relative < span:
            var out_bit = base + row + relative
            var truth = _conditional_truth_byte(
                data,
                data_bytes,
                valid,
                valid_bytes,
                bit + relative,
                source.scalar,
                scalar_truth,
            )
            if own_bytes > 0:
                truth &= _byte_from(own, own_bytes, out_bit)
            _write_bitmap_byte(out, out_bit, truth, span - relative)
        source.advance(span)
        row += span
    return out^


def _selection_masks(
    flags: BoolColumn,
    active: List[Bool],
    mut selected: List[Bool],
    mut then_mask: List[Bool],
    mut other_mask: List[Bool],
):
    """Fill the three row masks of a conditional from the predicate's
    bits: selected (true and valid), and the rows each branch may be
    observed on. A byte of the bitmap at a time, eight rows per read:
    three appends and three bit reads a row were most of a conditional's
    cost."""
    var size = len(selected)
    var out_selected = selected.unsafe_ptr()
    var out_then = then_mask.unsafe_ptr()
    var out_other = other_mask.unsafe_ptr()
    var observed = active.unsafe_ptr()
    var any_active = len(active) == 0
    if len(flags) == 1:
        var take = flags._valid(0) and flags._get(0)
        for i in range(size):
            var seen = any_active or observed[unsafe_offset=i]
            out_selected[unsafe_offset=i] = take
            out_then[unsafe_offset=i] = seen and take
            out_other[unsafe_offset=i] = seen and not take
        return
    var data = flags._data[].unsafe_ptr()
    var valid = flags._bits[].unsafe_ptr()
    var nulls = len(flags._bits[]) > 0
    var bit = flags._offset
    var i = 0
    while i < size:
        # The bits of this row's byte, aligned so this row is bit 0.
        var at = bit + i
        var byte = data[unsafe_offset=at >> 3]
        if nulls:
            byte &= valid[unsafe_offset=at >> 3]
        var word = Int(byte) >> (at & 7)
        var run = min(8 - (at & 7), size - i)
        for r in range(run):
            var take = (word >> r) & 1 == 1
            var seen = any_active or observed[unsafe_offset=i + r]
            out_selected[unsafe_offset=i + r] = take
            out_then[unsafe_offset=i + r] = seen and take
            out_other[unsafe_offset=i + r] = seen and not take
        i += run


def _every_row(mask: List[Bool]) -> Bool:
    """Whether an evaluation mask observes every row: empty, or all true
    (`fit_mask` broadcasts a one-row mask to every row)."""
    for active in mask:
        if not active:
            return False
    return True


def _null_otherwise(bound: BoundExpr, index: Int) -> Bool:
    """Whether node `index` is a conditional whose unselected rows are
    null: no otherwise, or a null literal."""
    ref node = bound.expr._nodes[index]
    if node.op != WHEN:
        return False
    if node.extra < 0:
        return True
    return bound.expr._nodes[node.extra].op == LIT_NULL


def _cannot_raise(bound: BoundExpr, index: Int) -> Bool:
    """Whether evaluating node `index` on any row is safe: a column, a
    literal, or a cast of one between numeric types (a decimal only to a
    float). Such a branch needs
    no row mask, which saves building one per batch."""
    ref node = bound.expr._nodes[index]
    if node.op == COL or node.op == LIT_INT or node.op == LIT_FLOAT:
        return True
    if node.op == CAST and node.left >= 0:
        ref source = bound.expr._nodes[node.left]
        if source.op != COL or len(node.dtypes) == 0 or not node.dtypes[0]:
            return False
        var target = node.dtypes[0].value()
        var source_type = bound.dtypes[node.left]
        return (
            target.is_numeric()
            and not target.is_decimal()
            and source_type.is_numeric()
            and (not source_type.is_decimal() or target.is_float())
            and (node.integer != 1 or _total_cast(source_type, target))
        )
    return False


def _total_cast(source: DataType, target: DataType) -> Bool:
    """Whether a strict numeric cast is defined for every value, so its
    strictness can never raise: a float target (a numeric cast raises only
    for an integer target out of range), or an integer target whose range
    holds the source's."""
    if target.is_float():
        return True
    if not (source.is_integer() and target.is_integer()):
        return False
    if source.is_unsigned():
        if target.is_unsigned():
            return target.bit_width() >= source.bit_width()
        return target.bit_width() > source.bit_width()
    return target.is_signed() and target.bit_width() >= source.bit_width()


def _masked_branch[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    index: Int,
    offset: Int,
    length: Int,
) raises -> Series:
    """The `then` branch of a conditional with null unselected rows, as a
    numeric batch whose validity is the branch's own and the predicate's
    together, combined a byte at a time; `choose` for any other branch."""
    ref node = bound.expr._nodes[index]
    var predicate = _eval[width](
        bound,
        columns,
        aggregates,
        node.left,
        offset,
        length,
        False,
        List[Bool](),
    )
    var size = length if bound.shapes[index] == ROWS else 1
    var flags = _prepare_conditional_flags(predicate, size)
    var then: Series
    var selected = List[Bool]()
    if _cannot_raise(bound, node.right):
        then = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            False,
            List[Bool](),
        )
    else:
        selected = List[Bool](unsafe_uninit_length=size)
        var then_mask = List[Bool](unsafe_uninit_length=size)
        var other_mask = List[Bool](unsafe_uninit_length=size)
        _selection_masks(flags, List[Bool](), selected, then_mask, other_mask)
        then = _eval[width](
            bound,
            columns,
            aggregates,
            node.right,
            offset,
            length,
            False,
            then_mask,
        )
    # Boolean/String null-otherwise branches use the same admitted window
    # choice as explicit otherwise branches, before their legacy merge.
    if (
        then.is_chunked()
        and then.dtype() == bound.dtypes[index]
        and (len(flags) == 1 or len(flags) == size)
        and _choice_chunk_input(then, bound.dtypes[index], size)
    ):
        if len(selected) == 0:
            selected = List[Bool](unsafe_uninit_length=size)
            var then_mask = List[Bool](unsafe_uninit_length=size)
            var other_mask = List[Bool](unsafe_uninit_length=size)
            _selection_masks(
                flags, List[Bool](), selected, then_mask, other_mask
            )
        return choose(
            selected, then, Series.full_null("", bound.dtypes[index], 1)
        )
    # A batch that spans a source's chunks (a Parquet column's row
    # groups) merges its branch once: one copy, where choosing every row
    # through three row masks cost more.
    if then.is_chunked():
        then = then.rechunk()
    # Decimals too: only the validity changes, so the branch keeps its
    # storage and type.
    var branch_numeric = (
        not then.is_chunked()
        and (
            not then.dtype().is_decimal() or then.dtype() == bound.dtypes[index]
        )
        and len(then) == size
        and len(flags) == size
    )
    if not branch_numeric:
        if len(selected) == 0:
            selected = List[Bool](unsafe_uninit_length=size)
            var then_mask = List[Bool](unsafe_uninit_length=size)
            var other_mask = List[Bool](unsafe_uninit_length=size)
            _selection_masks(
                flags, List[Bool](), selected, then_mask, other_mask
            )
        return choose(
            selected, then, Series.full_null("", bound.dtypes[index], 1)
        )
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if then._data.isa[Column[Scalar[D]]]():
            var masked = then._data[Column[Scalar[D]]].copy()
            masked._bits = _Buffer(
                _and_validity(flags, masked._bits[], masked._offset, size)
            )
            return Series("", masked^).with_dtype(then.dtype())
    if then._data.isa[Column[Int128]]():
        var masked = then._data[Column[Int128]].copy()
        masked._bits = _Buffer(
            _and_validity(flags, masked._bits[], masked._offset, size)
        )
        return Series("", masked^).with_dtype(then.dtype())
    if len(selected) == 0:
        selected = List[Bool](unsafe_uninit_length=size)
        var then_mask = List[Bool](unsafe_uninit_length=size)
        var other_mask = List[Bool](unsafe_uninit_length=size)
        _selection_masks(flags, List[Bool](), selected, then_mask, other_mask)
    return choose(selected, then, Series.full_null("", bound.dtypes[index], 1))


def _and_validity(
    flags: BoolColumn, bits: _BufferData[UInt8], base: Int, size: Int
) -> List[UInt8]:
    """A validity bitmap over rows [base, base + size) of a column: the
    column's own validity (`bits`, empty for none) and the predicate's
    true-and-valid bits together, a byte of rows at a time whatever bit
    each bitmap starts on (a morsel's column may start mid-byte), and
    shifted into place once when the column's rows do."""
    var data = flags._data[].unsafe_ptr()
    var data_bytes = len(flags._data[])
    var flag_bits = flags._bits[].unsafe_ptr()
    var flag_bytes = len(flags._bits[])
    var own = bits.unsafe_ptr()
    var own_bytes = len(bits)
    var flag_offset = flags._offset
    var bytes = (size + 7) // 8
    var aligned = base % 8 == 0
    var out = List[UInt8](
        length=(base + size + 7) // 8 if aligned else bytes, fill=0
    )
    var packed = out.unsafe_ptr().unsafe_offset(base // 8 if aligned else 0)
    for b in range(bytes):
        var byte = _byte_from(data, data_bytes, flag_offset + 8 * b)
        if flag_bytes > 0:
            byte &= _byte_from(flag_bits, flag_bytes, flag_offset + 8 * b)
        if own_bytes > 0:
            byte &= _byte_from(own, own_bytes, base + 8 * b)
        packed[unsafe_offset=b] = byte
    if aligned:
        return out^
    var placed = List[UInt8](length=(base + 7) // 8, fill=0)
    _append_bits(placed, base, out, 0, size)
    return placed^


@always_inline
def _byte_from(bits: Pointer[UInt8, _], bytes: Int, bit: Int) -> UInt8:
    """Bits [bit, bit + 8) of a bitmap of `bytes` bytes as one byte, LSB
    first; bits past its end read as 0."""
    return _bitmap_word[DType.uint8](
        Span(unsafe_ptr=bits, length=bytes), bit, 8
    )


def _conditional[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    index: Int,
    offset: Int,
    length: Int,
    grouped: Bool,
    mask: List[Bool],
) raises -> Series:
    if not grouped and _every_row(mask) and _null_otherwise(bound, index):
        # `when(c).then(x)` with null other rows: the branch's values under a
        # validity that adds the predicate, as a streamed reduction's input
        # already took (`_feed`), rather than chosen row by row: the values are
        # reused as they are and only the validity is computed. The aggregate
        # table's inputs are evaluated whole. A mask that observes every row
        # restricts nothing: the branch an enclosing scalar `when` takes passes
        # down a one-row true mask.
        return _masked_branch[width](
            bound, columns, aggregates, index, offset, length
        )
    ref node = bound.expr._nodes[index]
    var shape = bound.shapes[index]
    var size = (
        length if shape == ROWS or (grouped and shape == AGGREGATE) else 1
    )
    var active = fit_mask(mask, size)
    var predicate = _eval[width](
        bound, columns, aggregates, node.left, offset, length, grouped, mask
    )
    var flags = _prepare_conditional_flags(predicate, size)
    var selected = List[Bool](unsafe_uninit_length=size)
    var then_mask = List[Bool](unsafe_uninit_length=size)
    var other_mask = List[Bool](unsafe_uninit_length=size)
    _selection_masks(flags, active, selected, then_mask, other_mask)
    var then = _eval[width](
        bound,
        columns,
        aggregates,
        node.right,
        offset,
        length,
        grouped,
        then_mask,
    )
    var other: Series
    if node.extra >= 0:
        other = _eval[width](
            bound,
            columns,
            aggregates,
            node.extra,
            offset,
            length,
            grouped,
            other_mask,
        )
    else:
        other = Series.full_null("", bound.dtypes[index], 1)
    return choose(selected, then, other)


def _reduction_input(bound: BoundExpr, node: Node) -> DataType:
    """The type a reduction reads its input as. Expressions read a
    categorical as its strings, but an implode of a bare categorical column
    keeps the column's type (binding types its lists so)."""
    if node.op == IMPLODE:
        for i in range(len(bound.expr._nodes)):
            ref other = bound.expr._nodes[i]
            if other.op == IMPLODE and other.left == node.left:
                if _implodes_codes(bound, i):
                    try:
                        return bound.dtypes[i].inner()
                    except:
                        pass
                break
    return bound.dtypes[node.left]


def _new_reducer(bound: BoundExpr, node: Node, group_count: Int) -> Reducer:
    var input = _reduction_input(bound, node)
    return Reducer(
        node.op,
        input.physical(),
        group_count,
        node.min_count,
        node.integer,
        node.floating,
        node.text,
        Optional(input),
    )


def _feed[
    width: Int
](
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    node: Node,
    offset: Int,
    length: Int,
    grouped: Bool,
    groups: List[Int],
) raises:
    """Evaluate one batch of the reduction's input(s) and fold it in."""
    var chunk: Series
    if _null_otherwise(bound, node.left):
        # `sum(when(c).then(x))`: the rows the predicate drops are nulls
        # to the reduction, so the branch's own values are reduced under a
        # validity that adds the predicate; nothing is selected or copied.
        chunk = _masked_branch[width](
            bound, columns, states, node.left, offset, length
        )
    else:
        chunk = _batch[width](
            bound, columns, states, node.left, offset, length, False
        )
    var reads = _reduction_input(bound, node)
    if chunk.dtype().is_categorical() and reads == DataType.STRING:
        chunk = decode(chunk)
    elif reads.is_categorical() and not chunk.dtype().is_categorical():
        # The column was decoded for another reader of it.
        chunk = cast_series(chunk, reads, True, 0, List[Bool]())
    if is_pair_reduction(node.op):
        var other = _batch[width](
            bound, columns, states, node.right, offset, length, False
        )
        reducer.update_pair(chunk, other, offset, grouped, groups)
    else:
        # An ungrouped sum, mean, min, max or count of a computed numeric
        # batch reads it with the same SIMD loops as a column (#384).
        if (
            not grouped
            and (
                node.op == SUM
                or node.op == MEAN
                or node.op == MIN
                or node.op == MAX
                or node.op == COUNT
            )
            and not chunk.is_chunked()
            and not chunk.dtype().is_decimal()
            and _direct_numeric_part(reducer, chunk, node.op, 0, len(chunk))
        ):
            return
        reducer.update(chunk, offset, grouped, groups)


struct _ReduceInputs(Movable):
    """What every task of one reduction reads, held once and shared: each
    task keeps only a reference, so a task costs no copy of the
    expression or the column list.

    The bound expression and the column list are themselves shared: an
    expression that holds many reductions is one bound expression that
    each of its reductions reads a different node of, and every reduction
    of a plan reads the same columns. Holding a reference to each makes a
    reduction cost its own node, not a copy of the whole expression and a
    copy of every column's handle."""

    var bound: ArcPointer[BoundExpr]
    var columns: ArcPointer[List[Series]]
    var states: List[Series]
    var node: Node

    def __init__(
        out self,
        bound: BoundExpr,
        columns: List[Series],
        states: List[Series],
        node: Node,
    ):
        self.bound = ArcPointer(bound.copy())
        self.columns = ArcPointer(columns.copy())
        self.states = states.copy()
        self.node = node.copy()

    def __init__(
        out self,
        bound: ArcPointer[BoundExpr],
        columns: ArcPointer[List[Series]],
        node: Node,
    ):
        """One reduction of a shared bound expression over shared columns,
        reading no states of other nodes."""
        self.bound = bound
        self.columns = columns
        self.states = List[Series]()
        self.node = node.copy()


struct _ReduceJob[width: Int](Job):
    """Reduce rows [start, end) of one reduction input into a local state."""

    var inputs: ArcPointer[_ReduceInputs]
    var start: Int
    var end: Int
    var batch_size: Int
    var grouped: Bool
    var groups: ArcPointer[List[Int]]
    var reducer: Reducer
    # Column statistics shared by the expressions of one batch
    # (`_ColumnStats`); a job started with none keeps its own.
    var stats: ArcPointer[List[_ColumnStats]]

    def __init__(
        out self,
        inputs: ArcPointer[_ReduceInputs],
        start: Int,
        end: Int,
        batch_size: Int,
        grouped: Bool,
        groups: ArcPointer[List[Int]],
        group_count: Int,
        stats: Optional[ArcPointer[List[_ColumnStats]]] = None,
    ):
        self.stats = stats.value().copy() if stats else ArcPointer(
            List[_ColumnStats]()
        )
        self.inputs = inputs
        self.start = start
        self.end = end
        self.batch_size = batch_size
        self.grouped = grouped
        self.groups = groups
        ref shared = inputs[]
        self.reducer = _new_reducer(shared.bound[], shared.node, group_count)
        if shared.node.op == IMPLODE:
            # The lists' child keeps its input's field metadata, as the
            # evaluator's implode does (`_empty_output`).
            try:
                self.reducer.metadata = _empty_output(
                    shared.bound[], shared.columns[], shared.node.left
                )._field_metadata
            except:
                pass

    def into_reducer(deinit self) -> Reducer:
        return self.reducer^

    def run(mut self) raises:
        ref shared = self.inputs[]
        reduce_rows[Self.width](
            self.reducer,
            shared.bound[],
            shared.columns[],
            shared.states,
            shared.node,
            self.start,
            self.end,
            self.batch_size,
            self.grouped,
            self.groups[],
            self.stats,
        )


def reduce_rows[
    width: Int
](
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    node: Node,
    start: Int,
    end: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    stats: ArcPointer[List[_ColumnStats]],
) raises:
    """Fold rows [start, end) of one reduction's input into `reducer`,
    whose groups `groups` gives by row (`_ReduceJob`); a reducer fed
    windows of rows in order holds the state of all of them."""
    if _direct_grouped_count(
        reducer, bound, columns, node, start, end, grouped, groups
    ):
        return
    if _direct_grouped_sum(
        reducer, bound, columns, node, start, end, grouped, groups
    ):
        return
    if _direct_numeric_reduction(
        reducer, bound, columns, node, start, end, grouped, stats
    ):
        return
    for offset in range(start, end, batch_size):
        _feed[width](
            reducer,
            bound,
            columns,
            states,
            node,
            offset,
            min(batch_size, end - offset),
            grouped,
            groups,
        )


def _picks_row(op: Int) -> Bool:
    """Whether a reduction's value is its input at one row it picks."""
    return op == EXPR_MAX_BY or op == EXPR_MIN_BY


def constant_reductions(expr: Expr) -> Bool:
    """Whether `expr` is one value for all of its input's rows made from
    reductions over every row, with at least one reduction, that
    `ReduceRounds` can compute: outside its reductions only literals, the
    row count and row-wise steps on them; inside a reduction, row-wise
    steps on columns and literals. A reduction whose value is not one
    value (`mode`, `value_counts`, `get`, `implode`) is not one, nor is
    `n_unique`, which counts its input in a table of its own."""
    var shape = _reduction_shape(expr)
    return shape[0] and not shape[1] and shape[2] > 0


def row_reductions(expr: Expr) -> Int:
    """How many reductions over every row `expr` reads when it has a value
    per row made by row-wise steps on columns, literals, the row count and
    reductions `ReduceRounds` can compute (as `constant_reductions` says),
    such as `y - y.mean()`; -1 when it is not one. Once its reductions are
    known, any range of its rows can be evaluated on its own."""
    var shape = _reduction_shape(expr)
    if not shape[0] or not shape[1]:
        return -1
    return shape[2]


def _reduction_shape(expr: Expr) -> Tuple[Bool, Bool, Int]:
    """Whether every node of `expr` is a column, a literal, the row count,
    a row-wise step, or a reduction `ReduceRounds` computes over row-wise
    steps on columns and literals; whether its value is one per row; and
    how many reductions it holds."""
    var n = len(expr._nodes)
    if reduces_no_rows(expr):
        # A reduction of a literal is of that one value, not of a value
        # per row, which is how the rounds feed a reduction.
        return (False, False, 0)
    # By node: whether its value can be computed that way, whether it is
    # row-wise on columns and literals, and whether it has a value per row.
    var computable = List[Bool](capacity=n)
    var row_wise = List[Bool](capacity=n)
    var per_row = List[Bool](capacity=n)
    var reductions = 0
    for i in range(n):
        ref node = expr._nodes[i]
        var op = node.op
        var reduction = is_reduction(op) and not (
            op == MODE
            or op == VALUE_COUNTS
            or op == EXPR_GET
            or op == IMPLODE
            or op == N_UNIQUE
        )
        var local = op == COL or (_row_wise(op) and not is_replace(op))
        var ok = reduction or local or op == ROW_LEN
        var rows = op == COL
        for child in node_children(node):
            if child < 0 or child >= i:
                return (False, False, 0)
            ok = ok and computable[child]
            local = local and row_wise[child]
            rows = rows or per_row[child]
            if reduction and not row_wise[child]:
                ok = False
        if reduction:
            reductions += 1
            rows = False
        computable.append(ok)
        row_wise.append(local)
        per_row.append(rows)
    if n == 0:
        return (False, False, 0)
    return (computable[n - 1], per_row[n - 1], reductions)


struct ReduceRounds(Movable, Rounds):
    """The reductions over every row of `columns` that some expressions
    hold (each `constant_reductions`), as one round of tasks: the round
    splits the rows into ranges, and each task folds its range into a
    state of its own for every reduction. The states are then merged in
    row order, as one pass over every row would leave them, and finished.

    A count of a column's values, or of its rows, is a popcount or the
    height, read whole as the rounds are made rather than reduced by rows.
    `reduced(e)` gives expression e's computed reductions by node, for
    `evaluate`.

    A max_by or min_by keeps no running state: each task picks its
    range's row (`extreme_row`) and keeps that row's value and key, and
    the merge picks among the ranges' rows in row order the same way, so
    the first of equal keys over every row wins.

    A task that fails keeps its error, and the merge raises the first
    range's, so an error names the first failing row whichever task fails
    first."""

    var bound: List[BoundExpr]
    var columns: List[Series]
    var height: Int
    var batch_size: Int
    # Each row range's first row, then the end.
    var bounds: List[Int]
    # By expression and node, the states read while reducing; by
    # expression, its reductions once computed.
    var states: List[List[Series]]
    var computed: List[Dict[Int, Series]]
    # The reductions the round computes (expression, node), each task's
    # states for them (task-major), and whether the round ran.
    var work: List[Tuple[Int, Int]]
    var partials: List[Reducer]
    # Task-major like `partials`, for a max_by or min_by: the picked row's
    # value and its key, none when the range has no valid key (empty for
    # other reductions).
    var picked: List[Series]
    var picked_keys: List[Series]
    var failed: List[Optional[String]]
    var started: Bool

    def __init__(
        out self,
        var bound: List[BoundExpr],
        columns: List[Series],
        height: Int,
        batch_size: Int,
    ) raises:
        # A categorical is reduced by its strings, as the evaluator reads
        # it.
        # Local until filled: Mojo 1.3.0 destroys a constructor's unset fields
        # when a nested loop touches `self`.
        var read = columns.copy()
        for c in range(len(read)):
            if read[c].dtype().is_categorical():
                var used = False
                for b in bound:
                    for i in range(len(b.expr._nodes)):
                        used = used or (
                            b.expr._nodes[i].op == COL
                            and b.sources[i] == c
                            and not _reads_codes_only(b, i)
                        )
                if used:
                    read[c] = decode(read[c])
        self.bound = bound^
        self.columns = read^
        self.height = height
        self.batch_size = batch_size
        self.bounds = partitions(
            height, max(1, worker_count(height)), batch_size
        )
        self.states = List[List[Series]]()
        self.computed = List[Dict[Int, Series]]()
        self.work = List[Tuple[Int, Int]]()
        self.partials = List[Reducer]()
        self.picked = List[Series]()
        self.picked_keys = List[Series]()
        self.failed = List[Optional[String]]()
        self.started = False
        for e in range(len(self.bound)):
            ref b = self.bound[e]
            ref nodes = b.expr._nodes
            var states = List[Series](capacity=len(nodes))
            var computed = Dict[Int, Series]()
            for i in range(len(nodes)):
                ref node = nodes[i]
                if _counted_whole(b, node):
                    var none = Optional[ArcPointer[GroupRows]]()
                    var count = _reduce[8](
                        b,
                        self.columns,
                        states,
                        node,
                        height,
                        batch_size,
                        False,
                        List[Int](),
                        1,
                        none,
                    )
                    states.append(count.copy())
                    computed[i] = count^
                    continue
                # The row count is the height, which `evaluate` reads
                # itself.
                if is_reduction(node.op) and node.op != ROW_LEN:
                    self.work.append((e, i))
                states.append(_empty(b.dtypes[i]))
            self.states.append(states^)
            self.computed.append(computed^)

    def _tasks(self) -> Int:
        return len(self.bounds) - 1

    def next_round(mut self) raises -> Int:
        if self.started:
            self._merge()
            return 0
        self.started = True
        if len(self.work) == 0:
            return 0
        for _ in range(self._tasks()):
            self.failed.append(None)
            for item in self.work:
                ref b = self.bound[item[0]]
                self.partials.append(_new_reducer(b, b.expr._nodes[item[1]], 1))
                self.picked.append(_empty(b.dtypes[item[1]]))
                self.picked_keys.append(_empty(b.dtypes[item[1]]))
        return self._tasks()

    def round_task(mut self, task: Int) raises:
        var start = self.bounds[task]
        var end = self.bounds[task + 1]
        # Statistics of one range, shared by its reductions that read the
        # same column.
        var stats = ArcPointer(List[_ColumnStats]())
        var at = task * len(self.work)
        try:
            for k in range(len(self.work)):
                var e = self.work[k][0]
                ref b = self.bound[e]
                ref node = b.expr._nodes[self.work[k][1]]
                if _picks_row(node.op):
                    var values = _batch[8](
                        b,
                        self.columns,
                        self.states[e],
                        node.left,
                        start,
                        end - start,
                        False,
                    )
                    var keys = _batch[8](
                        b,
                        self.columns,
                        self.states[e],
                        node.right,
                        start,
                        end - start,
                        False,
                    )
                    if len(keys) == 1 and len(values) != 1:
                        keys = keys._broadcast(len(values))
                    # A range with no valid key picks no row.
                    var row = extreme_row(node, values, keys)
                    var rows = [row] if row >= 0 else List[Int]()
                    self.picked[at + k] = values.take(rows)
                    self.picked_keys[at + k] = keys.take(rows)
                    continue
                reduce_rows[8](
                    self.partials[at + k],
                    b,
                    self.columns,
                    self.states[e],
                    node,
                    start,
                    end,
                    self.batch_size,
                    False,
                    List[Int](),
                    stats,
                )
        except e:
            self.failed[task] = String(e)

    def _merge(mut self) raises:
        """The round's states, merged in row order and finished."""
        var count = len(self.work)
        if count == 0:
            return
        for message in self.failed:
            if message:
                raise Error(message.value())
        for k in range(count):
            ref b = self.bound[self.work[k][0]]
            ref node = b.expr._nodes[self.work[k][1]]
            if not _picks_row(node.op):
                continue
            # The ranges' picks in row order, picked among the same way.
            var values = List[Series](capacity=self._tasks())
            var keys = List[Series](capacity=self._tasks())
            for t in range(self._tasks()):
                values.append(self.picked[t * count + k].copy())
                keys.append(self.picked_keys[t * count + k].copy())
            self.computed[self.work[k][0]][self.work[k][1]] = select_sequence(
                node,
                Series._from_chunks(values).rechunk(),
                Series._from_chunks(keys).rechunk(),
            )
        # By reduction, its tasks' states in row order: taken from the
        # back of the task-major list, then reversed.
        var by_reduction = List[List[Reducer]](capacity=count)
        for _ in range(count):
            by_reduction.append(List[Reducer](capacity=self._tasks()))
        for index in range(len(self.partials) - 1, -1, -1):
            by_reduction[index % count].append(self.partials.pop())
        for k in range(count):
            by_reduction[k].reverse()
            ref b = self.bound[self.work[k][0]]
            if _picks_row(b.expr._nodes[self.work[k][1]].op):
                continue
            var merged = by_reduction[k].pop(0)
            for t in range(len(by_reduction[k])):
                merged.merge(by_reduction[k][t])
            self.computed[self.work[k][0]][self.work[k][1]] = merged.finish()

    def reduced(self, e: Int) -> Dict[Int, Series]:
        """Expression `e`'s reductions computed by the round, by node."""
        return self.computed[e].copy()


def _counted_whole(bound: BoundExpr, node: Node) -> Bool:
    """Whether a reduction is a count of a column's rows or of its valid
    values, which is the height or a popcount of its validity bitmap: less
    work than a round of tasks."""
    return (node.op == LEN or node.op == COUNT) and bound.expr._nodes[
        node.left
    ].op == COL


struct _RowsJob[width: Int](Job):
    """Evaluate rows [start, end) of a row-shaped expression."""

    var bound: BoundExpr
    var columns: List[Series]
    var states: List[Series]
    var root: Int
    var start: Int
    var end: Int
    var batch_size: Int
    var grouped: Bool
    var result: Series

    def __init__(
        out self,
        bound: BoundExpr,
        columns: List[Series],
        states: List[Series],
        root: Int,
        start: Int,
        end: Int,
        batch_size: Int,
        grouped: Bool,
    ) raises:
        self.bound = bound.copy()
        self.columns = columns.copy()
        self.states = states.copy()
        self.root = root
        self.start = start
        self.end = end
        self.batch_size = batch_size
        self.grouped = grouped
        self.result = _output_seed(bound, columns, states, root)
        self.result._reserve_rows(end - start, 0)

    def into_result(deinit self) -> Series:
        return self.result^

    def run(mut self) raises:
        var nested = self.bound.dtypes[self.root].is_nested()
        var parts = List[Series]()
        for offset in range(self.start, self.end, self.batch_size):
            var chunk = _batch[Self.width](
                self.bound,
                self.columns,
                self.states,
                self.root,
                offset,
                min(self.batch_size, self.end - offset),
                self.grouped,
            )
            if nested:
                parts.append(chunk^)
            else:
                self.result._append_series(chunk)
        if len(parts) != 0:
            self.result = Series._from_chunks(parts).rechunk()


def _direct_grouped_count_part(
    mut reducer: Reducer,
    part: Series,
    groups: List[Int],
    offset: Int,
    start: Int,
    end: Int,
):
    """Count valid source values by group without constructing row batches."""
    if part.null_count() == 0:
        for i in range(start, end):
            reducer.counts[groups[offset + i]] += 1
        return
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if part._data.isa[Column[Scalar[D]]]():
            ref column = part._data[Column[Scalar[D]]]
            for i in range(start, end):
                if column._valid(i):
                    reducer.counts[groups[offset + i]] += 1
            return
    if part._data.isa[Column[Int128]]():
        ref column = part._data[Column[Int128]]
        for i in range(start, end):
            if column._valid(i):
                reducer.counts[groups[offset + i]] += 1
        return
    if part._data.isa[BoolColumn]():
        ref column = part._data[BoolColumn]
        for i in range(start, end):
            if column._valid(i):
                reducer.counts[groups[offset + i]] += 1
        return
    if part._data.isa[ListColumn]():
        ref column = part._data[ListColumn]
        for i in range(start, end):
            if column._valid(i):
                reducer.counts[groups[offset + i]] += 1
        return
    if part._data.isa[StructColumn]():
        ref column = part._data[StructColumn]
        for i in range(start, end):
            if column._valid(i):
                reducer.counts[groups[offset + i]] += 1
        return
    ref column = part._data[StringColumn]
    for i in range(start, end):
        if column._valid(i):
            reducer.counts[groups[offset + i]] += 1


def _direct_grouped_count(
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    node: Node,
    start: Int,
    end: Int,
    grouped: Bool,
    groups: List[Int],
) -> Bool:
    if (
        not grouped
        or node.op != COUNT
        or bound.expr._nodes[node.left].op != COL
    ):
        return False
    ref source = columns[bound.sources[node.left]]
    var chunk_start = 0
    for part in source.chunks():
        var chunk_end = chunk_start + len(part)
        var lo = max(start, chunk_start)
        var hi = min(end, chunk_end)
        if lo < hi:
            _direct_grouped_count_part(
                reducer,
                part,
                groups,
                chunk_start,
                lo - chunk_start,
                hi - chunk_start,
            )
        chunk_start = chunk_end
        if chunk_start >= end:
            break
    return True


def _direct_grouped_sum(
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    node: Node,
    start: Int,
    end: Int,
    grouped: Bool,
    groups: List[Int],
) raises -> Bool:
    """Feed native grouped sums/means once per physical source interval.

    The state kernels keep row order, exact wide integer totals and null
    counts, and read every numeric width at its own type, so no interval
    is copied. Computed inputs and logical types (decimals, dates) keep
    bounded batch evaluation.
    """
    if (
        not grouped
        or (node.op != SUM and node.op != MEAN)
        or bound.expr._nodes[node.left].op != COL
    ):
        return False
    ref source = columns[bound.sources[node.left]]
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if source.dtype() == DataType.of(D):
            reducer.update(
                source.slice(start, end - start), start, True, groups
            )
            return True
    return False


def _direct_float_column_sum[
    D: DType
](mut reducer: Reducer, column: Column[Scalar[D]], start: Int, end: Int):
    """Accumulate a contiguous Float32 or Float64 interval into one reducer
    state, eight lanes at a time. Float32 values widen to Float64 lanes
    before they are added, as every float sum adds them (`_sum_floats`)."""
    var values = column.unsafe_values()
    var total = SIMD[DType.float64, 8](0)
    var count = _count_valid(
        column._bits[], column._offset + start, end - start
    )
    var i = start
    if count == end - start:
        while i + 8 <= end:
            total += values.unsafe_load[width=8](i).cast[DType.float64]()
            i += 8
    else:
        var bits = column.unsafe_validity()
        while i + 8 <= end:
            var bit = column._offset + i
            var mask = UInt16(bits.unsafe_load(bit // 8)) >> UInt16(bit % 8)
            if bit % 8 > 0:
                mask |= UInt16(bits.unsafe_load(bit // 8 + 1)) << UInt16(
                    8 - bit % 8
                )
            var valid = (
                SIMD[DType.uint64, 8](
                    UInt64(mask),
                    UInt64(mask),
                    UInt64(mask),
                    UInt64(mask),
                    UInt64(mask),
                    UInt64(mask),
                    UInt64(mask),
                    UInt64(mask),
                )
                & SIMD[DType.uint64, 8](1, 2, 4, 8, 16, 32, 64, 128)
            ).ne(SIMD[DType.uint64, 8](0))
            total += valid.select(
                values.unsafe_load[width=8](i).cast[DType.float64](),
                SIMD[DType.float64, 8](0),
            )
            i += 8
    reducer.float_sums[0].total += total.reduce_add()
    reducer.float_sums[0].count += Int64(count)
    while i < end:
        if column._valid(i):
            reducer.float_sums[0].total += column._get(i).cast[DType.float64]()
        i += 1


def _direct_float_series_sum[
    D: DType
](mut reducer: Reducer, series: Series, start: Int, end: Int):
    """`_direct_float_column_sum` across the physical chunks of `series`
    that intersect [start, end)."""
    if not series.is_chunked():
        _direct_float_column_sum[D](
            reducer, series._data[Column[Scalar[D]]], start, end
        )
        return
    ref chunks = series._chunked.value()[]
    var first = 0
    var upper = len(chunks.ends)
    while first < upper:
        var mid = (first + upper) // 2
        if chunks.ends[mid] <= start:
            first = mid + 1
        else:
            upper = mid
    for index in range(first, len(chunks.ends)):
        var chunk_start = 0 if index == 0 else chunks.ends[index - 1]
        if chunk_start >= end:
            break
        var chunk_end = chunks.ends[index]
        var lo = max(start, chunk_start)
        var hi = min(end, chunk_end)
        if lo < hi:
            _direct_float_column_sum[D](
                reducer,
                chunks.arrays[index][Column[Scalar[D]]],
                lo - chunk_start,
                hi - chunk_start,
            )


def _direct_float_sum(
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    node: Node,
    start: Int,
    end: Int,
    grouped: Bool,
) raises -> Bool:
    """SIMD Float32 or Float64 sum/mean across intersecting physical chunk
    intervals."""
    if (
        grouped
        or (node.op != SUM and node.op != MEAN)
        or bound.expr._nodes[node.left].op != COL
    ):
        return False
    ref series = columns[bound.sources[node.left]]
    if series.dtype() == DataType.FLOAT64:
        _direct_float_series_sum[DType.float64](reducer, series, start, end)
        return True
    if series.dtype() == DataType.FLOAT32:
        _direct_float_series_sum[DType.float32](reducer, series, start, end)
        return True
    return False


# Rows summed in Int64 lanes before folding into the 128-bit total. Each of
# 8 lanes adds at most 2**27 values below 2**32 in magnitude (narrow values
# whole, 64-bit ones as 32-bit halves), so no lane can overflow.
comptime _SUM_BLOCK = 1 << 30


@fieldwise_init
struct _ColumnStats(Copyable, Movable):
    """The sum, count, min and max of one column's valid rows [start, end), kept
    for the expressions of one batch that read the same column
    (`_shifted_int_sum`: many sums of one column plus different constants take
    one pass instead of one each)."""

    var column: Int
    var start: Int
    var end: Int
    var total: Int128
    var count: Int
    var smallest: Int64
    var largest: Int64


def _shifted_int_sum(
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    node: Node,
    start: Int,
    end: Int,
    stats: ArcPointer[List[_ColumnStats]],
) raises -> Bool:
    """`sum(col + c)`, `sum(col - c)`, `sum(c - col)` and `sum(col * c)` (or
    their means) of an integer column and an integer literal, from the column's
    own sum and count: `sum(col) + c * count`, and so on. Exact in integers. The
    materialized form raises when a row's result leaves the expression's type,
    so the same pass takes the column's min and max and the shortcut is declined
    when either would; the ordinary path then raises as before. Materializing
    `col + c` would write a full column and read it back for each sum; this
    reads the column once, however many such sums share it."""
    if node.op != SUM and node.op != MEAN:
        return False
    ref inner = bound.expr._nodes[node.left]
    if inner.op != ADD and inner.op != SUB and inner.op != MUL:
        return False
    if inner.left < 0 or inner.right < 0:
        return False
    var column_at = inner.left
    var literal_at = inner.right
    var column_first = True
    if (
        bound.expr._nodes[inner.left].op == LIT_INT
        and bound.expr._nodes[inner.right].op == COL
    ):
        column_at = inner.right
        literal_at = inner.left
        column_first = False
    elif not (
        bound.expr._nodes[inner.left].op == COL
        and bound.expr._nodes[inner.right].op == LIT_INT
    ):
        return False
    if inner.op == MUL and not column_first:
        column_first = True
    var c = bound.expr._nodes[literal_at].integer
    ref series = columns[bound.sources[column_at]]
    if series.dtype().is_decimal():
        return False
    var result = bound.dtypes[node.left]
    if result.is_decimal() or not result.is_integer():
        return False
    if result == DataType.UINT64 or result.bit_width() == 128:
        return False
    var low = Int64.min
    var high = Int64.max
    if result == DataType.INT8:
        low = Int64(Int8.min)
        high = Int64(Int8.max)
    elif result == DataType.INT16:
        low = Int64(Int16.min)
        high = Int64(Int16.max)
    elif result == DataType.INT32:
        low = Int64(Int32.min)
        high = Int64(Int32.max)
    elif result == DataType.UINT8:
        low = 0
        high = Int64(UInt8.max)
    elif result == DataType.UINT16:
        low = 0
        high = Int64(UInt16.max)
    elif result == DataType.UINT32:
        low = 0
        high = Int64(UInt32.max)
    var source = bound.sources[column_at]
    var found = Optional[_ColumnStats]()
    for k in range(len(stats[])):
        ref known = stats[][k]
        if known.column == source and known.start == start and known.end == end:
            found = known.copy()
            break
    if not found:
        # Chunk by chunk (a Parquet column holds a chunk per row group);
        # the chunks' stats combine.
        var gathered = _ColumnStats(
            source, start, end, 0, 0, Int64.max, Int64.min
        )
        var pieces = List[Series]()
        if series.is_chunked():
            pieces = series.chunks()
        else:
            pieces.append(series.copy())
        var chunk_start = 0
        for part in pieces:
            var chunk_end = chunk_start + len(part)
            var lo = max(start, chunk_start)
            var hi = min(end, chunk_end)
            if lo < hi:
                var added = False
                comptime for k in range(len(NUMERIC_DTYPES)):
                    comptime D = NUMERIC_DTYPES[k]
                    comptime if D.is_integral() and D != DType.uint64:
                        if part._data.isa[Column[Scalar[D]]]():
                            var piece = _column_stats[D](
                                part._data[Column[Scalar[D]]],
                                lo - chunk_start,
                                hi - chunk_start,
                            )
                            gathered.total += piece[0]
                            gathered.count += piece[1]
                            gathered.smallest = min(gathered.smallest, piece[2])
                            gathered.largest = max(gathered.largest, piece[3])
                            added = True
                if not added:
                    return False
            chunk_start = chunk_end
            if chunk_start >= end:
                break
        stats[].append(gathered.copy())
        found = gathered^
    return _shifted_int_sum_from(
        reducer, found.value(), inner.op, c, column_first, low, high
    )


def _column_stats[
    D: DType
](column: Column[Scalar[D]], start: Int, end: Int) -> Tuple[
    Int128, Int, Int64, Int64
]:
    """One pass for the sum, count, min and max of the valid rows
    [start, end); min and max are Int64.max and Int64.min when none.
    The sum is exact: Int64 values add in Int128 lanes, since eight Int64
    lanes wrap (eight values of 2**60 sum to 2**63, one past Int64.max);
    narrower integers add in Int64 lanes, which no realistic row count
    can overflow (#605)."""
    var values = column._ptr()
    var bits = column.unsafe_validity()
    var all_valid = len(column._bits[]) == 0
    var count = _count_valid(
        column._bits[], column._offset + start, end - start
    )
    var sum = SIMD[DType.int64, 8](0)
    var wide = SIMD[DType.int128, 8](0)
    var least = SIMD[DType.int64, 8](Int64.max)
    var most = SIMD[DType.int64, 8](Int64.min)
    var i = start
    while i + 8 <= end:
        var v = values.unsafe_load[width=8](i).cast[DType.int64]()
        if not all_valid:
            var valid = _valid_lanes(bits, column._offset + i)
            comptime if D == DType.int64:
                wide += valid.select(v, SIMD[DType.int64, 8](0)).cast[
                    DType.int128
                ]()
            else:
                sum += valid.select(v, SIMD[DType.int64, 8](0))
            least = min(least, valid.select(v, SIMD[DType.int64, 8](Int64.max)))
            most = max(most, valid.select(v, SIMD[DType.int64, 8](Int64.min)))
        else:
            comptime if D == DType.int64:
                wide += v.cast[DType.int128]()
            else:
                sum += v
            least = min(least, v)
            most = max(most, v)
        i += 8
    var total = sum.reduce_add().cast[DType.int128]() + wide.reduce_add()
    var smallest = least.reduce_min()
    var largest = most.reduce_max()
    while i < end:
        if all_valid or column._valid(i):
            var v = column._get(i).cast[DType.int64]()
            total += v.cast[DType.int128]()
            smallest = min(smallest, v)
            largest = max(largest, v)
        i += 1
    return (total, count, smallest, largest)


def _shifted_int_sum_from(
    mut reducer: Reducer,
    stats: _ColumnStats,
    op: Int,
    c: Int64,
    column_first: Bool,
    low: Int64,
    high: Int64,
) -> Bool:
    """Commit `sum(col op c)` from the column's stats; see
    `_shifted_int_sum`."""
    if stats.count == 0:
        return True
    # Each row's result must stay within the expression's type, as the
    # checked kernel requires; the extremes decide for every row.
    var n = Int128(stats.count)
    var wide_c = Int128(c)
    var smallest = Int128(stats.smallest)
    var largest = Int128(stats.largest)
    var edges = List[Int128]()
    var shifted: Int128
    if op == ADD:
        edges.append(smallest + wide_c)
        edges.append(largest + wide_c)
        shifted = stats.total + wide_c * n
    elif op == SUB and column_first:
        edges.append(smallest - wide_c)
        edges.append(largest - wide_c)
        shifted = stats.total - wide_c * n
    elif op == SUB:
        edges.append(wide_c - smallest)
        edges.append(wide_c - largest)
        shifted = wide_c * n - stats.total
    else:
        edges.append(smallest * wide_c)
        edges.append(largest * wide_c)
        shifted = stats.total * wide_c
    for edge in edges:
        if edge < Int128(low) or edge > Int128(high):
            return False
    reducer.int_sums[0].total += shifted
    reducer.int_sums[0].count += Int64(stats.count)
    return True


def _direct_int_sum[
    D: DType
](mut reducer: Reducer, column: Column[Scalar[D]], start: Int, end: Int):
    """Exact integer sum of rows [start, end), eight at a time (#333).

    Values narrower than 64 bits widen into Int64 lanes. A 64-bit value
    is split into its high and low 32-bit halves, summed in separate lanes
    and recombined in 128 bits, which keeps the sum exact without 128-bit
    lanes. Nulls are masked to zero, eight validity bits at a time.
    """
    comptime wide = D == DType.int64 or D == DType.uint64
    var values = column._ptr()
    var count = _count_valid(
        column._bits[], column._offset + start, end - start
    )
    var all_valid = count == end - start
    var bits = column.unsafe_validity()
    var total = Scalar[DType.int128](0)
    var i = start
    comptime lanes = 64 // size_of[Scalar[D]]()
    if all_valid:
        # No nulls: whole 64-byte vectors. 8- and 16-bit values sum in
        # Int32 lanes over blocks short enough that a lane stays below
        # 2**31 (2**14 additions of values below 2**16), then fold.
        comptime if size_of[Scalar[D]]() <= 2:
            while i + lanes <= end:
                var block_end = min(end, i + lanes * (1 << 14))
                var acc = SIMD[DType.int32, lanes](0)
                while i + lanes <= block_end:
                    acc += values.unsafe_load[width=lanes](i).cast[
                        DType.int32
                    ]()
                    i += lanes
                total += (
                    acc.cast[DType.int64]().reduce_add().cast[DType.int128]()
                )
    while i + 8 <= end:
        var block_end = min(end, i + _SUM_BLOCK)
        var low = SIMD[DType.int64, 8](0)
        var high = SIMD[DType.int64, 8](0)
        while i + 8 <= block_end:
            var v = values.unsafe_load[width=8](i)
            if not all_valid:
                v = _valid_lanes(bits, column._offset + i).select(
                    v, SIMD[D, 8](0)
                )
            comptime if wide:
                low += (v & SIMD[D, 8](0xFFFF_FFFF)).cast[DType.int64]()
                high += (v >> SIMD[D, 8](32)).cast[DType.int64]()
            else:
                low += v.cast[DType.int64]()
            i += 8
        total += low.reduce_add().cast[DType.int128]() + (
            high.reduce_add().cast[DType.int128]() << 32
        )
    while i < end:
        if all_valid or column._valid(i):
            total += column._get(i).cast[DType.int128]()
        i += 1
    reducer.int_sums[0].total += total
    reducer.int_sums[0].count += Int64(count)


def _direct_float_extreme[
    D: DType, is_max: Bool
](mut reducer: Reducer, column: Column[Scalar[D]], start: Int, end: Int):
    """Float min or max of rows [start, end), a vector of lanes at a time.

    NaN and nulls never win: their lanes hold the identity (-inf for max,
    +inf for min). Whether any value was compared and whether a NaN was
    seen are kept in lane masks rather than read off the result, so a
    column of infinities still records its extreme and an all-NaN interval
    records only `nan_seen`, as the per-row path does. A tie between
    `-0.0` and `0.0` goes to the earlier row, the one arg_min and arg_max
    report; vector min and max may order the zeros (ARM does).
    """
    var count = _count_valid(
        column._bits[], column._offset + start, end - start
    )
    if count == 0:
        return
    var all_valid = count == end - start
    var identity = -inf[D]() if is_max else inf[D]()
    var values = column._ptr()
    var bits = column.unsafe_validity()
    comptime width = 64 // size_of[Scalar[D]]()
    var best_lanes = SIMD[D, width](identity)
    var compared = SIMD[DType.bool, width](fill=False)
    var nans = SIMD[DType.bool, width](fill=False)
    var i = start
    if all_valid:
        while i + width <= end:
            var v = values.unsafe_load[width=width](i)
            var number = v.eq(v)
            compared |= number
            nans |= ~number
            comptime if is_max:
                best_lanes = max(best_lanes, number.select(v, best_lanes))
            else:
                best_lanes = min(best_lanes, number.select(v, best_lanes))
            i += width
    else:
        # Nulls: eight rows at a time, their validity bits as a lane mask.
        var lanes = SIMD[D, 8](identity)
        var counted = SIMD[DType.bool, 8](fill=False)
        var missing = SIMD[DType.bool, 8](fill=False)
        while i + 8 <= end:
            var v = values.unsafe_load[width=8](i)
            var valid = _valid_lanes(bits, column._offset + i)
            var number = valid & v.eq(v)
            counted |= number
            missing |= valid & ~v.eq(v)
            comptime if is_max:
                lanes = max(lanes, number.select(v, lanes))
            else:
                lanes = min(lanes, number.select(v, lanes))
            i += 8
        comptime if is_max:
            best_lanes = max(best_lanes, SIMD[D, width](lanes.reduce_max()))
        else:
            best_lanes = min(best_lanes, SIMD[D, width](lanes.reduce_min()))
        compared |= SIMD[DType.bool, width](fill=counted.reduce_or())
        nans |= SIMD[DType.bool, width](fill=missing.reduce_or())
    var best: Scalar[D]
    comptime if is_max:
        best = best_lanes.reduce_max()
    else:
        best = best_lanes.reduce_min()
    var any_value = compared.reduce_or()
    var any_nan = nans.reduce_or()
    while i < end:
        if all_valid or column._valid(i):
            var value = column._get(i)
            if value != value:
                any_nan = True
            else:
                any_value = True
                comptime if is_max:
                    best = max(best, value)
                else:
                    best = min(best, value)
        i += 1
    if any_nan:
        reducer.nan_seen[0] = True
    if not any_value:
        return
    if best == 0:
        for row in range(start, end):
            if (all_valid or column._valid(row)) and column._get(row) == 0:
                best = column._get(row)
                break
    var floating = best.cast[DType.float64]()
    if (
        not reducer.seen[0]
        or (is_max and floating > reducer.floats[0])
        or (not is_max and floating < reducer.floats[0])
    ):
        reducer.floats[0] = floating
        reducer.seen[0] = True


def _direct_int_extreme[
    D: DType, is_max: Bool
](mut reducer: Reducer, column: Column[Scalar[D]], start: Int, end: Int):
    """Integer min or max of rows [start, end), eight at a time (#333);
    nulls are masked to the identity, so they never win."""
    var count = _count_valid(
        column._bits[], column._offset + start, end - start
    )
    if count == 0:
        return
    var all_valid = count == end - start
    var identity = Scalar[D].min if is_max else Scalar[D].max
    var values = column._ptr()
    var bits = column.unsafe_validity()
    var lanes = SIMD[D, 8](identity)
    var i = start
    if all_valid:
        comptime width = 64 // size_of[Scalar[D]]()
        var wide = SIMD[D, width](identity)
        while i + width <= end:
            comptime if is_max:
                wide = max(wide, values.unsafe_load[width=width](i))
            else:
                wide = min(wide, values.unsafe_load[width=width](i))
            i += width
        comptime if is_max:
            lanes = SIMD[D, 8](wide.reduce_max())
        else:
            lanes = SIMD[D, 8](wide.reduce_min())
    while i + 8 <= end:
        var v = values.unsafe_load[width=8](i)
        if not all_valid:
            v = _valid_lanes(bits, column._offset + i).select(
                v, SIMD[D, 8](identity)
            )
        comptime if is_max:
            lanes = max(lanes, v)
        else:
            lanes = min(lanes, v)
        i += 8
    var best: Scalar[D]
    comptime if is_max:
        best = lanes.reduce_max()
    else:
        best = lanes.reduce_min()
    while i < end:
        if all_valid or column._valid(i):
            comptime if is_max:
                best = max(best, column._get(i))
            else:
                best = min(best, column._get(i))
        i += 1
    var integer: Int64
    comptime if D == DType.uint64:
        integer = (best.cast[DType.uint64]() ^ (UInt64(1) << 63)).cast[
            DType.int64
        ]()
    else:
        integer = best.cast[DType.int64]()
    if (
        not reducer.seen[0]
        or (is_max and integer > reducer.ints[0])
        or (not is_max and integer < reducer.ints[0])
    ):
        reducer.ints[0] = integer
        reducer.seen[0] = True


def _direct_numeric_column[
    D: DType
](
    mut reducer: Reducer,
    column: Column[Scalar[D]],
    op: Int,
    start: Int,
    end: Int,
) -> Bool:
    """Direct ungrouped reduction preserving Reducer's canonical state."""
    if op == COUNT:
        reducer.counts[0] += Int64(
            _count_valid(column._bits[], column._offset + start, end - start)
        )
        return True
    if op == STD or op == VAR:
        _variance_blocks[D](reducer.moments[0], column, start, end)
        return True
    comptime if D.is_integral():
        if op == SUM or op == MEAN:
            _direct_int_sum[D](reducer, column, start, end)
            return True
        if op == MAX:
            _direct_int_extreme[D, True](reducer, column, start, end)
            return True
        if op == MIN:
            _direct_int_extreme[D, False](reducer, column, start, end)
            return True
    comptime if D == DType.float64 or D == DType.float32:
        if op == SUM or op == MEAN:
            # The same eight-wide masked sum a plain column takes; a
            # masked conditional branch arrives here with its validity.
            _direct_float_column_sum[D](reducer, column, start, end)
            return True
        if op == MAX:
            _direct_float_extreme[D, True](reducer, column, start, end)
            return True
        if op == MIN:
            _direct_float_extreme[D, False](reducer, column, start, end)
            return True
    for i in range(start, end):
        if not column._valid(i):
            continue
        var value = column._get(i)
        if op == SUM or op == MEAN:
            comptime if D.is_integral():
                comptime if D == DType.uint64:
                    reducer.int_sums[0].add_wide(value.cast[DType.int128]())
                else:
                    reducer.int_sums[0].add(value.cast[DType.int64]())
            else:
                reducer.float_sums[0].add(value.cast[DType.float64]())
        else:
            var is_max = op == MAX
            comptime if D.is_floating_point():
                var floating = value.cast[DType.float64]()
                if isnan(floating):
                    reducer.nan_seen[0] = True
                elif (
                    not reducer.seen[0]
                    or (is_max and floating > reducer.floats[0])
                    or (not is_max and floating < reducer.floats[0])
                ):
                    reducer.floats[0] = floating
                    reducer.seen[0] = True
            else:
                var integer: Int64
                comptime if D == DType.uint64:
                    integer = (
                        value.cast[DType.uint64]() ^ (UInt64(1) << 63)
                    ).cast[DType.int64]()
                else:
                    integer = value.cast[DType.int64]()
                if (
                    not reducer.seen[0]
                    or (is_max and integer > reducer.ints[0])
                    or (not is_max and integer < reducer.ints[0])
                ):
                    reducer.ints[0] = integer
                    reducer.seen[0] = True
    return True


def _direct_numeric_part(
    mut reducer: Reducer,
    part: Series,
    op: Int,
    start: Int,
    end: Int,
) -> Bool:
    """Dispatch an interval inside one physical numeric array."""
    if part.dtype().is_categorical() and op != COUNT:
        # Categorical extrema compare labels; count needs only validity.
        return False
    if part.dtype().is_decimal():
        # A decimal32 or decimal64 array is stored in Int32 or Int64, but
        # its states are decimal ones: the reducer widens and sums it.
        return False
    if (op == SUM or op == MEAN) and part._data.isa[BoolColumn]():
        # Booleans sum as counts of set bits (`Reducer`'s `_sum_bools`).
        var window = part._data[BoolColumn].copy()
        window._offset += start
        window._length = end - start
        _sum_bools(window, 0, False, List[Int](), reducer.int_sums)
        return True
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        # 128-bit integers keep the reducer's 128-bit states.
        comptime if not is_wide(D):
            if part._data.isa[Column[Scalar[D]]]():
                return _direct_numeric_column[D](
                    reducer, part._data[Column[Scalar[D]]], op, start, end
                )
    return False


def _widening_cast(bound: BoundExpr, columns: List[Series], node: Node) -> Bool:
    """Whether a sum, mean, min or max reads `cast(Int64)` of a signed or
    narrower unsigned integer column: widening keeps every value, so the
    reduction reads the column itself instead of a materialized cast."""
    if node.op != SUM and node.op != MEAN and node.op != MIN and node.op != MAX:
        return False
    ref cast = bound.expr._nodes[node.left]
    if cast.op != CAST or len(cast.dtypes) == 0 or not cast.dtypes[0]:
        return False
    if cast.dtypes[0].value() != DataType.INT64:
        return False
    if bound.expr._nodes[cast.left].op != COL:
        return False
    var source = columns[bound.sources[cast.left]].dtype()
    return source in (
        DataType.INT8,
        DataType.INT16,
        DataType.INT32,
        DataType.INT64,
        DataType.UINT8,
        DataType.UINT16,
        DataType.UINT32,
    )


def _direct_numeric_reduction(
    mut reducer: Reducer,
    bound: BoundExpr,
    columns: List[Series],
    node: Node,
    start: Int,
    end: Int,
    grouped: Bool,
    stats: ArcPointer[List[_ColumnStats]],
) raises -> Bool:
    if grouped:
        return False
    var input = node.left
    if node.op == LEN and bound.expr._nodes[input].op == COL:
        # The answer is the row count; the column is never read.
        reducer.counts[0] += Int64(end - start)
        return True
    if _widening_cast(bound, columns, node):
        input = bound.expr._nodes[input].left
    elif _shifted_int_sum(reducer, bound, columns, node, start, end, stats):
        return True
    elif bound.expr._nodes[input].op != COL:
        return False
    if input == node.left and _direct_float_sum(
        reducer, bound, columns, node, start, end, grouped
    ):
        return True
    if (
        node.op != SUM
        and node.op != MEAN
        and node.op != COUNT
        and node.op != MIN
        and node.op != MAX
        and node.op != STD
        and node.op != VAR
    ):
        return False
    ref series = columns[bound.sources[input]]
    if not series.is_chunked():
        return _direct_numeric_part(reducer, series, node.op, start, end)
    var chunk_start = 0
    for part in series.chunks():
        var chunk_end = chunk_start + len(part)
        var lo = max(start, chunk_start)
        var hi = min(end, chunk_end)
        if lo < hi and not _direct_numeric_part(
            reducer, part, node.op, lo - chunk_start, hi - chunk_start
        ):
            return False
        chunk_start = chunk_end
        if chunk_start >= end:
            break
    return True


def _shifted_sum_shape(
    bound: BoundExpr, columns: List[Series], node: Node
) -> Bool:
    """Whether a reduction has the `sum(col op c)` shape `_shifted_int_sum`
    reads from the column's stats: an integer column and literal under
    `+`, `-` or `*`, summed or averaged into an integer type."""
    if node.op != SUM and node.op != MEAN:
        return False
    ref inner = bound.expr._nodes[node.left]
    if inner.op != ADD and inner.op != SUB and inner.op != MUL:
        return False
    if inner.left < 0 or inner.right < 0:
        return False
    var column_at: Int
    if (
        bound.expr._nodes[inner.left].op == COL
        and bound.expr._nodes[inner.right].op == LIT_INT
    ):
        column_at = inner.left
    elif (
        bound.expr._nodes[inner.left].op == LIT_INT
        and bound.expr._nodes[inner.right].op == COL
    ):
        column_at = inner.right
    else:
        return False
    var dtype = columns[bound.sources[column_at]].dtype()
    if dtype.is_decimal() or not dtype.is_integer() or dtype == DataType.UINT64:
        return False
    var result = bound.dtypes[node.left]
    return (
        result.is_integer()
        and not result.is_decimal()
        and result != DataType.UINT64
    )


def direct_reductions(
    expressions: List[Expr], columns: List[Series]
) raises -> Bool:
    """Whether every expression is one reduction that runs as one scan of its
    column (`_direct_scan`, or the `sum(col op c)` shape), writing no temporary:
    such a batch can be as long as the input allows, where one that materializes
    per-batch values must fit them in cache, or every temporary is written to
    memory and read back."""
    for expression in expressions:
        var bound = bind(expression, columns)
        var root = len(bound.expr._nodes) - 1
        ref node = bound.expr._nodes[root]
        if not is_reduction(node.op):
            return False
        if not (
            _direct_scan(bound, columns, node)
            or _shifted_sum_shape(bound, columns, node)
        ):
            return False
    return True


def _direct_scan(bound: BoundExpr, columns: List[Series], node: Node) -> Bool:
    """Whether an ungrouped reduction runs as one SIMD scan of a numeric
    column: Float64 sum and mean, integer sum, mean, min and max."""
    if node.left < 0:
        return False
    var input = node.left
    if _widening_cast(bound, columns, node):
        input = bound.expr._nodes[input].left
    if bound.expr._nodes[input].op != COL:
        return False
    var dtype = columns[bound.sources[input]].dtype().physical()
    if node.op == SUM or node.op == MEAN:
        return dtype == DataType.FLOAT64 or dtype.is_integer()
    if node.op == MIN or node.op == MAX:
        return dtype.is_integer()
    return False


def _row_wise(op: Int) -> Bool:
    """Whether op's value in a row depends on that row alone (and on scalar
    literals), so it may run on any set of rows in any order."""
    return (
        op == LIT_INT
        or op == LIT_FLOAT
        or op == LIT_BOOL
        or op == LIT_STRING
        or op == LIT_NULL
        or is_binary(op)
        or is_unary(op)
        or is_string_op(op)
        or is_text_function(op)
        or op == WHEN
        or op == CUT
        or is_dt_op(op)
        or is_nested_op(op)
        or is_replace(op)
        or op == HORIZONTAL
        or op == HORIZONTAL_ARGS
    )


def _dictionary_source(
    bound: BoundExpr, columns: List[Series], height: Int
) raises -> Int:
    """The categorical column a row-wise expression reads, when it reads no
    other column and its dictionary has under half as many values as there
    are rows: the expression then runs once per value (#106). -1 if not."""
    if bound.shape() != ROWS:
        return -1
    var source = -1
    for i in range(len(bound.expr._nodes)):
        var op = bound.expr._nodes[i].op
        if op == COL:
            var read = bound.sources[i]
            if read < 0 or (source >= 0 and read != source):
                return -1
            source = read
        elif not _row_wise(op):
            return -1
    if source < 0:
        return -1
    var dtype = columns[source].dtype()
    if dtype == DataType.STRING:
        # A String column that carries its source's dictionary codes (a
        # Parquet column chunk with a dictionary page, #430) evaluates as
        # the categorical it could be cast to; the caller resolves it.
        var size = _coded_dictionary_size(columns[source])
        if size < 0 or (size + 1) * 2 > height:
            return -1
        return source
    if not dtype.is_categorical() or not dtype.has_dictionary():
        return -1
    if (len(dtype.dictionary()[]) + 1) * 2 > height:
        return -1
    return source


def _coded_compare[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    offset: Int,
    length: Int,
) raises -> Optional[Series]:
    """`column <op> literal` (either order) for a String column carrying
    dictionary codes: the literal is compared with every dictionary value once
    and each row takes its value's answer by code, in one pass over the window's
    codes. None when the node is not of that shape or the dictionary is not
    small next to the rows: comparing every dictionary value costs work per
    batch, and in the small batches of a streamed reduction it must stay near
    the cost of the row loop itself."""
    ref node = bound.expr._nodes[index]
    ref left = bound.expr._nodes[node.left]
    ref right = bound.expr._nodes[node.right]
    var source = -1
    var literal_left = False
    if left.op == COL and right.op == LIT_STRING:
        source = bound.sources[node.left]
    elif right.op == COL and left.op == LIT_STRING:
        source = bound.sources[node.right]
        literal_left = True
    if source < 0 or columns[source].dtype() != DataType.STRING:
        return None
    var window = columns[source].slice(offset, length)
    var size = _coded_dictionary_size(window)
    if size < 0 or (size + 1) * 2 > length:
        return None
    var as_codes = window._dictionary_codes()
    if not as_codes:
        return None
    var codes = as_codes.take()
    var flat = codes.rechunk() if codes.is_chunked() else codes^
    ref column = flat._data[Column[UInt32]]
    var dictionary = flat.dtype().dictionary()
    ref literal = left.text if literal_left else right.text
    var op = _flip(node.op) if literal_left else node.op
    var lookup = List[UInt8](capacity=size)
    for code in range(size):
        var value = dictionary[].get(code)
        var holds: Bool
        if op == EQ:
            holds = value == literal
        elif op == NE:
            holds = value != literal
        elif op == LT:
            holds = value < literal
        elif op == LE:
            holds = value <= literal
        elif op == GT:
            holds = value > literal
        else:
            holds = value >= literal
        lookup.append(UInt8(1) if holds else UInt8(0))
    var n = len(column)
    var raw = column.unsafe_values()
    var table = lookup.unsafe_ptr()
    var values = List[UInt8](length=(n + 7) // 8, fill=0)
    var packed = values.unsafe_ptr()
    var row = 0
    while row < n:
        var end = min(row + 8, n)
        var byte: UInt8 = 0
        for i in range(row, end):
            var code = Int(raw.unsafe_offset(i)[])
            # A null row's code is unused; keep the lookup in bounds.
            if code < size:
                byte |= table.unsafe_offset(code)[] << UInt8(i - row)
        packed.unsafe_offset(row // 8)[] = byte
        row = end
    var bits = List[UInt8]()
    if column.null_count() > 0:
        bits = _copy_validity(column._bits[], column._offset, n)
    trace_path("expr.string_codes")
    return Optional(
        Series(flat.name(), BoolColumn(values=values^, bits=bits^, length=n))
    )


def _coded_dictionary_size(column: Series) -> Int:
    """The size of the one dictionary every chunk of a String column
    carries codes into, or -1 when a chunk carries none or they differ."""
    if column.is_chunked():
        var size = -1
        for chunk in column.chunks():
            var part = _coded_dictionary_size(chunk)
            if part < 0 or (size >= 0 and part != size):
                return -1
            size = part
        return size
    if not column._data.isa[StringColumn]():
        return -1
    ref strings = column._data[StringColumn]
    if not strings._codes:
        return -1
    return len(strings._codes.value()[].dtype.dictionary()[])


def _on_dictionary[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    source: Int,
    height: Int,
    batch_size: Int,
) raises -> Series:
    """A row-wise expression over a categorical, evaluated on each dictionary
    value and on null, then gathered by every row's code. A String column with
    dictionary codes beside it is read as that categorical: each distinct value
    is evaluated once instead of once per row, and a row reads its answer by
    code."""
    var coded = columns[source].copy()
    if coded.dtype() == DataType.STRING:
        var as_codes = coded._dictionary_codes()
        if not as_codes:
            raise Error("no dictionary codes")
        trace_path("expr.string_codes")
        coded = as_codes.take()
    var codes = coded.rechunk() if coded.is_chunked() else coded.copy()
    var dictionary = codes.dtype().dictionary()
    var count = len(dictionary[])
    var values = StringBuilder(count + 1)
    for code in range(count):
        values.append(dictionary[].get(code))
    values.append_null()
    var inputs = columns.copy()
    inputs[source] = Series(codes.name(), values^.finish())
    var per_value = evaluate[width](
        bound, inputs, count + 1, batch_size=batch_size
    )
    var result = gather(per_value, codes)
    result._name = bound.expr._name
    return result^


def _distinct_in_table(bound: BoundExpr, node: Node) -> Bool:
    """Whether `n_unique` counts its input in an aggregate table: every
    input the table groups by, lists and structs by their key bytes."""
    if node.op != N_UNIQUE:
        return False
    var dtype = bound.dtypes[node.left]
    return not dtype.is_nested() or nested_key_supported(dtype)


def _n_unique_table[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    prepared: List[Series],
    states: List[Series],
    node: Node,
    height: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    group_count: Int,
) raises -> Series:
    """`n_unique` overall (`distinct_count`) or by group
    (`distinct_counts`); a column input is read as it is stored (a
    categorical by its labels' canonical codes)."""
    var values: Series
    if bound.expr._nodes[node.left].op == COL:
        values = columns[bound.sources[node.left]].copy()
    else:
        values = _full[width](
            bound, prepared, states, node.left, height, batch_size, False
        )
    if grouped:
        return Series(
            "",
            Column[Int64](
                distinct_counts(values, groups, group_count, node.integer != 0)
            ),
        )
    var count = distinct_count(values, node.integer != 0)
    return Series("", Column[Int64]([Int64(count)]))


def _reduce[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    node: Node,
    height: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    group_count: Int,
    mut group_rows: Optional[ArcPointer[GroupRows]],
) raises -> Series:
    """Reduce every row of `node.left`: one pass, or in parallel. Without
    groups, one worker per row partition, with states merged in partition
    order (#6, #8). With groups, workers take slices of whole groups and
    reduce each group's rows: a worker keeps state only for its own
    groups, so nothing is merged and any number of groups runs in
    parallel."""
    var workers = worker_count(height)
    if (
        not grouped
        and (node.op == LEN or node.op == COUNT)
        and bound.expr._nodes[node.left].op == COL
    ):
        # The row count, or a popcount of the validity bitmap: less work
        # than starting a thread.
        workers = 1
    if workers <= 1 and (not grouped or len(groups) == height):
        var reducer = _new_reducer(bound, node, group_count)
        if _direct_grouped_count(
            reducer, bound, columns, node, 0, height, grouped, groups
        ):
            return reducer.finish()
        if _direct_numeric_reduction(
            reducer,
            bound,
            columns,
            node,
            0,
            height,
            grouped,
            ArcPointer(List[_ColumnStats]()),
        ):
            return reducer.finish()
        for offset in range(0, height, batch_size):
            _feed[width](
                reducer,
                bound,
                columns,
                states,
                node,
                offset,
                min(batch_size, height - offset),
                grouped,
                groups,
            )
        return reducer.finish()
    if grouped:
        if not group_rows:
            group_rows = ArcPointer(group_rows_from_ids(groups, group_count))
        return _reduce_groups[width](
            bound,
            columns,
            states,
            node,
            height,
            batch_size,
            workers,
            group_rows.value(),
        )
    var shared_groups = ArcPointer(groups.copy())
    var inputs = ArcPointer(_ReduceInputs(bound, columns, states, node))
    var bounds = partitions(height, workers, batch_size)
    var jobs = List[_ReduceJob[width]](capacity=workers)
    for w in range(workers):
        if bounds[w + 1] > bounds[w]:
            jobs.append(
                _ReduceJob[width](
                    inputs,
                    bounds[w],
                    bounds[w + 1],
                    batch_size,
                    grouped,
                    shared_groups,
                    group_count,
                )
            )
    run_jobs(jobs)
    var reducer = jobs.pop(0).into_reducer()
    while len(jobs) > 0:
        reducer.merge(jobs.pop(0).into_reducer())
    return reducer.finish()


def _rows_of[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    workers: Int,
) raises -> Series:
    """Node `index` over every row: as it is when it exists whole (a
    column), else evaluated by row ranges in parallel."""
    var whole = _whole(bound, columns, states, index, height, False)
    if whole:
        return whole.take()
    var bounds = partitions(height, workers, batch_size)
    var jobs = List[_RowsJob[width]](capacity=workers)
    for w in range(workers):
        if bounds[w + 1] > bounds[w]:
            jobs.append(
                _RowsJob[width](
                    bound,
                    columns,
                    states,
                    index,
                    bounds[w],
                    bounds[w + 1],
                    batch_size,
                    False,
                )
            )
    run_jobs(jobs)
    var parts = List[Series](capacity=len(jobs))
    while len(jobs) > 0:
        parts.append(jobs.pop(0).into_result())
    return Series._from_chunks(parts).rechunk()


struct _GroupReduceJob[width: Int](Job):
    """Reduce groups [first, last): each group's rows, read in row order
    from the whole input, into a state for these groups only."""

    var bound: BoundExpr
    var node: Node
    var values: Series
    var others: Series
    var groups: ArcPointer[GroupRows]
    var first: Int
    var last: Int
    var batch_size: Int
    var result: Series

    def __init__(
        out self,
        bound: BoundExpr,
        node: Node,
        values: Series,
        others: Series,
        groups: ArcPointer[GroupRows],
        first: Int,
        last: Int,
        batch_size: Int,
    ):
        self.bound = bound.copy()
        self.node = node.copy()
        self.values = values.copy()
        self.others = others.copy()
        self.groups = groups
        self.first = first
        self.last = last
        self.batch_size = batch_size
        self.result = Series("", Column[Int64](List[Int64]()))

    def run(mut self) raises:
        if self.groups[].wide:
            self._run[WIDE_ROW_INDEX]()
        else:
            self._run[ROW_INDEX]()

    def _run[I: DType](mut self) raises:
        if not is_pair_reduction(self.node.op):
            # Plain sums go straight to one value per group, with no
            # states to set up and finish.
            var sums = _new_reducer(self.bound, self.node, 0).group_sums[I](
                self.values,
                self.groups[].offsets_address(),
                self.groups[].rows_address(),
                self.first,
                self.last,
            )
            if sums:
                self.result = sums.take()
                return
        var reducer = _new_reducer(
            self.bound, self.node, self.last - self.first
        )
        if self.node.op == IMPLODE:
            reducer.metadata = self.values._field_metadata
        var pair = is_pair_reduction(self.node.op)
        var offsets = Pointer[Scalar[I], MutAnyOrigin](
            unsafe_from_address=self.groups[].offsets_address()
        )
        var all_rows = Pointer[Scalar[I], MutAnyOrigin](
            unsafe_from_address=self.groups[].rows_address()
        )
        if not pair and reducer.sum_group_rows[I](
            self.values,
            Int(offsets),
            Int(all_rows),
            self.first,
            self.last,
        ):
            self.result = reducer.finish()
            return
        var g = self.first
        var start = Int(offsets[unsafe_offset=self.first])
        var end = Int(offsets[unsafe_offset=self.last])
        # Bounded batches of whole or partial groups: the rows to read and
        # each one's group, numbered from `first`.
        while start < end:
            var stop = min(end, start + self.batch_size)
            var rows = List[Int](capacity=stop - start)
            var local = List[Int](capacity=stop - start)
            for k in range(start, stop):
                while Int(offsets[unsafe_offset=g + 1]) <= k:
                    g += 1
                rows.append(Int(all_rows[unsafe_offset=k]))
                local.append(g - self.first)
            var chunk = self.values.take(rows)
            if pair:
                reducer.update_pair(
                    chunk, self.others.take(rows), 0, True, local
                )
            else:
                reducer.update(chunk, 0, True, local)
            start = stop
        self.result = reducer.finish()


def _reduce_groups[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    node: Node,
    height: Int,
    batch_size: Int,
    workers: Int,
    groups: ArcPointer[GroupRows],
) raises -> Series:
    """A grouped reduction in parallel over slices of whole groups, each
    reading its groups' rows; the slices hold consecutive groups, so their
    results, concatenated, are in group order."""
    var values = _rows_of[width](
        bound, columns, states, node.left, height, batch_size, workers
    )
    if (
        values.dtype().is_categorical()
        and bound.dtypes[node.left] == DataType.STRING
    ):
        values = decode(values)
    var others = values.copy()
    if is_pair_reduction(node.op):
        others = _rows_of[width](
            bound, columns, states, node.right, height, batch_size, workers
        )
    if values.is_chunked():
        values = values.rechunk()
    if others.is_chunked():
        others = others.rechunk()
    var bounds = groups[].slices(workers)
    var jobs = List[_GroupReduceJob[width]](capacity=len(bounds))
    for s in range(len(bounds) - 1):
        jobs.append(
            _GroupReduceJob[width](
                bound,
                node,
                values,
                others,
                groups,
                bounds[s],
                bounds[s + 1],
                batch_size,
            )
        )
    if len(jobs) == 0:
        return _new_reducer(bound, node, 0).finish()
    if len(jobs) == 1:
        jobs[0].run()
    else:
        run_jobs(jobs)
    if len(jobs) == 1:
        return jobs[0].result.copy()
    var parts = List[Series](capacity=len(jobs))
    for j in range(len(jobs)):
        parts.append(jobs[j].result.copy())
    return Series._from_chunks(parts).rechunk()


def _batch[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    aggregates: List[Series],
    target: Int,
    offset: Int,
    length: Int,
    grouped: Bool,
) raises -> Series:
    return _eval[width](
        bound,
        columns,
        aggregates,
        target,
        offset,
        length,
        grouped,
        List[Bool](),
    )


def _whole(
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    index: Int,
    height: Int,
    grouped: Bool,
) raises -> Optional[Series]:
    """Node `index` over every row with no batch copies, when it already
    exists whole: a source column of the same type, or a window or over()
    state of `height` rows. None otherwise."""
    ref node = bound.expr._nodes[index]
    if node.op == COL and bound.sources[index] >= 0:
        ref column = columns[bound.sources[index]]
        if len(column) == height and column.dtype() == bound.dtypes[index]:
            return column.copy()
        return None
    if (
        node.op == CAST
        and node.left >= 0
        and len(node.dtypes) > 0
        and node.dtypes[0]
    ):
        var source = bound.dtypes[node.left]
        var target = node.dtypes[0].value()
        # Metadata-only casts of an existing whole column/state need no
        # batch assembly. In particular, appending each returned view chunk
        # would repeatedly copy descriptors. Categorical expressions still
        # decode/encode through their separate value representation.
        if (
            not source.is_nested()
            and not target.is_nested()
            and not source.is_categorical()
            and not target.is_categorical()
            and (
                source == target
                or (source == DataType.STRING and target == DataType.BINARY)
            )
        ):
            var whole = _whole(
                bound, columns, states, node.left, height, grouped
            )
            if whole:
                var input = whole.take()
                if len(input) == height and input.dtype() == source:
                    return cast_series(
                        input, target, node.integer == 1, 0, List[Bool]()
                    )
    if (is_window(node.op) or node.op == OVER or is_replace(node.op)) and len(
        states[index]
    ) == height:
        if states[index].dtype() == bound.dtypes[index]:
            return states[index].copy()
    return None


def _full[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    states: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    grouped: Bool,
) raises -> Series:
    """Materialize a row-valued node over every row, batch by batch; a column,
    or a window or over() already computed for every row, as it is: copying it
    batch by batch would only move every row twice."""
    var whole = _whole(bound, columns, states, index, height, grouped)
    if whole:
        return whole.take()
    var result = _output_seed(bound, columns, states, index)
    var nested = bound.dtypes[index].is_nested()
    var parts = List[Series]()
    for offset in range(0, height, batch_size):
        var chunk = _batch[width](
            bound,
            columns,
            states,
            index,
            offset,
            min(batch_size, height - offset),
            grouped,
        )
        if len(chunk) == 1 and min(batch_size, height - offset) != 1:
            chunk = chunk._broadcast(min(batch_size, height - offset))
        if nested:
            parts.append(chunk^)
        else:
            result._append_series(chunk)
    if len(parts) != 0:
        return Series._from_chunks(parts).rechunk()
    return result^


from dataframe.kernels.gather import GatherRounds, take_parallel, take_rows
from .parallel import (
    Rounds,
    configured_workers,
    in_shared_task,
    set_shared_task,
)
from .window_sort import (
    LayoutRounds,
    WindowLayout,
    rank_window,
    partition_groups,
    window_layout,
)


# Bound window tasks in execution-vector-sized blocks to share existing
# scratch and kernel batching.
comptime _WINDOW_BLOCK = 2048


struct WindowLayouts(Movable):
    """Cache one sorted partition/order layout for windows sharing the same
    keys in a with_columns operation. Reusing the layout avoids sorting the
    same input separately for each window expression."""

    var keys: List[String]
    var layouts: List[WindowLayout]
    # Each partition's rows, by partition keys, for constant aggregates,
    # and each row's partition number, empty until a consumer that reads
    # partitions row by row needs it.
    var id_keys: List[String]
    var groups: List[ArcPointer[GroupRows]]
    var ids: List[List[Int]]
    # Key columns made contiguous once for every window that reads them.
    var flat_names: List[String]
    var flat: List[Series]

    def __init__(out self):
        self.keys = List[String]()
        self.layouts = List[WindowLayout]()
        self.id_keys = List[String]()
        self.groups = List[ArcPointer[GroupRows]]()
        self.ids = List[List[Int]]()
        self.flat_names = List[String]()
        self.flat = List[Series]()

    def find(self, keys: String) -> Int:
        for k in range(len(self.keys)):
            if self.keys[k] == keys:
                return k
        return -1


def _layout_key(node: Node) -> String:
    """What a window's layout depends on: its partition keys, and its order
    keys with their direction and null placement."""
    var key = node.text2 + "\x1f"
    if node.min_count > 0:
        key += node.text + "\x1f" + String(node.integer & 3)
    return key^


def _flat_column(
    name: String, columns: List[Series], cache_address: Int
) raises -> Optional[Series]:
    """The named column in one chunk, made contiguous once per frame."""
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    for k in range(len(cache[].flat_names)):
        if cache[].flat_names[k] == name:
            return cache[].flat[k].copy()
    for column in columns:
        if column.name() == name:
            var flat = column.rechunk() if column.is_chunked() else (
                column.copy()
            )
            cache[].flat_names.append(name)
            cache[].flat.append(flat.copy())
            return flat^
    return None


def _partition_keys(
    node: Node, columns: List[Series], cache_address: Int
) raises -> List[Series]:
    """The over() node's partition key columns (none when global)."""
    var partition_keys = List[Series]()
    if (node.integer & OVER_GLOBAL) == 0:
        for name in split_names(node.text2):
            var column = _flat_column(name, columns, cache_address)
            if column:
                partition_keys.append(column.take())
    return partition_keys^


def _over_constant[
    width: Int
](
    node: Node,
    argument_expr: Expr,
    inputs: List[Series],
    columns: List[Series],
    height: Int,
    batch_size: Int,
    cache_address: Int,
) raises -> Series:
    """For a window over a whole partition with no order key, aggregate each
    partition once and write its result to every member row: number rows
    by hash partition, keeping each partition's rows, with no sort and no
    input values gathered."""
    var local = bind(argument_expr, inputs)
    if (node.integer & OVER_GLOBAL) != 0 or height == 0:
        # One partition: the ungrouped aggregate, broadcast; grouping every
        # row into one group would only add work.
        var total = evaluate[width](
            local, inputs, height, batch_size=batch_size
        )
        var whole = total._broadcast(height) if len(total) == 1 else total^
        whole._name = argument_expr._name
        return whole^
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    var at = _partition_rows(node, columns, height, cache_address)
    var groups = cache[].groups[at]
    var values = evaluate[width](
        local,
        inputs,
        height,
        batch_size=batch_size,
        grouped=True,
        group_count=groups[].count(),
        group_rows=groups,
    )
    var workers = worker_count(height)
    var set = write_by_groups(values, groups[], height, workers)
    var result: Series
    if set:
        result = set.take()
    else:
        if len(cache[].ids[at]) != height:
            cache[].ids[at] = group_ids(groups[], height, workers)
        result = take_parallel(
            [values^], cache[].ids[at].copy(), configured_workers()
        )[0].copy()
    result._name = argument_expr._name
    return result^


def _over_rank(
    node: Node,
    argument_expr: Expr,
    inputs: List[Series],
    columns: List[Series],
    height: Int,
    cache_address: Int,
) raises -> Series:
    """Evaluate rank directly from the window layout's peer boundaries. Add the
    ranked value to the order keys so the existing sort supplies the rank
    order without a second per-partition sort."""
    ref rank = argument_expr._nodes[len(argument_expr._nodes) - 1]
    var name = argument_expr._nodes[rank.left].text
    var value = Series("", Column[Int64](List[Int64]()))
    for column in inputs:
        if column.name() == name:
            value = column.copy()
    if value.dtype().is_categorical():
        value = decode(value)
    var result = rank_window(
        _partition_keys(node, columns, cache_address),
        value,
        rank.min_count == 1,
        rank.text,
        _known_groups(node, cache_address),
    )
    result._name = argument_expr._name
    return result^


def _layout_index(
    node: Node, columns: List[Series], height: Int, cache_address: Int
) raises -> Int:
    """The index of `node`'s layout in the cache at `cache_address`, built
    on first use."""
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    var key = _layout_key(node)
    var at = cache[].find(key)
    if at >= 0:
        return at
    var partition_keys = _partition_keys(node, columns, cache_address)
    var order_keys = List[Series]()
    if node.min_count > 0:
        for name in split_names(node.text):
            var column = _flat_column(name, columns, cache_address)
            if column:
                order_keys.append(column.take())
    var descending = List[Bool](
        length=len(order_keys), fill=(node.integer & 1) != 0
    )
    var nulls_last = List[Bool](
        length=len(order_keys), fill=(node.integer & 2) != 0
    )
    cache[].keys.append(key)
    cache[].layouts.append(
        window_layout(
            partition_keys,
            order_keys,
            descending,
            nulls_last,
            height,
            known=_known_groups(node, cache_address),
        )
    )
    return len(cache[].layouts) - 1


def _known_groups(
    node: Node, cache_address: Int
) -> Optional[ArcPointer[GroupRows]]:
    """The groups of `node`'s partition keys when the cache at
    `cache_address` already holds them (made for another window over the
    same keys, or given by the caller), so a sorted window's layout does
    not partition the rows again."""
    if (node.integer & OVER_GLOBAL) != 0:
        return None
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    for k in range(len(cache[].id_keys)):
        if cache[].id_keys[k] == node.text2:
            return cache[].groups[k]
    return None


# Each row's group, as the partition key that keeps an over() inside it.
comptime _GROUP_KEY = "\x1fgroup"


def _over_in_groups[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    ids: List[Int],
) raises -> Series:
    """Evaluate over() node `index` of a grouped expression: its partitions
    stay inside each group, so each row's group is one more partition
    key."""
    var confined = bound.copy()
    ref node = confined.expr._nodes[index]
    var keys = List[String]()
    if (node.integer & OVER_GLOBAL) == 0:
        keys = split_names(node.text2)
    keys.append(_GROUP_KEY)
    node.text2 = join_names(keys)
    node.integer &= ~OVER_GLOBAL
    var numbers = List[Int64](unsafe_uninit_length=height)
    for row in range(height):
        numbers[row] = Int64(ids[row])
    var group = Series(_GROUP_KEY, Column[Int64](numbers^))
    # An enclosing over() may have left its own groups' numbers here.
    var inputs = List[Series](capacity=len(columns) + 1)
    var placed = False
    for column in columns:
        if column.name() == _GROUP_KEY:
            inputs.append(group.copy())
            placed = True
        else:
            inputs.append(column.copy())
    if not placed:
        inputs.append(group^)
    return _over[width](confined, inputs, index, height, batch_size)


struct _OverJob(Job):
    """One run of whole partitions of the layout, evaluated on its own: the
    rows [lo, hi) of the gathered columns, partitions [first, last)."""

    var inner: BoundExpr
    var columns: List[Series]
    var starts: Int
    var lo: Int
    var hi: Int
    var first: Int
    var last: Int
    var batch_size: Int
    # The over()'s partition keys: a nested over() with the same keys
    # reads this job's partition numbers.
    var keys: String
    var result: Series

    def __init__(
        out self,
        inner: BoundExpr,
        columns: List[Series],
        starts: Int,
        first: Int,
        last: Int,
        lo: Int,
        hi: Int,
        batch_size: Int,
        keys: String,
    ):
        self.inner = inner.copy()
        self.columns = columns.copy()
        self.starts = starts
        self.first = first
        self.last = last
        self.lo = lo
        self.hi = hi
        self.batch_size = batch_size
        self.keys = keys
        self.result = Series("", Column[Int64](List[Int64]()))

    def run(mut self) raises:
        var starts = Pointer[Int, MutAnyOrigin](unsafe_from_address=self.starts)
        var rows = self.hi - self.lo
        var whole = (
            self.lo == 0
            and len(self.columns) > 0
            and rows == len(self.columns[0])
        )
        var part = List[Series](capacity=len(self.columns))
        for column in self.columns:
            part.append(column.copy() if whole else column.slice(self.lo, rows))
        # The group's partitions, numbered from 0 in layout order: each
        # holds one run of the gathered rows.
        var offsets = List[Int](capacity=self.last - self.first + 1)
        for g in range(self.first, self.last + 1):
            offsets.append(starts[unsafe_offset=g] - self.lo)
        var groups = ArcPointer(consecutive_group_rows(offsets, rows))
        var known = WindowLayouts()
        known.id_keys.append(self.keys)
        known.groups.append(groups)
        known.ids.append(List[Int]())
        self.result = evaluate(
            self.inner,
            part,
            rows,
            batch_size=self.batch_size,
            grouped=True,
            group_count=self.last - self.first,
            layouts=Int(Pointer(to=known)),
            group_rows=groups,
        )
        _ = known^


def _has_windows(expr: Expr) -> Bool:
    """Whether the expression holds a window function or a nested over()."""
    for node in expr._nodes:
        if node.op == OVER or is_window(node.op) or is_sequence(node.op):
            return True
    return False


def _used_columns(expr: Expr, columns: List[Series]) raises -> List[Bool]:
    """Which columns the expression under an over() reads, a nested
    over()'s partition and order columns included."""
    var probe = bind(expr, columns)
    var used = List[Bool](length=len(columns), fill=False)
    for source in probe.sources:
        if source >= 0:
            used[source] = True
    for nested in probe.expr._nodes:
        if nested.op != OVER:
            continue
        var names = split_names(nested.text2)
        if nested.min_count > 0:
            names.extend(split_names(nested.text))
        for name in names:
            for c in range(len(columns)):
                if columns[c].name() == name:
                    used[c] = True
    return used^


def _project_arguments[
    width: Int
](
    inner: BoundExpr,
    index: Int,
    local: List[Bool],
    source_columns: List[Series],
    mut columns: List[Series],
    mut nodes: List[Node],
    height: Int,
    batch_size: Int,
) raises -> Int:
    """Compute each largest row-local argument expression once over input rows
    before partitioning and sorting. Read its result as a column during
    window evaluation, preserving input-order expression faults and avoiding
    repeated computation in overlapping frames."""
    var node = inner.expr._nodes[index].copy()
    if local[index] and inner.shapes[index] == ROWS and node.op != COL:
        var value = evaluate[width](
            bind(subtree(inner.expr, index), source_columns),
            source_columns,
            height,
            batch_size=batch_size,
        )
        var name = String("\x1fargument:") + String(len(columns))
        var collision = True
        while collision:
            collision = False
            for column in columns:
                collision = collision or column.name() == name
            if collision:
                name += ":"
        columns.append(value.rename(name))
        nodes.append(_node(COL, text=name))
        return len(nodes) - 1
    var children = node_children(node)
    for k in range(len(children)):
        children[k] = _project_arguments[width](
            inner,
            children[k],
            local,
            source_columns,
            columns,
            nodes,
            height,
            batch_size,
        )
    _set_node_children(node, children)
    nodes.append(node^)
    return len(nodes) - 1


def _row_local_nodes(expr: Expr) -> List[Bool]:
    """Per node: whether its value at a row depends only on that row (no
    reduction, window, sequence, over() or row count beneath it)."""
    var local = List[Bool](capacity=len(expr._nodes))
    for i in range(len(expr._nodes)):
        ref node = expr._nodes[i]
        var ok = not (
            is_reduction(node.op)
            or is_sequence(node.op)
            or is_window(node.op)
            or node.op == OVER
            or node.op == ROW_LEN
            or node.op == IMPLODE
            or node.op == _SCALAR_SOURCE
        )
        for child in node_children(node):
            ok = ok and local[child]
        local.append(ok)
    return local^


def _partition_rows(
    node: Node, columns: List[Series], height: Int, cache_address: Int
) raises -> Int:
    """The index in the cache at `cache_address` of the rows of each of
    `node`'s partitions (by its partition keys alone), found on first use
    by hashing the keys."""
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    for k in range(len(cache[].id_keys)):
        if cache[].id_keys[k] == node.text2:
            return k
    var keys = _partition_keys(node, columns, cache_address)
    var made: GroupRows
    if len(keys) == 0:
        made = consecutive_group_rows([0, height], height)
    else:
        made = partition_groups(keys, height)
    cache[].id_keys.append(node.text2)
    cache[].groups.append(ArcPointer(made^))
    cache[].ids.append(List[Int]())
    return len(cache[].id_keys) - 1


def _over_mapping[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    cache_address: Int,
) raises -> Series:
    """over() with the join or explode mapping.

    The expression is evaluated once per partition as a grouped aggregate:
    one that already gives a value per group is used as is, and a
    row-shaped one collects each partition's values into a list, in the
    partition's order. Join then gives every row its partition's value (a
    list, for a row-shaped expression); explode concatenates the
    partitions' values in the order the partitions first appear in the
    input. Each partition's rows come from hashing its keys; with order
    keys, from the window layout, which also orders them, and the columns
    the expression reads are gathered into that order once."""
    ref node = bound.expr._nodes[index]
    var inner = bind(subtree(bound.expr, node.left), columns)
    var root = len(inner.expr._nodes) - 1
    var join = (node.integer & OVER_JOIN) != 0
    var rows_shaped = inner.shape() == ROWS
    var expr = inner.expr.implode() if rows_shaped else inner.expr.copy()
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    var input: List[Series]
    var groups: ArcPointer[GroupRows]
    # Each partition's first input row: the partition order for explode.
    var firsts: List[Int]
    var layout_at = -1
    var part_at = -1
    if height == 0:
        input = columns.copy()
        groups = ArcPointer(GroupRows())
        firsts = List[Int]()
    elif node.min_count == 0:
        # Hash partitions hold their rows ascending: the first is the
        # partition's first input row.
        input = columns.copy()
        part_at = _partition_rows(node, columns, height, cache_address)
        groups = cache[].groups[part_at]
        var count = groups[].count()
        firsts = List[Int](capacity=count)
        if groups[].wide:
            for g in range(count):
                firsts.append(Int(groups[].wide_rows[groups[].offset(g)]))
        else:
            for g in range(count):
                firsts.append(Int(groups[].rows[groups[].offset(g)]))
    else:
        layout_at = _layout_index(node, columns, height, cache_address)
        ref layout = cache[].layouts[layout_at]
        var used = _used_columns(expr, columns)
        input = List[Series]()
        for c in range(len(columns)):
            if used[c]:
                input.append(columns[c].copy())
        if not layout.in_place:
            input = take_parallel(
                input, layout.order.copy(), configured_workers()
            )
        groups = ArcPointer(
            consecutive_group_rows(layout.starts.copy(), height)
        )
        firsts = List[Int](capacity=layout.count)
        for p in range(layout.count):
            var lowest = height
            for k in range(layout.starts[p], layout.starts[p + 1]):
                lowest = min(lowest, layout.order[k])
            firsts.append(lowest)
    var count = groups[].count()
    var dtype = bound.dtypes[node.left]
    var values: Series
    if count == 0:
        # No partitions: an empty result that keeps the expression's field
        # metadata, which nothing evaluated can carry.
        values = _empty_output(inner, columns, root)
        if values.dtype() != dtype:
            values = values.cast(dtype)
        if rows_shaped and join:
            values = Series("", ListColumn([Int64(0)], values.rename("item")))
        return values.rename(bound.expr._name)
    # A nested over() with the same partition keys reads these partitions.
    var known = WindowLayouts()
    known.id_keys.append(node.text2)
    known.groups.append(groups)
    known.ids.append(List[Int]())
    values = evaluate[width](
        bind(expr, input),
        input,
        height,
        batch_size=batch_size,
        grouped=True,
        group_count=count,
        layouts=Int(Pointer(to=known)),
        group_rows=groups,
    )
    _ = known^
    if len(values) == 1 and count > 1:
        # A scalar expression: the same value for every partition.
        values = values._broadcast(count)
    var result: Series
    if join:
        # Each row's partition.
        var rows: List[Int]
        if layout_at >= 0:
            rows = cache[].layouts[layout_at].row_partitions()
        else:
            if len(cache[].ids[part_at]) != height:
                cache[].ids[part_at] = group_ids(
                    groups[], height, worker_count(height)
                )
            rows = cache[].ids[part_at].copy()
        result = take_parallel([values^], rows^, configured_workers())[0].copy()
        if not rows_shaped and result.dtype() != dtype:
            result = result.cast(dtype)
    else:
        # Partitions in order of their first input row.
        var by_row = List[Int](length=height, fill=-1)
        for g in range(count):
            by_row[firsts[g]] = g
        var order = List[Int](capacity=count)
        for row in range(height):
            if by_row[row] >= 0:
                order.append(by_row[row])
        result = values.take(order)
        if rows_shaped:
            var lists = result.list_column()
            var lo = lists._start(0)
            result = lists.child().slice(lo, lists._end(len(lists) - 1) - lo)
        if result.dtype() != dtype:
            result = result.cast(dtype)
    result._name = bound.expr._name
    return result^


def _over[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    layouts: Int = 0,
) raises -> Series:
    """Evaluate windows by hash-partitioning rows and sorting each group by
    partition/order keys. Gather required columns once into that order,
    evaluate independent groups in parallel over complete partitions, and
    scatter results back to original row positions."""
    ref node = bound.expr._nodes[index]
    var inner = bind(subtree(bound.expr, node.left), columns)
    var owned = WindowLayouts()
    var cache_address = layouts if layouts != 0 else Int(Pointer(to=owned))
    if (node.integer & OVER_MAPPING_MASK) != 0:
        var mapped = _over_mapping[width](
            bound, columns, index, height, batch_size, cache_address
        )
        _ = owned^
        return mapped^
    if inner.shape() == SCALAR:
        var scalar = evaluate[width](
            inner, columns, height, batch_size=batch_size
        )
        return scalar._broadcast(height)
    # Evaluate argument expressions in input order before partitioning so
    # checked-expression faults are observed before window execution.
    var inputs = columns.copy()
    var nodes = List[Node]()
    _ = _project_arguments[width](
        inner,
        len(inner.expr._nodes) - 1,
        _row_local_nodes(inner.expr),
        columns,
        inputs,
        nodes,
        height,
        batch_size,
    )
    var argument_expr = Expr(nodes^, inner.expr._name)
    ref root = argument_expr._nodes[len(argument_expr._nodes) - 1]
    if (
        root.op == RANK
        and node.min_count == 0
        and argument_expr._nodes[root.left].op == COL
    ):
        var ranked = _over_rank(
            node, argument_expr, inputs, columns, height, cache_address
        )
        _ = owned^
        return ranked^
    if (
        node.min_count == 0
        and inner.shape() != ROWS
        and not _has_windows(argument_expr)
    ):
        var constant = _over_constant[width](
            node,
            argument_expr,
            inputs,
            columns,
            height,
            batch_size,
            cache_address,
        )
        _ = owned^
        return constant^
    var at = _layout_index(node, columns, height, cache_address)
    var cache = Pointer[WindowLayouts, MutAnyOrigin](
        unsafe_from_address=cache_address
    )
    ref layout = cache[].layouts[at]
    var lanes = configured_workers()
    var used = _used_columns(argument_expr, inputs)
    var reads = List[Series]()
    for c in range(len(inputs)):
        if used[c]:
            reads.append(inputs[c].copy())
    var gathered = reads.copy() if layout.in_place else take_parallel(
        reads, layout.order.copy(), lanes
    )
    var local = bind(argument_expr, gathered)
    # Runs of partitions in parallel.
    var groups = len(layout.group_parts) - 1
    var jobs = List[_OverJob](capacity=max(groups, 1))
    if groups <= 1:
        jobs.append(
            _OverJob(
                local,
                gathered,
                Int(layout.starts.unsafe_ptr()),
                0,
                layout.count,
                0,
                height,
                batch_size,
                node.text2,
            )
        )
    else:
        # One task per thread over consecutive runs, each about an equal
        # share of the rows; a thread gets at least one STANDARD_VECTOR_SIZE
        # block, so no task is too small to repay its setup.
        var blocks = (height + _WINDOW_BLOCK - 1) // _WINDOW_BLOCK
        var tasks = max(1, min(lanes, blocks))
        var share = (height + tasks - 1) // tasks
        var cuts = List[Int]()
        cuts.append(0)
        for g in range(1, groups):
            var at = layout.starts[layout.group_parts[g]]
            if (
                at - layout.starts[layout.group_parts[cuts[len(cuts) - 1]]]
                >= share
            ):
                cuts.append(g)
        cuts.append(groups)
        for t in range(len(cuts) - 1):
            var first = layout.group_parts[cuts[t]]
            var last = layout.group_parts[cuts[t + 1]]
            jobs.append(
                _OverJob(
                    local,
                    gathered,
                    Int(layout.starts.unsafe_ptr()),
                    first,
                    last,
                    layout.starts[first],
                    layout.starts[last],
                    batch_size,
                    node.text2,
                )
            )
    if len(jobs) == 1 or _calls_functions(local.expr):
        # A user's function is called one call at a time, so partitions
        # that call one run in turn.
        for k in range(len(jobs)):
            jobs[k].run()
    else:
        run_jobs(jobs)
    var parts = List[Series](capacity=len(jobs))
    for k in range(len(jobs)):
        parts.append(jobs[k].result.copy())
    var dtype = parts[0].dtype()
    for k in range(len(parts)):
        if parts[k].dtype() != dtype:
            parts[k] = parts[k].cast(dtype)
    var combined = parts[0].copy() if len(parts) == 1 else Series._from_chunks(
        parts
    )
    combined._name = parts[0].name()
    # Row results go back to row order; one value per partition is spread
    # to its rows.
    if local.shape() == ROWS and layout.in_place:
        _ = owned^
        return combined.rechunk() if combined.is_chunked() else combined^
    var rows = layout.inverse.copy() if local.shape() == ROWS else (
        layout.row_partitions()
    )
    _ = owned^
    var spread = take_parallel([combined^], rows^, lanes)
    return spread[0].copy()


def whole_input_window(expr: Expr) -> Bool:
    """Whether `expr` is one ordered over() of all rows (order keys, no
    partition keys), mapping its results back to their rows, with no
    window inside it: what `OverRounds` evaluates."""
    var n = len(expr._nodes)
    if n < 2:
        return False
    ref root = expr._nodes[n - 1]
    if (
        root.op != OVER
        or root.min_count == 0
        or (root.integer & OVER_GLOBAL) == 0
        or (root.integer & OVER_MAPPING_MASK) != 0
    ):
        return False
    for i in range(n - 1):
        if expr._nodes[i].op == OVER:
            return False
    return True


# The stages of an `OverRounds`: the round that ran last.
comptime _OVER_LAYOUT = 0
comptime _OVER_GATHER = 1
comptime _OVER_EVALUATE = 2
comptime _OVER_SCATTER = 3
comptime _OVER_DONE = 4


struct OverRounds(Movable, Rounds):
    """An ordered over() of all rows (`whole_input_window`) as rounds of
    tasks. The rows form one partition, so its evaluation cannot be split
    by partitions: the rounds of the layout (`LayoutRounds`: the sort, peer
    boundaries, each row's sorted position), a round gathering the columns
    the window reads into sorted order, one task evaluating the window
    over them, and a round putting the results back in row order. Each
    round needs only the one before it. `take_result` once no round is
    left."""

    var height: Int
    var batch_size: Int
    var keys: String
    var stage: Int
    # The argument expression with its row-local parts computed, bound to
    # the gathered columns once they are; the columns it reads.
    var argument: Expr
    var reads: List[Series]
    var local: Optional[BoundExpr]
    var layouts: List[LayoutRounds]
    var layout: WindowLayout
    var gathering: List[GatherRounds]
    var gathered: List[Series]
    var result: Series

    def __init__(
        out self,
        bound: BoundExpr,
        columns: List[Series],
        index: Int,
        height: Int,
        batch_size: Int,
    ) raises:
        """Window node `index` of `bound` over `columns` (`height`
        rows)."""
        ref node = bound.expr._nodes[index]
        self.height = height
        self.batch_size = batch_size
        self.keys = node.text2
        self.stage = _OVER_LAYOUT
        self.argument = Expr(List[Node](), "")
        self.reads = List[Series]()
        self.local = None
        self.layouts = List[LayoutRounds]()
        self.layout = WindowLayout()
        self.gathering = List[GatherRounds]()
        self.gathered = List[Series]()
        self.result = Series("", Column[Int64](List[Int64]()))
        var inner = bind(subtree(bound.expr, node.left), columns)
        if inner.shape() == SCALAR:
            var scalar = evaluate(inner, columns, height, batch_size=batch_size)
            self.result = scalar._broadcast(height)
            self.stage = _OVER_DONE
            return
        # Argument expressions in input order before sorting, so
        # checked-expression faults are observed first.
        var inputs = columns.copy()
        var nodes = List[Node]()
        _ = _project_arguments[8](
            inner,
            len(inner.expr._nodes) - 1,
            _row_local_nodes(inner.expr),
            columns,
            inputs,
            nodes,
            height,
            batch_size,
        )
        self.argument = Expr(nodes^, inner.expr._name)
        var used = _used_columns(self.argument, inputs)
        for c in range(len(inputs)):
            if used[c]:
                self.reads.append(inputs[c].copy())
        var order_keys = List[Series]()
        for name in split_names(node.text):
            for column in columns:
                if column.name() == name:
                    order_keys.append(column.copy())
                    break
        var descending = List[Bool](
            length=len(order_keys), fill=(node.integer & 1) != 0
        )
        var nulls_last = List[Bool](
            length=len(order_keys), fill=(node.integer & 2) != 0
        )
        self.layouts.append(
            LayoutRounds(order_keys, descending, nulls_last, height)
        )

    def next_round(mut self) raises -> Int:
        if self.stage == _OVER_LAYOUT:
            var tasks = self.layouts[0].next_round()
            if tasks > 0:
                return tasks
            self.layout = self.layouts[0].take_layout()
            _ = self.layouts.pop()
            self.stage = _OVER_GATHER
            if not self.layout.in_place:
                self.gathering.append(
                    GatherRounds(
                        self.reads,
                        self.layout.order.copy(),
                        configured_workers(),
                    )
                )
            else:
                self.gathered = self.reads.copy()
        if self.stage == _OVER_GATHER:
            if len(self.gathering) > 0:
                var tasks = self.gathering[0].next_round()
                if tasks > 0:
                    return tasks
                self.gathered = self.gathering[0].take_result()
                _ = self.gathering.pop()
            self.reads = List[Series]()
            self.local = bind(self.argument, self.gathered)
            self.stage = _OVER_EVALUATE
            return 1
        if self.stage == _OVER_EVALUATE:
            self.gathered = List[Series]()
            ref local = self.local.value()
            var rows: List[Int]
            if local.shape() == ROWS:
                if self.layout.in_place:
                    if self.result.is_chunked():
                        self.result = self.result.rechunk()
                    self.stage = _OVER_DONE
                    return 0
                rows = self.layout.inverse.copy()
            else:
                rows = self.layout.row_partitions()
            self.gathering.append(
                GatherRounds([self.result.copy()], rows^, configured_workers())
            )
            self.stage = _OVER_SCATTER
        if self.stage == _OVER_SCATTER:
            var tasks = self.gathering[0].next_round()
            if tasks > 0:
                return tasks
            var spread = self.gathering[0].take_result()
            _ = self.gathering.pop()
            self.result = spread[0].copy()
            self.layout = WindowLayout()
            self.stage = _OVER_DONE
        return 0

    def round_task(mut self, task: Int) raises:
        if self.stage == _OVER_LAYOUT:
            self.layouts[0].round_task(task)
        elif self.stage == _OVER_EVALUATE:
            # The window over its one partition is this task's work, so
            # any jobs its evaluation starts run here, one after another.
            var shared = in_shared_task()
            set_shared_task(True)
            var job = _OverJob(
                self.local.value(),
                self.gathered,
                Int(self.layout.starts.unsafe_ptr()),
                0,
                self.layout.count,
                0,
                self.height,
                self.batch_size,
                self.keys,
            )
            try:
                job.run()
            except e:
                set_shared_task(shared)
                raise e^
            set_shared_task(shared)
            self.result = job.result.copy()
            _ = job^
        else:
            self.gathering[0].round_task(task)

    def take_result(mut self) -> Series:
        """The window's value at every row, in row order, moved out once
        no round is left."""
        var taken = Series("", Column[Int64](List[Int64]()))
        swap(taken, self.result)
        return taken^


def _sequence_emit[
    width: Int
](
    bound: BoundExpr,
    source_columns: List[Series],
    index: Int,
    root: Int,
    mut columns: List[Series],
    mut nodes: List[Node],
    height: Int,
    batch_size: Int,
) raises -> Int:
    """Keep row-wise nodes in the guarded evaluator; materialize sequence
    boundaries at their own height, with the original source columns."""
    var node = bound.expr._nodes[index].copy()
    if index != root and (
        is_sequence(node.op)
        or is_reduction(node.op)
        or is_window(node.op)
        or node.op == OVER
    ):
        var value = _sequence_value[width](
            bound, source_columns, index, height, batch_size
        )
        var name = String("\x1fsequence:") + String(len(columns))
        var collision = True
        while collision:
            collision = False
            for column in columns:
                collision = collision or column.name() == name
            if collision:
                name += ":"
        columns.append(value.rename(name))
        nodes.append(
            _node(
                COL if bound.shapes[index] == ROWS else _SCALAR_SOURCE,
                text=name,
            )
        )
    else:
        var children = node_children(node)
        for k in range(len(children)):
            children[k] = _sequence_emit[width](
                bound,
                source_columns,
                children[k],
                root,
                columns,
                nodes,
                height,
                batch_size,
            )
        _set_node_children(node, children)
        nodes.append(node^)
    return len(nodes) - 1


def _sequence_value[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
) raises -> Series:
    ref node = bound.expr._nodes[index]
    if node.op == ROW_LEN:
        return Series(bound.expr._name, Column[Int64]([Int64(height)]))
    if node.op == INT_RANGE:
        var first = _sequence_value[width](
            bound, columns, node.left, height, batch_size
        )
        var last = _sequence_value[width](
            bound, columns, node.right, height, batch_size
        )
        if (
            len(first) != 1
            or len(last) != 1
            or first.get(0).is_null()
            or last.get(0).is_null()
        ):
            raise Error("int_range bounds must each be one non-null integer")
        first = first.cast(DataType.INT64)
        last = last.cast(DataType.INT64)
        var at = first._data[Column[Int64]]._get(0)
        var stop = last._data[Column[Int64]]._get(0)
        var step = node.integer
        var values = List[Int64]()
        while at < stop if step > 0 else at > stop:
            values.append(at)
            if step > 0:
                if at > Int64.max - step:
                    break
            elif at < Int64.min - step:
                break
            at += step
        return Series(bound.expr._name, Column[Int64](values^))
    if node.op == OVER:
        return _over[width](bound, columns, index, height, batch_size, 0)
    if is_sequence(node.op) and not is_drop(node.op):
        var input = _sequence_value[width](
            bound, columns, node.left, height, batch_size
        )
        if input.dtype() != bound.dtypes[node.left]:
            input = input.cast(bound.dtypes[node.left])
        var predicate = Series("", BoolColumn(List[Bool]()))
        if node.right >= 0:
            predicate = _sequence_value[width](
                bound, columns, node.right, height, batch_size
            )
        return select_sequence(node, input, predicate).rename(bound.expr._name)
    if is_drop(node.op):
        var input = _sequence_value[width](
            bound, columns, node.left, height, batch_size
        )
        if input.dtype() != bound.dtypes[index]:
            input = input.cast(bound.dtypes[index])
        if node.op == DROP_NANS and not input.dtype().is_float():
            return input.rename(bound.expr._name)
        var valid = validity(input)
        var picks = List[Int](capacity=len(input))
        if node.op == DROP_NULLS:
            for row in range(len(input)):
                if valid[row]:
                    picks.append(row)
        else:
            var contiguous = (
                input.rechunk() if input.is_chunked() else input.copy()
            )
            if contiguous._data.isa[Column[Float32]]():
                ref values = contiguous._data[Column[Float32]]
                for row in range(len(input)):
                    if not valid[row] or not isnan(values._get(row)):
                        picks.append(row)
            elif contiguous._data.isa[Column[Float16]]():
                ref values = contiguous._data[Column[Float16]]
                for row in range(len(input)):
                    if not valid[row] or not isnan(values._get(row)):
                        picks.append(row)
            else:
                ref values = contiguous._data[Column[Float64]]
                for row in range(len(input)):
                    if not valid[row] or not isnan(values._get(row)):
                        picks.append(row)
        return take_rows(input, picks^).rename(bound.expr._name)
    var prepared = columns.copy()
    var nodes = List[Node]()
    _ = _sequence_emit[width](
        bound, columns, index, index, prepared, nodes, height, batch_size
    )
    var lowered = bind(Expr(nodes^, bound.expr._name), prepared)
    var length = -1
    for k in range(len(lowered.expr._nodes)):
        if lowered.expr._nodes[k].op != COL:
            continue
        var n = len(prepared[lowered.sources[k]])
        if length < 0 or length == 1:
            length = n
        elif n != length and n != 1:
            raise Error(
                "Expression operands have different lengths after dropping values"
            )
    length = max(0, length) if length >= 0 else 1
    for k in range(len(lowered.expr._nodes)):
        if lowered.expr._nodes[k].op == COL:
            var source = lowered.sources[k]
            if len(prepared[source]) == 1 and length != 1:
                prepared[source] = prepared[source]._broadcast(length)
    return evaluate[width](lowered, prepared, length, batch_size=batch_size)


def _grouped_int_range[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    ids: List[Int],
    count: Int,
) raises -> Optional[Series]:
    """int_range per group, each group's bounds evaluated as one value per
    group, in one pass over the rows; None when a bound is row-valued or
    some group's range is not as long as the group (the rows can then not
    take it in place)."""
    ref node = bound.expr._nodes[index]
    var ends = List[List[Int64]]()
    for child in [node.left, node.right]:
        var sub = bind(subtree(bound.expr, child), columns)
        if sub.shape() == ROWS:
            return None
        # A scalar bound is one value; an aggregate one, one per group.
        var value = evaluate[width](
            sub, columns, height, batch_size=batch_size
        ) if sub.shape() == SCALAR else evaluate[width](
            sub,
            columns,
            height,
            batch_size=batch_size,
            grouped=True,
            groups=ids,
            group_count=count,
        )
        if sub.shape() == SCALAR and len(value) > 1:
            value = value.slice(0, 1)
        if len(value) != count and len(value) != 1:
            return None
        if value.null_count() > 0:
            raise Error("int_range bounds must each be one non-null integer")
        value = value.cast(DataType.INT64).rechunk()
        ref column = value._data[Column[Int64]]
        var values = List[Int64](capacity=count)
        for g in range(count):
            values.append(column._get(g if len(value) == count else 0))
        ends.append(values^)
    var step = node.integer
    var sizes = List[Int](length=count, fill=0)
    var ip = ids.unsafe_ptr()
    for row in range(height):
        sizes[ip[unsafe_offset=row]] += 1
    for g in range(count):
        var first = ends[0][g].cast[DType.int128]()
        var stop = ends[1][g].cast[DType.int128]()
        var span = stop - first if step > 0 else first - stop
        var magnitude = (step if step > 0 else -step).cast[DType.int128]()
        var length = (span + magnitude - 1) // magnitude if span > 0 else 0
        if length != Int128(sizes[g]):
            return None
    var seen = List[Int64](length=count, fill=0)
    var out = List[Int64](unsafe_uninit_length=height)
    var op = out.unsafe_ptr()
    var sp = seen.unsafe_ptr()
    var fp = ends[0].unsafe_ptr()
    for row in range(height):
        var g = ip[unsafe_offset=row]
        op[unsafe_offset=row] = fp[unsafe_offset=g] + step * sp[unsafe_offset=g]
        sp[unsafe_offset=g] += 1
    return Series(bound.expr._name, Column[Int64](out^))


def _elementwise_function(node: Node) -> Bool:
    """Whether node calls a user's function promised to be elementwise:
    map_elements, or map_batches with is_elementwise=True."""
    return node.op == MAP_ELEMENTS or (
        node.op == MAP_BATCHES and (node.min_count & BATCH_ELEMENTWISE) != 0
    )


def _calls_functions(expr: Expr) -> Bool:
    """Whether expr calls a user's function (map_batches, map_elements)."""
    for node in expr._nodes:
        if is_udf(node.op):
            return True
    return False


def _lower_grouped[
    width: Int
](
    bound: BoundExpr,
    index: Int,
    mut columns: List[Series],
    mut nodes: List[Node],
    height: Int,
    batch_size: Int,
    ids: List[Int],
    count: Int,
) raises -> Int:
    """Replace every int_range in `bound` by its grouped values (a column
    appended to `columns`), as `_sequence_emit` lowers sequences of one
    group. -1 when some sequence cannot be lowered."""
    var node = bound.expr._nodes[index].copy()
    if node.op == INT_RANGE:
        var value = _grouped_int_range[width](
            bound, columns, index, height, batch_size, ids, count
        )
        if not value:
            return -1
        var name = String("\x1fsequence:") + String(len(columns))
        columns.append(value.take().rename(name))
        nodes.append(_node(COL, text=name))
        return len(nodes) - 1
    if _elementwise_function(node):
        # An elementwise function's value at a row does not depend on the
        # group: its input at every row, then one call over all of them.
        var input_nodes = List[Node]()
        if (
            _lower_grouped[width](
                bound,
                node.left,
                columns,
                input_nodes,
                height,
                batch_size,
                ids,
                count,
            )
            < 0
        ):
            return -1
        var input = bind(Expr(input_nodes^, bound.expr._name), columns)
        if input.shape() != ROWS:
            return -1
        var values = evaluate[width](
            input,
            columns,
            height,
            batch_size=batch_size,
            grouped=True,
            groups=ids,
            group_count=count,
        )
        if len(values) != height:
            return -1
        if values.dtype() != bound.dtypes[node.left]:
            values = values.cast(bound.dtypes[node.left])
        trace_path("udf.elementwise_grouped")
        var name = String("\x1fsequence:") + String(len(columns))
        columns.append(call_function(node, values).rename(name))
        nodes.append(_node(COL, text=name))
        return len(nodes) - 1
    if is_sequence(node.op) or (
        node.op == OVER and (node.integer & OVER_EXPLODE) != 0
    ):
        return -1
    var children = node_children(node)
    for k in range(len(children)):
        children[k] = _lower_grouped[width](
            bound,
            children[k],
            columns,
            nodes,
            height,
            batch_size,
            ids,
            count,
        )
        if children[k] < 0:
            return -1
    _set_node_children(node, children)
    nodes.append(node^)
    return len(nodes) - 1


def _sequence_grouped[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    height: Int,
    batch_size: Int,
    ids: List[Int],
    count: Int,
) raises -> Series:
    # int_range bounds that are one value per group make each group's range
    # in one pass; the rest of the expression is then row-wise per group.
    var prepared = columns.copy()
    var nodes = List[Node]()
    if (
        _lower_grouped[width](
            bound,
            len(bound.expr._nodes) - 1,
            prepared,
            nodes,
            height,
            batch_size,
            ids,
            count,
        )
        >= 0
    ):
        trace_path("sequence.grouped_ranges")
        var lowered = bind(Expr(nodes^, bound.expr._name), prepared)
        return evaluate[width](
            lowered,
            prepared,
            height,
            batch_size=batch_size,
            grouped=True,
            groups=ids,
            group_count=count,
        )
    var rows = List[List[Int]](length=count, fill=List[Int]())
    for row in range(height):
        rows[ids[row]].append(row)
    var parts = List[Series](capacity=count)
    var order = List[Int](length=height if bound.shape() == ROWS else 0, fill=0)
    var start = 0
    for group in rows:
        var input = List[Series](capacity=len(columns))
        for column in columns:
            input.append(column.take(group))
        var value = _sequence_value[width](
            bound, input, len(bound.expr._nodes) - 1, len(group), batch_size
        )
        if bound.shape() == ROWS:
            if len(value) != len(group):
                raise Error(
                    "Window expression has a different length from its group after dropping values"
                )
            for k in range(len(group)):
                order[group[k]] = start + k
            start += len(value)
        elif len(value) != 1:
            raise Error("Grouped aggregate must return one value per group")
        parts.append(value^)
    if len(parts) == 0:
        return _empty(bound.dtypes[len(bound.dtypes) - 1]).rename(
            bound.expr._name
        )
    var result = Series._from_chunks(parts).rechunk()
    return result.take(order) if bound.shape() == ROWS else result^


def _reduces_values(bound: BoundExpr, index: Int) -> Bool:
    """Whether reduction node `index` reduces values that are not plain
    rows of the input: a value that no row gives (a literal), one value
    per group (another reduction's result), or rows that an aggregate
    takes part in (`x - x.mean()`). `_reduce_values` computes it."""
    ref node = bound.expr._nodes[index]
    if (
        not is_reduction(node.op)
        or node.left < 0
        or node.op == EXPR_GET
        or node.op == EXPR_MAX_BY
        or node.op == EXPR_MIN_BY
        or is_pair_reduction(node.op)
    ):
        return False
    return bound.shapes[node.left] != ROWS or bound.aggregated[node.left]


def _reduce_values[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    group_count: Int,
    group_rows: Optional[ArcPointer[GroupRows]],
    layouts: Int,
) raises -> Series:
    """Reduction node `index` of an input that is not plain rows
    (`_reduces_values`), in two steps: the input is evaluated as an
    expression of its own into a column, and the reduction then runs over
    that column, so its type, its null handling and its errors are those
    of any column's.

    What rows the column has follows from what the input is:

    - a value that no row gives (a literal, or steps on literals): one
      row. The input's rows and groups play no part, and the result is
      one value for all of them.
    - a value per row that reads an aggregate, such as `x - x.mean()`:
      every row, with the aggregate at each row being its group's value
      (the whole input's without groups), as inside `over()`. The
      reduction is by the same groups.
    - one value per group, such as `x.sum()`: one row per group (one row
      without groups), each a group of its own."""
    var node = bound.expr._nodes[index].copy()
    if node.right >= 0 or node.extra >= 0:
        raise Error(
            op_name(node.op)
            + " of an aggregate's result takes one input expression"
        )
    var input = bind(subtree(bound.expr, node.left), columns)
    var constant = bound.shapes[index] == SCALAR
    var value: Series
    if constant:
        value = evaluate[width](input, columns, 1, batch_size=batch_size)
    elif grouped:
        value = evaluate[width](
            input,
            columns,
            height,
            batch_size=batch_size,
            grouped=True,
            groups=groups,
            group_count=group_count,
            layouts=layouts,
            group_rows=group_rows,
        )
    else:
        value = evaluate[width](
            input, columns, height, batch_size=batch_size, layouts=layouts
        )
    var by_row = not constant and input.shape() == ROWS
    var rows = height if by_row else (
        group_count if grouped and not constant else 1
    )
    if len(value) != rows:
        if len(value) != 1:
            raise Error("An aggregate's input has a different length")
        value = value._broadcast(rows) if rows > 0 else value.slice(0, 0)
    if value.dtype() != bound.dtypes[node.left]:
        value = value.cast(bound.dtypes[node.left])
    var name = String("\x1fvalues")
    node.left = 0
    var held: List[Series] = [value.rename(name)]
    var reduction = bind(Expr([_node(COL, text=name), node^], ""), held)
    var result: Series
    if constant or not grouped:
        result = evaluate[width](reduction, held, rows, batch_size=batch_size)
    elif by_row:
        result = evaluate[width](
            reduction,
            held,
            rows,
            batch_size=batch_size,
            grouped=True,
            groups=groups,
            group_count=group_count,
            group_rows=group_rows,
        )
    else:
        # One value per group: each row is a group of its own.
        var own = List[Int](capacity=rows)
        for g in range(rows):
            own.append(g)
        result = evaluate[width](
            reduction,
            held,
            rows,
            batch_size=batch_size,
            grouped=True,
            groups=own,
            group_count=group_count,
        )
    if result.dtype() != bound.dtypes[index]:
        result = result.cast(bound.dtypes[index])
    return result^


# Eight lanes amortize expression-step dispatch across two AVX2 vectors and
# align fused comparisons with their packed output byte.
def _reads_group_ids(bound: BoundExpr) -> Bool:
    """Whether evaluating the expression grouped walks the groups row by
    row (windows, sequences, implode, distinct tables), which needs each
    row's group number."""
    for node in bound.expr._nodes:
        if (
            is_sequence(node.op)
            or is_window(node.op)
            or node.op == IMPLODE
            or (node.op == OVER and (node.integer & OVER_EXPLODE) != 0)
            or _distinct_in_table(bound, node)
        ):
            return True
    return False


def _to_group_rows(
    state: Series,
    groups: List[Int],
    group_rows: Optional[ArcPointer[GroupRows]],
    height: Int,
) raises -> Series:
    """One value per group, spread to the `height` rows of its group: by
    each row's group when given, else written to each group's rows."""
    if len(groups) == height:
        return state.take(groups)
    var rows = group_rows.value()
    var workers = worker_count(height)
    var written = write_by_groups(state, rows[], height, workers)
    if written:
        return written.take()
    return state.take(group_ids(rows[], height, workers))


def evaluate[
    width: Int = 8
](
    bound: BoundExpr,
    columns: List[Series],
    height: Int,
    *,
    batch_size: Int = 1024,
    grouped: Bool = False,
    groups: List[Int] = List[Int](),
    group_count: Int = 1,
    layouts: Int = 0,
    group_rows: Optional[ArcPointer[GroupRows]] = None,
    reduced: Dict[Int, Series] = Dict[Int, Series](),
    workers: Int = 0,
) raises -> Series:
    """Evaluate a bound expression; temporary vectors are bounded by batch_size.

    `layouts`, when not 0, is the address of a `WindowLayouts` that every
    `over()` of one frame shares. When grouped, the groups come as each
    row's group (`groups`), as each group's rows (`group_rows`), or both.
    Reductions and their write back to rows read group rows; the steps
    that walk groups row by row (windows, sequences, implode, distinct
    tables) read group numbers by row, which are made from the group rows
    only when such a step is present.

    Reductions, window operations, and over() partitions are computed first,
    in node order, and then read per batch. Full output and
    O(groups * aggregates) states are materialized. With grouped=True, an
    aggregate-shaped expression yields one value per group; a row-shaped one
    (inside over()) yields one value per row, with windows restarting and
    aggregates broadcasting per group.

    `reduced` holds, by node, reductions over every row already computed
    (`ReduceRounds`); those nodes are read from it, not computed again.
    `workers`, when not 0, is how many workers evaluate a row-valued
    expression's rows (1: on this thread alone).
    """
    comptime if SHARED_ENGINE and width == 8:
        return linked[_EvaluateEntry, "dataframe_native_evaluate"]()(
            bound,
            columns,
            height,
            batch_size,
            grouped,
            groups,
            group_count,
            layouts,
            group_rows,
            reduced,
            workers,
        )
    else:
        return _impl_evaluate[width](
            bound,
            columns,
            height,
            batch_size=batch_size,
            grouped=grouped,
            groups=groups,
            group_count=group_count,
            layouts=layouts,
            group_rows=group_rows,
            reduced=reduced,
            workers=workers,
        )


def _impl_evaluate[
    width: Int = 8
](
    bound: BoundExpr,
    columns: List[Series],
    height: Int,
    *,
    batch_size: Int = 1024,
    grouped: Bool = False,
    groups: List[Int] = List[Int](),
    group_count: Int = 1,
    layouts: Int = 0,
    group_rows: Optional[ArcPointer[GroupRows]] = None,
    reduced: Dict[Int, Series] = Dict[Int, Series](),
    workers: Int = 0,
) raises -> Series:
    if batch_size <= 0:
        raise Error("batch_size must be positive")
    if grouped and len(groups) != height:
        if not group_rows or group_rows.value()[].count() != group_count:
            raise Error("Invalid group mapping")
        if _reads_group_ids(bound):
            var rows = group_rows.value()
            return evaluate[width](
                bound,
                columns,
                height,
                batch_size=batch_size,
                grouped=True,
                groups=group_ids(rows[], height, worker_count(height)),
                group_count=group_count,
                layouts=layouts,
                group_rows=group_rows,
            )
    if grouped and group_count < 0:
        raise Error("Invalid group mapping")
    var count = len(bound.expr._nodes)
    var root = count - 1
    var sequence = False
    for node in bound.expr._nodes:
        sequence = (
            sequence
            or is_sequence(node.op)
            or (node.op == OVER and (node.integer & OVER_EXPLODE) != 0)
        )
    if sequence:
        return _sequence_grouped[width](
            bound, columns, height, batch_size, groups, group_count
        ) if grouped else _sequence_value[width](
            bound, columns, root, height, batch_size
        )
    # A bare column is itself, categoricals included; any other expression
    # reads a categorical as its strings (#106).
    if count == 1 and bound.expr._nodes[0].op == COL and bound.sources[0] >= 0:
        var column = columns[bound.sources[0]].copy()
        column._name = bound.expr._name
        return column^
    if not grouped:
        var source = _dictionary_source(bound, columns, height)
        if source >= 0:
            try:
                return _on_dictionary[width](
                    bound, columns, source, height, batch_size
                )
            except:
                # Rerun row by row, so that an error names its row.
                pass
    var has_fused = False
    for i in range(count):
        if bound.fusible[i] and bound.expr._nodes[i].left >= 0:
            has_fused = True
            break
    # The columns to prepare before the kernels read them, by position: a
    # categorical the expression reads as strings is decoded, and since
    # fused kernels read source buffers directly, a small chunked Float64
    # column is made contiguous once (small frames repay one contiguous
    # copy through lower per-batch overhead; larger ones keep source
    # chunks and use bounded windows in fused()).
    var changed = List[Int]()
    var replacements = List[Series]()
    for i in range(count):
        if bound.expr._nodes[i].op != COL or bound.sources[i] < 0:
            continue
        var source = bound.sources[i]
        if source in changed:
            continue
        ref column = columns[source]
        if column.dtype().is_categorical():
            if not _reads_codes_only(bound, i):
                changed.append(source)
                replacements.append(decode(column))
        elif (
            has_fused
            and height < FUSED_CONTIGUOUS_ROWS
            and column.dtype() == DataType.FLOAT64
            and column.is_chunked()
        ):
            changed.append(source)
            replacements.append(column.rechunk())
    # An expression reads a few columns of a frame that may hold
    # thousands, and a projection evaluates one expression per output
    # column: a copy of the whole column list for each expression would
    # cost the frame's width squared. The list is copied only when one of
    # its columns is replaced; otherwise the caller's list is read as it
    # is.
    if len(changed) == 0:
        return _evaluate_prepared[width](
            bound,
            columns,
            columns,
            height,
            batch_size,
            grouped,
            groups,
            group_count,
            layouts,
            group_rows,
            reduced,
            workers,
        )
    var prepared_columns = columns.copy()
    for k in range(len(changed)):
        prepared_columns[changed[k]] = replacements[k].copy()
    return _evaluate_prepared[width](
        bound,
        columns,
        prepared_columns,
        height,
        batch_size,
        grouped,
        groups,
        group_count,
        layouts,
        group_rows,
        reduced,
        workers,
    )


def _evaluate_prepared[
    width: Int = 8
](
    bound: BoundExpr,
    columns: List[Series],
    prepared_columns: List[Series],
    height: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    group_count: Int,
    layouts: Int,
    group_rows: Optional[ArcPointer[GroupRows]],
    reduced: Dict[Int, Series],
    workers: Int,
) raises -> Series:
    """`evaluate` of an expression that is not a sequence or a bare
    column, over `prepared_columns`: `columns` with those the expression
    reads made ready for its kernels (`_impl_evaluate`)."""
    var count = len(bound.expr._nodes)
    var root = count - 1
    var row_mode = grouped and bound.shape() == ROWS
    # Nodes under over() are evaluated by that over() in its own partitions.
    var inside_over = List[Bool](length=count, fill=False)
    for i in range(count):
        if bound.expr._nodes[i].op != OVER:
            continue
        var reachable = List[Bool](length=count, fill=False)
        reachable[bound.expr._nodes[i].left] = True
        for reverse in range(i):
            var j = i - 1 - reverse
            if not reachable[j]:
                continue
            inside_over[j] = True
            ref child = bound.expr._nodes[j]
            for dependency in node_children(child):
                reachable[dependency] = True
    # So are the nodes under a reduction of values that are not plain rows
    # (`_reduce_values`), by that reduction.
    for i in range(count):
        if inside_over[i] or not _reduces_values(bound, i):
            continue
        var reachable = List[Bool](length=count, fill=False)
        reachable[bound.expr._nodes[i].left] = True
        for reverse in range(i):
            var j = i - 1 - reverse
            if not reachable[j]:
                continue
            inside_over[j] = True
            for dependency in node_children(bound.expr._nodes[j]):
                reachable[dependency] = True
    var states = List[Series]()
    for i in range(count):
        states.append(_empty(bound.dtypes[i]))
    var known_rows = group_rows
    for node_index in range(count):
        if inside_over[node_index]:
            continue
        if node_index in reduced:
            states[node_index] = reduced[node_index].copy()
            continue
        var node = bound.expr._nodes[node_index].copy()
        if _reduces_values(bound, node_index):
            var state = _reduce_values[width](
                bound,
                columns,
                node_index,
                height,
                batch_size,
                grouped,
                groups,
                group_count,
                known_rows,
                layouts,
            )
            if row_mode and bound.shapes[node_index] != SCALAR:
                state = _to_group_rows(state, groups, known_rows, height)
            states[node_index] = state^
        elif node.op == ROW_LEN:
            var counts = List[Int64](
                length=group_count if grouped else 1, fill=0
            )
            if grouped and len(groups) == height:
                for group in groups:
                    counts[group] += 1
            elif grouped:
                ref lists = known_rows.value()[]
                for g in range(group_count):
                    counts[g] = Int64(lists.offset(g + 1) - lists.offset(g))
            else:
                counts[0] = Int64(height)
            var state = Series("", Column[Int64](counts^))
            if row_mode:
                state = _to_group_rows(state, groups, known_rows, height)
            states[node_index] = state^
        elif node.op == IMPLODE:
            var state = _implode[width](
                bound,
                prepared_columns,
                states,
                node,
                height,
                batch_size,
                grouped,
                groups,
                group_count,
            )
            if row_mode:
                state = state.take(groups)
            states[node_index] = state^
        elif _distinct_in_table(bound, node):
            var state = _n_unique_table[width](
                bound,
                columns,
                prepared_columns,
                states,
                node,
                height,
                batch_size,
                grouped,
                groups,
                group_count,
            )
            if row_mode:
                state = state.take(groups)
            states[node_index] = state^
        elif is_reduction(node.op):
            var state = _reduce[width](
                bound,
                prepared_columns,
                states,
                node,
                height,
                batch_size,
                grouped,
                groups,
                group_count,
                known_rows,
            )
            if row_mode:
                state = _to_group_rows(state, groups, known_rows, height)
            states[node_index] = state^
        elif is_window(node.op):
            var input = _full[width](
                bound,
                prepared_columns,
                states,
                node.left,
                height,
                batch_size,
                row_mode,
            )
            var window_groups = groups.copy() if grouped else List[Int]()
            if (
                node.op == INTERPOLATE_BY
                or node.op == EWM_BY
                or is_rolling_by(node.op)
            ):
                var by = _full[width](
                    bound,
                    prepared_columns,
                    states,
                    node.right,
                    height,
                    batch_size,
                    row_mode,
                )
                if is_rolling_by(node.op):
                    states[node_index] = rolling_by_op(
                        node, input, by, window_groups
                    )
                elif node.op == EWM_BY:
                    states[node_index] = ewm_by_op(
                        node, input, by, window_groups
                    )
                else:
                    states[node_index] = interpolate_by_op(
                        input, by, window_groups
                    )
            elif node.op == RANGE_FRAME:
                var key = _full[width](
                    bound,
                    prepared_columns,
                    states,
                    node.right,
                    height,
                    batch_size,
                    row_mode,
                )
                states[node_index] = range_frame_op(
                    node, input, key, window_groups
                )
            elif node.op == ROLLING_AGG:
                states[node_index] = rolling_agg(node, input, window_groups)
            else:
                states[node_index] = window_op(node, input, window_groups)
        elif is_replace(node.op) and bound.shapes[node_index] == ROWS:
            states[node_index] = _replace_rows[width](
                bound,
                prepared_columns,
                states,
                node_index,
                height,
                batch_size,
                row_mode,
            )
        elif (
            node.op == OVER
            and grouped
            and group_count > 1
            # An over() by the groups' own keys already stays inside them.
            and not (layouts != 0 and _known_groups(node, layouts))
        ):
            var ids = groups.copy() if len(groups) == height else group_ids(
                known_rows.value()[], height, worker_count(height)
            )
            states[node_index] = _over_in_groups[width](
                bound,
                prepared_columns,
                node_index,
                height,
                batch_size,
                ids,
            )
        elif node.op == OVER:
            states[node_index] = _over[width](
                bound,
                prepared_columns,
                node_index,
                height,
                batch_size,
                layouts,
            )
    # A value per row, a value per group, or one value that reads no rows.
    var size = height if bound.shape() == ROWS else (
        group_count if grouped and bound.shape() == AGGREGATE else 1
    )
    if bound.shape() == ROWS and not bound.dtypes[root].is_categorical():
        var whole = _whole(bound, prepared_columns, states, root, size, grouped)
        if whole and bound.expr._nodes[root].op != COL:
            var done = whole.take()
            done._name = bound.expr._name
            return done^
    var row_workers = workers if workers > 0 else worker_count(size)
    if bound.shape() != ROWS:
        row_workers = 1
    if (
        bound.shape() == ROWS
        and not grouped
        and not bound.dtypes[root].is_categorical()
        and _null_otherwise(bound, root)
    ):
        var masked = _whole_masked_branch[width](
            bound,
            columns,
            prepared_columns,
            states,
            root,
            size,
            batch_size,
            row_workers,
        )
        if masked:
            var done = masked.take()
            done._name = bound.expr._name
            return done^
    var result = _rows[width](
        bound,
        columns,
        prepared_columns,
        states,
        root,
        size,
        batch_size,
        grouped,
        row_workers,
    )
    if bound.dtypes[root].is_categorical():
        # A non-strict cast at the root nulls values its dictionary lacks.
        var strict = not (
            bound.expr._nodes[root].op == CAST
            and bound.expr._nodes[root].integer != 1
        )
        result = cast_series(
            result, bound.dtypes[root], strict, 0, List[Bool]()
        )
    result._name = bound.expr._name
    return result^


def _rows[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    prepared_columns: List[Series],
    states: List[Series],
    index: Int,
    size: Int,
    batch_size: Int,
    grouped: Bool,
    workers: Int,
) raises -> Series:
    """Node `index` over `size` rows, batch by batch, on `workers` workers
    when more than one."""
    var result = _output_seed(bound, columns, states, index)
    if workers <= 1:
        var nested = bound.dtypes[index].is_nested()
        var parts = List[Series]()
        result._reserve_rows(size, 0)
        for offset in range(0, size, batch_size):
            var chunk = _batch[width](
                bound,
                prepared_columns,
                states,
                index,
                offset,
                min(batch_size, size - offset),
                grouped,
            )
            if nested:
                parts.append(chunk^)
            else:
                result._append_series(chunk)
        if len(parts) != 0:
            return Series._from_chunks(parts).rechunk()
        return result^
    # Row-parallel evaluation (#5): each worker evaluates the batches of
    # one contiguous partition into a private series; pieces are joined
    # in partition order. Precomputed states are shared read-only, and a
    # worker error discards every piece (no partial result escapes).
    var bounds = partitions(size, workers, batch_size)
    var jobs = List[_RowsJob[width]](capacity=workers)
    for w in range(workers):
        jobs.append(
            _RowsJob[width](
                bound,
                prepared_columns,
                states,
                index,
                bounds[w],
                bounds[w + 1],
                batch_size,
                grouped,
            )
        )
    run_jobs(jobs)
    var parts = List[Series](capacity=len(jobs))
    while len(jobs) > 0:
        parts.append(jobs.pop(0).into_result())
    return Series._from_chunks(parts)


def _whole_masked_branch[
    width: Int
](
    bound: BoundExpr,
    columns: List[Series],
    prepared_columns: List[Series],
    states: List[Series],
    index: Int,
    height: Int,
    batch_size: Int,
    workers: Int,
) raises -> Optional[Series]:
    """`when(c).then(x)` with null other rows over every row, when `x` is a
    whole numeric column: reuse `x`'s values with a validity mask that includes
    the predicate, rather than copying values batch by batch into a new column,
    a copy of the input for every such expression. Only the predicate is
    evaluated in batches. None otherwise."""
    ref node = bound.expr._nodes[index]
    if (
        node.left < 0
        or node.right < 0
        or bound.shapes[node.left] != ROWS
        or bound.dtypes[node.right] != bound.dtypes[index]
    ):
        return None
    var whole = _whole(
        bound, prepared_columns, states, node.right, height, False
    )
    if not whole:
        return None
    var then = whole.take()
    if then.is_chunked() or len(then) != height:
        return None
    var numeric = then._data.isa[Column[Int128]]()
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if then._data.isa[Column[Scalar[D]]]():
            numeric = True
    if not numeric:
        return None
    var prepared_flags = Optional[_ConditionalFlags]()
    var original = _whole(
        bound, prepared_columns, states, node.left, height, False
    )
    if original:
        prepared_flags = _original_conditional_flags(original.take(), height)
    if not prepared_flags:
        var predicate = _rows[width](
            bound,
            columns,
            prepared_columns,
            states,
            node.left,
            height,
            batch_size,
            False,
            workers,
        )
        prepared_flags = _evaluated_whole_conditional_flags(predicate, height)
    if not prepared_flags:
        return None
    var flags = prepared_flags.take()
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if then._data.isa[Column[Scalar[D]]]():
            var masked = then._data[Column[Scalar[D]]].copy()
            masked._bits = _Buffer(
                _and_validity(flags, masked._bits[], masked._offset, height)
            )
            return Series("", masked^).with_dtype(then.dtype())
    var masked = then._data[Column[Int128]].copy()
    masked._bits = _Buffer(
        _and_validity(flags, masked._bits[], masked._offset, height)
    )
    return Series("", masked^).with_dtype(then.dtype())


comptime _EvaluateEntry = def(
    BoundExpr,
    List[Series],
    Int,
    Int,
    Bool,
    List[Int],
    Int,
    Int,
    Optional[ArcPointer[GroupRows]],
    Dict[Int, Series],
    Int,
) raises thin -> Series


def _native_evaluate(
    bound: BoundExpr,
    columns: List[Series],
    height: Int,
    batch_size: Int,
    grouped: Bool,
    groups: List[Int],
    group_count: Int,
    layouts: Int,
    group_rows: Optional[ArcPointer[GroupRows]],
    reduced: Dict[Int, Series],
    workers: Int,
) raises -> Series:
    return _impl_evaluate[8](
        bound,
        columns,
        height,
        batch_size=batch_size,
        grouped=grouped,
        groups=groups,
        group_count=group_count,
        layouts=layouts,
        group_rows=group_rows,
        reduced=reduced,
        workers=workers,
    )
