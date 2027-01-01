"""Schema-only binding and expression shape analysis before execution."""
from std.memory import ArcPointer
from regex_mojo import Regex
from dataframe.text.regex_adapter import compile_pattern, is_literal_pattern
from std.math import isinf, isnan
from dataframe.text.parse import parse_float64, parse_integer
from .expr import (
    HASH,
    IS_CLOSE,
    STR_MATCH_ROWS,
    STR_REPLACE_ROWS,
    REPEAT_BY,
    EXPR_SEARCH_SORTED,
    EXPR_RLE,
    EXPR_EXTEND_CONSTANT,
    EXPR_SAMPLE,
    RLE_ID,
    PEAK_MAX,
    PEAK_MIN,
    RANGE_FRAME,
    NAN_MAX,
    NAN_MIN,
    ENTROPY,
    APPROX_QUANTILE,
    is_value_reduction,
    _bits_float,
    BIT_AND,
    BIT_OR,
    BIT_XOR,
    BIT_NOT,
    SHIFT_LEFT,
    SHIFT_RIGHT,
    BIT_COUNT_ONES,
    BIT_COUNT_ZEROS,
    BIT_LEADING_ZEROS,
    BIT_TRAILING_ZEROS,
    BIT_LEADING_ONES,
    BIT_TRAILING_ONES,
    BITWISE_AND,
    BITWISE_OR,
    BITWISE_XOR,
    is_bitwise,
    is_bit_count,
    is_bitwise_reduction,
    MAP_BATCHES,
    MAP_ELEMENTS,
    is_udf,
    Expr,
    COL,
    _SCALAR_SOURCE,
    ROW_LEN,
    INT_RANGE,
    DROP_NULLS,
    DROP_NANS,
    is_drop,
    is_sequence,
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
    LIT_INT,
    UNTYPED,
    Node,
    LIT_FLOAT,
    LIT_BOOL,
    LIT_STRING,
    ADD,
    SUB,
    MUL,
    GT,
    GE,
    LT,
    LE,
    EQ,
    EQ_MISSING,
    NE_MISSING,
    SUM,
    COUNT,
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
    ANY,
    ALL,
    NULL_COUNT,
    ARG_MIN,
    ARG_MAX,
    MODE,
    SKEW,
    KURTOSIS,
    CORR,
    COV,
    VALUE_COUNTS,
    is_pair_reduction,
    MIN,
    MAX,
    MEAN,
    FIRST,
    LAST,
    N_UNIQUE,
    APPROX_N_UNIQUE,
    STD,
    VAR,
    MEDIAN,
    QUANTILE,
    LEN,
    Node,
    SELECTOR,
    SEP,
    split_names,
    CUM_SUM,
    CUM_COUNT,
    IS_DUPLICATED,
    IS_UNIQUE,
    IS_FIRST_DISTINCT,
    IS_LAST_DISTINCT,
    is_distinct_flag,
    RANK,
    CUM_MIN,
    CUM_MAX,
    ROLLING_SUM,
    ROLLING_STD,
    ROLLING_VAR,
    ROLLING_SUM_BY,
    ROLLING_MIN_BY,
    ROLLING_MAX_BY,
    is_rolling_by,
    ROLLING_MEAN,
    ROLLING_MAX,
    ROLLING_MIN,
    ROLLING_QUANTILE,
    ROLLING_QUANTILE_BY,
    ROLLING_SKEW,
    ROLLING_KURTOSIS,
    ROLLING_RANK,
    ROLLING_RANK_BY,
    ROLLING_AGG,
    ROLLING_CORR,
    ROLLING_COV,
    rolling_pair_float32,
    rolling_options,
    is_fixed_rolling,
    EWM,
    EWM_BY,
    FORWARD_FILL,
    BACKWARD_FILL,
    INTERPOLATE,
    INTERPOLATE_BY,
    CUT,
    QCUT,
    OVER,
    OVER_GLOBAL,
    OVER_JOIN,
    OVER_MAPPING_MASK,
    FLOORDIV,
    DT_DAY,
    DT_NANOSECOND,
    DT_DATE,
    DT_TIME,
    DT_TRUNCATE,
    DT_OFFSET_BY,
    DT_TOTAL,
    DT_STRFTIME,
    DT_STRPTIME,
    DT_QUARTER,
    DT_WEEK,
    DT_ISO_YEAR,
    DT_MILLISECOND,
    DT_MICROSECOND,
    DT_CENTURY,
    DT_MILLENNIUM,
    DT_EPOCH,
    DT_MONTH_START,
    DT_MONTH_END,
    DT_DAYS_IN_MONTH,
    DT_IS_LEAP_YEAR,
    DT_ROUND,
    DT_WITH_TIME_UNIT,
    DT_BUILD,
    DT_REPLACE,
    DT_COMBINE,
    DT_IS_BUSINESS_DAY,
    DT_ADD_BUSINESS_DAYS,
    DT_BUSINESS_DAY_COUNT,
    DT_REPLACE_TZ,
    DT_CONVERT_TZ,
    is_dt_op,
    is_window,
    STR_CONCAT,
    CAST,
    STR_LEN_CHARS,
    STR_LEN_BYTES,
    STR_STARTS_WITH,
    STR_ENDS_WITH,
    STR_CONTAINS,
    STR_EXTRACT,
    STR_EXTRACT_ALL,
    STR_EXTRACT_GROUPS,
    STR_ESCAPE_REGEX,
    STR_REPLACE,
    STR_IS_IN,
    INT_IS_IN,
    CAT_LABELS,
    CAT_PHYSICAL,
    STR_LIKE,
    STR_SLICE,
    STR_PAD,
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
    BIN_DECODE,
    STR_TITLECASE,
    STR_STRIP_PREFIX,
    STR_STRIP_SUFFIX,
    STR_FIND,
    STR_COUNT_MATCHES,
    STR_CONTAINS_ANY,
    STR_REPLACE_MANY,
    STR_ENCODE,
    STR_DECODE,
    STR_TO_INTEGER,
    STR_SPLIT_FIELDS,
    STR_NORMALIZE,
    STR_JSON_DECODE,
    STR_JSON_PATH,
    STR_TO_DECIMAL,
    STRUCT_RENAME,
    STRUCT_WITH_FIELDS,
    STRUCT_JSON_ENCODE,
    STRUCT_UNNEST,
    STRUCT_SELF_FIELD,
    LIST_ITEM,
    LIST_SAMPLE,
    is_nested_op,
    IMPLODE,
    STRUCT_PACK,
    node_children,
    _set_node_children,
    _node,
    struct_pack_names,
    HORIZONTAL,
    HORIZONTAL_ARGS,
    H_ANY,
    H_ALL,
    horizontal_inputs,
    STR_SPLIT,
    STRUCT_FIELD,
    LIST_LEN,
    LIST_GET,
    LIST_CONTAINS,
    LIST_JOIN,
    LIST_SUM,
    LIST_MEAN,
    LIST_CONCAT,
    LIST_DIFF,
    LIST_N_UNIQUE,
    LIST_MEDIAN,
    LIST_STD,
    LIST_VAR,
    LIST_ANY,
    LIST_ALL,
    LIST_ARG_MIN,
    LIST_ARG_MAX,
    LIST_COUNT_MATCHES,
    LIST_HAS,
    is_list_transform,
    is_list_set,
    LIST_EVAL,
    LIST_TO_STRUCT,
    ARR_TO_LIST,
    LIST_TO_ARRAY,
    ARR_FROM_LIST,
    LIST_PRODUCT,
    VECTOR_FOLD,
    EXPR_EXPLODE,
    EXPR_HIST,
    BINS_INDEX,
    BINS_INVALID_LABELS,
    BINS_ENUM,
    LIST_EVAL_AGG,
    LIST_MAX,
    LIST_MIN,
    encode_nodes,
    LIST_EVAL_FILTER,
    ELEMENT,
    decode_nodes,
    is_conditional,
    is_logical,
    is_binary,
    is_unary,
    is_reduction,
    is_comparison,
    REPLACE,
    REPLACE_STRICT,
    is_replace,
    replace_literals,
    is_math,
    ARCTAN2,
    LOG_BASE,
    LOG1P,
    SIGN,
    CBRT,
    TRUNCATE,
    SIN,
    COS,
    TAN,
    ARCSIN,
    ARCCOS,
    ARCTAN,
    SINH,
    COSH,
    TANH,
    ARCSINH,
    ARCCOSH,
    ARCTANH,
    COT,
    DEGREES,
    RADIANS,
    PRODUCT,
    CUM_PROD,
)
from dataframe.kernels.replace import values_dtype, replace_supertype
from .series import Series
from .column_names import ColumnNames
from .dtype import DataType, NUMERIC_DTYPES
from .udf import (
    ELEMENTS_SEES_NULLS,
    ELEMENTS_SKIP_NULLS,
    batch_result_dtype,
)
from .decimal import (
    common_decimal,
    decimal_add_type,
    decimal_mod_type,
    decimal_mul_type,
    decimal_round_type,
    pow10,
)
from .promotion import promoted_operands
from dataframe.kernels.list_reductions import list_match_check
from dataframe.kernels.list_vector import vector_fold_dtype
from dataframe.kernels.list_transforms import (
    list_concat_inner,
    list_diff_inner,
    list_op_name,
)
from dataframe.kernels.horizontal import (
    horizontal_input,
    horizontal_result,
    horizontal_supertype,
)
from dataframe.time.temporal import (
    ambiguous_code,
    non_existent_code,
    parse_every,
    strptime_target,
)

comptime SCALAR = 0
comptime ROWS = 1
comptime AGGREGATE = 2


@fieldwise_init
struct BoundExpr(Copyable):
    var expr: Expr
    var dtypes: List[DataType]
    var shapes: List[Int]
    var aggregated: List[Bool]
    var sources: List[Int]
    # True where the node's whole subtree can run in one fused Float64 kernel.
    var fusible: List[Bool]
    # Validated constant patterns are immutable and shared by every batch.
    var regexes: Optional[ArcPointer[Dict[Int, Regex]]]
    # The row of the whole input that row 0 of the columns it is evaluated
    # over is, which errors naming a row add: a range of an input's rows
    # numbers its rows as the input does.
    var first_row: Int

    def _regex(self, index: Int) -> Optional[Regex]:
        if self.regexes:
            ref patterns = self.regexes.value()[]
            return patterns.get(index)
        return None

    def shape(self) -> Int:
        return self.shapes[len(self.shapes) - 1]


from dataframe.json.decode import validate_json_dtype
from dataframe.json.path import JsonPath


def _text_function_name(op: Int) -> String:
    if op == STR_JSON_PATH:
        return "str.json_path_match"
    if op == STR_JSON_DECODE:
        return "str.json_decode"
    if op == STR_NORMALIZE:
        return "str.normalize"
    if op == STR_TITLECASE:
        return "str.to_titlecase"
    if op == STR_STRIP_PREFIX:
        return "str.strip_prefix"
    if op == STR_STRIP_SUFFIX:
        return "str.strip_suffix"
    if op == STR_FIND:
        return "str.find"
    if op == STR_COUNT_MATCHES:
        return "str.count_matches"
    if op == STR_CONTAINS_ANY:
        return "str.contains_any"
    if op == STR_REPLACE_MANY:
        return "str.replace_many"
    if op == STR_ENCODE:
        return "str.encode"
    if op == STR_DECODE:
        return "str.decode"
    if op == STR_TO_INTEGER:
        return "str.to_integer"
    if op == STR_TO_DECIMAL:
        return "str.to_decimal"
    return "str.split_exact"


def _check_pattern(node: Node) raises -> Optional[Regex]:
    """Raise now for an invalid regular expression in a strict regex
    string operation, and retain the validated pattern for execution."""
    var regex = False
    if node.op == STR_CONTAINS:
        regex = node.integer == 1
    elif node.op == STR_FIND or node.op == STR_COUNT_MATCHES:
        regex = node.integer == 0
    elif (
        node.op == STR_EXTRACT
        or node.op == STR_EXTRACT_ALL
        or node.op == STR_EXTRACT_GROUPS
    ):
        regex = True
    elif node.op == STR_SPLIT:
        regex = node.min_count == 1 and node.text.byte_length() > 0
    elif node.op == STR_REPLACE:
        regex = node.min_count == 0 and not is_literal_pattern(node.text)
        if regex and node.integer > 1:
            raise Error("regex replacement with 'n > 1' not yet supported")
    var compiled: Optional[Regex] = None
    if regex:
        compiled = compile_pattern(node.text, False)
    if node.op == STR_EXTRACT and node.integer < 0:
        raise Error("str.extract group_index must be nonnegative")
    return compiled^


def _check_element_input(node: Node, input: DataType) raises:
    """Raise unless a map_elements function can take `input`'s values: its
    argument's column type (dtypes[1]) is the input's, both are numeric
    (not decimal), or the argument is a String and the input categorical.
    A function that sees nulls (skip_nulls=False) must take an Optional."""
    var argument = node.dtypes[1].value()
    var numeric = (
        argument.is_numeric()
        and not argument.is_decimal()
        and input.is_numeric()
        and not input.is_decimal()
    )
    var text = argument == DataType.STRING and input.is_categorical()
    if (
        input != argument
        and not numeric
        and not text
        and input != DataType.NULL
    ):
        raise Error(
            "map_elements: the function takes "
            + argument.name()
            + " values, but the input is "
            + input.name()
        )
    if (node.min_count & (ELEMENTS_SKIP_NULLS | ELEMENTS_SEES_NULLS)) == 0:
        raise Error(
            "map_elements with skip_nulls=False needs a function that takes"
            " an Optional, which is None at a null"
        )


def with_fields_dtype(
    own: DataType, packed: DataType, names: List[String]
) raises -> DataType:
    """The struct `own` with the new fields of `packed` (its fields after
    the first) named `names`: a field of the same name is replaced in
    place, others are appended in order."""
    var field_names = own.field_names()
    var field_types = own.field_dtypes()
    var added = List[String]()
    for k in range(len(names)):
        var name = names[k]
        if name in added:
            raise Error(
                "struct().with_fields: field '" + name + "' is given twice"
            )
        added.append(name)
        var value = packed.field_dtype(k + 1)
        var at = -1
        for f in range(len(field_names)):
            if field_names[f] == name:
                at = f
        if at >= 0:
            field_types[at] = value
        else:
            field_names.append(name)
            field_types.append(value)
    return DataType.struct(field_names, field_types)


def op_name(op: Int) -> String:
    if is_list_transform(op) or (op >= LIST_LEN and op <= LIST_MEAN):
        return list_op_name(op)
    if op == EXPR_HIST:
        return "hist"
    if op == REPEAT_BY:
        return "repeat_by"
    if op == EXPR_SEARCH_SORTED:
        return "search_sorted"
    if op == EXPR_RLE:
        return "rle"
    if op == EXPR_EXTEND_CONSTANT:
        return "extend_constant"
    if op == EXPR_SAMPLE:
        return "sample"
    if op == RLE_ID:
        return "rle_id"
    if op == PEAK_MAX:
        return "peak_max"
    if op == PEAK_MIN:
        return "peak_min"
    if op == RANGE_FRAME:
        return "range_frame"
    if op == IS_DUPLICATED:
        return "is_duplicated"
    if op == ROLLING_SKEW:
        return "rolling_skew"
    if op == ROLLING_KURTOSIS:
        return "rolling_kurtosis"
    if op == ROLLING_RANK:
        return "rolling_rank"
    if op == ROLLING_AGG:
        return "rolling"
    if op == ROLLING_CORR:
        return "rolling_corr"
    if op == ROLLING_COV:
        return "rolling_cov"
    if op == ROLLING_RANK_BY:
        return "rolling_rank_by"
    if op == IS_UNIQUE:
        return "is_unique"
    if op == IS_FIRST_DISTINCT:
        return "is_first_distinct"
    if op == IS_LAST_DISTINCT:
        return "is_last_distinct"
    if op == APPROX_N_UNIQUE:
        return "approx_n_unique"

    if op == MAP_BATCHES:
        return "map_batches"
    if op == MAP_ELEMENTS:
        return "map_elements"
    if op == DROP_NULLS:
        return "drop_nulls"
    if op == DROP_NANS:
        return "drop_nans"
    if op == EQ_MISSING:
        return "eq_missing"
    if op == NE_MISSING:
        return "ne_missing"
    if is_text_function(op):
        return _text_function_name(op)
    if op == ADD:
        return "+"
    if op == SUB:
        return "-"
    if op == MUL:
        return "*"
    if op == DIV:
        return "/"
    if op == FLOORDIV or op == QUOTIENT:
        return "//"
    if op == MOD or op == REMAINDER:
        return "%"
    if op == POW:
        return "pow"
    if op == GT:
        return ">"
    if op == EQ:
        return "eq"
    if op == NE:
        return "ne"
    if op == CLIP_LOW or op == CLIP_HIGH:
        return "clip"
    if op == NEG:
        return "negation"
    if op == ABS:
        return "abs"
    if op == SQRT:
        return "sqrt"
    if op == EXP:
        return "exp"
    if op == LOG:
        return "log"
    if op == FLOOR:
        return "floor"
    if op == CEIL:
        return "ceil"
    if op == ROUND:
        return "round"
    if op == LOG_BASE:
        return "log"
    if op == LOG1P:
        return "log1p"
    if op == SIGN:
        return "sign"
    if op == CBRT:
        return "cbrt"
    if op == TRUNCATE:
        return "truncate"
    if op == SIN:
        return "sin"
    if op == COS:
        return "cos"
    if op == TAN:
        return "tan"
    if op == ARCSIN:
        return "arcsin"
    if op == ARCCOS:
        return "arccos"
    if op == ARCTAN:
        return "arctan"
    if op == SINH:
        return "sinh"
    if op == COSH:
        return "cosh"
    if op == TANH:
        return "tanh"
    if op == ARCSINH:
        return "arcsinh"
    if op == ARCCOSH:
        return "arccosh"
    if op == ARCTANH:
        return "arctanh"
    if op == COT:
        return "cot"
    if op == DEGREES:
        return "degrees"
    if op == RADIANS:
        return "radians"
    if op == ARCTAN2:
        return "arctan2"
    if op == PRODUCT:
        return "product"
    if op == CUM_PROD:
        return "cum_prod"
    if op == AND or op == BIT_AND:
        return "and"
    if op == OR or op == BIT_OR:
        return "or"
    if op == XOR or op == BIT_XOR:
        return "xor"
    if op == BIT_NOT:
        return "not"
    if op == SHIFT_LEFT:
        return "shift_left"
    if op == SHIFT_RIGHT:
        return "shift_right"
    if op == BIT_COUNT_ONES:
        return "bitwise_count_ones"
    if op == BIT_COUNT_ZEROS:
        return "bitwise_count_zeros"
    if op == BIT_LEADING_ZEROS:
        return "bitwise_leading_zeros"
    if op == BIT_TRAILING_ZEROS:
        return "bitwise_trailing_zeros"
    if op == BIT_LEADING_ONES:
        return "bitwise_leading_ones"
    if op == BIT_TRAILING_ONES:
        return "bitwise_trailing_ones"
    if op == BITWISE_AND:
        return "bitwise_and"
    if op == HASH:
        return "hash"
    if op == IS_CLOSE:
        return "is_close"
    if op == STR_MATCH_ROWS:
        return "str.starts_with/ends_with/contains"
    if op == STR_REPLACE_ROWS:
        return "str.replace"
    if op == NAN_MAX:
        return "nan_max"
    if op == NAN_MIN:
        return "nan_min"
    if op == ENTROPY:
        return "entropy"
    if op == APPROX_QUANTILE:
        return "approx_quantile"
    if op == BITWISE_OR:
        return "bitwise_or"
    if op == BITWISE_XOR:
        return "bitwise_xor"
    if op == OR:
        return "or"
    if op == XOR:
        return "xor"
    if op == NOT:
        return "not"
    if op == FILL_NULL:
        return "fill_null"
    if op == FILL_NAN:
        return "fill_nan"
    if op == IS_NAN:
        return "is_nan"
    if op == IS_NOT_NAN:
        return "is_not_nan"
    if op == IS_FINITE:
        return "is_finite"
    if op == IS_INFINITE:
        return "is_infinite"
    if op == ANY:
        return "any"
    if op == ALL:
        return "all"
    if op == INTERPOLATE:
        return "interpolate"
    if op == INTERPOLATE_BY:
        return "interpolate_by"
    if op == CUT:
        return "cut"
    if op == QCUT:
        return "qcut"
    if op == NULL_COUNT:
        return "null_count"
    if op == MIN:
        return "min"
    if op == MAX:
        return "max"
    if op == MEAN:
        return "mean"
    if op == FIRST:
        return "first"
    if op == LAST:
        return "last"
    if op == N_UNIQUE:
        return "n_unique"
    if op == STD:
        return "std"
    if op == VAR:
        return "var"
    if op == MEDIAN:
        return "median"
    if op == ARG_MIN:
        return "arg_min"
    if op == ARG_MAX:
        return "arg_max"
    if op == MODE:
        return "mode"
    if op == SKEW:
        return "skew"
    if op == KURTOSIS:
        return "kurtosis"
    if op == CORR:
        return "corr"
    if op == COV:
        return "cov"
    if op == VALUE_COUNTS:
        return "value_counts"
    if op == QUANTILE:
        return "quantile"
    if op == LEN:
        return "len"
    if op == SUM:
        return "sum"
    if op == COUNT:
        return "count"
    if op == REPLACE:
        return "replace"
    if op == REPLACE_STRICT:
        return "replace_strict"
    if is_comparison(op):
        return "comparison"
    return "operation " + String(op)


def _numeric(dtype: DataType) -> Bool:
    return dtype.is_numeric()


def _weighted_rolling_type(
    node: Node, input: DataType
) raises -> Optional[DataType]:
    """The type of a fixed rolling window with weights, after checking
    them (None without weights): Float64, Float32 for a sum, extreme or
    quantile of Float32, as the products of values and weights are."""
    var options = rolling_options(node)
    if len(options.weights) == 0:
        return None
    if not _numeric(input):
        raise Error(
            "weighted rolling windows require a numeric expression, found "
            + input.name()
        )
    if len(options.weights) != Int(node.integer):
        raise Error("weights must hold window_size values")
    var total = Float64(0)
    for w in options.weights:
        total += w
    if (
        total == 0
        and node.op != ROLLING_SUM
        and (node.op != ROLLING_MIN and node.op != ROLLING_MAX)
    ):
        raise Error("weights must not sum to zero")
    var keeps = (
        node.op == ROLLING_SUM
        or node.op == ROLLING_MIN
        or node.op == ROLLING_MAX
        or node.op == ROLLING_QUANTILE
    )
    if keeps and input == DataType.FLOAT32:
        return DataType.FLOAT32
    if keeps and input == DataType.FLOAT16 and node.op != ROLLING_QUANTILE:
        # A rolling sum, min or max of Float16 stays Float16 (computed in
        # Float64 and rounded once); interpolated windows give Float64.
        return DataType.FLOAT16
    return DataType.FLOAT64


def _rolling_pair_type(node: Node, input: DataType) raises -> DataType:
    """The type of a rolling correlation or covariance of the struct of
    its two inputs (see `rolling_pair_float32`)."""
    var fields = input.field_dtypes()
    if len(fields) != 2 or not _numeric(fields[0]) or not _numeric(fields[1]):
        raise Error(op_name(node.op) + " requires two numeric expressions")
    if node.min_count < 0:
        raise Error("ddof must be nonnegative")
    if rolling_pair_float32(fields[0], fields[1]):
        return DataType.FLOAT32
    return DataType.FLOAT64


def _rolling_agg_type(
    nodes: List[Node],
    sources: List[Int],
    types: List[DataType],
    columns: List[Series],
    node: Node,
) raises -> DataType:
    """Check a rolling aggregation's window and bind the aggregation over
    the fields of its input struct: its result type."""
    from dataframe.time.temporal import parse_interval
    from dataframe.time.windows import closed_sides, positive_period

    if node.integer == 1:
        raise Error(
            "rolling does not support a selector inside a horizontal"
            " reduction; name the columns instead"
        )
    var window = split_names(node.text2)
    positive_period(window[0])
    _ = parse_interval(window[1])
    _ = closed_sides(window[2])
    var input = types[node.left]
    var names = input.field_names()
    var dtypes = input.field_dtypes()
    if not (dtypes[0].is_date() or dtypes[0].is_datetime()):
        raise Error(
            "rolling requires a Date or Datetime index, found "
            + dtypes[0].name()
        )
    # The columns packed, where the struct is not computed already: an enum
    # column binds as an enum, so operations that cannot order its labels
    # are refused.
    var packed = List[Int]()
    if nodes[node.left].op == STRUCT_PACK:
        packed = node_children(nodes[node.left])
    var fields = List[Series](capacity=len(names))
    for k in range(len(names)):
        var source = sources[packed[k]] if k < len(packed) else -1
        if source >= 0:
            fields.append(columns[source].slice(0, 0).rename(names[k]))
        else:
            fields.append(Series.full_null(names[k], dtypes[k], 0))
    var body = bind(Expr(decode_nodes(node.text), "rolling"), fields)
    # A value without rows (a literal) is every window's value.
    if body.shape() != AGGREGATE and body.shape() != SCALAR:
        raise Error(
            "rolling requires an expression that reduces each window to one"
            " value, such as sum() or implode()"
        )
    return body.dtypes[len(body.dtypes) - 1]


def _check_rolling_rank(node: Node, input: DataType) raises:
    """A rolling rank orders numbers, Booleans and temporal values."""
    var method = rolling_options(node).rank_method
    if (
        method != "average"
        and method != "min"
        and method != "max"
        and method != "dense"
        and method != "random"
    ):
        raise Error("rank method must be average, min, max, dense or random")
    if not (_numeric(input) or input == DataType.BOOL or input.is_temporal()):
        raise Error(
            op_name(node.op)
            + " requires a numeric, Boolean or temporal expression, found "
            + input.name()
        )


def _rolling_rank_type(node: Node) raises -> DataType:
    """An average rank is Float64; the others count rows, UInt32."""
    if rolling_options(node).rank_method == "average":
        return DataType.FLOAT64
    return DataType.UINT32


def _narrow_float(dtype: DataType) -> Bool:
    """Float32 or Float16: a float whose elementwise results keep its own
    width rather than widening to Float64."""
    return dtype == DataType.FLOAT32 or dtype == DataType.FLOAT16


def _ewm_type(
    node: Node,
    input: DataType,
    types: List[DataType],
    shapes: List[Int],
    i: Int,
) raises -> DataType:
    """The type of an exponentially weighted function of `input`, after
    checking its options: Float32 and Float16 keep their type, other
    numbers give Float64."""
    from dataframe.time.windows import ewm_half_life

    if not _numeric(input):
        raise Error(
            "ewm functions require a numeric expression, found " + input.name()
        )
    if node.op == EWM:
        if node.text2 != "":
            raise Error(node.text2)
        if node.integer < 0:
            raise Error("min_samples must be nonnegative")
    else:
        if node.right < 0 or node.right >= i or shapes[node.right] != ROWS:
            raise Error("ewm_*_by requires a row-valued by expression")
        var index = types[node.right]
        if not (index.is_date() or index.is_datetime()):
            raise Error("ewm_*_by requires a Date or Datetime index")
        _ = ewm_half_life(node.text, index)
    return input if _narrow_float(input) else DataType.FLOAT64


def _rolling_quantile_type(node: Node, input: DataType) raises -> DataType:
    """The type of a rolling quantile of `input`, after checking its
    options: Float32 and decimals keep their type (a quantile lies among
    the values, and interpolation stays at their precision), other numbers
    give Float64."""
    if not _numeric(input):
        raise Error(
            "rolling_quantile requires a numeric expression, found "
            + input.name()
        )
    var options = rolling_options(node)
    if not (options.quantile >= 0 and options.quantile <= 1):
        raise Error("quantile must be between 0 and 1")
    var method = options.method
    if (
        method != "linear"
        and method != "nearest"
        and method != "lower"
        and method != "higher"
        and method != "midpoint"
        and method != "equiprobable"
    ):
        raise Error(
            "interpolation must be nearest, lower, higher, midpoint, linear"
            " or equiprobable"
        )
    if input == DataType.FLOAT32 or input.is_decimal():
        return input
    return DataType.FLOAT64


def temporal_result(
    op: Int, left: DataType, right: DataType
) raises -> DataType:
    """Result type of + - * // involving a temporal operand."""
    var ok = False
    var result = left
    if op == SUB and left == right and left.is_datetime():
        result = DataType.duration(left.unit())
        ok = True
    elif op == SUB and left == right and left.is_date():
        result = DataType.duration("ms")
        ok = True
    elif op == SUB and left == right and left.is_time():
        result = DataType.duration("ns")
        ok = True
    elif (op == ADD or op == SUB) and left.is_duration() and right == left:
        result = left
        ok = True
    elif (
        (op == ADD or op == SUB) and left.is_datetime() and right.is_duration()
    ):
        ok = left.unit() == right.unit()
        result = left
    elif op == ADD and left.is_duration() and right.is_datetime():
        ok = left.unit() == right.unit()
        result = right
    elif (op == ADD or op == SUB) and left.is_date() and right.is_duration():
        result = DataType.datetime(right.unit())
        ok = True
    elif (
        (op == MUL or op == FLOORDIV)
        and left.is_duration()
        and right == DataType.INT64
    ):
        result = left
        ok = True
    elif op == MUL and left == DataType.INT64 and right.is_duration():
        result = right
        ok = True
    if not ok:
        raise Error(
            op_name(op)
            + " is not defined for "
            + left.name()
            + " and "
            + right.name()
            + "; cast to matching temporal types and units"
        )
    return result


def _element_type(dtype: DataType) raises -> DataType:
    """The type at the bottom of a list or array type; any other type as
    it is."""
    var out = dtype
    while out.is_list_like():
        out = out.inner()
    return out


def _list_arithmetic_dtype(
    op: Int, left: DataType, right: DataType
) raises -> DataType:
    """The type of arithmetic on two lists' (or arrays') elements, or on a
    list's elements and a scalar."""
    if left.is_list_like() or right.is_list_like():
        if left.is_list_like() and right.is_list_like():
            if left.is_array() != right.is_array():
                raise Error(
                    op_name(op)
                    + " needs two lists or two arrays, found "
                    + left.name()
                    + " and "
                    + right.name()
                    + "; use arr().to_list() or list().to_array()"
                )
            if left.width() != right.width():
                raise Error(
                    op_name(op)
                    + " needs arrays of the same width, found "
                    + left.name()
                    + " and "
                    + right.name()
                )
        var inner = _list_arithmetic_dtype(
            op,
            left.inner() if left.is_list_like() else left,
            right.inner() if right.is_list_like() else right,
        )
        var width = max(left.width(), right.width())
        if left.is_array() or right.is_array():
            return DataType.array(inner, width)
        return DataType.list(inner)
    if not _numeric(left) or not _numeric(right):
        raise Error(
            op_name(op)
            + " on lists requires numeric elements, found "
            + left.name()
            + " and "
            + right.name()
        )
    if op == DIV and left.is_integer() and right.is_integer():
        return DataType.FLOAT64
    var operands = promoted_operands(left, right, True)
    if operands:
        var pair = operands.value()
        return _binary_dtype(op, pair[0], pair[1])
    return _binary_dtype(op, left, right)


def _binary_dtype(op: Int, left: DataType, right: DataType) raises -> DataType:
    var missing = op == EQ_MISSING or op == NE_MISSING
    if missing and (left == DataType.NULL or right == DataType.NULL):
        return DataType.BOOL
    if (
        missing
        and (left.is_categorical() or left == DataType.STRING)
        and (right.is_categorical() or right == DataType.STRING)
    ):
        return DataType.BOOL
    var equality = missing or op == EQ or op == NE
    if equality and left.is_list_like() and right.is_list_like():
        # Compared by value, whatever the widths.
        if left.physical() == right.physical():
            return DataType.BOOL
    elif (
        not equality
        and op != FILL_NULL
        and (left.is_nested() or right.is_nested())
    ):
        # A fill only moves whole rows, which any type allows; two nested
        # types that differ meet the matching-dtypes check below.
        raise Error(
            op_name(op)
            + " does not support list or struct operands, found "
            + left.name()
            + " and "
            + right.name()
        )
    if op == KEEP_NULLS:
        return right
    if (left.is_temporal() or right.is_temporal()) and (
        op == ADD or op == SUB or op == MUL or op == FLOORDIV
    ):
        return temporal_result(op, left, right)
    if op == STR_CONCAT:
        if left != DataType.STRING or right != DataType.STRING:
            raise Error(
                "concat_str requires string operands, found "
                + left.name()
                + " and "
                + right.name()
            )
        return DataType.STRING
    if left.is_decimal() or right.is_decimal():
        if not left.is_decimal() or not right.is_decimal():
            raise Error(op_name(op) + " requires two decimal operands")
        if is_comparison(op) or missing:
            return DataType.BOOL
        # Decimal arithmetic result types: sums and differences at the
        # larger scale with one more integer digit, exact products, and
        # quotients (true or floored) as DOUBLE, and remainders at the
        # larger scale.
        if op == ADD or op == SUB:
            return decimal_add_type(left, right)
        if op == MUL:
            return decimal_mul_type(left, right)
        if op == DIV or op == FLOORDIV:
            return DataType.FLOAT64
        if op == MOD or op == REMAINDER:
            return decimal_mod_type(left, right)
        if op == FILL_NULL:
            return common_decimal(left, right)
        raise Error(op_name(op) + " is not supported for decimal operands")
    if (is_logical(op) or is_bitwise(op)) and (
        (left == DataType.BOOL and right.is_integer())
        or (left.is_integer() and right == DataType.BOOL)
    ):
        raise Error(
            op_name(op)
            + " does not mix Bool and integer operands, found "
            + left.name()
            + " and "
            + right.name()
            + "; cast one side"
        )
    if left != right:
        raise Error(
            op_name(op)
            + " requires matching dtypes, found "
            + left.name()
            + " and "
            + right.name()
            + "; use typed literals"
        )
    if op == EQ or op == NE or missing:
        return DataType.BOOL
    if is_comparison(op):
        return DataType.BOOL
    if is_bitwise(op):
        if not _bit_integer(left):
            raise Error(
                op_name(op)
                + " requires integer operands of at most 64 bits, found "
                + left.name()
            )
        return left
    if is_logical(op):
        if left.is_integer():
            # Bitwise on integers (binding rewrites the op to BIT_*).
            if not _bit_integer(left):
                raise Error(
                    op_name(op)
                    + " requires integers of at most 64 bits, found "
                    + left.name()
                )
            return left
        if left != DataType.BOOL:
            raise Error(
                op_name(op) + " requires bool operands, found " + left.name()
            )
        return DataType.BOOL
    if op == FILL_NULL:
        return left
    if op == FILL_NAN:
        if not left.is_float():
            raise Error(
                "fill_nan requires float operands, found " + left.name()
            )
        return left
    if not _numeric(left):
        raise Error(
            op_name(op) + " requires numeric operands, found " + left.name()
        )
    if op == QUOTIENT and not left.is_integer():
        raise Error("// requires integers, found " + left.name())
    if op == DIV:
        # Integer division yields float64; narrower floats keep their type.
        return left if _narrow_float(left) else DataType.FLOAT64
    return left


def _bit_integer(dtype: DataType) -> Bool:
    """Whether the integer bit operations take `dtype`: an integer of at
    most 64 bits."""
    return dtype.is_integer() and dtype.bit_width() <= 64


def _unary_dtype(op: Int, input: DataType) raises -> DataType:
    if op == HASH:
        return DataType.UINT64
    if op == BIT_NOT or is_bit_count(op) or (op == NOT and input.is_integer()):
        if not _bit_integer(input):
            raise Error(
                op_name(op)
                + " requires an integer operand of at most 64 bits, found "
                + input.name()
            )
        return DataType.UINT32 if is_bit_count(op) else input
    if (op == NEG or op == ABS) and input.is_duration():
        return input
    if op == IS_NULL or op == IS_NOT_NULL:
        return DataType.BOOL
    if op == NOT:
        if input != DataType.BOOL:
            raise Error("not requires a bool operand, found " + input.name())
        return DataType.BOOL
    if op >= IS_NAN and op <= IS_INFINITE:
        if not input.is_float():
            raise Error(
                op_name(op) + " requires a float operand, found " + input.name()
            )
        return DataType.BOOL
    if not _numeric(input):
        raise Error(
            op_name(op) + " requires a numeric operand, found " + input.name()
        )
    if op == SIGN or op == TRUNCATE:
        return input
    if op == SQRT or op == EXP or op == LOG or is_math(op):
        return input if _narrow_float(input) else DataType.FLOAT64
    return input


def _reaches(nodes: List[Node], root: Int, op: Int) -> Bool:
    """Whether the subtree under `root` contains a node with `op`."""
    var pending = List[Int]()
    pending.append(root)
    while len(pending) > 0:
        var index = pending.pop()
        if index < 0:
            continue
        ref node = nodes[index]
        if node.op == op:
            return True
        for child in node_children(node):
            pending.append(child)
    return False


def _reduction_dtype(node: Node, input: DataType) raises -> DataType:
    var op = node.op
    if op == IMPLODE:
        return DataType.list(input)
    if op == COUNT or op == NULL_COUNT or op == LEN:
        return DataType.INT64
    if op == FIRST or op == LAST:
        # A value taken as it is: any type, list and struct included.
        return input
    if op == N_UNIQUE and input.is_nested():
        # Lists and structs are counted by value, as keys compare them.
        return DataType.INT64
    if input.is_nested():
        raise Error(
            op_name(op)
            + " does not support list or struct expressions yet, found "
            + input.name()
        )
    if op == SUM:
        if input.is_duration():
            return input
        if input == DataType.BOOL:
            # Count true values as UInt32 by summing a
            # Boolean (its index type), not the Int64 of count and len.
            return DataType.UINT32
        if not _numeric(input):
            raise Error(
                "sum requires a numeric expression, found " + input.name()
            )
        return input.sum_type()
    if op == PRODUCT:
        if not _numeric(input) and input != DataType.BOOL:
            raise Error(
                "product requires a numeric expression, found " + input.name()
            )
        return input.product_type()
    if op == APPROX_N_UNIQUE:
        return DataType.UINT32
    if op == NAN_MAX or op == NAN_MIN:
        if not input.is_float():
            # Binding reads it as max or min (`_bind`).
            return input
        return input
    if op == APPROX_QUANTILE:
        if not _numeric(input):
            raise Error(
                "approx_quantile requires a numeric expression, found "
                + input.name()
            )
        if not (node.floating >= 0 and node.floating <= 1):
            raise Error("quantile must be between 0 and 1")
        return input
    if op == ENTROPY:
        if not _numeric(input):
            raise Error(
                "entropy requires a numeric expression, found " + input.name()
            )
        return DataType.FLOAT32 if input == DataType.FLOAT32 else (
            DataType.FLOAT64
        )
    if is_bitwise_reduction(op):
        if input != DataType.BOOL and not _bit_integer(input):
            raise Error(
                op_name(op)
                + " requires an integer or Bool expression of at most 64"
                " bits, found " + input.name()
            )
        return input
    if op == N_UNIQUE:
        return DataType.INT64
    if op == ANY or op == ALL:
        if input != DataType.BOOL:
            raise Error(
                op_name(op)
                + " requires a bool expression, found "
                + input.name()
            )
        return DataType.BOOL
    if op == MIN or op == MAX or op == FIRST or op == LAST:
        return input
    if op == ARG_MIN or op == ARG_MAX:
        return DataType.UINT32
    if op == MODE:
        return DataType.list(input)
    if op == VALUE_COUNTS:
        var names = split_names(node.text)
        if names[0] == names[1]:
            raise Error(
                "value_counts count name must differ from the value name: "
                + names[0]
            )
        var types: List[DataType] = [
            input,
            DataType.FLOAT64 if (node.integer & 2) != 0 else DataType.UINT32,
        ]
        return DataType.list(DataType.struct(names, types))
    if op == SKEW or op == KURTOSIS:
        if not _numeric(input):
            raise Error(
                op_name(op)
                + " requires a numeric expression, found "
                + input.name()
            )
        return DataType.FLOAT64
    if op == MEAN or op == STD or op == VAR or op == MEDIAN or op == QUANTILE:
        if op == MEAN and input.is_decimal():
            # Use Float64 because a mean can require more fractional digits
            # than the input's fixed decimal scale (#341).
            return DataType.FLOAT64
        if op == MEAN and input == DataType.BOOL:
            # The share of true values among the valid ones.
            return DataType.FLOAT64
        if not _numeric(input):
            raise Error(
                op_name(op)
                + " requires a numeric expression, found "
                + input.name()
            )
        if (op == STD or op == VAR) and node.integer < 0:
            raise Error("ddof must be nonnegative")
        if op == QUANTILE:
            if not (node.floating >= 0 and node.floating <= 1):
                raise Error("quantile must be between 0 and 1")
            var method = node.text
            if (
                method != "linear"
                and method != "nearest"
                and method != "lower"
                and method != "higher"
                and method != "midpoint"
                and method != "equiprobable"
            ):
                raise Error(
                    "interpolation must be nearest, lower, higher, midpoint,"
                    " linear or equiprobable"
                )
        if (op == MEDIAN or op == QUANTILE) and input == DataType.FLOAT32:
            # A median or quantile lies among or between the values, so
            # Float32 stays Float32.
            return DataType.FLOAT32
        if input == DataType.FLOAT16:
            # Float16 is a storage format: the statistic is computed in
            # Float64 and rounded once to the column's own type, so a
            # Float16 column summarizes as Float16 (as Polars does).
            return DataType.FLOAT16
        return DataType.FLOAT64
    raise Error("Unsupported reduction: " + op_name(op))


def _fusible(expr: Expr, types: List[DataType], fuse: Bool) -> List[Bool]:
    """Float64 columns and literals, and + - * / or comparisons over them."""
    var n = len(expr._nodes)
    var result = List[Bool](length=n, fill=False)
    if not fuse:
        return result^
    for i in range(n):
        ref node = expr._nodes[i]
        if node.op == COL or node.op == LIT_FLOAT:
            result[i] = types[i] == DataType.FLOAT64
        elif (
            node.op == ADD or node.op == SUB or node.op == MUL or node.op == DIV
        ) or is_comparison(node.op):
            result[i] = (
                result[node.left]
                and result[node.right]
                and types[node.left] == DataType.FLOAT64
                and types[node.right] == DataType.FLOAT64
            )
            # A comparison of two leaves (columns or literals) runs faster
            # in the bitmap kernel than through the fused interpreter (#327);
            # comparisons over arithmetic still fuse.
            if (
                is_comparison(node.op)
                and _leaf(expr, node.left)
                and _leaf(expr, node.right)
            ):
                result[i] = False
    return result^


def _leaf(expr: Expr, index: Int) -> Bool:
    var op = expr._nodes[index].op
    return op == COL or op == LIT_FLOAT


def _dt_dtype(node: Node, input: DataType) raises -> DataType:
    var op = node.op
    if (
        op == DT_BUILD
        or op == DT_REPLACE
        or op == DT_COMBINE
        or op == DT_ADD_BUSINESS_DAYS
        or op == DT_BUSINESS_DAY_COUNT
    ):
        if not input.is_struct():
            raise Error("temporal constructor requires field inputs")
        if op == DT_BUILD:
            return DataType.parse(node.text)
        var base = input.field_dtype(0)
        if not (base.is_date() or base.is_datetime()):
            raise Error("calendar operation requires date or datetime input")
        if op == DT_COMBINE:
            if not input.field_dtype(1).is_time():
                raise Error("combine requires a time expression")
            return DataType.datetime(node.text, base.time_zone())
        if op == DT_BUSINESS_DAY_COUNT:
            if not base.is_date() or not input.field_dtype(1).is_date():
                raise Error("business_day_count requires dates")
            return DataType.INT64
        if op == DT_ADD_BUSINESS_DAYS:
            if (
                node.text != "raise"
                and node.text != "forward"
                and node.text != "backward"
            ):
                raise Error("roll must be raise, forward or backward")
        else:
            _ = ambiguous_code(node.text)
            if base.is_date():
                for name in input.field_names():
                    if (
                        name == "hour"
                        or name == "minute"
                        or name == "second"
                        or name == "microsecond"
                    ):
                        raise Error("date values have no time-of-day fields")
        return base
    if op == DT_WITH_TIME_UNIT:
        if input.is_datetime():
            return DataType.datetime(node.text, input.time_zone())
        if input.is_duration():
            return DataType.duration(node.text)
        raise Error("with_time_unit requires datetime or duration")
    if op == DT_EPOCH:
        if not (input.is_date() or input.is_datetime()):
            raise Error("epoch requires date or datetime")
        if (
            node.text != "ns"
            and node.text != "us"
            and node.text != "ms"
            and (
                node.text2 == "timestamp"
                or (node.text != "s" and node.text != "d")
            )
        ):
            raise Error("invalid epoch time unit: " + node.text)
        return DataType.INT64
    if op >= DT_QUARTER and op <= DT_IS_LEAP_YEAR:
        var subsecond = op == DT_MILLISECOND or op == DT_MICROSECOND
        if subsecond:
            if not (input.is_datetime() or input.is_time()):
                raise Error("subsecond fields require datetime or time")
        elif not (input.is_date() or input.is_datetime()):
            raise Error("calendar fields require date or datetime")
        if op == DT_MONTH_START or op == DT_MONTH_END:
            return input
        if op == DT_IS_LEAP_YEAR:
            return DataType.BOOL
        return DataType.INT64
    if op == DT_IS_BUSINESS_DAY:
        if not (input.is_date() or input.is_datetime()):
            raise Error("is_business_day requires date or datetime")
        return DataType.BOOL
    if op == DT_STRPTIME:
        if input != DataType.STRING:
            raise Error(
                "strptime requires a string expression, found " + input.name()
            )
        if len(node.dtypes) == 0 or not node.dtypes[0]:
            raise Error("Unknown dtype: " + node.text2)
        var target = node.dtypes[0].value()
        if not (target.is_date() or target.is_datetime() or target.is_time()):
            raise Error("strptime target must be date, datetime, or time")
        return strptime_target(target, node.text)
    if op == DT_REPLACE_TZ or op == DT_CONVERT_TZ:
        var name = (
            "replace_time_zone" if op == DT_REPLACE_TZ else "convert_time_zone"
        )
        if not input.is_datetime():
            raise Error(
                name + " requires a datetime expression, found " + input.name()
            )
        if op == DT_CONVERT_TZ and node.text.byte_length() == 0:
            raise Error(
                "convert_time_zone needs a time zone; use"
                " replace_time_zone('') to drop one"
            )
        if op == DT_REPLACE_TZ:
            var options = node.text2.split(",")
            _ = ambiguous_code(String(options[0]))
            _ = non_existent_code(String(options[1]))
        return input.with_time_zone(node.text)
    if op == DT_TOTAL:
        if not input.is_duration():
            raise Error(
                "total requires a duration expression, found " + input.name()
            )
        var unit = node.text
        if (
            unit != "days"
            and unit != "hours"
            and unit != "minutes"
            and unit != "seconds"
            and unit != "milliseconds"
            and unit != "microseconds"
            and unit != "nanoseconds"
        ):
            raise Error("unknown total unit: " + unit)
        return DataType.INT64
    if not (input.is_date() or input.is_datetime() or input.is_time()):
        raise Error(
            "dt operations require a date, datetime, or time expression, found "
            + input.name()
        )
    if op == DT_STRFTIME:
        return DataType.STRING
    if op == DT_DATE:
        if not input.is_datetime():
            raise Error("dt.date requires a datetime expression")
        return DataType.DATE
    if op == DT_TIME:
        if not input.is_datetime():
            raise Error("dt.time requires a datetime expression")
        return DataType.TIME
    if op == DT_TRUNCATE or op == DT_OFFSET_BY or op == DT_ROUND:
        _ = parse_every(node.text)
        return input
    if input.is_time() and op <= DT_DAY:
        raise Error("time values have no calendar fields")
    if input.is_date() and op > DT_DAY and op <= DT_NANOSECOND:
        raise Error("date values have no time-of-day fields")
    return DataType.INT64


def _literal_text(node: Node) -> String:
    if node.op == LIT_INT:
        return String(node.integer)
    return String(node.floating)


def _check_adoption(node: Node, target: DataType) raises:
    """Raise unless an untyped literal can take `target` exactly."""
    var kind = "integer" if node.op == LIT_INT else "float"
    var hint = (
        "; write lit(...) with an explicit type, or cast the other operand"
    )
    if not target.is_numeric():
        raise Error(
            kind
            + " literal "
            + _literal_text(node)
            + " cannot be used with "
            + target.name()
            + hint
        )
    if node.op == LIT_FLOAT and not target.is_float():
        raise Error(
            "float literal "
            + _literal_text(node)
            + " cannot adopt "
            + target.name()
            + " (no implicit float-to-integer conversion)"
            + hint
        )
    if node.op == LIT_INT and target.is_decimal():
        # The literal is a number: it must fit the integer digits.
        var limit = pow10(target.precision() - target.scale())
        var value = node.integer.cast[DType.int128]()
        if value >= limit or value <= -limit:
            raise Error(
                "integer literal "
                + _literal_text(node)
                + " does not fit "
                + target.name()
                + hint
            )
    if node.op == LIT_INT and target.is_integer():
        var value = node.integer.cast[DType.int128]()
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            comptime if D.is_integral():
                if target == DataType.of(D) and (
                    value < Scalar[D].min.cast[DType.int128]()
                    or (
                        D != DType.uint128
                        and value > Scalar[D].max.cast[DType.int128]()
                    )
                ):
                    raise Error(
                        "integer literal "
                        + _literal_text(node)
                        + " does not fit "
                        + target.name()
                        + hint
                    )


def _adopt(
    mut nodes: List[Node],
    mut types: List[DataType],
    root: Int,
    target: DataType,
) raises:
    """Give every untyped node under `root` the dtype `target`.

    Literal leaves are range-checked and rewritten to typed literals; an
    integer adopting a float type becomes a float literal (so Float64
    expressions stay fusible).
    """
    if root < 0 or not types[root].is_untyped():
        return
    types[root] = target
    var op = nodes[root].op
    if (op == LIT_INT or op == LIT_FLOAT) and nodes[root].text == UNTYPED:
        _check_adoption(nodes[root], target)
        if op == LIT_INT and target.is_float():
            nodes[root].op = LIT_FLOAT
            nodes[root].floating = Float64(nodes[root].integer)
        elif op == LIT_INT and target.is_decimal():
            # A decimal literal holds its stored integer, the number
            # scaled by 10^scale; 128-bit ones keep the high word in text2.
            var raw = nodes[root].integer.cast[DType.int128]() * pow10(
                target.scale()
            )
            nodes[root].integer = raw.cast[DType.int64]()
            if target.decimal_width() == 128:
                nodes[root].text2 = String((raw >> 64).cast[DType.int64]())
        nodes[root].text = target.name()
        nodes[root].dtypes = [Optional(target)]
        return
    var left = nodes[root].left
    var right = nodes[root].right
    var extra = nodes[root].extra
    _adopt(nodes, types, left, target)
    _adopt(nodes, types, right, target)
    _adopt(nodes, types, extra, target)


def _default(
    mut nodes: List[Node], mut types: List[DataType], root: Int
) raises:
    """Give an untyped subexpression its standalone type (Int64/Float64)."""
    if root >= 0 and types[root].is_untyped():
        _adopt(nodes, types, root, types[root].default())


def _join_untyped(a: DataType, b: DataType) -> DataType:
    """The untyped result of combining two untyped operands."""
    if a == DataType.UNTYPED_FLOAT or b == DataType.UNTYPED_FLOAT:
        return DataType.UNTYPED_FLOAT
    return DataType.UNTYPED_INT


def _stays_untyped(op: Int) -> Bool:
    """Binary operations whose untyped operands keep the result untyped."""
    return (
        op == ADD
        or op == SUB
        or op == MUL
        or op == FLOORDIV
        or op == MOD
        or op == QUOTIENT
        or op == REMAINDER
        or op == POW
        or op == CLIP_LOW
        or op == CLIP_HIGH
    )


def _horizontal_target(untyped: DataType, other: DataType) -> DataType:
    """What an untyped input of a horizontal reduction adopts beside a
    typed one: an integer takes a number's type, a float a float's, and
    otherwise the literal keeps its own default (Int64 or Float64) for the
    supertype to combine."""
    if other.is_float() or (
        untyped == DataType.UNTYPED_INT and other.is_integer()
    ):
        return other
    return untyped.default()


def _target(other: DataType) -> DataType:
    """What an untyped operand adopts next to `other`: Int64 beside temporal
    types (for duration * n), otherwise `other` itself."""
    return DataType.INT64 if other.is_temporal() else other


def _packed_count(text: String) -> Int:
    """How many values `pack_literals` packed into text."""
    var bytes = text.as_bytes()
    var count = 0
    var at = 0
    while at < len(bytes):
        var length = 0
        while bytes[at] != 58:
            length = length * 10 + Int(bytes[at]) - 48
            at += 1
        at += 1 + length
        count += 1
    return count


def _text_function_dtype(node: Node) raises -> DataType:
    """The result dtype of a text_functions.mojo operation, after checking
    its arguments."""
    var op = node.op
    if op == STR_JSON_PATH:
        _ = JsonPath(node.text)
        return DataType.STRING
    if op == STR_TO_DECIMAL:
        if node.min_count < 0 or node.min_count > 38:
            raise Error(
                "str.to_decimal scale must be between 0 and 38, found "
                + String(node.min_count)
            )
        return DataType.decimal(38, node.min_count)
    if op == STR_JSON_DECODE:
        if len(node.dtypes) != 1 or not node.dtypes[0]:
            raise Error("str.json_decode requires an output dtype")
        var target = node.dtypes[0].value()
        validate_json_dtype(target)
        return target
    if op == STR_NORMALIZE:
        if node.text not in ["NFC", "NFD", "NFKC", "NFKD"]:
            raise Error("str.normalize form must be NFC, NFD, NFKC or NFKD")
        return DataType.STRING
    if op == STR_FIND or op == STR_COUNT_MATCHES:
        return DataType.UINT32
    if op == STR_CONTAINS_ANY or op == STR_REPLACE_MANY:
        var patterns = _packed_count(node.text)
        if patterns == 0:
            raise Error(op_name(op) + " needs at least one pattern")
        if op == STR_CONTAINS_ANY:
            return DataType.BOOL
        var replacements = _packed_count(node.text2)
        if replacements != 1 and replacements != patterns:
            raise Error(
                "str.replace_many needs one replacement, or one per pattern;"
                " found "
                + String(replacements)
                + " for "
                + String(patterns)
                + " patterns"
            )
        return DataType.STRING
    if op == STR_ENCODE or op == STR_DECODE:
        if node.text != "hex" and node.text != "base64":
            raise Error(
                op_name(op)
                + " encoding must be 'hex' or 'base64', found '"
                + node.text
                + "'"
            )
        return DataType.STRING if op == STR_ENCODE else DataType.BINARY
    if op == STR_TO_INTEGER:
        if node.min_count < 2 or node.min_count > 36:
            raise Error(
                "str.to_integer base must be between 2 and 36, found "
                + String(node.min_count)
            )
        return DataType.INT64
    if op == STR_SPLIT_FIELDS:
        if node.min_count < 1:
            raise Error(
                "str.split_exact needs n >= 0 and str.splitn needs n >= 1"
            )
        var names = List[String]()
        var dtypes = List[DataType]()
        for k in range(node.min_count):
            names.append("field_" + String(k))
            dtypes.append(DataType.STRING)
        return DataType.struct(names, dtypes)
    return DataType.STRING


def _replace_dtype(
    mut nodes: List[Node],
    mut types: List[DataType],
    columns: List[Series],
    sources: List[Int],
    i: Int,
) raises -> DataType:
    """The result dtype of a REPLACE or REPLACE_STRICT node, checking its
    values. `replace` keeps the input dtype, and a categorical stays one
    when it is the result. `replace_strict` takes `return_dtype`, or the
    common type of the new values and the default."""
    var node = nodes[i].copy()
    if node.left < 0 or node.left >= i or node.right >= i:
        raise Error("Invalid " + op_name(node.op) + " input")
    _default(nodes, types, node.left)
    var input = types[node.left]
    if input.is_nested():
        raise Error(
            op_name(node.op)
            + " does not support list or struct expressions, found "
            + input.name()
        )
    var old = replace_literals(node.text)
    var new = replace_literals(node.text2)
    var old_type = values_dtype(old)
    var new_type = values_dtype(new)
    if (len(old) > 0 and not old_type) or (len(new) > 0 and not new_type):
        raise Error(op_name(node.op) + " values must be literals")
    if len(new) != len(old) and len(new) != 1:
        raise Error(
            "new values for "
            + op_name(node.op)
            + " must have the same length as old or length 1"
        )
    if node.op == REPLACE:
        var source = sources[node.left] if node.left < len(sources) else -1
        var categorical = input.is_categorical() or (
            nodes[node.left].op == COL
            and source >= 0
            and columns[source].dtype().is_categorical()
        )
        if categorical:
            # Carried as strings inside an expression (#106); the result
            # is encoded again when it is the expression's value.
            return (
                DataType.CATEGORICAL if i == len(nodes) - 1 else DataType.STRING
            )
        return input
    var result = new_type.value() if new_type else input
    if len(node.dtypes) > 0:
        if not node.dtypes[0]:
            raise Error("Unknown replace_strict return_dtype")
        result = node.dtypes[0].value()
    if node.right >= 0:
        var default = types[node.right]
        if default.is_untyped():
            if (
                len(node.dtypes) == 0
                and result.is_integer()
                and (default == DataType.UNTYPED_FLOAT)
            ):
                result = DataType.FLOAT64
            if result.is_numeric():
                _adopt(nodes, types, node.right, result)
            else:
                _default(nodes, types, node.right)
        elif len(node.dtypes) == 0 and nodes[node.right].op != LIT_NULL:
            result = replace_supertype(result, default)
        if types[node.right].is_nested():
            raise Error(
                "replace_strict does not support a list or struct default"
            )
    return result


def _adoptable(
    nodes: List[Node], types: List[DataType], root: Int, target: DataType
) -> Bool:
    """Whether every untyped literal under `root` can take `target`."""
    if root < 0 or not types[root].is_untyped():
        return True
    ref node = nodes[root]
    if (node.op == LIT_INT or node.op == LIT_FLOAT) and node.text == UNTYPED:
        try:
            _check_adoption(node, target)
        except:
            return False
        return True
    return (
        _adoptable(nodes, types, node.left, target)
        and _adoptable(nodes, types, node.right, target)
        and _adoptable(nodes, types, node.extra, target)
    )


def _adopt_beside(
    mut nodes: List[Node],
    mut types: List[DataType],
    root: Int,
    other: DataType,
) raises:
    """Type the untyped operand at `root` for an operation with a typed
    `other` operand. A literal that fits takes `other`'s type, so
    `col("u8") + 1` stays UInt8. Beside a number it cannot take exactly (an
    integer out of range, a float beside an integer, or any literal beside
    a decimal, whose stored integers are scaled), it takes a type of its
    own: Float64 for a float, Int32 for an integer that fits it and Int64
    otherwise. Promotion then combines the two types."""
    var target = _target(other)
    if other.is_decimal() or (
        other.is_numeric() and not _adoptable(nodes, types, root, target)
    ):
        if types[root] == DataType.UNTYPED_FLOAT:
            target = DataType.FLOAT64
        elif _adoptable(nodes, types, root, DataType.INT32):
            target = DataType.INT32
        else:
            target = DataType.INT64
    _adopt(nodes, types, root, target)


def _rows_of_both(left: DataType, right: DataType) raises -> DataType:
    """The type that holds the rows of two list or array types that differ,
    for an expression whose rows come from either. Its elements have the
    type that holds both sides' elements. Two arrays of one width stay an
    array of that width, as every row has that many elements; a list has
    rows of any length, and so have two arrays of different widths taken
    together, which makes those a list."""
    var inner = list_concat_inner(left.inner(), right.inner())
    if left.is_array() and right.is_array() and left.width() == right.width():
        return DataType.array(inner, left.width())
    return DataType.list(inner)


def _promotes(op: Int) -> Int:
    """How a binary operation promotes mixed numeric operands: 1 for the
    arithmetic type, 0 for the common type (comparisons, and fill values,
    whose result is one of the two inputs), -1 for no promotion."""
    if (
        op == ADD
        or op == SUB
        or op == MUL
        or op == DIV
        or op == FLOORDIV
        or op == MOD
        or op == QUOTIENT
        or op == REMAINDER
        or op == POW
    ):
        return 1
    if (
        is_comparison(op)
        or op == EQ_MISSING
        or op == NE_MISSING
        or op == FILL_NULL
    ):
        return 0
    return -1


def _values_within(text: String, dtype: DataType) -> Optional[String]:
    """The comma-separated integers of `text` that integer type `dtype`
    holds, or None when it holds none of them."""
    var low = Int128(0)
    var high = Int128(0)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        comptime if D.is_integral():
            if dtype == DataType.of(D):
                low = Scalar[D].min.cast[DType.int128]()
                # The listed values are Int128, all below UInt128's bound.
                high = Int128.max if D == DType.uint128 else (
                    Scalar[D].max.cast[DType.int128]()
                )
    var kept = String()
    for part in text.split(","):
        var value: Int128
        try:
            value = parse_integer[DType.int128](part)
        except:
            continue
        if value < low or value > high:
            continue
        if kept.byte_length() > 0:
            kept += ","
        kept += part
    if kept.byte_length() == 0:
        return None
    return kept^


@fieldwise_init
struct _Cast(Copyable):
    """A conversion of one operand of node `parent` to `target`; `slot` is
    0, 1 or 2 for its left, right or extra input."""

    var parent: Int
    var slot: Int
    var target: DataType


def _with_casts(nodes: List[Node], casts: List[_Cast]) -> List[Node]:
    """`nodes` with a cast node inserted before each parent named in
    `casts`, between it and the operand it converts. Order stays
    topological: each cast follows its input and precedes its parent."""
    var out = List[Node](capacity=len(nodes) + len(casts))
    var moved = List[Int](capacity=len(nodes))
    for k in range(len(nodes)):
        var node = nodes[k].copy()
        var children = node_children(node)
        for j in range(len(children)):
            children[j] = moved[children[j]]
        _set_node_children(node, children)
        for c in casts:
            if c.parent != k:
                continue
            var input = node.left if c.slot == 0 else (
                node.right if c.slot == 1 else node.extra
            )
            out.append(
                _node(
                    CAST,
                    input,
                    text=c.target.name(),
                    integer=1,
                    dtypes=[Optional(c.target)],
                )
            )
            var at = len(out) - 1
            if c.slot == 0:
                node.left = at
            elif c.slot == 1:
                node.right = at
            else:
                node.extra = at
        moved.append(len(out))
        out.append(node^)
    return out^


def bind(
    expr: Expr,
    columns: List[Series],
    fuse: Bool = True,
    names: Optional[ArcPointer[ColumnNames]] = None,
) raises -> BoundExpr:
    """Resolve types and shapes of `expr` over `columns`. Operands of mixed
    numeric types get explicit casts to their promoted types, so every
    kernel sees matching operand types.

    A column the expression reads is found by scanning `columns` for its
    name, or through `names`, the positions of that list's names, when the
    caller has them: one that binds an expression per column of a wide
    frame builds them once (`ColumnNames`), so each read costs a probe and
    not a pass over every column. Without `names`, one expression that
    reads many columns of a wide list gets the same from a `ColumnNames`
    of its own."""
    return _bind(expr, columns, fuse, True, names)


def _bin_dtype(node: Node) raises -> DataType:
    """The result type of a `bin()` operation, after checking its options."""
    var op = node.op
    if op == BIN_CONTAINS or op == BIN_STARTS_WITH or op == BIN_ENDS_WITH:
        return DataType.BOOL
    if op == BIN_SIZE:
        if node.text == "b":
            return DataType.UINT32
        if (
            node.text == "kb"
            or node.text == "mb"
            or node.text == "gb"
            or node.text == "tb"
        ):
            return DataType.FLOAT64
        raise Error(
            "bin.size unit must be 'b', 'kb', 'mb', 'gb' or 'tb', found '"
            + node.text
            + "'"
        )
    if op == BIN_SLICE:
        if node.min_count < -1:
            raise Error("bin.slice length must be nonnegative")
        return DataType.BINARY
    if op == BIN_GET:
        return DataType.UINT8
    if node.text != "hex" and node.text != "base64":
        raise Error(
            "bin encoding must be 'hex' or 'base64', found '" + node.text + "'"
        )
    return DataType.STRING if op == BIN_ENCODE else DataType.BINARY


def _orders_values(op: Int) -> Bool:
    """Operations whose answer depends on how values order."""
    return (
        op == LT
        or op == GT
        or op == LE
        or op == GE
        or op == MIN
        or op == MAX
        or op == ARG_MIN
        or op == ARG_MAX
        or op == RANK
        or op == CUM_MIN
        or op == CUM_MAX
    )


def _bind(
    expr: Expr,
    columns: List[Series],
    fuse: Bool,
    promote: Bool,
    names: Optional[ArcPointer[ColumnNames]],
) raises -> BoundExpr:
    if len(expr._nodes) == 0:
        raise Error("An expression must contain at least one node")
    var types = List[DataType]()
    var shapes = List[Int]()
    var aggregated = List[Bool]()
    var sources = List[Int]()
    from dataframe.enum_order import order_enums

    var regexes = Dict[Int, Regex]()
    var casts = List[_Cast]()
    # Nodes that read an enum column. Inside an expression an enum, like any
    # categorical, is carried as its labels, which order alphabetically.
    # Operations that order its values read the codes instead
    # (`order_enums`); one left over labels is refused rather than answered
    # in the wrong order.
    var enum_labels = List[Bool]()
    # Finds the columns the expression reads when the caller gave no
    # `names`: by scanning, or through a table once one expression has
    # read enough columns of a wide list to pay for it (`ColumnNames`).
    var own_names = ColumnNames()
    # Untyped literals are resolved in place, so bind works on a copy.
    var nodes = expr._nodes.copy()
    for i in range(len(nodes)):
        var node = nodes[i].copy()
        # Operations other than binary arithmetic/comparison, negation, and
        # when/then branches give untyped inputs their default types first.
        if not (
            is_binary(node.op)
            or is_conditional(node.op)
            or node.op == NEG
            or is_replace(node.op)
            or node.op == HORIZONTAL_ARGS
            or node.op == HORIZONTAL
            or node.op == LIST_COUNT_MATCHES
            or node.op == LIST_HAS
            or node.op == EXPR_SEARCH_SORTED
            or node.op == EXPR_EXTEND_CONSTANT
        ):
            _default(nodes, types, node.left)
            _default(nodes, types, node.right)
            _default(nodes, types, node.extra)
        var dtype: DataType
        var shape = SCALAR
        var has_aggregate = False
        var source = -1
        if node.op == COL or node.op == _SCALAR_SOURCE:
            if names:
                source = names.value()[].find(columns, node.text)
            else:
                source = own_names.find(columns, node.text)
            if source < 0:
                raise Error("Unknown expression column: " + node.text)
            dtype = columns[source].dtype()
            # Expressions read a categorical as its strings (#106); a bare
            # column keeps its type, since evaluate returns it as is.
            if dtype.is_categorical() and len(nodes) > 1:
                dtype = DataType.STRING
            shape = SCALAR if node.op == _SCALAR_SOURCE else ROWS
        elif node.op == ROW_LEN:
            dtype = DataType.INT64
            shape = AGGREGATE
            has_aggregate = True
        elif node.op == INT_RANGE:
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid int_range bounds")
            if node.integer == 0:
                raise Error("int_range step must be nonzero")
            for child in [node.left, node.right]:
                _default(nodes, types, child)
                if (
                    not types[child].is_integer()
                    or types[child] != types[child].physical()
                ):
                    raise Error("int_range bounds must be integer expressions")
                if shapes[child] == ROWS:
                    raise Error(
                        "int_range bounds must be scalar or aggregate expressions"
                    )
            dtype = DataType.INT64
            shape = ROWS
            # A generated sequence starts a fresh row axis. Reducing it
            # is not a reduction of either scalar bound's aggregate state.
            has_aggregate = False
        elif node.op == LIT_INT:
            if node.text == UNTYPED:
                dtype = DataType.UNTYPED_INT
            else:
                dtype = node.dtypes[0].value() if len(
                    node.dtypes
                ) else DataType.INT64
        elif node.op == LIT_FLOAT:
            if node.text == UNTYPED:
                dtype = DataType.UNTYPED_FLOAT
            else:
                dtype = node.dtypes[0].value() if len(
                    node.dtypes
                ) else DataType.FLOAT64
        elif node.op == LIT_BOOL:
            dtype = DataType.BOOL
        elif node.op == LIT_STRING:
            dtype = DataType.STRING
        elif node.op == SELECTOR:
            raise Error(
                "Selectors must be expanded before binding; use select,"
                " with_columns, agg, or filter"
            )
        elif node.op == STRUCT_UNNEST:
            raise Error(
                "struct().unnest() and struct().field(names) give several"
                " outputs; use them in select, with_columns or agg"
            )
        elif node.op == STRUCT_SELF_FIELD:
            raise Error(
                "field('" + node.text + "') names a struct's field only inside"
                " struct().with_fields(); use col(...).struct().field(...)"
            )
        elif node.op == LIT_NULL:
            if len(node.dtypes) == 0 or not node.dtypes[0]:
                raise Error("Unknown null literal dtype: " + node.text)
            dtype = node.dtypes[0].value()
        elif is_sequence(node.op) and not is_drop(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid sequence input")
            _default(nodes, types, node.left)
            dtype = types[node.left]
            shape = ROWS
            has_aggregate = aggregated[node.left]
            if node.op == EXPR_FILTER:
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid filter predicate")
                _default(nodes, types, node.right)
                if types[node.right] != DataType.BOOL:
                    raise Error(
                        "Expression filter requires a Boolean predicate"
                    )
                has_aggregate = has_aggregate or aggregated[node.right]
            elif node.op == EXPR_GATHER and node.right >= 0:
                if node.right >= i:
                    raise Error("Invalid gather indices")
                _default(nodes, types, node.right)
                if not types[node.right].is_integer():
                    raise Error("Expression gather requires integer indices")
                has_aggregate = has_aggregate or aggregated[node.right]
            elif (
                node.op == EXPR_SEARCH_SORTED or node.op == EXPR_EXTEND_CONSTANT
            ):
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid " + op_name(node.op) + " input")
                # A bare number takes the column's type when it fits.
                if _adoptable(nodes, types, node.right, dtype):
                    _adopt(nodes, types, node.right, dtype)
                _default(nodes, types, node.right)
                has_aggregate = has_aggregate or aggregated[node.right]
                if node.op == EXPR_SEARCH_SORTED:
                    if node.integer < 0:
                        raise Error(
                            "search_sorted side must be 'any', 'left' or"
                            " 'right'"
                        )
                    var other = types[node.right]
                    if dtype.is_nested() or other.is_nested():
                        raise Error(
                            "search_sorted does not support list or struct"
                            " values, found " + dtype.name()
                        )
                    if dtype != other and not (
                        dtype.is_numeric() and other.is_numeric()
                    ):
                        raise Error(
                            "search_sorted needs comparable types, found "
                            + dtype.name()
                            + " and "
                            + other.name()
                        )
                    dtype = DataType.UINT32
                else:
                    if node.integer < 0:
                        raise Error("extend_constant n must be nonnegative")
                    if shapes[node.right] == ROWS:
                        raise Error(
                            "extend_constant needs a single value, not a"
                            " column"
                        )
            elif node.op == EXPR_RLE:
                if dtype.is_list_like():
                    raise Error("rle does not support list values")
                if dtype.is_struct():
                    for field in dtype.field_dtypes():
                        if field.is_nested():
                            raise Error("rle requires scalar struct fields")
                dtype = DataType.struct(
                    [String("len"), "value"], [DataType.UINT32, dtype]
                )
            elif node.op == EXPR_HIST:
                if not _numeric(dtype):
                    raise Error(
                        "hist requires a numeric expression, found "
                        + dtype.name()
                    )
                if (node.min_count & 1) != 0:
                    dtype = DataType.struct(
                        [String("breakpoint"), "count"],
                        [DataType.FLOAT64, DataType.UINT32],
                    )
                else:
                    dtype = DataType.UINT32
            elif node.op == EXPR_EXPLODE:
                if not dtype.is_list_like():
                    raise Error(
                        "explode requires a list expression, found "
                        + dtype.name()
                    )
                dtype = dtype.inner()
            elif is_udf(node.op):
                if len(node.dtypes) == 0:
                    raise Error(op_name(node.op) + " needs a return_dtype")
                if node.dtypes[0]:
                    dtype = node.dtypes[0].value()
                elif node.op == MAP_BATCHES:
                    dtype = batch_result_dtype(
                        node.integer,
                        node.text,
                        types[node.left],
                        node.min_count,
                    )
                else:
                    raise Error(op_name(node.op) + " needs a return_dtype")
                if node.op == MAP_ELEMENTS:
                    _check_element_input(node, types[node.left])
            elif node.op == EXPR_SLICE:
                if node.min_count < -1 or (
                    node.text != "" and node.min_count < 0
                ):
                    raise Error(
                        "Expression slice length and head/tail count must be nonnegative"
                    )
            if node.op in [
                EXPR_SORT_BY,
                EXPR_TOP_K_BY,
                EXPR_BOTTOM_K_BY,
                EXPR_MAX_BY,
                EXPR_MIN_BY,
            ]:
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid sequence ordering key")
                _default(nodes, types, node.right)
                has_aggregate = has_aggregate or aggregated[node.right]
            if (
                node.op
                in [EXPR_TOP_K, EXPR_BOTTOM_K, EXPR_TOP_K_BY, EXPR_BOTTOM_K_BY]
                and node.integer < 0
            ):
                raise Error("top/bottom k must be nonnegative")
            if node.op == EXPR_UNIQUE_COUNTS:
                dtype = DataType.UINT32
            if node.op == EXPR_ARG_SORT:
                dtype = DataType.INT64
            if node.op in [EXPR_GET, EXPR_MAX_BY, EXPR_MIN_BY]:
                shape = AGGREGATE
                has_aggregate = True
        elif is_reduction(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid aggregate input")
            # A value that no row gives (a literal, or steps on literals)
            # is reduced as the one value it is: the reduction of a column
            # holding only that value, whatever rows the input has.
            var constant = (
                shapes[node.left] == SCALAR
                and not aggregated[node.left]
                and not is_pair_reduction(node.op)
            )
            # Any other input is reduced over the rows it has: a value per
            # row, where an aggregate inside it is its group's value at
            # each of the group's rows (`x - x.mean()`), or one value per
            # group (`x.sum().max()`), a column of one row. A pair's two
            # inputs must each be plain rows.
            if is_pair_reduction(node.op) and (
                shapes[node.left] != ROWS or aggregated[node.left]
            ):
                raise Error(
                    "Aggregate input must be row-valued without nested aggregates"
                )
            if node.min_count < 0:
                raise Error("min_count must be nonnegative")
            if is_pair_reduction(node.op):
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid aggregate input")
                if shapes[node.right] != ROWS or aggregated[node.right]:
                    raise Error(
                        "Aggregate input must be row-valued without nested"
                        " aggregates"
                    )
                for side in [node.left, node.right]:
                    if types[side].is_untyped():
                        _default(nodes, types, side)
                    if not _numeric(types[side]):
                        raise Error(
                            op_name(node.op)
                            + " requires numeric expressions, found "
                            + types[side].name()
                        )
                if node.op == CORR and (
                    node.text != "pearson" and node.text != "spearman"
                ):
                    raise Error("corr method must be pearson or spearman")
                if node.op == COV and node.integer < 0:
                    raise Error("ddof must be nonnegative")
                dtype = DataType.FLOAT64
            elif (
                node.op == IMPLODE
                and nodes[node.left].op == COL
                and sources[node.left] >= 0
                and columns[sources[node.left]].dtype().is_categorical()
            ):
                # Imploding a bare column keeps its type, as the bare column
                # does, so the lists hold the categorical, not its strings.
                dtype = DataType.list(columns[sources[node.left]].dtype())
            else:
                dtype = _reduction_dtype(node, types[node.left])
                if (node.op == NAN_MAX or node.op == NAN_MIN) and not types[
                    node.left
                ].is_float():
                    # Without NaN values it is max or min.
                    nodes[i].op = MAX if node.op == NAN_MAX else MIN
            if not constant:
                # One value per group of rows; a constant's reduction stays
                # one value that reads none.
                shape = AGGREGATE
                has_aggregate = True
        elif is_conditional(node.op):
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
                or node.extra >= i
            ):
                raise Error("Invalid conditional expression inputs")
            # An untyped branch adopts the other branch's type.
            var then_type = types[node.right]
            var else_type = types[node.extra] if node.extra >= 0 else then_type
            if then_type.is_untyped() and not else_type.is_untyped():
                _adopt_beside(nodes, types, node.right, else_type)
            elif else_type.is_untyped() and not then_type.is_untyped():
                _adopt_beside(nodes, types, node.extra, then_type)
            else:
                var joined = _join_untyped(
                    then_type, else_type
                ).default() if then_type.is_untyped() else then_type
                if then_type.is_untyped():
                    _adopt(nodes, types, node.right, joined)
                    _adopt(nodes, types, node.extra, joined)
            if types[node.left] != DataType.BOOL:
                raise Error(
                    "when requires a bool predicate, found "
                    + types[node.left].name()
                )
            dtype = types[node.right]
            var else_dtype = types[node.extra] if node.extra >= 0 else dtype
            if node.extra >= 0:
                # Numeric branches of different types take the type that
                # holds both, so every row's value is exact.
                var operands = promoted_operands(dtype, else_dtype, False)
                if operands:
                    var pair = operands.value()
                    if pair[0] != dtype:
                        casts.append(_Cast(i, 1, pair[0]))
                    if pair[1] != else_dtype:
                        casts.append(_Cast(i, 2, pair[1]))
                    dtype = pair[0]
                    else_dtype = pair[1]
                elif (
                    dtype.is_list_like()
                    and else_dtype.is_list_like()
                    and dtype != else_dtype
                ):
                    # Lists and arrays that differ take the type that holds
                    # the rows of both.
                    var common = _rows_of_both(dtype, else_dtype)
                    if common != dtype:
                        casts.append(_Cast(i, 1, common))
                    if common != else_dtype:
                        casts.append(_Cast(i, 2, common))
                    dtype = common
                    else_dtype = common
            if dtype.is_decimal() and else_dtype.is_decimal():
                dtype = common_decimal(dtype, else_dtype)
            var children = List[Int]()
            children.append(node.left)
            children.append(node.right)
            if node.extra >= 0:
                if else_dtype != dtype and not (
                    dtype.is_decimal() and else_dtype.is_decimal()
                ):
                    raise Error(
                        "when/then/otherwise branches require matching dtypes,"
                        " found " + dtype.name() + " and " + else_dtype.name()
                    )
                children.append(node.extra)
            for child in children:
                has_aggregate = has_aggregate or aggregated[child]
                if shapes[child] == ROWS:
                    shape = ROWS
            if shape != ROWS and has_aggregate:
                shape = AGGREGATE
        elif is_window(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid window input")
            if shapes[node.left] != ROWS and not is_drop(node.op):
                raise Error("Window operations require a row-valued input")
            var input = types[node.left]
            if (
                is_distinct_flag(node.op)
                or node.op == RLE_ID
                or (node.op == RANK and input.is_struct())
            ):
                # Compare struct fields in sequence to obtain a lexicographic
                # multi-column rank.
                if input.is_list_like():
                    raise Error(
                        op_name(node.op) + " does not support list values"
                    )
                if input.is_struct():
                    for field in input.field_dtypes():
                        if field.is_nested():
                            raise Error(
                                op_name(node.op)
                                + " requires scalar struct fields"
                            )
            elif (
                input.is_nested()
                and not is_drop(node.op)
                and node.op != FORWARD_FILL
                and node.op != BACKWARD_FILL
                # The struct of a rolling correlation's two inputs, or of
                # what a rolling aggregation reads.
                and not (
                    input.is_struct()
                    and (
                        node.op == ROLLING_CORR
                        or node.op == ROLLING_COV
                        or node.op == ROLLING_AGG
                    )
                )
            ):
                raise Error(
                    op_name(node.op)
                    + " does not support list or struct expressions, found "
                    + input.name()
                )
            dtype = input
            if is_distinct_flag(node.op):
                dtype = DataType.BOOL
            if node.op == RLE_ID:
                dtype = DataType.UINT32
            if node.op == PEAK_MAX or node.op == PEAK_MIN:
                if not (_numeric(input) or input == DataType.BOOL):
                    raise Error(
                        op_name(node.op)
                        + " requires a numeric expression, found "
                        + input.name()
                    )
                dtype = DataType.BOOL
            if node.op == RANGE_FRAME:
                if (
                    node.right < 0
                    or node.right >= i
                    or shapes[node.right] != ROWS
                ):
                    raise Error("a range frame needs a row-valued key")
                if node.text == "count" or node.text == "count_rows":
                    dtype = DataType.INT64
                elif node.text == "sum":
                    dtype = input.sum_type()
                elif (
                    node.text == "mean"
                    or node.text == "std"
                    or node.text == "var"
                ):
                    dtype = DataType.FLOAT64
                elif node.text == "quantile_cont":
                    # An interpolated value: a decimal and a Float32 keep
                    # their type, other numbers are Float64.
                    if not (input.is_decimal() or input == DataType.FLOAT32):
                        dtype = DataType.FLOAT64
            if node.op == INTERPOLATE_BY:
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid interpolate_by input")
                if shapes[node.right] != ROWS:
                    raise Error(
                        "interpolate_by requires a row-valued by expression"
                    )
                if not _numeric(types[node.right]):
                    raise Error(
                        "interpolate_by requires a numeric by expression, found "
                        + types[node.right].name()
                    )
            if node.op == INTERPOLATE or node.op == INTERPOLATE_BY:
                if not _numeric(input):
                    raise Error(
                        op_name(node.op)
                        + " requires a numeric expression, found "
                        + input.name()
                    )
                if node.op == INTERPOLATE and (
                    node.text != "linear" and node.text != "nearest"
                ):
                    raise Error("interpolate method must be linear or nearest")
                if node.op == INTERPOLATE_BY or node.text == "linear":
                    dtype = DataType.FLOAT64
            elif node.op == CUT or node.op == QCUT:
                if not _numeric(input):
                    raise Error(
                        op_name(node.op)
                        + " requires a numeric expression, found "
                        + input.name()
                    )
                var edge_count = 0 if node.text.byte_length() == 0 else len(
                    node.text.split(SEP)
                )
                if (
                    node.text2.byte_length() > 0
                    and len(split_names(node.text2)) != edge_count + 1
                ):
                    raise Error("labels must have one more value than breaks")
                if (node.integer & BINS_INDEX) != 0:
                    if (node.integer & BINS_INVALID_LABELS) != 0:
                        raise Error(
                            "bin_intervals labels must be a list of strings or"
                            " False"
                        )
                    var previous = Float64(0)
                    var k = 0
                    for part in node.text.split(SEP):
                        if node.text.byte_length() == 0:
                            break
                        var edge = parse_float64(String(part))
                        if isnan(edge) or isinf(edge):
                            raise Error(
                                "bin_intervals intervals must not contain NaN"
                                " or infinity"
                            )
                        if k > 0 and not edge > previous:
                            raise Error(
                                "bin_intervals intervals must be strictly"
                                " increasing"
                            )
                        previous = edge
                        k += 1
                    if (node.integer & BINS_ENUM) != 0:
                        var labels = (
                            split_names(node.text2) if node.text2.byte_length()
                            > 0 else List[String]()
                        )
                        if len(labels) != edge_count + 1:
                            raise Error(
                                "bin_intervals expects "
                                + String(edge_count + 1)
                                + " labels (one more than intervals), got "
                                + String(len(labels))
                            )
                        # The method casts the labels to its enum.
                        dtype = DataType.STRING
                    else:
                        dtype = DataType.UINT32
                elif (node.integer & 2) != 0:
                    dtype = DataType.struct(
                        [String("breakpoint"), "category"],
                        [DataType.FLOAT64, DataType.STRING],
                    )
                else:
                    dtype = DataType.STRING
            elif is_rolling_by(node.op):
                if (
                    node.right < 0
                    or node.right >= i
                    or shapes[node.right] != ROWS
                ):
                    raise Error(
                        "rolling_by requires a row-valued by expression"
                    )
                var index_type = types[node.right]
                if not (index_type.is_date() or index_type.is_datetime()):
                    raise Error("rolling_by requires a Date or Datetime index")
                if node.op == ROLLING_RANK_BY:
                    _check_rolling_rank(node, input)
                    var closed = rolling_options(node).closed
                    if closed != "right" and closed != "both":
                        raise Error(
                            "rolling_rank_by needs a window closed on the"
                            " right (closed must be right or both)"
                        )
                elif not _numeric(input):
                    raise Error("rolling_by requires numeric values")
                if node.floating < 0 or node.min_count < 0:
                    raise Error("min_samples and ddof must be nonnegative")
                if node.op == ROLLING_SUM_BY:
                    dtype = input.sum_type()
                elif node.op == ROLLING_QUANTILE_BY:
                    dtype = _rolling_quantile_type(node, input)
                elif node.op == ROLLING_RANK_BY:
                    dtype = _rolling_rank_type(node)
                elif node.op != ROLLING_MIN_BY and node.op != ROLLING_MAX_BY:
                    dtype = DataType.FLOAT64
            elif node.op == CUM_SUM and input == DataType.BOOL:
                # A running count of true values, UInt32.
                dtype = DataType.UINT32
            elif node.op == CUM_PROD:
                if not _numeric(input) and input != DataType.BOOL:
                    raise Error(
                        "cum_prod requires a numeric expression, found "
                        + input.name()
                    )
                dtype = input.product_type()
            elif node.op == CUM_SUM or node.op == ROLLING_SUM:
                if not _numeric(input) and not input.is_duration():
                    raise Error(
                        "cum_sum and rolling_sum require a numeric expression,"
                        " found " + input.name()
                    )
                if node.op == CUM_SUM:
                    dtype = input.cum_sum_type()
                else:
                    dtype = input.sum_type()
            elif (
                node.op == ROLLING_MEAN
                or node.op == ROLLING_STD
                or node.op == ROLLING_VAR
            ):
                if not _numeric(input):
                    raise Error(
                        "rolling_mean requires a numeric expression, found "
                        + input.name()
                    )
                dtype = DataType.FLOAT64
            elif node.op == ROLLING_QUANTILE:
                dtype = _rolling_quantile_type(node, input)
            elif node.op == ROLLING_AGG:
                dtype = _rolling_agg_type(nodes, sources, types, columns, node)
            elif node.op == ROLLING_CORR or node.op == ROLLING_COV:
                dtype = _rolling_pair_type(node, input)
            elif node.op == ROLLING_RANK:
                _check_rolling_rank(node, input)
                dtype = _rolling_rank_type(node)
            elif node.op == ROLLING_SKEW or node.op == ROLLING_KURTOSIS:
                if not _numeric(input):
                    raise Error(
                        op_name(node.op)
                        + " requires a numeric expression, found "
                        + input.name()
                    )
                # Moments are taken in Float64; narrow floats round back.
                dtype = input if _narrow_float(input) else DataType.FLOAT64
            elif node.op == EWM or node.op == EWM_BY:
                dtype = _ewm_type(node, input, types, shapes, i)
            elif node.op == CUM_COUNT:
                dtype = DataType.INT64
            elif node.op == RANK:
                var method = node.text
                if (
                    method != "average"
                    and method != "min"
                    and method != "max"
                    and method != "dense"
                    and method != "ordinal"
                ):
                    raise Error(
                        "rank method must be average, min, max, dense, or"
                        " ordinal"
                    )
                dtype = (
                    DataType.FLOAT64 if method == "average" else DataType.INT64
                )
            if (
                (node.op >= ROLLING_SUM and node.op <= ROLLING_MAX)
                or node.op == ROLLING_STD
                or node.op == ROLLING_VAR
                or node.op == ROLLING_QUANTILE
                or node.op == ROLLING_SKEW
                or node.op == ROLLING_KURTOSIS
                or node.op == ROLLING_RANK
                or node.op == ROLLING_CORR
                or node.op == ROLLING_COV
            ):
                if node.integer < 1:
                    raise Error("window_size must be at least 1")
                if node.floating < -1:
                    raise Error("min_samples must be nonnegative")
            if is_fixed_rolling(node.op):
                var weighted = _weighted_rolling_type(node, input)
                if weighted:
                    dtype = weighted.value()
            if (
                node.op == FORWARD_FILL or node.op == BACKWARD_FILL
            ) and node.integer < -1:
                raise Error("fill limit must be nonnegative")
            if (
                node.op == ROLLING_STD or node.op == ROLLING_VAR
            ) and node.min_count < 0:
                raise Error("ddof must be nonnegative")
            if (
                node.op == ROLLING_STD
                or node.op == ROLLING_VAR
                or node.op == ROLLING_QUANTILE
                or node.op == ROLLING_RANK
            ) and node.floating > Float64(node.integer):
                raise Error("min_samples cannot exceed window_size")
            shape = ROWS
            has_aggregate = aggregated[node.left]
        elif is_dt_op(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid dt input")
            dtype = _dt_dtype(node, types[node.left])
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif node.op == OVER:
            if node.left < 0 or node.left >= i:
                raise Error("Invalid over input")
            if (node.integer & OVER_MAPPING_MASK) == OVER_MAPPING_MASK:
                raise Error(
                    "mapping_strategy must be group_to_rows, join, or explode"
                )
            if (node.integer & OVER_GLOBAL) != 0 and node.min_count == 0:
                raise Error("over requires partition columns or order_by")
            var window_keys = List[String]()
            if (node.integer & OVER_GLOBAL) == 0:
                window_keys = split_names(node.text2)
            if node.min_count > 0:
                for part in split_names(node.text):
                    window_keys.append(part)
            for part in window_keys:
                var found = False
                for column in columns:
                    found = found or column.name() == part
                if not found:
                    raise Error("Unknown window column: " + part)
            if _reaches(nodes, node.left, MODE) or _reaches(
                nodes, node.left, VALUE_COUNTS
            ):
                raise Error(
                    "mode() and value_counts() return a list per group and"
                    " cannot be used in over(); use group_by().agg() instead"
                )
            dtype = types[node.left]
            if (node.integer & OVER_JOIN) != 0 and shapes[node.left] == ROWS:
                dtype = DataType.list(dtype)
            shape = ROWS
        elif node.op == CAST:
            if node.left < 0 or node.left >= i:
                raise Error("Invalid cast input")
            if len(node.dtypes) == 0 or not node.dtypes[0]:
                raise Error("Unknown cast dtype: " + node.text)
            dtype = node.dtypes[0].value()
            var cast_from = types[node.left]
            if (
                cast_from.is_temporal()
                and dtype.is_temporal()
                and not _temporal_cast_pair(cast_from, dtype)
            ):
                # A pair of time types with no conversion between them is
                # a schema error, raised whatever rows the cast reads.
                raise Error(
                    "cannot cast " + cast_from.name() + " to " + dtype.name()
                )
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif is_replace(node.op):
            dtype = _replace_dtype(nodes, types, columns, sources, i)
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
            if node.right >= 0:
                has_aggregate = has_aggregate or aggregated[node.right]
                if shapes[node.right] == ROWS:
                    shape = ROWS
                elif shape != ROWS and has_aggregate:
                    shape = AGGREGATE
        elif node.op == CAT_PHYSICAL:
            if node.left < 0 or node.left >= i:
                raise Error("Invalid cat.physical input")
            var codes = (
                nodes[node.left].op == COL
                and sources[node.left] >= 0
                and columns[sources[node.left]].dtype().is_categorical()
            )
            # A route that decoded the column binds again what was bound over
            # its codes: the node holds the categorical it read.
            var decoded = (
                types[node.left] == DataType.STRING and len(node.dtypes) > 0
            )
            if (
                not types[node.left].is_categorical()
                and not codes
                and not decoded
            ):
                raise Error(
                    "cat.physical requires a categorical or enum expression,"
                    " found " + types[node.left].name()
                )
            # The categorical type, whose dictionary maps labels back to
            # codes where a route reads the column as labels.
            var categorical = types[node.left]
            if codes:
                categorical = columns[sources[node.left]].dtype()
            elif decoded:
                categorical = node.dtypes[0].value()
            dtype = categorical.code_type()
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
            nodes[i].dtypes = [Optional(categorical^)]
        elif node.op == CAT_LABELS:
            if not types[node.left].is_integer():
                raise Error("enum codes must be integers")
            # Carried as labels inside an expression; the result is encoded
            # again when it is the expression's value.
            dtype = (
                node.dtypes[0].value() if i
                == len(nodes) - 1 else DataType.STRING
            )
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif node.op == INT_IS_IN:
            if node.left < 0 or node.left >= i:
                raise Error("Invalid is_in input")
            var wanted = node.dtypes[0].value()
            var input = types[node.left]
            if input != wanted:
                # The same rule as the `==` it stands for: integers of
                # different types compare by value.
                var operands = promoted_operands(input, wanted, False)
                if not operands:
                    raise Error(
                        "eq requires matching dtypes, found "
                        + input.name()
                        + " and "
                        + wanted.name()
                        + "; use typed literals"
                    )
                if not input.is_integer():
                    raise Error(
                        "is_in with "
                        + wanted.name()
                        + " values on a "
                        + input.name()
                        + " expression needs values of its type"
                    )
                var kept = _values_within(node.text, input)
                if kept:
                    # A listed value outside the input's range can never
                    # equal a row, so the rest are tested at the input's
                    # own type and the input is read as it is.
                    nodes[i].text = kept.value()
                    nodes[i].dtypes = [Optional(input)]
                elif input == DataType.UINT128:
                    # Only negative values, which no row equals.
                    nodes[i].text = ""
                    nodes[i].dtypes = [Optional(input)]
                else:
                    # No listed value fits the input's type: widen the
                    # input to the common type, which holds every value.
                    var common = operands.value()[0]
                    nodes[i].dtypes = [Optional(common)]
                    casts.append(_Cast(i, 0, common))
            dtype = DataType.BOOL
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif is_string_op(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid string expression input")
            if types[node.left] != DataType.STRING:
                # `is_in` with string values reads as `==` (#373).
                if node.op == STR_IS_IN:
                    raise Error(
                        "eq requires matching dtypes, found "
                        + types[node.left].name()
                        + " and string; use typed literals"
                    )
                raise Error(
                    "str operations require a string expression, found "
                    + types[node.left].name()
                )
            if node.op == STR_SLICE and node.min_count < -1:
                raise Error("str.slice length must be nonnegative")
            if node.op == STR_PAD:
                if node.min_count < 0:
                    raise Error("pad width must be nonnegative")
                if len(node.text.codepoints()) != 1:
                    raise Error("pad fill_char must be one character")
            var regex = _check_pattern(node)
            if regex:
                regexes[i] = regex.take()
            if node.op == STR_LEN_CHARS or node.op == STR_LEN_BYTES:
                dtype = DataType.INT64
            elif (
                node.op == STR_STARTS_WITH
                or node.op == STR_ENDS_WITH
                or node.op == STR_CONTAINS
                or node.op == STR_IS_IN
                or node.op == STR_LIKE
            ):
                dtype = DataType.BOOL
            else:
                dtype = DataType.STRING
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif node.op == HORIZONTAL_ARGS:
            # Two runs of a horizontal reduction's inputs, typed as their
            # supertype; untyped literals adopt the other side's type.
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid horizontal expression inputs")
            var kind = Int(node.integer)
            var left = types[node.left]
            var right = types[node.right]
            if kind == H_ANY or kind == H_ALL:
                _default(nodes, types, node.left)
                _default(nodes, types, node.right)
                dtype = DataType.BOOL
            elif left.is_untyped() and right.is_untyped():
                dtype = _join_untyped(left, right)
            else:
                if left.is_untyped():
                    _adopt(
                        nodes, types, node.left, _horizontal_target(left, right)
                    )
                elif right.is_untyped():
                    _adopt(
                        nodes,
                        types,
                        node.right,
                        _horizontal_target(right, left),
                    )
                dtype = horizontal_supertype(
                    kind, types[node.left], types[node.right]
                )
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        elif node.op == HORIZONTAL:
            if node.left < 0 or node.left >= i:
                raise Error("Invalid horizontal expression input")
            _default(nodes, types, node.left)
            var kind = Int(node.integer)
            var inputs = horizontal_inputs(nodes, i)
            for input in inputs:
                horizontal_input(kind, types[input])
            dtype = horizontal_result(kind, types[node.left], len(inputs))
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif is_bin_op(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid binary expression input")
            if not types[node.left].is_binary():
                raise Error(
                    "bin operations require a binary expression, found "
                    + types[node.left].name()
                )
            dtype = _bin_dtype(node)
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif is_text_function(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid string expression input")
            if types[node.left] != DataType.STRING:
                raise Error(
                    "str operations require a string expression, found "
                    + types[node.left].name()
                )
            dtype = _text_function_dtype(node)
            var regex = _check_pattern(node)
            if regex:
                regexes[i] = regex.take()
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif node.op == STRUCT_PACK:
            var children = node_children(node)
            var names = struct_pack_names(node)
            if len(children) == 0 or len(children) != len(names):
                raise Error("Invalid struct expression")
            var field_types = List[DataType]()
            var any_rows = False
            for child in children:
                if child < 0 or child >= i:
                    raise Error("Invalid struct expression input")
                _default(nodes, types, child)
                field_types.append(types[child])
                if shapes[child] == ROWS:
                    any_rows = True
                elif shapes[child] == AGGREGATE:
                    shape = AGGREGATE
                has_aggregate = has_aggregate or aggregated[child]
            if any_rows:
                shape = ROWS
            dtype = DataType.struct(names, field_types)
        elif is_nested_op(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid list expression input")
            var input = types[node.left]
            if node.op == STR_EXTRACT_GROUPS:
                if input != DataType.STRING:
                    raise Error(
                        "str.extract_groups requires a string expression, found "
                        + input.name()
                    )
                var regex = compile_pattern(node.text, False)
                var names = regex.group_names()
                regexes[i] = regex.copy()
                dtype = DataType.struct(
                    names,
                    List[DataType](length=len(names), fill=DataType.STRING),
                )
            elif node.op == STR_SPLIT or node.op == STR_EXTRACT_ALL:
                if input != DataType.STRING:
                    raise Error(
                        (
                            "str.split" if node.op
                            == STR_SPLIT else "str.extract_all"
                        )
                        + " requires a string expression, found "
                        + input.name()
                    )
                var regex = _check_pattern(node)
                if regex:
                    regexes[i] = regex.take()
                dtype = DataType.list(DataType.STRING)
            elif node.op == LIST_CONCAT or is_list_set(node.op):
                # A bare literal takes its default type, as in a list
                # literal, rather than the other side's element type.
                var operands = List[Int]()
                operands.append(node.left)
                if node.right >= 0:
                    if node.right >= i:
                        raise Error("Invalid list.concat input")
                    operands.append(node.right)
                var inner = DataType.NULL
                var first = True
                # `list` (integer 1) keeps its last operand whole, so a
                # list there is one element rather than spliced.
                var whole = node.op == LIST_CONCAT and node.integer == 1
                for k in range(len(operands)):
                    _default(nodes, types, operands[k])
                    var item = types[operands[k]]
                    var spliced = item.is_list() and not (
                        whole and k == len(operands) - 1
                    )
                    var element = item.inner() if spliced else item
                    inner = element if first else list_concat_inner(
                        inner, element
                    )
                    first = False
                dtype = DataType.list(inner)
            elif is_list_transform(node.op):
                if not input.is_list():
                    raise Error(
                        list_op_name(node.op)
                        + " requires a list expression, found "
                        + input.name()
                    )
                var inner = input.inner()
                if node.op == LIST_TO_STRUCT:
                    var names = split_names(node.text)
                    if node.text.byte_length() == 0:
                        raise Error("list.to_struct needs field names")
                    dtype = DataType.struct(
                        names, List[DataType](length=len(names), fill=inner)
                    )
                elif node.op == LIST_EVAL:
                    var elements: List[Series] = [
                        Series.full_null(ELEMENT, inner, 0)
                    ]
                    var body = bind(
                        order_enums(
                            Expr(decode_nodes(node.text), ELEMENT), elements
                        ),
                        elements,
                    )
                    var root = len(body.dtypes) - 1
                    var result = body.dtypes[root]
                    if node.integer == LIST_EVAL_FILTER:
                        if result != DataType.BOOL:
                            raise Error(
                                "list.filter needs a Bool predicate, found "
                                + result.name()
                            )
                        dtype = input
                    elif (
                        node.integer == LIST_EVAL_AGG
                        and body.shapes[root] != ROWS
                    ):
                        dtype = result
                    else:
                        dtype = DataType.list(result)
                elif node.op == LIST_COUNT_MATCHES or node.op == LIST_HAS:
                    if node.right < 0 or node.right >= i:
                        raise Error(
                            "Invalid " + list_op_name(node.op) + " input"
                        )
                    # A bare integer takes a decimal element type when it
                    # fits, so it is matched at the list's scale. Other
                    # bare numbers keep their own type and compare by value.
                    if inner.is_decimal() and _adoptable(
                        nodes, types, node.right, inner
                    ):
                        _adopt(nodes, types, node.right, inner)
                    _default(nodes, types, node.right)
                    list_match_check(node.op, inner, types[node.right])
                    dtype = (
                        DataType.BOOL if node.op
                        == LIST_HAS else DataType.UINT32
                    )
                elif (
                    node.op == LIST_MEDIAN
                    or node.op == LIST_STD
                    or node.op == LIST_VAR
                ):
                    if inner.is_categorical() or not inner.is_numeric():
                        raise Error(
                            list_op_name(node.op)
                            + " needs a numeric list, found "
                            + input.name()
                        )
                    if node.min_count < 0:
                        raise Error("ddof must be nonnegative")
                    dtype = DataType.FLOAT64
                    if node.op == LIST_MEDIAN and inner == DataType.FLOAT32:
                        dtype = DataType.FLOAT32
                elif node.op == LIST_ANY or node.op == LIST_ALL:
                    if inner != DataType.BOOL:
                        raise Error(
                            list_op_name(node.op)
                            + " needs a Bool list, found "
                            + input.name()
                        )
                    dtype = DataType.BOOL
                elif node.op == LIST_ARG_MIN or node.op == LIST_ARG_MAX:
                    if inner.is_categorical() or not (
                        inner.is_numeric()
                        or inner.is_temporal()
                        or inner == DataType.STRING
                        or inner == DataType.BINARY
                    ):
                        raise Error(
                            list_op_name(node.op)
                            + " needs a numeric, temporal or string list,"
                            " found " + input.name()
                        )
                    dtype = DataType.UINT32
                elif node.op == LIST_N_UNIQUE:
                    dtype = DataType.INT64
                elif node.op == LIST_DIFF:
                    dtype = DataType.list(list_diff_inner(input.inner()))
                else:
                    dtype = input
            elif node.op == ARR_TO_LIST:
                if not input.is_array():
                    raise Error(
                        "arr operations require an array expression, found "
                        + input.name()
                    )
                if node.min_count == 1:
                    var width = input.width()
                    var at = Int(node.integer)
                    if at < -width or at >= width:
                        raise Error(
                            "get index "
                            + String(at)
                            + " is out of bounds for array of width "
                            + String(width)
                        )
                dtype = input.physical()
            elif node.op == LIST_PRODUCT:
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid arr.dot input")
                var other = types[node.right]
                if not input.is_list() or not other.is_list():
                    raise Error("arr.dot needs two array expressions")
                # Each side reaches the product through ARR_TO_LIST, whose
                # input carries the width.
                var widths = List[Int]()
                for side in [node.left, node.right]:
                    if nodes[side].op == ARR_TO_LIST:
                        widths.append(types[nodes[side].left].width())
                if len(widths) == 2 and widths[0] != widths[1]:
                    raise Error(
                        "arr.dot needs arrays of the same width, found "
                        + String(widths[0])
                        + " and "
                        + String(widths[1])
                    )
                var inner = list_concat_inner(input.inner(), other.inner())
                if inner.is_categorical() or not (
                    inner.is_integer() or inner.is_float()
                ):
                    raise Error(
                        "arr.dot needs integer or float arrays, found "
                        + types[nodes[node.left].left].name()
                        + " and "
                        + types[nodes[node.right].left].name()
                    )
                dtype = DataType.list(inner)
            elif node.op == VECTOR_FOLD:
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid vector function input")
                dtype = vector_fold_dtype(
                    input,
                    types[node.right],
                    Int(node.integer),
                    node.min_count == 1,
                )
            elif node.op == ARR_FROM_LIST:
                if node.right < 0 or node.right >= i:
                    raise Error("Invalid array expression input")
                var array = types[node.right]
                if not input.is_list() or not array.is_array():
                    raise Error("Invalid array expression input")
                dtype = DataType.array(input.inner(), array.width())
            elif node.op == LIST_TO_ARRAY:
                if not input.is_list():
                    raise Error(
                        "list.to_array requires a list expression, found "
                        + input.name()
                    )
                dtype = DataType.array(input.inner(), Int(node.integer))
            elif node.op == STRUCT_FIELD:
                if not input.is_struct():
                    raise Error(
                        "field() requires a struct expression, found "
                        + input.name()
                    )
                dtype = input.field_dtype(input.field_index(node.text))
            elif node.op == STRUCT_RENAME or node.op == STRUCT_JSON_ENCODE:
                var method = (
                    "struct().rename_fields" if node.op
                    == STRUCT_RENAME else "struct().json_encode"
                )
                if not input.is_struct():
                    raise Error(
                        method
                        + " requires a struct expression, found "
                        + input.name()
                    )
                if node.op == STRUCT_JSON_ENCODE:
                    validate_json_dtype(input, io=True)
                    dtype = DataType.STRING
                else:
                    var names = split_names(node.text)
                    if node.text.byte_length() == 0:
                        names = List[String]()
                    if len(names) != input.field_count():
                        raise Error(
                            method
                            + " needs one name per field: got "
                            + String(len(names))
                            + " names for "
                            + String(input.field_count())
                            + " fields"
                        )
                    dtype = DataType.struct(names, input.field_dtypes())
            elif node.op == STRUCT_WITH_FIELDS:
                # The input packs the struct with its new fields.
                var own = input.field_dtype(0)
                if not own.is_struct():
                    raise Error(
                        "struct().with_fields requires a struct expression,"
                        " found " + own.name()
                    )
                dtype = with_fields_dtype(own, input, split_names(node.text))
            elif node.op == LIST_ITEM or node.op == LIST_SAMPLE:
                if not input.is_list():
                    raise Error(
                        ("list.item" if node.op == LIST_ITEM else "list.sample")
                        + " requires a list expression, found "
                        + input.name()
                    )
                if node.op == LIST_ITEM:
                    dtype = input.inner()
                else:
                    if node.integer >= 0 and node.floating >= 0:
                        raise Error("list.sample takes n or fraction, not both")
                    if node.integer < -1:
                        raise Error("list.sample n must be nonnegative")
                    if node.floating < 0 and node.floating != -1.0:
                        raise Error("list.sample fraction must be nonnegative")
                    dtype = input
            else:
                if not input.is_list():
                    raise Error(
                        op_name(node.op)
                        + " requires a list expression, found "
                        + input.name()
                    )
                var inner = input.inner()
                if node.op == LIST_LEN:
                    dtype = DataType.INT64
                elif node.op == LIST_GET:
                    dtype = inner
                elif node.op == LIST_CONTAINS:
                    var wanted = (
                        DataType.STRING if node.min_count == 0 else inner
                    )
                    if node.min_count == 0 and inner != DataType.STRING:
                        raise Error(
                            "list.contains with a string needs a string"
                            " list, found " + input.name()
                        )
                    if node.min_count == 1 and not inner.is_integer():
                        raise Error(
                            "list.contains with an integer needs an integer"
                            " list, found " + input.name()
                        )
                    if node.min_count == 2 and not inner.is_float():
                        raise Error(
                            "list.contains with a float needs a float list,"
                            " found " + input.name()
                        )
                    _ = wanted
                    dtype = DataType.BOOL
                elif node.op == LIST_JOIN:
                    if inner != DataType.STRING:
                        raise Error(
                            "list.join needs a string list, found "
                            + input.name()
                        )
                    dtype = DataType.STRING
                elif node.op == LIST_MEAN:
                    if not inner.is_numeric():
                        raise Error(
                            "list.mean needs a numeric list, found "
                            + input.name()
                        )
                    dtype = DataType.FLOAT64
                elif (node.op == LIST_MIN or node.op == LIST_MAX) and (
                    inner == DataType.STRING or inner.is_enum()
                ):
                    # The element extreme, as an aggregation of each list.
                    var extreme: List[Node] = [
                        _node(COL, text=ELEMENT),
                        _node(MIN if node.op == LIST_MIN else MAX, 0),
                    ]
                    nodes[i].op = LIST_EVAL
                    nodes[i].text = encode_nodes(extreme)
                    nodes[i].integer = LIST_EVAL_AGG
                    dtype = inner
                else:
                    if not inner.is_numeric():
                        raise Error(
                            op_name(node.op)
                            + " needs a numeric list, found "
                            + input.name()
                        )
                    dtype = inner.sum_type() if node.op == LIST_SUM else inner
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
            # A second input gives the result its rows as much as the
            # first does: one vector on the left meets every row on the
            # right.
            if (
                is_list_transform(node.op)
                or node.op == LIST_PRODUCT
                or node.op == VECTOR_FOLD
            ) and node.right >= 0:
                has_aggregate = has_aggregate or aggregated[node.right]
                if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                    shape = ROWS
                elif has_aggregate:
                    shape = AGGREGATE
        elif is_unary(node.op):
            if node.left < 0 or node.left >= i:
                raise Error("Invalid unary expression input")
            if node.op == NEG and types[node.left].is_untyped():
                dtype = types[node.left]  # -(untyped) stays untyped
            else:
                _default(nodes, types, node.left)
                dtype = _unary_dtype(node.op, types[node.left])
                if dtype.is_decimal() and (
                    node.op == ROUND or node.op == FLOOR or node.op == CEIL
                ):
                    dtype = decimal_round_type(
                        dtype, Int(node.integer) if node.op == ROUND else 0
                    )
                if node.op == NOT and dtype.is_integer():
                    nodes[i].op = BIT_NOT
            shape = shapes[node.left]
            has_aggregate = aggregated[node.left]
        elif node.op == ARCTAN2:
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid arctan2 inputs")
            _default(nodes, types, node.left)
            _default(nodes, types, node.right)
            var y = types[node.left]
            var x = types[node.right]
            if not _numeric(y) or not _numeric(x):
                raise Error(
                    "arctan2 requires numeric operands, found "
                    + y.name()
                    + " and "
                    + x.name()
                )
            # Cast x to y's float type; use Float64 when y is not floating-point.
            dtype = DataType.FLOAT32 if y == DataType.FLOAT32 else (
                DataType.FLOAT64
            )
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        elif node.op == REPEAT_BY:
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid repeat_by inputs")
            _default(nodes, types, node.left)
            _default(nodes, types, node.right)
            if not types[node.right].is_integer():
                raise Error(
                    "repeat_by needs integer counts, found "
                    + types[node.right].name()
                )
            dtype = DataType.list(types[node.left])
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        elif node.op == STR_MATCH_ROWS or node.op == STR_REPLACE_ROWS:
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid string expression inputs")
            if (
                types[node.left] != DataType.STRING
                or types[node.right] != DataType.STRING
            ):
                raise Error(
                    "str operations require string expressions, found "
                    + types[node.left].name()
                    + " and "
                    + types[node.right].name()
                )
            if node.op == STR_MATCH_ROWS:
                dtype = DataType.BOOL
            else:
                var plain = node.min_count == 1 or is_literal_pattern(node.text)
                if not plain:
                    if node.integer > 1:
                        raise Error(
                            "regex replacement with 'n > 1' not yet supported"
                        )
                    # Raise now for an invalid pattern, before any row.
                    _ = compile_pattern(node.text, False)
                dtype = DataType.STRING
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        elif node.op == IS_CLOSE:
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid is_close inputs")
            _default(nodes, types, node.left)
            _default(nodes, types, node.right)
            if not _numeric(types[node.left]) or not _numeric(
                types[node.right]
            ):
                raise Error(
                    "is_close requires numeric operands, found "
                    + types[node.left].name()
                    + " and "
                    + types[node.right].name()
                )
            var rel_tol = _bits_float(node.text)
            if not (node.floating >= 0):
                raise Error("is_close: abs_tol must be nonnegative")
            if not (rel_tol >= 0 and rel_tol < 1):
                raise Error("is_close: rel_tol must be in [0, 1)")
            dtype = DataType.BOOL
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        elif node.op == SHIFT_LEFT or node.op == SHIFT_RIGHT:
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid shift inputs")
            # The shift amount is a count of places, whatever the shifted
            # value's type: a bare number takes Int64.
            _default(nodes, types, node.left)
            _default(nodes, types, node.right)
            dtype = types[node.left]
            if not _bit_integer(dtype) or not types[node.right].is_integer():
                raise Error(
                    op_name(node.op)
                    + " requires an integer of at most 64 bits and an"
                    " integer shift, found "
                    + dtype.name()
                    + " and "
                    + types[node.right].name()
                )
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        elif is_binary(node.op):
            if (
                node.left < 0
                or node.right < 0
                or node.left >= i
                or node.right >= i
            ):
                raise Error("Invalid binary expression inputs")
            var left = types[node.left]
            var right = types[node.right]
            if left.is_untyped() and right.is_untyped():
                if _stays_untyped(node.op):
                    dtype = _join_untyped(left, right)
                else:
                    var joined = _join_untyped(left, right).default()
                    _adopt(nodes, types, node.left, joined)
                    _adopt(nodes, types, node.right, joined)
                    dtype = _binary_dtype(
                        node.op, types[node.left], types[node.right]
                    )
            else:
                var promotes = _promotes(node.op)
                if (is_logical(node.op) or is_bitwise(node.op)) and (
                    (left.is_integer() or left == DataType.UNTYPED_INT)
                    and (right.is_integer() or right == DataType.UNTYPED_INT)
                ):
                    # Integer operands of a bitwise operation meet in their
                    # common integer type.
                    promotes = 0
                var elementwise = (
                    promotes == 1
                    and node.op != POW
                    and (left.is_list_like() or right.is_list_like())
                )
                if elementwise:
                    # A literal takes its type beside the elements.
                    left = _element_type(left)
                    right = _element_type(right)
                if left.is_untyped():
                    if promotes >= 0:
                        _adopt_beside(nodes, types, node.left, right)
                    else:
                        _adopt(nodes, types, node.left, _target(right))
                elif right.is_untyped():
                    if promotes >= 0:
                        _adopt_beside(nodes, types, node.right, left)
                    else:
                        _adopt(nodes, types, node.right, _target(left))
                # A string literal compared with binary stands for its
                # UTF-8 bytes; both share one storage layout.
                if (
                    is_comparison(node.op)
                    or node.op == EQ_MISSING
                    or node.op == NE_MISSING
                ):
                    if left.is_binary() and nodes[node.right].op == LIT_STRING:
                        types[node.right] = DataType.BINARY
                    elif (
                        right.is_binary() and nodes[node.left].op == LIT_STRING
                    ):
                        types[node.left] = DataType.BINARY
                var operands = Optional[Tuple[DataType, DataType]](None)
                if elementwise:
                    pass
                elif (
                    node.op == FILL_NULL
                    and types[node.left].is_list_like()
                    and types[node.right].is_list_like()
                    and types[node.left] != types[node.right]
                ):
                    # A fill's rows come from both sides, so its type must
                    # hold the rows of each.
                    var common = _rows_of_both(
                        types[node.left], types[node.right]
                    )
                    operands = Optional((common, common))
                elif (
                    promotes == 0
                    and types[node.left].is_list_like()
                    and types[node.right].is_list_like()
                    and types[node.left].physical()
                    != types[node.right].physical()
                ):
                    var common = DataType.list(
                        list_concat_inner(
                            types[node.left].inner(), types[node.right].inner()
                        )
                    )
                    operands = Optional((common, common))
                elif (
                    node.op == DIV
                    and types[node.left].is_integer()
                    and types[node.right].is_integer()
                    and types[node.left] != types[node.right]
                ):
                    # Integer division yields Float64 whatever the widths,
                    # so mixed integers divide as Float64 directly.
                    operands = Optional((DataType.FLOAT64, DataType.FLOAT64))
                elif promotes >= 0:
                    operands = promoted_operands(
                        types[node.left], types[node.right], promotes == 1
                    )
                if elementwise:
                    dtype = _list_arithmetic_dtype(
                        node.op, types[node.left], types[node.right]
                    )
                elif operands:
                    var pair = operands.value()
                    if pair[0] != types[node.left]:
                        casts.append(_Cast(i, 0, pair[0]))
                    if pair[1] != types[node.right]:
                        casts.append(_Cast(i, 1, pair[1]))
                    dtype = _binary_dtype(node.op, pair[0], pair[1])
                else:
                    dtype = _binary_dtype(
                        node.op, types[node.left], types[node.right]
                    )
            if is_logical(node.op) and dtype.is_integer():
                nodes[i].op = BIT_AND + (node.op - AND)
            has_aggregate = aggregated[node.left] or aggregated[node.right]
            if shapes[node.left] == ROWS or shapes[node.right] == ROWS:
                shape = ROWS
            elif has_aggregate:
                shape = AGGREGATE
        else:
            raise Error("Unknown expression operation")
        var reads_enum = (
            node.op == COL and source >= 0 and columns[source].dtype().is_enum()
        )
        if _orders_values(node.op) and (
            (node.left >= 0 and node.left < i and enum_labels[node.left])
            or (node.right >= 0 and node.right < i and enum_labels[node.right])
        ):
            raise Error(
                op_name(node.op)
                + " on an enum is not supported here; use cat().physical(),"
                " whose codes follow the declared order"
            )
        enum_labels.append(reads_enum)
        types.append(dtype)
        shapes.append(shape)
        aggregated.append(has_aggregate)
        sources.append(source)
    if len(casts) > 0:
        # Bind again with the casts in place, so the bound expression,
        # its types and every kernel that runs it agree.
        if not promote:
            raise Error("Operand promotion did not settle")
        return _bind(
            Expr(_with_casts(nodes, casts), expr._name),
            columns,
            fuse,
            False,
            names,
        )
    # A standalone untyped result takes its default type.
    _default(nodes, types, len(nodes) - 1)
    var resolved = Expr(nodes^, expr._name)
    var fusible = _fusible(resolved, types, fuse)
    var compiled: Optional[ArcPointer[Dict[Int, Regex]]] = None
    if len(regexes) > 0:
        compiled = ArcPointer(regexes^)
    return BoundExpr(
        resolved^,
        types^,
        shapes^,
        aggregated^,
        sources^,
        fusible^,
        compiled^,
        0,
    )


def _temporal_cast_pair(source: DataType, target: DataType) -> Bool:
    """Whether a cast between two time types converts: to itself, a date
    to a datetime and back, a datetime to its time of day, or between
    units of datetimes or of durations."""
    return (
        source == target
        or (source.is_date() and target.is_datetime())
        or (source.is_datetime() and target.is_date())
        or (source.is_datetime() and target.is_time())
        or (source.is_datetime() and target.is_datetime())
        or (source.is_duration() and target.is_duration())
    )
