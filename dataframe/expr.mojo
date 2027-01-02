"""Immutable-by-convention expression IR. No data access or execution here."""
from std.collections import Dict, Optional
from std.memory import Pointer, bitcast
from std.math import isnan, exp, log
from .dtype import DataType, is_wide
from .value import AnyValue
from .expr_meta import ExprMeta
from regex_mojo import Matcher, Template, cached_pattern, escape
from .udf import (
    BATCH_ELEMENTWISE,
    BATCH_ROLLING,
    BATCH_ROLLING_WEIGHTED,
    BATCH_SCALAR,
    BatchFunction,
    RollingFunction,
    ELEMENTS_SEES_NULLS,
    ELEMENTS_SKIP_NULLS,
    batch_address,
    rolling_address,
    rolling_window_text,
    element_address,
    element_dtype,
    element_loop_address,
    element_optional,
)

# Node text of an untyped numeric literal; the binder replaces it with the
# adopted dtype name.
comptime UNTYPED = "?"
comptime COL = 0
comptime LIT_INT = 1
comptime LIT_FLOAT = 2
comptime LIT_BOOL = 3
comptime LIT_STRING = 4
comptime ADD = 5
comptime SUB = 6
comptime MUL = 7
comptime GT = 8
comptime EQ = 9
comptime SUM = 10
comptime COUNT = 11
# A typed null literal; the dtype name is kept in `text`.
comptime LIT_NULL = 12
# A column selector leaf, expanded into one expression per matched column
# before binding. min_count: kind (SELECT_*); text: the name operations
# applied to each matched column's name (see `apply_name_ops`), empty for
# none; text2: SEP-joined names or dtypes, or a SELECT_SET's spec;
# integer: nth index.
comptime SELECTOR = 13
comptime SELECT_ALL = 0
comptime SELECT_COLS = 1
comptime SELECT_EXCLUDE = 2
comptime SELECT_DTYPE = 3
comptime SELECT_NTH = 4
comptime SELECT_REGEX = 5
# A selector from the `selectors` module. Its text2 is a spec: a tree of
# column predicates and set operations written in prefix order as one SEP-
# joined list of items (see `selector_expansion._evaluate`). Every node of
# the tree says how many items follow it, so two specs combine by plain
# concatenation behind an operator item.
comptime SELECT_SET = 6
comptime SEP = "\x1f"
# Lists of names (and labels, dtypes, numbers) are kept in one String,
# joined by SEP. A name may hold any character, SEP included (#438), so
# each item is escaped first: _ESC becomes _ESC "0" and SEP becomes
# _ESC "1", and no raw SEP is left inside an item. Items holding neither
# are unchanged, so ordinary names read the same as before.
comptime _ESC = "\x1e"


def encode_name(name: String) -> String:
    """`name` with SEP and _ESC escaped, to join with SEP losslessly."""
    if SEP not in name and _ESC not in name:
        return name
    return name.replace(_ESC, _ESC + "0").replace(SEP, _ESC + "1")


def decode_name(item: String) -> String:
    """The name `encode_name` escaped. Every _ESC in an escaped item is
    followed by "0" or "1", so the two replacements cannot overlap."""
    if _ESC not in item:
        return item
    return item.replace(_ESC + "1", SEP).replace(_ESC + "0", _ESC)


def join_names(names: List[String]) -> String:
    """`names` as one String: each escaped, joined by SEP."""
    var out = String()
    for i in range(len(names)):
        if i > 0:
            out += SEP
        out += encode_name(names[i])
    return out^


def split_names(text: String) -> List[String]:
    """The names `join_names` joined (one empty name for empty text, as
    splitting it gives)."""
    var out = List[String]()
    for part in text.split(SEP):
        out.append(decode_name(String(part)))
    return out^


# Binary operations occupy 20..49.
comptime LT = 20
comptime GE = 21
comptime LE = 22
comptime NE = 23
comptime DIV = 24
comptime FLOORDIV = 25
comptime MOD = 26
comptime POW = 27
comptime CLIP_LOW = 28
comptime CLIP_HIGH = 29
comptime AND = 30
comptime OR = 31
comptime XOR = 32
comptime FILL_NULL = 33
comptime FILL_NAN = 34
# Right's values where left is valid, null where left is null.
comptime KEEP_NULLS = 35
# String concatenation with the separator in `text`; nulls propagate, or
# with `integer` 1 a null side is skipped (null only if both are).
comptime STR_CONCAT = 36
# arctan2(y, x): left is y, right is x; x is cast to y's float type.
comptime ARCTAN2 = 37
comptime EQ_MISSING = 38
comptime NE_MISSING = 39

# Unary operations occupy 50..79; ROUND keeps its decimals in `integer`.
comptime NEG = 50
comptime ABS = 51
comptime SQRT = 52
comptime EXP = 53
comptime LOG = 54
comptime FLOOR = 55
comptime CEIL = 56
comptime ROUND = 57
comptime NOT = 60
comptime IS_NULL = 61
comptime IS_NOT_NULL = 62
comptime IS_NAN = 63
comptime IS_NOT_NAN = 64
comptime IS_FINITE = 65
comptime IS_INFINITE = 66

# Elementwise math functions occupy 190..209 (unary as well). They return
# Float64, or Float32 for Float32 input, except SIGN and TRUNCATE, which
# keep the input type. LOG_BASE keeps its base in `floating`.
comptime LOG_BASE = 190
comptime LOG1P = 191
comptime SIGN = 192
comptime CBRT = 193
comptime TRUNCATE = 194
comptime SIN = 195
comptime COS = 196
comptime TAN = 197
comptime ARCSIN = 198
comptime ARCCOS = 199
comptime ARCTAN = 200
comptime SINH = 201
comptime COSH = 202
comptime TANH = 203
comptime ARCSINH = 204
comptime ARCCOSH = 205
comptime ARCTANH = 206
comptime COT = 207
comptime DEGREES = 208
comptime RADIANS = 209

# String operations (unary, parameters in text/text2/integer/min_count).
comptime STR_LEN_CHARS = 67
comptime STR_LEN_BYTES = 68
comptime STR_UPPER = 69
comptime STR_LOWER = 70
# integer: 0 both ends, 1 start, 2 end; text: characters ("" = whitespace).
comptime STR_STRIP = 71
comptime STR_STARTS_WITH = 72
comptime STR_ENDS_WITH = 73
# text: pattern; integer: 0 literal, 1 regex, 2 regex giving null when the
# pattern is invalid (strict=False).
comptime STR_CONTAINS = 74
# text: pattern, text2: replacement, integer: how many matches to replace
# (-1 every one), min_count: 1 when the pattern is literal.
comptime STR_REPLACE = 75
# integer: code point offset (negative from end), min_count: length (-1 all).
comptime STR_SLICE = 76
comptime STR_REVERSE = 77
# integer: 0 pad start, 1 pad end, 2 zfill; min_count: width; text: fill.
comptime STR_PAD = 78
# Cast: text holds the target dtype, integer is 1 for strict.
comptime CAST = 79
# `is_in` over string literals, one string op: text holds the values, each
# as its byte length, ':' and its bytes (string_predicates.decode_values).
comptime STR_IS_IN = 170
# SQL LIKE: text holds the pattern ('%' any run, '_' one character).
comptime STR_LIKE = 171
# `is_in` over typed integer literals: one pass, values in `text` (#486).
comptime INT_IS_IN = 172
# Regex string operations (#219); text holds the pattern.
# integer: the capture group.
comptime STR_EXTRACT = 182
# A list of every match (a nested op, see list_kernels.mojo).
comptime STR_EXTRACT_ALL = 183
comptime STR_EXTRACT_GROUPS = 241
comptime STR_ESCAPE_REGEX = 242
# Recode values (#789). text: the old values, text2: the new values, each a
# list of literals (`replace_item`); right: the default, -1 for none;
# dtypes: replace_strict's return_dtype, when given.
comptime REPLACE = 252
comptime REPLACE_STRICT = 253

# Reductions occupy 80..99; ANY/ALL and N_UNIQUE keep ignore_nulls in `integer`.
comptime MIN = 80
comptime MAX = 81
comptime MEAN = 82
comptime FIRST = 83
comptime LAST = 84
comptime N_UNIQUE = 85
comptime STD = 86
comptime VAR = 87
comptime MEDIAN = 88
comptime QUANTILE = 89
comptime LEN = 90
comptime ANY = 91
comptime ALL = 92
comptime NULL_COUNT = 93
# Index of the first minimum/maximum within its group, as UInt32.
comptime ARG_MIN = 95
comptime ARG_MAX = 96
# Every most frequent value (nulls count as a value), sorted, as a list.
comptime MODE = 97
# integer: 1 for the biased estimator.
comptime SKEW = 98
# integer: bit 0 biased, bit 1 Fisher (excess) kurtosis.
comptime KURTOSIS = 99
# Gather each group's values into a list (a reduction whose result is a list).
comptime IMPLODE = 94

# Conditional: left=predicate, right=then, extra=otherwise (-1 means null).
comptime WHEN = 100

# Order-dependent window operations occupy 110..121. They are computed over
# the whole input column (per partition) before batches are evaluated.
# min_count: 1 reverses cumulative ops; integer: shift/limit/window size;
# floating: rolling min_samples; text: rank method.
comptime CUM_SUM = 110
comptime CUM_MIN = 111
comptime CUM_MAX = 112
comptime CUM_COUNT = 113
comptime SHIFT = 114
comptime RANK = 115
comptime ROLLING_SUM = 116
comptime ROLLING_MEAN = 117
comptime ROLLING_MIN = 118
comptime ROLLING_MAX = 119
comptime FORWARD_FILL = 120
comptime BACKWARD_FILL = 121
# Evaluate the child per partition of the SEP-joined key names in text2.
comptime OVER = 122
# An empty partition list and a partition column named "" encode differently.
comptime OVER_GLOBAL = 4
comptime OVER_JOIN = 8
comptime OVER_EXPLODE = 16
comptime OVER_MAPPING_MASK = OVER_JOIN + OVER_EXPLODE
comptime SHIFT_IGNORE_NULLS = 2
# Fill interior nulls in row position, or using a second numeric expression.
comptime INTERPOLATE = 123
comptime INTERPOLATE_BY = 124
# Numeric binning. text holds SEP-joined edges/quantiles, text2 labels;
# integer bit 0 is left_closed and bit 1 is include_breaks.
comptime CUT = 125
comptime QCUT = 126
# Running product; integer products are checked for overflow.
comptime CUM_PROD = 127

# Temporal field and conversion operations occupy 130..149 (text holds an
# interval, format, or unit; text2 a target dtype name).
comptime DT_YEAR = 130
comptime DT_MONTH = 131
comptime DT_DAY = 132
comptime DT_HOUR = 133
comptime DT_MINUTE = 134
comptime DT_SECOND = 135
comptime DT_NANOSECOND = 136
comptime DT_WEEKDAY = 137
comptime DT_ORDINAL_DAY = 138
comptime DT_DATE = 139
comptime DT_TIME = 140
comptime DT_TRUNCATE = 141
comptime DT_OFFSET_BY = 142
comptime DT_TOTAL = 143
comptime DT_STRFTIME = 144
comptime DT_STRPTIME = 145
# List and struct operations (see list_kernels.mojo).
comptime STR_SPLIT = 146
comptime LIST_LEN = 147
comptime LIST_GET = 148
comptime LIST_CONTAINS = 149
comptime LIST_JOIN = 150
comptime LIST_SUM = 151
comptime LIST_MIN = 152
comptime LIST_MAX = 153
comptime LIST_MEAN = 154
comptime STRUCT_FIELD = 155
# Pack several expressions into one struct column; the children beyond the
# first are listed in text2 (SEP-separated node indices) and named in text.
comptime STRUCT_PACK = 156

# Two-input reductions of (left, right) pairs; rows where either side is
# null are dropped pairwise. CORR: text "pearson" or "spearman". COV:
# integer is ddof.
comptime CORR = 160
comptime COV = 161
# Distinct values and their counts per group, as a list of structs.
# text: value field SEP count field; integer: bit 0 sort by count, bit 1
# normalize (proportions).
comptime VALUE_COUNTS = 162
# Product of the non-null values; 1 when there are none.
comptime PRODUCT = 163
# Time zones of datetimes (#222). text: the zone ("" for naive). For
# DT_REPLACE_TZ, text2 is "<ambiguous>,<non_existent>".
comptime DT_REPLACE_TZ = 157
comptime DT_CONVERT_TZ = 158


# Row-count variance and duration windows. `min_count` stores ddof, `text` the
# duration, and `text2` the closed-boundary option for binary *_by nodes.
comptime ROLLING_STD = 173
comptime ROLLING_VAR = 174
comptime ROLLING_SUM_BY = 175
comptime ROLLING_MEAN_BY = 176
comptime ROLLING_MIN_BY = 177
comptime ROLLING_MAX_BY = 178
comptime ROLLING_STD_BY = 179
comptime ROLLING_VAR_BY = 180
# Order statistics of sliding windows. ROLLING_QUANTILE is a fixed window
# (integer: window size, floating: min_samples); ROLLING_QUANTILE_BY a
# duration window like the *_by ops above (text: duration). Both keep the
# closed side, the quantile and its interpolation in `text2`
# (`pack_rolling_options`). A median is the 0.5 quantile, interpolated
# linearly.
comptime ROLLING_QUANTILE = 340
comptime ROLLING_QUANTILE_BY = 341
# Third and fourth standardized moments of fixed windows (integer: window
# size, floating: min_samples, text2: the packed options as for the other
# fixed windows). min_count holds the flags ROLLING_BIAS and, for
# kurtosis, ROLLING_FISHER.
comptime ROLLING_SKEW = 380
comptime ROLLING_KURTOSIS = 381
comptime ROLLING_BIAS = 1
comptime ROLLING_FISHER = 2
# The rank of each row's value within its window: ROLLING_RANK a fixed
# window, ROLLING_RANK_BY a duration window like the *_by ops. text2 holds
# the packed options: the method and, for random ties, the seed.
comptime ROLLING_RANK = 382
comptime ROLLING_RANK_BY = 383
# Correlation and covariance of fixed windows over pairs: the input is a
# struct of the two columns (`rolling_corr`, `rolling_cov`); integer is
# the window size, floating min_samples and min_count the covariance's
# ddof.
comptime ROLLING_CORR = 384
comptime ROLLING_COV = 385
# An aggregation of each row's duration window (`Expr.rolling`). left: a
# struct of the index and then of every column the aggregation reads; text:
# the aggregation's nodes (`encode_nodes`), reading those fields by name;
# text2: the joined period, offset and closed side; integer: 1 when the
# aggregation holds both a selector and a horizontal reduction, which would
# expand into several expressions.
comptime ROLLING_AGG = 386
# The struct's fields holding the index and the column a selector matched.
comptime ROLLING_INDEX = "\x1findex"
comptime ROLLING_SELECTED = "\x1fselected"
# Exponentially weighted functions. EWM: text is the function (mean, var,
# std, sum), floating alpha (NaN when the smoothing options were not one
# valid choice; text2 then holds the error), integer min_samples, and
# min_count the flags EWM_ADJUST, EWM_BIAS and EWM_IGNORE_NULLS. EWM_BY:
# left the values, right the time index, text the half-life, text2 the
# function (mean or sum).
comptime EWM = 342
comptime EWM_BY = 343
# A categorical's codes as UInt32 (`cat().physical()`).
comptime CAT_PHYSICAL = 344
# The enum values (dtypes[0]) whose codes the input holds (`enum_order`).
comptime CAT_LABELS = 345
# Binary operations (`bin()`); a byte pattern rides in `text` as hex.
comptime BIN_CONTAINS = 350
comptime BIN_STARTS_WITH = 351
comptime BIN_ENDS_WITH = 352
# text: "b", "kb", "mb", "gb" or "tb".
comptime BIN_SIZE = 353
# integer: offset; min_count: length, -1 for the rest.
comptime BIN_SLICE = 354
# integer: index; min_count: 1 for null out of bounds.
comptime BIN_GET = 355
# text: "hex" or "base64"; for BIN_DECODE, integer 1 is strict.
comptime BIN_ENCODE = 356
comptime BIN_DECODE = 357

# User functions (udf.mojo). Both are sequence steps: evaluated over a whole
# column (or a group's rows) at their own row boundary, never per morsel.
# MAP_BATCHES calls a `def(Series) -> Series` (address in `integer`, flags
# in `min_count`); MAP_ELEMENTS runs a per-value loop (its address in
# `text2`) with a `def(In) -> Out` (address in `integer`, flags in
# `min_count`, In's column type in dtypes[1]). Both keep the input's name
# in `text` and the result type in dtypes[0].
comptime MAP_BATCHES = 360
comptime MAP_ELEMENTS = 361


def is_udf(op: Int) -> Bool:
    """Whether op calls a user's function."""
    return op == MAP_BATCHES or op == MAP_ELEMENTS


def is_bin_op(op: Int) -> Bool:
    return op >= BIN_CONTAINS and op <= BIN_DECODE


def pattern_text(pattern: Span[UInt8, _]) -> String:
    """A byte pattern as the hex text a node carries, so bytes that are not
    UTF-8 survive in a String."""
    comptime digits = "0123456789abcdef"
    var out = List[UInt8](capacity=2 * len(pattern))
    for byte in pattern:
        out.append(digits.as_bytes()[Int(byte >> 4)])
        out.append(digits.as_bytes()[Int(byte & 15)])
    return String(unsafe_from_utf8=out)


comptime EWM_ADJUST = 1
comptime EWM_BIAS = 2
comptime EWM_IGNORE_NULLS = 4

# String functions that need no regular expressions (#798), unary on a
# string input (text_functions.mojo). `text` holds a literal, or several
# packed by `pack_literals`; `text2` packed replacements; `integer` flags;
# `min_count` a count or a base.
comptime STR_TITLECASE = 230
comptime STR_STRIP_PREFIX = 231
comptime STR_STRIP_SUFFIX = 232
# Byte offset of the first occurrence (UInt32), or null; integer 1: literal.
comptime STR_FIND = 233
# Non-overlapping occurrences (UInt32); integer 1: literal.
comptime STR_COUNT_MATCHES = 234
# integer bit 0: ASCII case-insensitive.
comptime STR_CONTAINS_ANY = 235
# integer bit 0: ASCII case-insensitive; bit 1: leftmost-first matches.
comptime STR_REPLACE_MANY = 236
# text: "hex" or "base64"; for STR_DECODE, integer 1 is strict.
comptime STR_ENCODE = 237
comptime STR_DECODE = 238
# min_count: base (2 to 36); integer 1: strict.
comptime STR_TO_INTEGER = 239
# A struct of min_count string fields. integer bit 0: inclusive; bit 1:
# the last field keeps the remainder (splitn).
comptime STR_SPLIT_FIELDS = 240
comptime STR_NORMALIZE = 243
comptime STR_JSON_DECODE = 244
comptime STR_JSON_PATH = 245
# Decimal(38, min_count): text that is not a number is null; a number that
# needs more than 38 digits raises.
comptime STR_TO_DECIMAL = 246

# Additional temporal operations (#794). Multi-input operations consume a
# STRUCT_PACK so ordinary expression traversal handles every dependency.
comptime DT_QUARTER = 260
comptime DT_WEEK = 261
comptime DT_ISO_YEAR = 262
comptime DT_MILLISECOND = 263
comptime DT_MICROSECOND = 264
comptime DT_CENTURY = 265
comptime DT_MILLENNIUM = 266
comptime DT_EPOCH = 267
comptime DT_MONTH_START = 268
comptime DT_MONTH_END = 269
comptime DT_DAYS_IN_MONTH = 270
comptime DT_IS_LEAP_YEAR = 271
comptime DT_ROUND = 272
comptime DT_WITH_TIME_UNIT = 273
comptime DT_BUILD = 274
comptime DT_REPLACE = 275
comptime DT_COMBINE = 276
comptime DT_IS_BUSINESS_DAY = 277
comptime DT_ADD_BUSINESS_DAYS = 278
comptime DT_BUSINESS_DAY_COUNT = 279

# Whole-column distinct predicates, evaluated once per partition.
comptime IS_DUPLICATED = 280
comptime IS_UNIQUE = 281
comptime IS_FIRST_DISTINCT = 282
comptime IS_LAST_DISTINCT = 283

# Approximate count of all distinct values, including null.
comptime APPROX_N_UNIQUE = 284

# Whole-input sequence filters. The private scalar source is introduced
# only during execution, after length-changing boundaries are materialized.
comptime DROP_NULLS = 285
comptime DROP_NANS = 286
comptime _SCALAR_SOURCE = 287

# CUT flags (integer) beyond left_closed (1), include_breaks (2) and
# allow_duplicates (4): bin numbers as UInt32 with NaN in the last bin
# (bin_intervals); labels=True was given; the bins as an Enum of the labels
# in text2.
comptime BINS_INDEX: Int64 = 8
comptime BINS_INVALID_LABELS: Int64 = 16
comptime BINS_ENUM: Int64 = 32

# Per-expression row selection, materialized at sequence boundaries.
comptime EXPR_FILTER = 288
comptime EXPR_SLICE = 289
comptime EXPR_GATHER = 290
comptime EXPR_GET = 291
comptime EXPR_SORT = 292
comptime EXPR_SORT_BY = 293
comptime EXPR_UNIQUE = 294
comptime EXPR_UNIQUE_COUNTS = 295
comptime EXPR_TOP_K = 296
comptime EXPR_BOTTOM_K = 297
comptime EXPR_TOP_K_BY = 298
comptime EXPR_BOTTOM_K_BY = 299
comptime EXPR_MAX_BY = 300
comptime EXPR_MIN_BY = 301
comptime EXPR_ARG_SORT = 302
comptime EXPR_REVERSE = 303
comptime ROW_LEN = 304
comptime INT_RANGE = 305
# One row per list element (a sequence); integer bit 0: an empty list gives
# one null row, bit 1: a null list gives one null row.
comptime EXPR_EXPLODE = 306
# Counts per bin (a sequence, one row per bin). text: SEP-joined edges;
# integer: bin_count; min_count bit 0: a struct with the breakpoint, bit 1:
# the edges were given instead of a bin_count.
comptime EXPR_HIST = 398

# The struct namespace beyond field access. STRUCT_RENAME: text the new
# field names (SEP-joined).
comptime STRUCT_RENAME = 406
# Reads a STRUCT_PACK whose first field is the struct and the others its new
# fields; text holds their names (SEP-joined). A new field replaces one of
# the same name; the struct's nulls are kept.
comptime STRUCT_WITH_FIELDS = 407
# Each struct row as JSON text.
comptime STRUCT_JSON_ENCODE = 408
# One output per struct field (text2: SEP-joined field names, empty for all
# of them). Like a selector it expands once the input schema is known, and
# its text holds the output name operations.
comptime STRUCT_UNNEST = 409
# `field(name)`: a field of the struct `with_fields` is applied to. Building
# `with_fields` replaces it with STRUCT_FIELD on that struct.
comptime STRUCT_SELF_FIELD = 410
# The one element of each list; integer 1 makes an empty list null rather
# than an error.
comptime LIST_ITEM = 411
# A random sample of each list. integer: n (-1 when not given); floating:
# fraction (-1 when not given); min_count bit 0 with_replacement, bit 1
# shuffle; text: the seed ("" for none).
comptime LIST_SAMPLE = 412
# A string tested against the same row of a second string expression
# (right): integer 0 starts_with, 1 ends_with, 2 contains as text, 3
# contains as a regular expression (invalid raises), 4 likewise with null
# for an invalid pattern (strict=False).
comptime STR_MATCH_ROWS = 413
# `replace` whose value is the same row of a second string expression
# (right). text: pattern; integer: how many matches to replace (-1 every
# one); min_count: 1 when the pattern is literal.
comptime STR_REPLACE_ROWS = 414

# List element transforms (list_transforms.mojo). Each reads one list input
# in `left`; LIST_CONCAT also reads `right`, where a non-list operand counts
# as a one-element list per row. LIST_CONCAT with integer 1 (from `list`)
# makes its last operand one element even when that operand is a list.
# LIST_UNIQUE: integer 1 keeps first-occurrence order.
comptime LIST_UNIQUE = 310
comptime LIST_N_UNIQUE = 311
# LIST_SORT: integer bit 0 descending, bit 1 nulls last.
comptime LIST_SORT = 312
comptime LIST_REVERSE = 313
# LIST_SLICE: integer the offset (negative counts from the end), min_count
# the length (-1: to the end).
comptime LIST_SLICE = 314
# LIST_GATHER: text the SEP-joined positions, integer 1 makes an out of
# range position null instead of an error.
comptime LIST_GATHER = 315
# LIST_GATHER_EVERY: integer the step, min_count the first position.
comptime LIST_GATHER_EVERY = 316
comptime LIST_DROP_NULLS = 317
# LIST_SHIFT and LIST_DIFF: integer the number of positions.
comptime LIST_SHIFT = 318
comptime LIST_DIFF = 319
comptime LIST_CONCAT = 320
# List reductions: one value per row from that row's elements. LIST_STD
# and LIST_VAR: min_count is ddof. LIST_COUNT_MATCHES and LIST_HAS (contains
# with an expression) read the value in `right`, one per row.
comptime LIST_MEDIAN = 321
comptime LIST_STD = 322
comptime LIST_VAR = 323
comptime LIST_ANY = 324
comptime LIST_ALL = 325
comptime LIST_ARG_MIN = 326
comptime LIST_ARG_MAX = 327
comptime LIST_COUNT_MATCHES = 328
comptime LIST_HAS = 329
# Set operations between the list in `left` and the one in `right`.
comptime LIST_SET_UNION = 330
comptime LIST_SET_INTERSECTION = 331
comptime LIST_SET_DIFFERENCE = 332
comptime LIST_SET_SYMMETRIC_DIFFERENCE = 333
# An expression over each list's elements, which `element()` names. text
# holds the expression's nodes (`encode_nodes`); integer is the mode: 0
# eval (a list per row), 1 filter (the elements meeting a predicate), 2
# agg (a value per row when the expression aggregates).
comptime LIST_EVAL = 334
comptime LIST_EVAL_FILTER = 1
comptime LIST_EVAL_AGG = 2
# The column name `element()` refers to inside a list expression.
comptime ELEMENT = ""
# A struct of the first elements of each list; text holds the SEP-joined
# field names.
comptime LIST_TO_STRUCT = 335
# An array's rows as a list of the same elements (the storage is shared).
# min_count 1 asks the binder to check `integer` as an element position
# against the array's width, for arr.get without null_on_oob.
comptime ARR_TO_LIST = 336
# A list's rows as an array of width `integer`; a valid row of another
# length is an error.
comptime LIST_TO_ARRAY = 337
# The list in `left`, the result of an operation on the rows of the array in
# `right`, as an array of that array's width again. Only operations that keep
# every row's length use it, so it is a retag; `right` is read for its type
# and never evaluated.
comptime ARR_FROM_LIST = 338
# The pairwise product of the elements of the lists in `left` and `right`,
# in their common element type; both lists of a row must be equally long.
comptime LIST_PRODUCT = 339
# A float value from two equally long vectors (lists or arrays) per row:
# integer is the kind below, min_count 1 the array_* family (both operands
# arrays of one width, a float element type).
comptime VECTOR_FOLD = 390
comptime VECTOR_INNER_PRODUCT = 0
comptime VECTOR_COSINE_SIMILARITY = 1
comptime VECTOR_DISTANCE = 2

# Row-wise reductions across expressions (#221): sum_horizontal and the
# rest. HORIZONTAL's left is its one input, or a tree of HORIZONTAL_ARGS
# whose leaves, read left to right, are the inputs; both keep the kind
# (H_SUM ...) in `integer`, and HORIZONTAL keeps ignore_nulls in min_count.
# Each input is one operand, so a selector among them expands into more
# inputs rather than more expressions.
comptime HORIZONTAL = 250
comptime HORIZONTAL_ARGS = 251
comptime H_SUM = 0
comptime H_MIN = 1
comptime H_MAX = 2
comptime H_MEAN = 3
comptime H_ANY = 4
comptime H_ALL = 5

# Integer bit operations. `&`, `|`, `^` and `~` build AND, OR, XOR and NOT;
# binding turns them into BIT_AND, BIT_OR, BIT_XOR and BIT_NOT when the
# operands are integers. BIT_AND..SHIFT_RIGHT are binary, BIT_NOT and the
# bit counts unary; the bit counts return UInt32.
comptime BIT_AND = 40
comptime BIT_OR = 41
comptime BIT_XOR = 42
comptime SHIFT_LEFT = 43
comptime SHIFT_RIGHT = 44
comptime BIT_NOT = 58
comptime BIT_COUNT_ONES = 210
comptime BIT_COUNT_ZEROS = 211
comptime BIT_LEADING_ZEROS = 212
comptime BIT_TRAILING_ZEROS = 213
comptime BIT_LEADING_ONES = 214
comptime BIT_TRAILING_ONES = 215
# Reductions folding a group's valid values with AND, OR or XOR.
comptime BITWISE_AND = 391
comptime BITWISE_OR = 392
comptime BITWISE_XOR = 393


def is_bitwise(op: Int) -> Bool:
    """Whether op is an elementwise integer bit operation."""
    return (
        (op >= BIT_AND and op <= SHIFT_RIGHT)
        or op == BIT_NOT
        or is_bit_count(op)
    )


def is_bit_count(op: Int) -> Bool:
    """Whether op counts bits of an integer (a UInt32 result)."""
    return op >= BIT_COUNT_ONES and op <= BIT_TRAILING_ONES


def is_bitwise_reduction(op: Int) -> Bool:
    return op >= BITWISE_AND and op <= BITWISE_XOR


# A UInt64 hash of each value; the seed is kept in `integer`.
comptime HASH = 216
# Whether two numbers are close: abs_tol in `floating`, rel_tol as float
# bits in `text`, nans_equal in `integer`.
comptime IS_CLOSE = 45
# Maximum and minimum that are NaN when any value is NaN.
comptime NAN_MAX = 394
comptime NAN_MIN = 395
# Entropy of the values read as a distribution: the base in `floating`,
# normalize in `integer`.
comptime ENTROPY = 396
# A quantile read from a t-digest sketch; the quantile in `floating`.
comptime APPROX_QUANTILE = 397
# Each value repeated `right` times, as a list.
comptime REPEAT_BY = 46
# Division rounding toward zero that raises for a zero divisor, where
# FLOORDIV and MOD round down and give null. Only SQL queries build these.
comptime QUOTIENT = 47
comptime REMAINDER = 48

# Order-dependent sequences over a whole column or partition.
# EXPR_SEARCH_SORTED: the UInt32 position each value of `right` takes in the
# sorted input; integer: side (search_sorted.mojo SIDE_*, -1 invalid),
# min_count 1: descending.
comptime EXPR_SEARCH_SORTED = 399
# One struct {len, value} per run of equal values.
comptime EXPR_RLE = 400
# The input followed by `integer` copies of the scalar `right`.
comptime EXPR_EXTEND_CONSTANT = 401
# Random rows: integer n (-1 when not given), floating the fraction, text2
# the seed; min_count holds the SAMPLE_* flags.
comptime EXPR_SAMPLE = 402
comptime SAMPLE_WITH_REPLACEMENT = 1
comptime SAMPLE_SHUFFLE = 2
comptime SAMPLE_SEEDED = 4
comptime SAMPLE_FRACTION = 8
# Every row once, in random order (shuffle): the length is kept.
comptime SAMPLE_PERMUTATION = 16
# Same-length windows: a UInt32 run number per row, and local extremes.
comptime RLE_ID = 403
comptime PEAK_MAX = 404
comptime PEAK_MIN = 405
# A function over frames bounded by values of the sorted key `right`
# (window_range.mojo): text the function, text2 the two edges joined by
# ";", integer a position (nth), min_count bit 0 a descending key.
comptime RANGE_FRAME = 415


def is_value_reduction(op: Int) -> Bool:
    """Whether op is nan_max, nan_min or entropy."""
    return op >= NAN_MAX and op <= ENTROPY


def horizontal_name(kind: Int) -> String:
    if kind == H_SUM:
        return "sum_horizontal"
    if kind == H_MIN:
        return "min_horizontal"
    if kind == H_MAX:
        return "max_horizontal"
    if kind == H_MEAN:
        return "mean_horizontal"
    if kind == H_ANY:
        return "any_horizontal"
    return "all_horizontal"


def horizontal_inputs(nodes: List[Node], index: Int) -> List[Int]:
    """The input roots of the HORIZONTAL node at `index`, in order."""
    var inputs = List[Int]()
    var pending = List[Int]()
    pending.append(nodes[index].left)
    while len(pending) > 0:
        var at = pending.pop()
        if nodes[at].op == HORIZONTAL_ARGS:
            # Right is pushed first so the left side is read first.
            pending.append(nodes[at].right)
            pending.append(nodes[at].left)
        else:
            inputs.append(at)
    return inputs^


def is_fixed_rolling(op: Int) -> Bool:
    """Whether op is a rolling window of a fixed number of rows."""
    return (
        (op >= ROLLING_SUM and op <= ROLLING_MAX)
        or op == ROLLING_STD
        or op == ROLLING_VAR
        or op == ROLLING_QUANTILE
        or op == ROLLING_SKEW
        or op == ROLLING_KURTOSIS
        or op == ROLLING_RANK
        or op == ROLLING_CORR
        or op == ROLLING_COV
    )


def is_rolling_by(op: Int) -> Bool:
    return (
        (op >= ROLLING_SUM_BY and op <= ROLLING_VAR_BY)
        or op == ROLLING_QUANTILE_BY
        or op == ROLLING_RANK_BY
    )


struct RollingOptions(Copyable, Movable):
    """The options a rolling node keeps in `text2`: the closed side of a
    duration window ("" for a fixed window), then `key=value` items for
    the options set (`q`: the quantile as its Float64 bits, `m`: the
    interpolation, `c`: a centered window, `w`: the weights as Float64
    bits joined by commas, `r`: a rank method, `s`: the seed of random
    ties). A fixed window with none of them keeps an empty `text2`."""

    var closed: String
    var quantile: Float64
    var method: String
    var center: Bool
    var weights: List[Float64]
    var rank_method: String
    var seed: Optional[Int]

    def __init__(out self):
        self.closed = ""
        self.quantile = 0.5
        self.method = ""
        self.center = False
        self.weights = List[Float64]()
        self.rank_method = ""
        self.seed = None


def _float_bits(value: Float64) -> String:
    return String(Int64(bitcast[DType.int64, 1](SIMD[DType.float64, 1](value))))


def _bits_float(text: String) raises -> Float64:
    return Float64(
        bitcast[DType.float64, 1](SIMD[DType.int64, 1](Int64(atol(text))))
    )


def pack_rolling_options(options: RollingOptions) -> String:
    var text = options.closed
    if options.method != "":
        text += SEP + "q=" + _float_bits(options.quantile)
        text += SEP + "m=" + options.method
    if options.center:
        text += SEP + "c=1"
    if len(options.weights) > 0:
        text += SEP + "w="
        for k in range(len(options.weights)):
            if k > 0:
                text += ","
            text += _float_bits(options.weights[k])
    if options.rank_method != "":
        text += SEP + "r=" + options.rank_method
    if options.seed:
        text += SEP + "s=" + String(options.seed.value())
    return text^


def rolling_options(node: Node) raises -> RollingOptions:
    """The options `pack_rolling_options` stored in `node.text2`."""
    var options = RollingOptions()
    var parts = node.text2.split(SEP)
    options.closed = String(parts[0])
    for k in range(1, len(parts)):
        var item = String(parts[k])
        if item.startswith("q="):
            options.quantile = _bits_float(String(item[byte=2:]))
        elif item.startswith("m="):
            options.method = String(item[byte=2:])
        elif item.startswith("c="):
            options.center = True
        elif item.startswith("w="):
            for weight in String(item[byte=2:]).split(","):
                options.weights.append(_bits_float(String(weight)))
        elif item.startswith("r="):
            options.rank_method = String(item[byte=2:])
        elif item.startswith("s="):
            options.seed = Int(String(item[byte=2:]))
    return options^


def is_binary(op: Int) -> Bool:
    return (op >= ADD and op <= EQ) or (op >= 20 and op < 50)


def is_unary(op: Int) -> Bool:
    return (
        (op >= 50 and op < 80) or is_math(op) or is_bit_count(op) or op == HASH
    )


def is_math(op: Int) -> Bool:
    """Whether op is one of the elementwise math functions (log10, sin...)."""
    return op >= LOG_BASE and op <= RADIANS


def is_reduction(op: Int) -> Bool:
    return (
        op == SUM
        or op == COUNT
        or (op >= 80 and op < 100)
        or is_pair_reduction(op)
        or op == VALUE_COUNTS
        or op == PRODUCT
        or op == APPROX_N_UNIQUE
        or is_bitwise_reduction(op)
        or is_value_reduction(op)
        or op == APPROX_QUANTILE
        or op == EXPR_GET
        or op == EXPR_MAX_BY
        or op == EXPR_MIN_BY
        or op == ROW_LEN
    )


def is_pair_reduction(op: Int) -> Bool:
    """Reductions over (left, right) pairs of rows."""
    return op == CORR or op == COV


def is_comparison(op: Int) -> Bool:
    return op == GT or op == EQ or (op >= LT and op <= NE)


def is_string_op(op: Int) -> Bool:
    return (
        (op >= STR_LEN_CHARS and op <= STR_PAD)
        or op == STR_IS_IN
        or op == STR_LIKE
        or op == STR_EXTRACT
        or op == STR_ESCAPE_REGEX
    )


def is_text_function(op: Int) -> Bool:
    """Whether op is one of the string functions in text_functions.mojo."""
    return (
        (op >= STR_TITLECASE and op <= STR_SPLIT_FIELDS)
        or op == STR_NORMALIZE
        or op == STR_JSON_DECODE
        or op == STR_JSON_PATH
        or op == STR_TO_DECIMAL
    )


def pack_literals(values: List[String]) -> String:
    """Values in one String, each as its byte length, ':' and its bytes
    (string_predicates.decode_values reads them back)."""
    var packed = String()
    for value in values:
        packed += String(value.byte_length()) + ":" + value
    return packed^


def is_dt_op(op: Int) -> Bool:
    return (
        (op >= DT_YEAR and op <= DT_STRPTIME)
        or op == DT_REPLACE_TZ
        or op == DT_CONVERT_TZ
        or (op >= DT_QUARTER and op <= DT_BUSINESS_DAY_COUNT)
    )


def is_distinct_flag(op: Int) -> Bool:
    return op >= IS_DUPLICATED and op <= IS_LAST_DISTINCT


def is_drop(op: Int) -> Bool:
    return op == DROP_NULLS or op == DROP_NANS


def is_sequence(op: Int) -> Bool:
    """Whole-expression operations evaluated at their own row boundary."""
    return (
        is_drop(op)
        or (op >= EXPR_FILTER and op <= EXPR_REVERSE)
        or op == INT_RANGE
        or op == EXPR_EXPLODE
        or op == EXPR_HIST
        or (op >= EXPR_SEARCH_SORTED and op <= EXPR_SAMPLE)
        or is_udf(op)
    )


def changes_length(expr: Expr) -> Bool:
    """Whether the output's row axis can differ from the input's."""
    var changing = List[Bool]()
    for node in expr._nodes:
        var changed = is_drop(node.op) or node.op in [
            INT_RANGE,
            EXPR_FILTER,
            EXPR_SLICE,
            EXPR_GATHER,
            EXPR_UNIQUE,
            EXPR_UNIQUE_COUNTS,
            EXPR_TOP_K,
            EXPR_BOTTOM_K,
            EXPR_TOP_K_BY,
            EXPR_BOTTOM_K_BY,
            EXPR_EXPLODE,
            EXPR_HIST,
            EXPR_SEARCH_SORTED,
            EXPR_RLE,
            EXPR_EXTEND_CONSTANT,
        ]
        if node.op == OVER and (node.integer & OVER_EXPLODE) != 0:
            changed = True
        if (
            node.op == EXPR_SAMPLE
            and (node.min_count & SAMPLE_PERMUTATION) == 0
        ):
            changed = True
        # A batch function may return any number of values.
        if (
            node.op == MAP_BATCHES
            and (node.min_count & (BATCH_ELEMENTWISE | BATCH_ROLLING)) == 0
        ):
            changed = True
        if not is_reduction(node.op) and node.op != OVER:
            for child in node_children(node):
                changed = changed or changing[child]
        changing.append(changed)
    return len(changing) > 0 and changing[len(changing) - 1]


def group_sequence_rows(expr: Expr) -> Bool:
    """Whether `expr` gives rows rather than one value per group, so that a
    grouped aggregation collects it into a list per group.

    A group's output row holds one value per expression. A reduction turns
    the group's rows into one value, and a literal has no rows to begin
    with; anything else still has a value per row (a bare column, a
    running sum, a shift, a mapped column, rows minus their mean), and the
    only one value it can give is the list of them. So, from the leaves up:
    a column read has rows; a sequence step (filter, slice, int_range, ...)
    and a window (`over`) make rows of their own whatever their inputs are;
    a reduction has none; every other node has rows when any input does."""
    var rows = List[Bool]()
    for node in expr._nodes:
        var has_rows: Bool
        if is_reduction(node.op):
            has_rows = False
        elif (
            node.op == COL
            or node.op == SELECTOR
            or node.op == OVER
            or is_sequence(node.op)
        ):
            has_rows = True
        else:
            has_rows = False
            for child in node_children(node):
                has_rows = has_rows or rows[child]
        rows.append(has_rows)
    return len(rows) > 0 and rows[len(rows) - 1]


def reads_no_rows(expr: Expr) -> List[Bool]:
    """By node, whether its value is one value that no row of the input
    gives: a literal, or a step whose every input is such a value.

    A column has a value per row; the row count, a window, an `over()` and
    a sequence step are made from the rows; a reduction of rows is one
    value, but one that the rows (or a group's rows) decide. What is left
    reads nothing: a literal, arithmetic over literals, and a reduction of
    such a value, which is the reduction of a column holding that one
    value and so again a value that no row gives."""
    var free = List[Bool](capacity=len(expr._nodes))
    for node in expr._nodes:
        var op = node.op
        var value = not (
            op == COL
            or op == ROW_LEN
            or op == OVER
            or op == EXPR_GET
            or op == EXPR_MAX_BY
            or op == EXPR_MIN_BY
            or is_expanding(op)
            or is_sequence(op)
            or is_window(op)
        )
        if is_reduction(op) and node.left < 0:
            value = False
        for child in node_children(node):
            value = value and child < len(free) and free[child]
        free.append(value)
    return free^


def reduces_no_rows(expr: Expr) -> Bool:
    """Whether some reduction in `expr` reduces a value that no row gives
    (`reads_no_rows`), such as `lit(1).sum()`. Such a reduction is of one
    value however many rows the input has, so a route that feeds a
    reduction its input once per row must not take it."""
    var free = reads_no_rows(expr)
    for i in range(len(expr._nodes)):
        if is_reduction(expr._nodes[i].op) and free[i]:
            return True
    return False


def row_local_nodes(expr: Expr) -> List[Bool]:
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


def is_window(op: Int) -> Bool:
    return (
        (op >= CUM_SUM and op <= CUM_PROD and op != OVER)
        or (op >= ROLLING_STD and op <= ROLLING_VAR_BY)
        or op == ROLLING_QUANTILE
        or op == ROLLING_QUANTILE_BY
        or op == ROLLING_SKEW
        or op == ROLLING_KURTOSIS
        or op == ROLLING_RANK
        or op == ROLLING_RANK_BY
        or op == ROLLING_CORR
        or op == ROLLING_COV
        or op == ROLLING_AGG
        or op == EWM
        or op == EWM_BY
        or is_distinct_flag(op)
        or (op >= RLE_ID and op <= PEAK_MIN)
        or op == RANGE_FRAME
        or is_sequence(op)
    )


def is_nested_op(op: Int) -> Bool:
    """Whether op is str.split, a .list or .arr operation, or struct field
    access."""
    return (
        (op >= STR_SPLIT and op <= STRUCT_FIELD)
        or is_list_transform(op)
        or op == STR_EXTRACT_ALL
        or op == STR_EXTRACT_GROUPS
        or op == ARR_TO_LIST
        or op == LIST_TO_ARRAY
        or op == ARR_FROM_LIST
        or op == LIST_PRODUCT
        or op == VECTOR_FOLD
        or op == STRUCT_RENAME
        or op == STRUCT_WITH_FIELDS
        or op == STRUCT_JSON_ENCODE
        or op == LIST_ITEM
        or op == LIST_SAMPLE
    )


def is_expanding(op: Int) -> Bool:
    """Whether op stands for outputs that are known only once the input
    schema is: a selector (columns) or a struct unnest (fields)."""
    return op == SELECTOR or op == STRUCT_UNNEST


def is_list_transform(op: Int) -> Bool:
    """Whether op builds each row's result from that row's list elements
    (list_transforms.mojo)."""
    return op >= LIST_UNIQUE and op <= LIST_TO_STRUCT


def is_list_set(op: Int) -> Bool:
    """Whether op is a set operation between two lists."""
    return op >= LIST_SET_UNION and op <= LIST_SET_SYMMETRIC_DIFFERENCE


def is_conditional(op: Int) -> Bool:
    return op == WHEN


def is_logical(op: Int) -> Bool:
    return op == AND or op == OR or op == XOR


def is_replace(op: Int) -> Bool:
    return op == REPLACE or op == REPLACE_STRICT


def replace_item(value: Expr) -> String:
    """A literal as one item of a REPLACE node's value list: its op, integer,
    float bits, high word and dtype, then its text. "?" for anything but a
    literal, which binding reports."""
    if len(value._nodes) != 1:
        return "?"
    ref node = value._nodes[0]
    if not (
        node.op == LIT_INT
        or node.op == LIT_FLOAT
        or node.op == LIT_BOOL
        or node.op == LIT_STRING
        or node.op == LIT_NULL
    ):
        return "?"
    var dtype = String()
    if len(node.dtypes) > 0 and node.dtypes[0]:
        dtype = node.dtypes[0].value().name()
    return (
        String(node.op)
        + ":"
        + String(node.integer)
        + ":"
        + String(bitcast[DType.int64](node.floating))
        + ":"
        + node.text2
        + ":"
        + dtype
        + ":"
        + node.text
    )


def replace_items(values: List[Expr]) -> String:
    """`values` as a REPLACE node's list (see `replace_item`)."""
    var items = List[String](capacity=len(values))
    for value in values:
        items.append(replace_item(value))
    return join_names(items)


def replace_literals(text: String) raises -> List[Node]:
    """The literal nodes `replace_items` listed; empty text is no values."""
    var out = List[Node]()
    if text.byte_length() == 0:
        return out^
    for item in split_names(text):
        if ":" not in item:
            raise Error("replace values must be literals")
        var fields = List[String]()
        var rest = item
        for _ in range(5):
            var at = rest.find(":").or_else(-1)
            fields.append(String(rest[byte=0:at]))
            var tail = String(rest[byte = at + 1 :])
            rest = tail^
        var dtypes = List[Optional[DataType]]()
        if fields[4].byte_length() > 0:
            dtypes.append(_parse_dtype(fields[4]))
        out.append(
            _node(
                Int(atol(fields[0])),
                text=rest,
                integer=Int64(atol(fields[1])),
                floating=bitcast[DType.float64](Int64(atol(fields[2]))),
                text2=fields[3],
                dtypes=dtypes,
            )
        )
    return out^


@fieldwise_init
struct Node(Copyable):
    var op: Int
    var left: Int
    var right: Int
    var text: String
    # Internal Decimal128 LIT_INT: integer holds the low word and text2
    # holds the signed high word, preserving it in expression signatures.
    var integer: Int64
    var floating: Float64
    var min_count: Int
    var extra: Int
    var text2: String
    # Parsed dtypes for casts, typed and null literals, strptime targets and
    # dtype selectors, in the order their names appear; None marks a name
    # that did not parse, which binding or expansion reports.
    var dtypes: List[Optional[DataType]]


def literal_int128(node: Node) -> Int128:
    """An integer literal's value: its `integer` (a UInt64 by its bits), or
    for a 128-bit value that low word with the signed high word in `text2`.
    A UInt128 above Int128's range wraps: its bits are the result's."""
    if node.text2.byte_length() == 0:
        if len(node.dtypes) > 0 and node.dtypes[0]:
            if node.dtypes[0].value() == DataType.UINT64:
                return Int128(node.integer.cast[DType.uint64]())
        return Int128(node.integer)
    try:
        var high = Int64(atol(node.text2))
        return (Int128(high) << 64) | Int128(node.integer.cast[DType.uint64]())
    except:
        return Int128(node.integer)


def _parse_dtype(name: String) -> Optional[DataType]:
    try:
        return DataType.parse(name)
    except:
        return None


def _node(
    op: Int,
    left: Int = -1,
    right: Int = -1,
    text: String = "",
    integer: Int64 = 0,
    floating: Float64 = 0,
    min_count: Int = 0,
    extra: Int = -1,
    text2: String = "",
    dtypes: List[Optional[DataType]] = List[Optional[DataType]](),
) -> Node:
    return Node(
        op,
        left,
        right,
        text,
        integer,
        floating,
        min_count,
        extra,
        text2,
        dtypes.copy(),
    )


struct Expr(Copyable):
    """A flat, topologically ordered tree; composition never evaluates data."""

    var _nodes: List[Node]
    var _name: String
    # A rename (alias, a name operation) changes only `_name`, so the name
    # the expression had before its first rename is kept here; None when
    # it was never renamed. Arithmetic and other one-input steps built by
    # `_binary`/`_unary` carry their left operand's value, since they take
    # its name. `meta().undo_aliases()` restores it.
    var _unaliased: Optional[String]

    def __init__(out self, var nodes: List[Node], var name: String):
        """An expression from its nodes, for the library's own builders."""
        self._nodes = nodes^
        self._name = name^
        self._unaliased = None

    def _renamed(self, var name: String) -> Self:
        """A copy named `name`, remembering the name before any rename."""
        var result = self.copy()
        if not result._unaliased:
            result._unaliased = result._name
        result._name = name^
        return result^

    @implicit
    def __init__(out self, then: Then):
        """A when/then chain without otherwise yields null for unmatched rows."""
        self = then.end()

    # Bare numbers and Bools convert to literals wherever an Expr is expected:
    # `col("x") > 0`, `col("x") * 2.5`, `.fill_null(0)`, `when(...).then(1)`,
    # `1 + col("x")`. Strings are not implicit (a list literal of strings
    # would be ambiguous between List[String] and List[Expr] overloads); the
    # comparison, fill_null, is_in, and then/otherwise methods take String
    # overloads instead, so `col("k") == "a"` still works. Numbers are *untyped*: at bind time
    # an integer adopts the other operand's numeric dtype (range-checked) and
    # a float adopts Float32/Float64; alone they default to Int64/Float64.
    # Use lit(...) to fix a type explicitly.

    @implicit
    def __init__(out self, value: Int):
        self = Expr(
            [_node(LIT_INT, integer=Int64(value), text=UNTYPED)], "literal"
        )

    @implicit
    def __init__(out self, value: Float64):
        self = Expr([_node(LIT_FLOAT, floating=value, text=UNTYPED)], "literal")

    @implicit
    def __init__(out self, value: Bool):
        self = lit(value)

    def alias(self, name: String) -> Self:
        return self._renamed(name)

    def name(self) -> NameNamespace:
        """Output name operations: `all().name().suffix("_x")`."""
        return NameNamespace(self.copy())

    def meta(self) -> ExprMeta:
        """Questions about the expression itself, answered without data:
        its output name, the columns it reads, its shape. See `ExprMeta`."""
        return ExprMeta(self.copy())

    def _set_operation(self, other: Self, operator: String) -> Optional[Self]:
        """The selector `self operator other` when both are bare selectors
        from the `selectors` module, else None."""
        var left = _set_spec(self)
        var right = _set_spec(other)
        if not left or not right:
            return None
        return selector_set(
            encode_name(operator) + SEP + left.value() + SEP + right.value()
        )

    def _binary(self, other: Self, op: Int) -> Self:
        var nodes = self._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, other._nodes, offset)
        nodes.append(_node(op, offset - 1, len(nodes) - 1))
        var result = Self(nodes^, self._name)
        result._unaliased = self._unaliased
        return result^

    def _unary(self, op: Int, integer: Int64 = 0) -> Self:
        var nodes = self._nodes.copy()
        nodes.append(_node(op, len(nodes) - 1, integer=integer))
        var result = Self(nodes^, self._name)
        result._unaliased = self._unaliased
        return result^

    def __add__(self, other: Self) -> Self:
        return self._binary(other, ADD)

    def __sub__(self, other: Self) -> Self:
        """Subtraction; for two selectors from the `selectors` module, the
        columns of the first that the second does not select."""
        var selector = self._set_operation(other, _SET_SUB)
        if selector:
            return selector.value().copy()
        return self._binary(other, SUB)

    def __mul__(self, other: Self) -> Self:
        return self._binary(other, MUL)

    def __truediv__(self, other: Self) -> Self:
        """True division; always Float64, including for Int64 operands."""
        return self._binary(other, DIV)

    def __floordiv__(self, other: Self) -> Self:
        """Floor division; Int64 division by zero yields null."""
        return self._binary(other, FLOORDIV)

    def __mod__(self, other: Self) -> Self:
        """Remainder with the divisor's sign; Int64 modulo zero yields null."""
        return self._binary(other, MOD)

    def __pow__(self, other: Self) -> Self:
        return self._binary(other, POW)

    # Reflected forms, so a bare number can come first: `1 + col("x")`,
    # `10 - col("x")`, `2 ** col("n")`. The literal is the left operand.

    def __radd__(self, other: Self) -> Self:
        return other._binary(self, ADD)

    def __rsub__(self, other: Self) -> Self:
        return other._binary(self, SUB)

    def __rmul__(self, other: Self) -> Self:
        return other._binary(self, MUL)

    def __rtruediv__(self, other: Self) -> Self:
        return other._binary(self, DIV)

    def __rfloordiv__(self, other: Self) -> Self:
        return other._binary(self, FLOORDIV)

    def __rmod__(self, other: Self) -> Self:
        return other._binary(self, MOD)

    def __rpow__(self, other: Self) -> Self:
        return other._binary(self, POW)

    def __rand__(self, other: Self) -> Self:
        return other._binary(self, AND)

    def __ror__(self, other: Self) -> Self:
        return other._binary(self, OR)

    def __rxor__(self, other: Self) -> Self:
        return other._binary(self, XOR)

    def __rlshift__(self, other: Self) -> Self:
        return other._binary(self, SHIFT_LEFT)

    def __rrshift__(self, other: Self) -> Self:
        return other._binary(self, SHIFT_RIGHT)

    def pow(self, exponent: Self) -> Self:
        return self._binary(exponent, POW)

    def __neg__(self) -> Self:
        return self._unary(NEG)

    def __gt__(self, other: Self) -> Self:
        return self._binary(other, GT)

    def __lt__(self, other: Self) -> Self:
        return self._binary(other, LT)

    def __ge__(self, other: Self) -> Self:
        return self._binary(other, GE)

    def __le__(self, other: Self) -> Self:
        return self._binary(other, LE)

    def __eq__(self, other: Self) -> Self:
        """Elementwise equality (an expression, not a Bool); same as eq."""
        return self.eq(other)

    def __ne__(self, other: Self) -> Self:
        """Elementwise inequality (an expression, not a Bool); same as ne."""
        return self.ne(other)

    def __eq__(self, other: String) -> Self:
        return self.eq(lit(other))

    def __ne__(self, other: String) -> Self:
        return self.ne(lit(other))

    def __lt__(self, other: String) -> Self:
        return self < lit(other)

    def __le__(self, other: String) -> Self:
        return self <= lit(other)

    def __gt__(self, other: String) -> Self:
        return self > lit(other)

    def __ge__(self, other: String) -> Self:
        return self >= lit(other)

    def eq(self, other: String) -> Self:
        return self.eq(lit(other))

    def ne(self, other: String) -> Self:
        return self.ne(lit(other))

    def eq_missing(self, other: String) -> Self:
        """Null-safe equality with a string literal; see the Expr overload."""
        return self.eq_missing(lit(other))

    def ne_missing(self, other: String) -> Self:
        """Null-safe inequality with a string literal; see the Expr overload."""
        return self.ne_missing(lit(other))

    def fill_null(self, value: String) -> Self:
        return self.fill_null(lit(value))

    def is_in(self, other: List[String]) -> Self:
        var literals = List[Expr](capacity=len(other))
        for value in other:
            literals.append(lit(value))
        return self.is_in(literals)

    def eq(self, other: Self) -> Self:
        return self._binary(other, EQ)

    def ne(self, other: Self) -> Self:
        return self._binary(other, NE)

    def eq_missing(self, other: Self) -> Self:
        """Compare for equality, returning a Bool for every row.

        Null equals null and differs from a value. Two NaNs compare equal;
        signed zeros compare equal. Categoricals compare by label and
        nested values compare structurally.
        """
        return self._binary(other, EQ_MISSING)

    def ne_missing(self, other: Self) -> Self:
        """The Boolean complement of eq_missing, with no null results."""
        return self._binary(other, NE_MISSING)

    def abs(self) -> Self:
        return self._unary(ABS)

    def sqrt(self) -> Self:
        return self._unary(SQRT)

    def exp(self) -> Self:
        return self._unary(EXP)

    def log(self) -> Self:
        """Natural logarithm."""
        return self._unary(LOG)

    def log(self, base: Float64) -> Self:
        """Logarithm to `base`: ln(x) / ln(base), with log10 and log2
        exact at powers of their base. Float64, or the input's type for
        Float32 and Float16 input; log(0) is -inf and negative input NaN,
        as in IEEE."""
        var nodes = self._nodes.copy()
        nodes.append(_node(LOG_BASE, len(nodes) - 1, floating=base))
        return Self(nodes^, self._name)

    def log10(self) -> Self:
        """Base-10 logarithm; see log(base)."""
        return self.log(10.0)

    def log1p(self) -> Self:
        """Log of (1 + x), accurate near zero; -inf at -1, NaN below."""
        return self._unary(LOG1P)

    def sign(self) -> Self:
        """-1, 0, or 1 in the input's type. A float NaN stays NaN and a
        signed zero keeps its sign."""
        return self._unary(SIGN)

    def cbrt(self) -> Self:
        """Cube root (negative for negative input)."""
        return self._unary(CBRT)

    def truncate(self) -> Self:
        """Round toward zero, keeping the input's type; integers are
        unchanged."""
        return self._unary(TRUNCATE)

    def sin(self) -> Self:
        """Sine of radians, as Float64 (Float32 and Float16 keep their
        type)."""
        return self._unary(SIN)

    def cos(self) -> Self:
        """Cosine of radians; see sin."""
        return self._unary(COS)

    def tan(self) -> Self:
        """Tangent of radians; see sin."""
        return self._unary(TAN)

    def cot(self) -> Self:
        """Cotangent, 1 / tan(x): inf at 0 and -inf at -0.0."""
        return self._unary(COT)

    def arcsin(self) -> Self:
        """Inverse sine in radians; NaN outside [-1, 1]."""
        return self._unary(ARCSIN)

    def arccos(self) -> Self:
        """Inverse cosine in radians; NaN outside [-1, 1]."""
        return self._unary(ARCCOS)

    def arctan(self) -> Self:
        """Inverse tangent in radians."""
        return self._unary(ARCTAN)

    def sinh(self) -> Self:
        """Hyperbolic sine."""
        return self._unary(SINH)

    def cosh(self) -> Self:
        """Hyperbolic cosine."""
        return self._unary(COSH)

    def tanh(self) -> Self:
        """Hyperbolic tangent."""
        return self._unary(TANH)

    def arcsinh(self) -> Self:
        """Inverse hyperbolic sine."""
        return self._unary(ARCSINH)

    def arccosh(self) -> Self:
        """Inverse hyperbolic cosine; NaN below 1."""
        return self._unary(ARCCOSH)

    def arctanh(self) -> Self:
        """Inverse hyperbolic tangent; +-inf at +-1, NaN outside."""
        return self._unary(ARCTANH)

    def degrees(self) -> Self:
        """Radians converted to degrees."""
        return self._unary(DEGREES)

    def radians(self) -> Self:
        """Degrees converted to radians."""
        return self._unary(RADIANS)

    def floor(self) -> Self:
        return self._unary(FLOOR)

    def ceil(self) -> Self:
        return self._unary(CEIL)

    def round(self, decimals: Int = 0) -> Self:
        """Round half away from zero to `decimals` places. A decimal's scale
        becomes `decimals` if that is smaller."""
        return self._unary(ROUND, Int64(decimals))

    def clip(self, lower_bound: Self, upper_bound: Self) -> Self:
        """Bound values to [lower_bound, upper_bound]; nulls and NaN pass
        through."""
        return self._binary(lower_bound, CLIP_LOW)._binary(
            upper_bound, CLIP_HIGH
        )

    def clip(self, *, lower_bound: Self) -> Self:
        """Raise values below `lower_bound` to it; no upper bound."""
        return self._binary(lower_bound, CLIP_LOW)

    def clip(self, *, upper_bound: Self) -> Self:
        """Lower values above `upper_bound` to it; no lower bound."""
        return self._binary(upper_bound, CLIP_HIGH)

    def clip_min(self, lower: Self) -> Self:
        return self._binary(lower, CLIP_LOW)

    def clip_max(self, upper: Self) -> Self:
        return self._binary(upper, CLIP_HIGH)

    def __and__(self, other: Self) -> Self:
        """Kleene AND of Booleans: false wins over null; otherwise null
        propagates. Bitwise AND of integers, in their common integer type;
        a null operand gives null. Mixing Bool and integers raises. For two
        selectors from the `selectors` module, their intersection."""
        var selector = self._set_operation(other, _SET_AND)
        if selector:
            return selector.value().copy()
        return self._binary(other, AND)

    def __or__(self, other: Self) -> Self:
        """Kleene OR of Booleans: true wins over null; otherwise null
        propagates. Bitwise OR of integers, as `&`. For two selectors from
        the `selectors` module, their union."""
        var selector = self._set_operation(other, _SET_OR)
        if selector:
            return selector.value().copy()
        return self._binary(other, OR)

    def __xor__(self, other: Self) -> Self:
        """XOR of Booleans, or bitwise XOR of integers, as `&`; a null
        operand gives null. For two selectors from the `selectors` module,
        the columns exactly one of them selects."""
        var selector = self._set_operation(other, _SET_XOR)
        if selector:
            return selector.value().copy()
        return self._binary(other, XOR)

    def __invert__(self) -> Self:
        """NOT of a Boolean, or the bitwise complement of an integer in its
        own type. For a selector from the `selectors` module, every column
        it does not select."""
        var spec = _set_spec(self)
        if spec:
            return selector_set(encode_name(_SET_NOT) + SEP + spec.value())
        return self._unary(NOT)

    def __lshift__(self, other: Self) -> Self:
        """`shift_left(other)`."""
        return self._binary(other, SHIFT_LEFT)

    def __rshift__(self, other: Self) -> Self:
        """`shift_right(other)`."""
        return self._binary(other, SHIFT_RIGHT)

    def shift_left(self, n: Self) -> Self:
        """The integer's bits moved `n` places toward the high end, in its
        own type; bits moved past the top are dropped and zeros fill in
        (so a value can change sign or wrap). `n` is an integer expression
        or number; `n` at or above the bit width gives 0, and a negative
        `n` raises. Null where either side is null."""
        return self._binary(n, SHIFT_LEFT)

    def shift_right(self, n: Self) -> Self:
        """The integer's bits moved `n` places toward the low end, in its
        own type: signed integers copy their sign bit in (a floor division
        by 2^n), unsigned ones zeros. `n` at or above the bit width gives
        0, or -1 for a negative signed value; a negative `n` raises. Null
        where either side is null."""
        return self._binary(n, SHIFT_RIGHT)

    def bitwise_count_ones(self) -> Self:
        """Set bits of each integer (of its two's-complement form), as
        UInt32."""
        return self._unary(BIT_COUNT_ONES)

    def bitwise_count_zeros(self) -> Self:
        """Clear bits of each integer within its own width, as UInt32."""
        return self._unary(BIT_COUNT_ZEROS)

    def bitwise_leading_zeros(self) -> Self:
        """Clear bits above the highest set bit, as UInt32; the bit width
        for 0."""
        return self._unary(BIT_LEADING_ZEROS)

    def bitwise_trailing_zeros(self) -> Self:
        """Clear bits below the lowest set bit, as UInt32; the bit width
        for 0."""
        return self._unary(BIT_TRAILING_ZEROS)

    def bitwise_leading_ones(self) -> Self:
        """Set bits above the highest clear bit, as UInt32."""
        return self._unary(BIT_LEADING_ONES)

    def bitwise_trailing_ones(self) -> Self:
        """Set bits below the lowest clear bit, as UInt32."""
        return self._unary(BIT_TRAILING_ONES)

    def bitwise_and(self) -> Self:
        """AND of the valid values of an integer or Bool column, in its
        type; null when there are none."""
        return self._unary(BITWISE_AND)

    def bitwise_or(self) -> Self:
        """OR of the valid values, as `bitwise_and`."""
        return self._unary(BITWISE_OR)

    def bitwise_xor(self) -> Self:
        """XOR of the valid values, as `bitwise_and`."""
        return self._unary(BITWISE_XOR)

    def hash(self, seed: Int = 0) -> Self:
        """A UInt64 hash of each value, never null.

        Equal values hash equal (every NaN alike, -0.0 as 0.0); a string
        hashes its bytes, and a list or struct its whole value, so
        `as_struct([...]).hash()` hashes several columns together. A null
        hashes to a value of its own. Different seeds give unrelated
        hashes. For bucketing, sampling (`hash() % 100 < 10`) and change
        checks; hashes are stable within one release of the library only.
        """
        return self._unary(HASH, Int64(seed))

    def is_close(
        self,
        other: Self,
        *,
        abs_tol: Float64 = 0.0,
        rel_tol: Float64 = 1e-09,
        nans_equal: Bool = False,
    ) -> Self:
        """Whether two numbers are equal within a tolerance:
        `|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)`, read as
        Float64. Equal infinities are close; NaN is close only to NaN and
        only with `nans_equal`. Null where either side is null. Binding
        raises for a negative `abs_tol` or a `rel_tol` outside [0, 1)."""
        var nodes = self._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, other._nodes, offset)
        nodes.append(
            _node(
                IS_CLOSE,
                offset - 1,
                len(nodes) - 1,
                integer=Int64(nans_equal),
                floating=abs_tol,
                text=_float_bits(rel_tol),
            )
        )
        return Self(nodes^, self._name)

    def approx_quantile(self, quantile: Float64) -> Self:
        """An approximate quantile from a fixed-size, mergeable sketch (a
        t-digest of compression 100), in the input's type: integers are
        rounded to the nearest, as are decimals at their scale.

        Its rank is within `pi * sqrt(q * (1 - q)) / 100` of the count from
        `quantile` (at most 1.6% of the values at the median, less toward
        the ends); small groups are read almost exactly. Nulls and NaN are
        skipped; null when nothing is left. A group's sketch keeps at most
        about 200 centroids and 800 buffered values whatever its size, and
        sketches merge across workers, so unlike `quantile` it does not
        hold every value."""
        var nodes = self._nodes.copy()
        nodes.append(_node(APPROX_QUANTILE, len(nodes) - 1, floating=quantile))
        return Self(nodes^, self._name)

    def nan_max(self) -> Self:
        """Largest non-null value, or NaN if any value is NaN (`max`
        skips NaN). For non-float input it is `max`."""
        return self._unary(NAN_MAX)

    def nan_min(self) -> Self:
        """Smallest non-null value, or NaN if any value is NaN; see
        `nan_max`."""
        return self._unary(NAN_MIN)

    def entropy(
        self, base: Float64 = 2.718281828459045, normalize: Bool = True
    ) -> Self:
        """Entropy `-sum(p * log(p)) / log(base)` of the non-null values
        read as a distribution, as Float64 (Float32 stays Float32).

        With `normalize` the values are first divided by their sum. Zero
        values add nothing (the limit of p log p), so a group whose values
        sum to zero, or that has none, gives 0.0; a negative value gives
        NaN. A mergeable reduction: a group keeps the sum of its values and
        of `x * log(x)`."""
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                ENTROPY,
                len(nodes) - 1,
                integer=Int64(normalize),
                floating=base,
            )
        )
        return Self(nodes^, self._name)

    def and_(self, other: Self) -> Self:
        return self._binary(other, AND)

    def or_(self, other: Self) -> Self:
        return self._binary(other, OR)

    def xor(self, other: Self) -> Self:
        return self._binary(other, XOR)

    def not_(self) -> Self:
        return self._unary(NOT)

    def is_null(self) -> Self:
        return self._unary(IS_NULL)

    def is_not_null(self) -> Self:
        return self._unary(IS_NOT_NULL)

    def is_nan(self) -> Self:
        return self._unary(IS_NAN)

    def is_not_nan(self) -> Self:
        return self._unary(IS_NOT_NAN)

    def is_finite(self) -> Self:
        return self._unary(IS_FINITE)

    def is_infinite(self) -> Self:
        return self._unary(IS_INFINITE)

    def fill_null(self, value: Self) -> Self:
        """Replace nulls with value. Numeric types of the two sides promote
        to the type that holds both; other types must match."""
        return self._binary(value, FILL_NULL)

    def fill_null(
        self, *, strategy: String, limit: Optional[Int] = None
    ) raises -> Self:
        """Fill nulls by strategy: forward (`forward_fill`) or backward
        (`backward_fill`), with `limit` bounding how many nulls in a row
        are filled; or min or max, the expression's own extreme. Use
        `fill_null(value)` for a constant."""
        if limit and strategy != "forward" and strategy != "backward":
            raise Error("limit is only valid for forward/backward fill")
        var run = -1
        if limit:
            run = limit.value()
            if run < 0:
                raise Error("fill limit must be nonnegative")
        if strategy == "forward":
            return self.forward_fill(run)
        if strategy == "backward":
            return self.backward_fill(run)
        if strategy == "min":
            return self.fill_null(self.min())
        if strategy == "max":
            return self.fill_null(self.max())
        raise Error(
            "Unknown fill_null strategy for an expression: "
            + strategy
            + " (forward, backward, min or max)"
        )

    def fill_nan(self, value: Self) -> Self:
        """Replace valid NaNs in a Float64 expression with value."""
        return self._binary(value, FILL_NAN)

    def is_in(self, other: List[Self]) -> Self:
        """True when equal to any value of `other`; null input stays null.

        A null in `other` never matches. An empty list yields false.
        """
        # String literals are one node that hashes or compares each row
        # once (#373); other values compare one at a time.
        var strings = String()
        var only_strings = True
        var any_string = False
        for value in other:
            if len(value._nodes) != 1:
                only_strings = False
                break
            ref node = value._nodes[0]
            if node.op == LIT_STRING:
                strings += String(node.text.byte_length()) + ":" + node.text
                any_string = True
            elif node.op != LIT_NULL:
                only_strings = False
                break
        if only_strings and any_string:
            return self.str()._op(STR_IS_IN, strings)
        # Typed integer literals of one dtype: one node that tests each row
        # against the list in a single pass, instead of an equality, a null fill
        # and an OR per value, each of which would write a full-length
        # intermediate column.
        var integers = String()
        var kind = Optional[String]()
        var any_integer = False
        var only_integers = True
        for value in other:
            if len(value._nodes) != 1:
                only_integers = False
                break
            ref node = value._nodes[0]
            if node.op == LIT_NULL:
                continue
            if node.op != LIT_INT or node.text == UNTYPED:
                only_integers = False
                break
            if node.text == "uint128":
                # The list's values are Int128.
                only_integers = False
                break
            if kind and kind.value() != node.text:
                only_integers = False
                break
            kind = node.text
            if any_integer:
                integers += ","
            integers += String(literal_int128(node))
            any_integer = True
        if only_integers and any_integer:
            var nodes = self._nodes.copy()
            # The literals' dtype: Int64 unless lit() was given another.
            var dtype = DataType.INT64
            for value in other:
                ref node = value._nodes[0]
                if node.op == LIT_INT and len(node.dtypes) > 0:
                    if node.dtypes[0]:
                        dtype = node.dtypes[0].value()
                    break
            nodes.append(
                _node(
                    INT_IS_IN,
                    len(nodes) - 1,
                    text=integers,
                    dtypes=[Optional(dtype)],
                )
            )
            return Self(nodes^, self._name)
        var found = lit(False)
        for value in other:
            found = found._binary(
                self._binary(value, EQ)._binary(lit(False), FILL_NULL), OR
            )
        return self._binary(found, KEEP_NULLS)

    def is_between(
        self, lower_bound: Self, upper_bound: Self, closed: String = "both"
    ) raises -> Self:
        """True when lower_bound <= x <= upper_bound; `closed` is both, left,
        right, or none."""
        var low: Self
        var high: Self
        if closed == "both":
            low = self._binary(lower_bound, GE)
            high = self._binary(upper_bound, LE)
        elif closed == "left":
            low = self._binary(lower_bound, GE)
            high = self._binary(upper_bound, LT)
        elif closed == "right":
            low = self._binary(lower_bound, GT)
            high = self._binary(upper_bound, LE)
        elif closed == "none":
            low = self._binary(lower_bound, GT)
            high = self._binary(upper_bound, LT)
        else:
            raise Error("closed must be 'both', 'left', 'right', or 'none'")
        return low._binary(high, AND)

    def _replace(
        self,
        op: Int,
        old: List[Self],
        new: List[Self],
        default: Self,
        return_dtype: Optional[DataType],
    ) -> Self:
        var nodes = self._nodes.copy()
        var input = len(nodes) - 1
        var right = -1
        if len(default._nodes) > 0:
            _append_shifted(nodes, default._nodes, len(nodes))
            right = len(nodes) - 1
        var dtypes = List[Optional[DataType]]()
        if return_dtype:
            dtypes.append(return_dtype)
        nodes.append(
            _node(
                op,
                input,
                right,
                text=replace_items(old),
                text2=replace_items(new),
                dtypes=dtypes,
            )
        )
        return Self(nodes^, self._name)

    def replace(self, old: List[Self], new: List[Self]) -> Self:
        """Replace values equal to an entry of `old` with the entry of `new`
        at the same position; every other value, and the dtype, is kept.

        `old` and `new` hold literals (numbers, `lit(...)`, `null(...)`).
        `new` has one value per entry of `old`, or one value for all of
        them. Both are cast to the input dtype, so they must fit it; `old`
        must not repeat a value. A null in `old` matches null input, NaN
        matches NaN, and -0.0 matches 0.0. A categorical stays categorical.
        """
        return self._replace(REPLACE, old, new, _no_default(), None)

    def replace(self, old: List[String], new: List[String]) -> Self:
        """Replace strings; see the List[Expr] overload."""
        return self.replace(_string_literals(old), _string_literals(new))

    def replace(self, old: Self, new: Self) -> Self:
        """Replace one value; see the List[Expr] overload."""
        return self.replace([old.copy()], [new.copy()])

    def replace(self, old: String, new: String) -> Self:
        """Replace one string; see the List[Expr] overload."""
        return self.replace([lit(old)], [lit(new)])

    def replace(self, old: List[Self], new: Self) -> Self:
        """Replace each value of `old` with the one value `new`."""
        return self.replace(old, [new.copy()])

    def replace(self, old: List[String], new: String) -> Self:
        """Replace each string of `old` with the one string `new`."""
        return self.replace(_string_literals(old), [lit(new)])

    def replace(self, mapping: Dict[String, String]) -> Self:
        """Replace each key of `mapping` with its value."""
        var old = List[String]()
        var new = List[String]()
        for entry in mapping.items():
            old.append(entry.key)
            new.append(entry.value)
        return self.replace(old, new)

    def replace(self, mapping: Dict[Int, Int]) -> Self:
        """Replace each key of `mapping` with its value."""
        var old = List[Self]()
        var new = List[Self]()
        for entry in mapping.items():
            old.append(Self(entry.key))
            new.append(Self(entry.value))
        return self.replace(old, new)

    def replace_strict(
        self,
        old: List[Self],
        new: List[Self],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map every value through `old` -> `new`; the result may change
        dtype.

        A non-null value with no entry in `old` raises unless `default` is
        given; with one, it and null input (unless `old` holds a null) take
        `default`, which may be any expression. The result dtype is
        `return_dtype`, or that of `new` and `default` together (a string
        with anything is a string, mixed numbers widen). `old` is cast to
        the input dtype and matches as in `replace`.
        """
        return self._replace(REPLACE_STRICT, old, new, default, return_dtype)

    def replace_strict(
        self,
        old: List[String],
        new: List[String],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map strings to strings; see the List[Expr] overload."""
        return self.replace_strict(
            _string_literals(old), _string_literals(new), default, return_dtype
        )

    def replace_strict(
        self,
        old: List[String],
        new: List[String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map strings to strings, with a string default."""
        return self.replace_strict(
            _string_literals(old),
            _string_literals(new),
            lit(default),
            return_dtype,
        )

    def replace_strict(
        self,
        old: List[String],
        new: List[Self],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map strings to other values; see the List[Expr] overload."""
        return self.replace_strict(
            _string_literals(old), new, default, return_dtype
        )

    def replace_strict(
        self,
        old: List[Self],
        new: List[String],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map values to strings; see the List[Expr] overload."""
        return self.replace_strict(
            old, _string_literals(new), default, return_dtype
        )

    def replace_strict(
        self,
        old: List[Self],
        new: List[String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map values to strings, with a string default."""
        return self.replace_strict(
            old, _string_literals(new), lit(default), return_dtype
        )

    def replace_strict(
        self,
        old: Self,
        new: Self,
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map one value; see the List[Expr] overload."""
        return self.replace_strict(
            [old.copy()], [new.copy()], default, return_dtype
        )

    def replace_strict(
        self,
        mapping: Dict[String, String],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map each key of `mapping` to its value."""
        var old = List[String]()
        var new = List[String]()
        for entry in mapping.items():
            old.append(entry.key)
            new.append(entry.value)
        return self.replace_strict(old, new, default, return_dtype)

    def replace_strict(
        self,
        mapping: Dict[String, String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map each key of `mapping` to its value, with a string default."""
        return self.replace_strict(mapping, lit(default), return_dtype)

    def replace_strict(
        self,
        mapping: Dict[String, Int],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map each key of `mapping` to its value."""
        var old = List[String]()
        var new = List[Self]()
        for entry in mapping.items():
            old.append(entry.key)
            new.append(Self(entry.value))
        return self.replace_strict(old, new, default, return_dtype)

    def replace_strict(
        self,
        mapping: Dict[Int, String],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map each key of `mapping` to its value."""
        var old = List[Self]()
        var new = List[String]()
        for entry in mapping.items():
            old.append(Self(entry.key))
            new.append(entry.value)
        return self.replace_strict(old, new, default, return_dtype)

    def replace_strict(
        self,
        mapping: Dict[Int, String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map each key of `mapping` to its value, with a string default."""
        return self.replace_strict(mapping, lit(default), return_dtype)

    def replace_strict(
        self,
        mapping: Dict[Int, Int],
        default: Self = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) -> Self:
        """Map each key of `mapping` to its value."""
        var old = List[Self]()
        var new = List[Self]()
        for entry in mapping.items():
            old.append(Self(entry.key))
            new.append(Self(entry.value))
        return self.replace_strict(old, new, default, return_dtype)

    def any(self, ignore_nulls: Bool = True) -> Self:
        """Any true value. With ignore_nulls=False, Kleene: null if no true
        and some null."""
        return self._unary(ANY, Int64(ignore_nulls))

    def all(self, ignore_nulls: Bool = True) -> Self:
        """All values true; empty is true. With ignore_nulls=False, Kleene:
        null if no false and some null."""
        return self._unary(ALL, Int64(ignore_nulls))

    def null_count(self) -> Self:
        """Number of null values, as Int64."""
        return self._unary(NULL_COUNT)

    def approx_n_unique(self) -> Self:
        """Estimate distinct values as UInt32 using 256 HyperLogLog registers.

        Expected relative standard error is about 6.5%; this is a
        statistical estimate, with no hard error bound. Null counts as one
        value, NaNs as one value, and signed zeros as equal. Empty input
        returns zero. Uses 256 bytes of sketch state per group, independent
        of cardinality, and saturates at UInt32.max.
        """
        return self._unary(APPROX_N_UNIQUE)

    def filter(self, predicate: Self) -> Self:
        """Keep values whose corresponding predicate is true; null is false.

        Inside aggregation, filter each group's values before reducing or
        collecting them. Outside aggregation, the result can change height.
        """
        return self._binary(predicate, EXPR_FILTER)

    def filter(self, *predicates: Self) raises -> Self:
        """Keep values where every predicate is true (combined with `&`)."""
        return self.filter(all_predicates(variadic_exprs(predicates)))

    def slice(self, offset: Int, length: Int = -1) -> Self:
        """Select a range; negative offsets count from the end, -1 means rest."""
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                EXPR_SLICE,
                len(nodes) - 1,
                integer=Int64(offset),
                min_count=length,
            )
        )
        return Self(nodes^, self._name)

    def head(self, n: Int = 5) -> Self:
        """First n values, independently in each aggregation group."""
        var result = self.slice(0, n)
        result._nodes[len(result._nodes) - 1].text = "head"
        return result^

    def tail(self, n: Int = 5) -> Self:
        """Last n values, independently in each aggregation group."""
        var result = self.slice(-n, n)
        result._nodes[len(result._nodes) - 1].text = "tail"
        return result^

    def gather(self, indices: List[Int]) -> Self:
        """Values at the given positions; negative indices count from the end."""
        var encoded = List[String](capacity=len(indices))
        for index in indices:
            encoded.append(String(index))
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                EXPR_GATHER,
                len(nodes) - 1,
                text=_joined(encoded),
                min_count=len(indices),
            )
        )
        return Self(nodes^, self._name)

    def gather(self, indices: Self) -> Self:
        """Values at expression-computed integer positions; null indices yield null."""
        return self._binary(indices, EXPR_GATHER)

    def get(self, index: Int) -> Self:
        """One value at a position, returning a scalar per aggregation group."""
        return self._window(EXPR_GET, Int64(index))

    def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Self:
        """Sort values stably, per group inside aggregation."""
        return self._window(EXPR_SORT, Int64(nulls_last), reverse=descending)

    def arg_sort(
        self, descending: Bool = False, nulls_last: Bool = False
    ) -> Self:
        """Int64 positions in stable sorted order, relative to each group."""
        return self._window(
            EXPR_ARG_SORT, Int64(nulls_last), reverse=descending
        )

    def reverse(self) -> Self:
        """Reverse value order, independently within each aggregation group."""
        return self._window(EXPR_REVERSE)

    def explode(
        self, *, empty_as_null: Bool = False, keep_nulls: Bool = True
    ) -> Self:
        """One row per element of a list expression, in order. An empty
        list gives no row (one null row with empty_as_null), and a null
        list one null row (none without keep_nulls)."""
        return self._window(
            EXPR_EXPLODE, Int64(empty_as_null) | (Int64(keep_nulls) << 1)
        )

    def unique(self, maintain_order: Bool = False) -> Self:
        """Distinct values, including one null; optionally keep first appearance."""
        return self._window(EXPR_UNIQUE, Int64(maintain_order))

    def unique_counts(self) -> Self:
        """UInt32 frequencies of distinct values in first-appearance order."""
        return self._window(EXPR_UNIQUE_COUNTS)

    def top_k(self, k: Int = 5) -> Self:
        """Largest k values, preferring non-null values and keeping ties stable."""
        return self._window(EXPR_TOP_K, Int64(k))

    def bottom_k(self, k: Int = 5) -> Self:
        """Smallest k values, preferring non-null values and keeping ties stable."""
        return self._window(EXPR_BOTTOM_K, Int64(k))

    def search_sorted(
        self, element: Self, side: String = "any", *, descending: Bool = False
    ) -> Self:
        """The UInt32 position at which each value of `element` would be
        inserted to keep this sorted expression in order: one row per
        value of `element` (one row for a single value).

        `side` "left" (or "any") gives the position before the values equal
        to it, "right" the position after them. With `descending` the
        expression is sorted from largest to smallest. It must be sorted,
        any nulls together at one end, or the positions are unspecified;
        NaN counts as the largest value. A null `element` value goes to the
        start ("left") or end ("right") of the nulls, or 0 when there are
        none. Both sides are compared in their common type; another `side`
        raises when bound. Within `group_by().agg()` it searches each
        group's values."""
        var code = Int64(-1)
        if side == "any":
            code = 0
        elif side == "left":
            code = 1
        elif side == "right":
            code = 2
        var result = self._binary(element, EXPR_SEARCH_SORTED)
        result._nodes[len(result._nodes) - 1].integer = code
        result._nodes[len(result._nodes) - 1].min_count = Int(descending)
        return result^

    def search_sorted(
        self, element: String, side: String = "any", *, descending: Bool = False
    ) -> Self:
        """`search_sorted` of one string value."""
        return self.search_sorted(lit(element), side, descending=descending)

    def rle(self) -> Self:
        """Run-length encoding: one row per run of consecutive equal
        values, a struct of the run's length (`len`, UInt32) and its value
        (`value`). Consecutive nulls are one run, as are consecutive NaN;
        -0.0 equals 0.0. Restarted within each group or `over()`
        partition."""
        return self._window(EXPR_RLE)

    def rle_id(self) -> Self:
        """A UInt32 run number per row: 0 for the first run of
        consecutive equal values, one more at each change of value (see
        `rle` for equality). `group_by(col("x").rle_id())` groups the
        streaks of `x`."""
        return self._window(RLE_ID)

    def peak_max(self) -> Self:
        """Whether each value is a local maximum: greater than the value
        before it and the one after it. A value at either end compares
        with 0 in place of its missing neighbour, so a lone positive value
        is a peak. NaN is the largest value. A null value gives null, as
        does a null neighbour unless the other side already rules the peak
        out. Numeric or Bool input."""
        return self._window(PEAK_MAX)

    def peak_min(self) -> Self:
        """Whether each value is a local minimum, less than both its
        neighbours; see `peak_max` for the ends, NaN and nulls."""
        return self._window(PEAK_MIN)

    def _range_frame(
        self,
        key: Self,
        function: String,
        first: String,
        last: String,
        descending: Bool,
        position: Int = 0,
        quantile: Float64 = 0.5,
    ) -> Self:
        """`function` of this expression over each row's frame: the rows
        whose `key` lies between the edges `first` and `last` measured from
        the row's own key (see window_range.mojo for the edges and
        functions). The rows must be in order of `key` within each
        partition, nulls together at one end, as the SQL window frames
        that use this arrange. `position` is nth_value's row, or the delta
        degrees of freedom of "std" and "var"; `quantile` is the fraction
        of the quantile functions."""
        var result = self._binary(key, RANGE_FRAME)
        ref node = result._nodes[len(result._nodes) - 1]
        node.text = function
        node.text2 = first + ";" + last
        if function.startswith("quantile"):
            node.text2 += ";" + _float_bits(quantile)
        node.integer = Int64(position)
        node.min_count = Int(descending)
        return result^

    def repeat_by(self, by: Self) -> Self:
        """Each value repeated `by` times as a list (a null value gives a
        list of nulls). A null count gives a null list; a negative count
        raises. `repeat_by(n).explode()` expands weighted rows."""
        return self._binary(by, REPEAT_BY)

    def repeat_by(self, by: String) -> Self:
        """`repeat_by` with the counts in the column named `by`."""
        return self.repeat_by(col(by))

    def extend_constant(self, value: Self, n: Int) -> Self:
        """The values followed by `n` copies of `value`, a single value
        cast to this expression's type (`lit(None)`-like null literals add
        nulls). Within `group_by().agg()` each group is extended."""
        var result = self._binary(value, EXPR_EXTEND_CONSTANT)
        result._nodes[len(result._nodes) - 1].integer = Int64(n)
        return result^

    def extend_constant(self, value: String, n: Int) -> Self:
        """`extend_constant` with a string value."""
        return self.extend_constant(lit(value), n)

    def shuffle(self, seed: Optional[Int] = None) -> Self:
        """The values in random order. A seed gives the same order on
        every run, platform and thread count; without one the order comes
        from the clock. Each group or `over()` partition is shuffled on
        its own (partitions of one size share an order under a seed)."""
        return self._sample(-1, None, False, True, seed, SAMPLE_PERMUTATION)

    def sample(
        self,
        n: Optional[Int] = None,
        *,
        fraction: Optional[Float64] = None,
        with_replacement: Bool = False,
        shuffle: Bool = False,
        seed: Optional[Int] = None,
    ) -> Self:
        """`n` random values, or `floor(fraction * count)` of them, or one
        when neither is given; within `group_by().agg()` or `over()` the
        count applies to each group. Without replacement no row repeats
        and asking for more rows than there are raises. The values keep
        their order unless `shuffle`. A seed makes it reproducible across
        runs, platforms and thread counts (see `shuffle`). Giving both `n`
        and `fraction` raises."""
        return self._sample(
            n.value() if n else -1,
            fraction,
            with_replacement,
            shuffle,
            seed,
            0,
        )

    def _sample(
        self,
        n: Int,
        fraction: Optional[Float64],
        with_replacement: Bool,
        shuffle: Bool,
        seed: Optional[Int],
        extra: Int,
    ) -> Self:
        var flags = extra
        if with_replacement:
            flags |= SAMPLE_WITH_REPLACEMENT
        if shuffle:
            flags |= SAMPLE_SHUFFLE
        if seed:
            flags |= SAMPLE_SEEDED
        if fraction:
            flags |= SAMPLE_FRACTION
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                EXPR_SAMPLE,
                len(nodes) - 1,
                integer=Int64(n),
                floating=fraction.value() if fraction else 0.0,
                min_count=flags,
                text2=String(seed.value()) if seed else String(),
            )
        )
        return Self(nodes^, self._name)

    def _sequence_by(
        self, by: Self, op: Int, integer: Int64 = 0, descending: Bool = False
    ) -> Self:
        var result = self._binary(by, op)
        result._nodes[len(result._nodes) - 1].integer = integer
        result._nodes[len(result._nodes) - 1].min_count = Int(descending)
        return result^

    def sort_by(
        self, by: Self, descending: Bool = False, nulls_last: Bool = False
    ) -> Self:
        """Order these values by a corresponding expression, keeping ties stable."""
        return self._sequence_by(
            by, EXPR_SORT_BY, Int64(nulls_last), descending
        )

    def top_k_by(self, by: Self, k: Int = 5) -> Self:
        """Values at the k largest non-null-preferred ordering keys."""
        return self._sequence_by(by, EXPR_TOP_K_BY, Int64(k))

    def bottom_k_by(self, by: Self, k: Int = 5) -> Self:
        """Values at the k smallest non-null-preferred ordering keys."""
        return self._sequence_by(by, EXPR_BOTTOM_K_BY, Int64(k))

    def max_by(self, by: Self) -> Self:
        """Value at the largest non-null key; first input row wins ties."""
        return self._sequence_by(by, EXPR_MAX_BY)

    def min_by(self, by: Self) -> Self:
        """Value at the smallest non-null key; first input row wins ties."""
        return self._sequence_by(by, EXPR_MIN_BY)

    def sort_by(
        self, by: String, descending: Bool = False, nulls_last: Bool = False
    ) -> Self:
        return self.sort_by(col(by), descending, nulls_last)

    def sort_by(
        self,
        by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
    ) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(col(by[i]).alias(String(i)))
        var result = self.sort_by(as_struct(fields), descending, nulls_last)
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def sort_by(
        self, by: List[Expr], descending: Bool = False, nulls_last: Bool = False
    ) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(by[i].alias(String(i)))
        var result = self.sort_by(as_struct(fields), descending, nulls_last)
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def top_k_by(self, by: String, k: Int = 5) -> Self:
        return self.top_k_by(col(by), k)

    def top_k_by(self, by: List[String], k: Int = 5) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(col(by[i]).alias(String(i)))
        var result = self.top_k_by(as_struct(fields), k)
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def top_k_by(self, by: List[Expr], k: Int = 5) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(by[i].alias(String(i)))
        var result = self.top_k_by(as_struct(fields), k)
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def bottom_k_by(self, by: String, k: Int = 5) -> Self:
        return self.bottom_k_by(col(by), k)

    def bottom_k_by(self, by: List[String], k: Int = 5) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(col(by[i]).alias(String(i)))
        var result = self.bottom_k_by(as_struct(fields), k)
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def bottom_k_by(self, by: List[Expr], k: Int = 5) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(by[i].alias(String(i)))
        var result = self.bottom_k_by(as_struct(fields), k)
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def max_by(self, by: String) -> Self:
        return self.max_by(col(by))

    def max_by(self, by: List[String]) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(col(by[i]).alias(String(i)))
        var result = self.max_by(as_struct(fields))
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def max_by(self, by: List[Expr]) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(by[i].alias(String(i)))
        var result = self.max_by(as_struct(fields))
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def min_by(self, by: String) -> Self:
        return self.min_by(col(by))

    def min_by(self, by: List[String]) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(col(by[i]).alias(String(i)))
        var result = self.min_by(as_struct(fields))
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def min_by(self, by: List[Expr]) raises -> Self:
        var fields = List[Expr](capacity=len(by))
        for i in range(len(by)):
            fields.append(by[i].alias(String(i)))
        var result = self.min_by(as_struct(fields))
        result._nodes[len(result._nodes) - 1].text = "keys"
        return result^

    def drop_nulls(self) -> Self:
        """Remove null values, preserving the order of the remaining values.

        This changes length: select siblings must return the same number
        of rows, or be scalars. In a grouped aggregation this returns a
        list per group; reduce it to obtain a scalar per group.
        """
        return self._unary(DROP_NULLS)

    def drop_nans(self) -> Self:
        """Remove NaNs while retaining nulls; a no-op for non-float values.

        The length and grouped aggregation rules are those of drop_nulls.
        """
        return self._unary(DROP_NANS)

    def pipe[
        R: Copyable & Deinitable
    ](self, function: def(Self) raises thin -> R) raises -> R:
        """Call `function` on this expression and return its result."""
        return function(self.copy())

    def has_nulls(self) -> Self:
        """Whether any value is null, as one Bool; false for empty input."""
        return self.null_count() > 0

    def map_batches(
        self,
        function: BatchFunction,
        return_dtype: Optional[DataType] = None,
        *,
        is_elementwise: Bool = False,
        returns_scalar: Bool = False,
    ) -> Self:
        """Call a Mojo function on the whole column: `def(Series) raises
        -> Series`, such as a domain-specific parser or a call into another
        library.

        The function sees the input as one Series, named as the input
        expression is. In `group_by().agg()` and in `over()` it is called
        once per group with that group's values, and in `agg()` its result
        becomes a list per group. With `returns_scalar=True` it must return
        exactly one value, which is then a scalar (one value per group in
        `agg()`, one row in `select`).

        `return_dtype` tells plans the result type without calling the
        function; a result of any other type raises. Without it, the type
        is that of the function's result on two sample values of the input
        type (1 for numbers, empty text, false, null otherwise), and a
        function that raises on those needs `return_dtype`. The result
        may have a different length from the input, as `filter` or `head`
        does, unless `is_elementwise=True`. `is_elementwise=True` promises
        each output value depends only on the input value at the same row:
        the function must return one value per input value, and in
        `group_by().agg()` and `over()` it is called once on every row
        instead of once per group.

        The optimizer treats the call as a black box: filters, slices and
        projections never move from one side of it to the other in a way
        that changes which rows it sees. It may be called on a worker
        thread; one place in a plan never calls it twice at once, but the
        same function used in two places (both inputs of a join) may run
        at the same time.

        A function is never called on zero rows: plans learn their schemas
        by running on empty inputs, so an empty input gives an empty result
        of `return_dtype` (one null with `returns_scalar=True`).
        """
        var flags = BATCH_SCALAR if returns_scalar else (
            BATCH_ELEMENTWISE if is_elementwise else 0
        )
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                MAP_BATCHES,
                len(nodes) - 1,
                text=self._name,
                integer=batch_address(function),
                min_count=flags,
                dtypes=[return_dtype],
            )
        )
        var result = Self(nodes^, self._name)
        if returns_scalar:
            return result.get(0)
        return result^

    def rolling_map(
        self,
        function: RollingFunction,
        window_size: Int,
        weights: List[Float64] = List[Float64](),
        *,
        min_samples: Int = -1,
        center: Bool = False,
    ) -> Self:
        """Call a Mojo function on each row's window: `def(Series) raises
        -> AnyValue`, for a statistic the `rolling_*` methods lack.

        The window is the `window_size` rows ending at the row, or
        centered on it with `center` (the extra row of an even window
        before it), cut short at the ends, and nulls included. A window
        with fewer valid values than `min_samples` (default
        `window_size`) is null and the function is not called. `weights`,
        one per window row, multiply the values first, as Float64. The
        result takes the input's type (Float64 with weights), and each
        returned value is cast to it.

        It calls the function once per row, so it is much slower than the
        built-in `rolling_sum`, `rolling_mean`, `rolling_quantile` and the
        rest; use those where they fit. In `group_by().agg()` it gives a
        list per group, and with `over()` it runs per partition.
        """
        var flags = BATCH_ROLLING | (
            BATCH_ROLLING_WEIGHTED if len(weights) > 0 else 0
        )
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                MAP_BATCHES,
                len(nodes) - 1,
                text=self._name,
                integer=rolling_address(function),
                min_count=flags,
                text2=rolling_window_text(
                    window_size, min_samples, center, weights
                ),
                dtypes=[Optional[DataType]()],
            )
        )
        return Self(nodes^, self._name)

    def map_elements[
        In: Copyable & Deinitable, Out: Copyable & Deinitable
    ](
        self,
        function: def(In) raises thin -> Out,
        return_dtype: Optional[DataType] = None,
        *,
        skip_nulls: Bool = True,
    ) -> Self:
        """Call a Mojo function on each value: `def(In) raises -> Out`.

        In and Out are each a numeric Scalar (Int64, Int32, Float64, UInt8,
        ...), Bool or String, or an Optional of one; anything else fails to
        compile. The input converts to In's type first (any numeric input to
        a numeric In; a categorical to String). The result's type is Out's
        (Int64 for an Int64, String for a String) unless `return_dtype`
        names another, which the results then convert to.

        Nulls: with `skip_nulls=True` (the default) a null input stays null
        and the function is not called on it. With `skip_nulls=False` the
        function is called on every row and must take an Optional, which is
        None at a null. A function returning an Optional makes a null where
        it returns None.

        The loop is compiled for the function's own types when the
        expression is built, and reads each argument straight from the
        column. The function is called per value in the order of the rows
        (each group's rows in `agg()`), one call at a time, possibly on a
        worker thread. It is elementwise: in `group_by().agg()` the results
        form a list per group, and in `over()` it runs once over all rows.
        """
        var flags = (ELEMENTS_SKIP_NULLS if skip_nulls else 0) | (
            ELEMENTS_SEES_NULLS if element_optional[In]() else 0
        )
        var natural = element_dtype[Out]()
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                MAP_ELEMENTS,
                len(nodes) - 1,
                text=self._name,
                integer=element_address(function),
                min_count=flags,
                text2=String(element_loop_address[In, Out]()),
                dtypes=[Optional(natural), Optional(element_dtype[In]())],
            )
        )
        var result = Self(nodes^, self._name)
        if return_dtype and return_dtype.value() != natural:
            return result.cast(return_dtype.value())
        return result^

    def cast(self, dtype: DataType, strict: Bool = True) -> Self:
        """Convert to dtype; see the String overload."""
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                CAST,
                len(nodes) - 1,
                text=dtype.name(),
                integer=Int64(strict),
                dtypes=[Optional(dtype)],
            )
        )
        return Self(nodes^, self._name)

    def cast(self, dtype: String, strict: Bool = True) -> Self:
        """Convert to any dtype by name (numeric, bool, string, temporal).

        Integer targets are range-checked and floats truncate toward zero.

        Values that cannot convert raise (with the row and value) when
        strict, or become null otherwise. Nulls stay null.
        """
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                CAST,
                len(nodes) - 1,
                text=dtype,
                integer=Int64(strict),
                dtypes=[_parse_dtype(dtype)],
            )
        )
        return Self(nodes^, self._name)

    def _window(
        self,
        op: Int,
        integer: Int64 = 0,
        reverse: Bool = False,
        text: String = "",
        floating: Float64 = 0,
    ) -> Self:
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                op,
                len(nodes) - 1,
                text=text,
                integer=integer,
                floating=floating,
                min_count=Int(reverse),
            )
        )
        return Self(nodes^, self._name)

    def cum_sum(self, reverse: Bool = False) -> Self:
        """Running sum of non-null values; null rows stay null. 8- and
        16-bit integers give Int64; wider integers keep their type (32-bit
        ones too, unlike `sum`: there is a total for every row) and raise
        on overflow. A Bool gives a UInt32 running count of true values."""
        return self._window(CUM_SUM, reverse=reverse)

    def cum_prod(self, reverse: Bool = False) -> Self:
        """Running product of non-null values; null rows stay null.

        Int64 for Bool and integers up to 32 bits, UInt64, Int64 and Float
        types keep theirs, decimals give Float64. Integer products raise on
        overflow."""
        return self._window(CUM_PROD, reverse=reverse)

    def cum_min(self, reverse: Bool = False) -> Self:
        return self._window(CUM_MIN, reverse=reverse)

    def cum_max(self, reverse: Bool = False) -> Self:
        return self._window(CUM_MAX, reverse=reverse)

    def cum_count(self, reverse: Bool = False) -> Self:
        """Running count of non-null values, as Int64 (never null)."""
        return self._window(CUM_COUNT, reverse=reverse)

    def is_duplicated(self) -> Self:
        """Whether a value occurs more than once, including its first row.

        Nulls are one value, all NaNs are one value, and signed zeros are
        equal. Returns non-null Bool flags, restarted within over() groups.
        Supports scalar columns and structs with scalar fields.
        """
        return self._window(IS_DUPLICATED)

    def is_unique(self) -> Self:
        """Whether a value occurs exactly once; see is_duplicated."""
        return self._window(IS_UNIQUE)

    def is_first_distinct(self) -> Self:
        """True at each value's first row; see is_duplicated for equality."""
        return self._window(IS_FIRST_DISTINCT)

    def is_last_distinct(self) -> Self:
        """True at each value's last row; see is_duplicated for equality."""
        return self._window(IS_LAST_DISTINCT)

    def shift(self, n: Int = 1, *, ignore_nulls: Bool = False) -> Self:
        """Move values by n rows, or n non-null values when ignoring nulls.

        Positive offsets look backward, negative offsets forward. Offset
        zero keeps the current value, including null. Vacated rows are null.
        """
        var result = self._window(SHIFT, Int64(n))
        if ignore_nulls:
            result._nodes[len(result._nodes) - 1].min_count = SHIFT_IGNORE_NULLS
        return result^

    def shift(
        self, n: Int, fill_value: Self, *, ignore_nulls: Bool = False
    ) -> Self:
        """Shift, filling only positions without a source; keep source nulls.

        `fill_value` follows conditional-expression dtype/broadcast rules.
        """
        var shifted = self.shift(n, ignore_nulls=ignore_nulls)
        var occupied = (
            shifted.is_not_null() if ignore_nulls
            and n != 0 else self.is_null().cum_count().shift(n).is_not_null()
        )
        return when(occupied).then(shifted).otherwise(fill_value)

    def shift(self, fill_value: Self, *, ignore_nulls: Bool = False) -> Self:
        return self.shift(1, fill_value, ignore_nulls=ignore_nulls)

    def shift(
        self, n: Int, fill_value: String, *, ignore_nulls: Bool = False
    ) -> Self:
        return self.shift(n, lit(fill_value), ignore_nulls=ignore_nulls)

    def shift(self, fill_value: String, *, ignore_nulls: Bool = False) -> Self:
        return self.shift(1, lit(fill_value), ignore_nulls=ignore_nulls)

    def diff(self, n: Int = 1) -> Self:
        """Difference from the value n rows earlier."""
        return self - self.shift(n)

    def pct_change(self, n: Int = 1) -> Self:
        """Relative change from the value n rows earlier, as Float64."""
        var previous = self.shift(n)
        return (self - previous) / previous

    def rank(
        self, method: String = "average", descending: Bool = False
    ) -> Self:
        """Rank non-null values: average, min, max, dense, or ordinal.

        Ranks start at 1; average gives Float64, the rest Int64. Ordinal
        breaks ties by row order. NaN is the largest value, as in sort: it
        ranks after the numbers ascending and before them descending. A
        struct (`as_struct`) ranks by its fields in turn, a null field
        below any value, which is how to rank by several columns.
        """
        return self._window(RANK, reverse=descending, text=method)

    def _rolling(
        self,
        op: Int,
        window_size: Int,
        min_samples: Int,
        center: Bool,
        weights: List[Float64],
        ddof: Int = 0,
        quantile: Float64 = 0.5,
        method: String = "",
    ) -> Self:
        var result = self._window(
            op, Int64(window_size), floating=Float64(min_samples)
        )
        ref node = result._nodes[len(result._nodes) - 1]
        node.min_count = ddof
        var options = RollingOptions()
        options.quantile = quantile
        options.method = method
        options.center = center
        options.weights = weights.copy()
        node.text2 = pack_rolling_options(options)
        return result^

    def rolling_sum(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Sum over the current row and the window_size - 1 rows before it
        (center=True: the window_size rows around it, the extra row of an
        even window before it).

        Nulls are skipped; fewer than min_samples valid values (default
        window_size) give null. The result has the type of `sum`: Int64
        for integers of up to 32 bits. `weights` (window_size of them)
        multiply the values by their position in the window, and the
        result is Float64 (Float32 stays Float32).
        """
        return self._rolling(
            ROLLING_SUM, window_size, min_samples, center, weights
        )

    def rolling_mean(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Mean over the window (see rolling_sum), as Float64; with
        weights, the weighted sum over the sum of the weights."""
        return self._rolling(
            ROLLING_MEAN, window_size, min_samples, center, weights
        )

    def rolling_min(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Least value of the window (see rolling_sum); with weights, the
        least weighted value, as Float64 (Float32 stays Float32)."""
        return self._rolling(
            ROLLING_MIN, window_size, min_samples, center, weights
        )

    def rolling_max(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Greatest value of the window (see rolling_min)."""
        return self._rolling(
            ROLLING_MAX, window_size, min_samples, center, weights
        )

    def rolling_std(
        self,
        window_size: Int,
        min_samples: Int = -1,
        ddof: Int = 1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Rolling std with stable sliding moments and count minus ddof.
        With weights, the square root of the weighted mean squared
        deviation from the weighted mean (ddof does not apply)."""
        return self._rolling(
            ROLLING_STD, window_size, min_samples, center, weights, ddof
        )

    def rolling_var(
        self,
        window_size: Int,
        min_samples: Int = -1,
        ddof: Int = 1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Rolling var with stable sliding moments and count minus ddof;
        weights as for rolling_std."""
        return self._rolling(
            ROLLING_VAR, window_size, min_samples, center, weights, ddof
        )

    def rolling_median(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Median of the current row and the window_size - 1 rows before
        it, as Float64 (Float32 stays Float32, a decimal keeps its type).

        Nulls are skipped; fewer than min_samples valid values (default
        window_size) give null. NaN sorts above every number. center and
        weights as for rolling_sum; a weighted median is Float64 (Float32
        stays Float32).
        """
        return self.rolling_quantile(
            0.5,
            "linear",
            window_size,
            min_samples,
            center=center,
            weights=weights,
        )

    def rolling_quantile(
        self,
        quantile: Float64,
        interpolation: String = "nearest",
        window_size: Int = 2,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) -> Self:
        """Quantile of the current row and the window_size - 1 rows before
        it. Interpolation: nearest, lower, higher, midpoint, linear or
        equiprobable; types, nulls, center and weights as in
        rolling_median. A weighted quantile treats each value as spanning
        its weight.
        """
        return self._rolling(
            ROLLING_QUANTILE,
            window_size,
            min_samples,
            center,
            weights,
            0,
            quantile,
            interpolation,
        )

    def rolling_skew(
        self,
        window_size: Int,
        *,
        bias: Bool = True,
        min_samples: Int = -1,
        center: Bool = False,
    ) -> Self:
        """Sample skewness of the current row and the window_size - 1
        rows before it (center as for rolling_sum).

        Nulls are skipped; fewer than min_samples valid values (default
        window_size) give null. bias=False corrects for sample size and
        needs at least three values. A window holding NaN or infinity is
        NaN, and so is one whose values are all equal. Float64, except
        that Float32 and Float16 keep their type.
        """
        return self._rolling(
            ROLLING_SKEW,
            window_size,
            min_samples,
            center,
            List[Float64](),
            ROLLING_BIAS if bias else 0,
        )

    def rolling_kurtosis(
        self,
        window_size: Int,
        *,
        fisher: Bool = True,
        bias: Bool = True,
        min_samples: Int = -1,
        center: Bool = False,
    ) -> Self:
        """Sample kurtosis of the window (see rolling_skew): excess
        kurtosis (normal is 0.0) when fisher, Pearson's (normal is 3.0)
        otherwise. bias=False corrects for sample size and needs at least
        four values.
        """
        var flags = ROLLING_BIAS if bias else 0
        if fisher:
            flags += ROLLING_FISHER
        return self._rolling(
            ROLLING_KURTOSIS,
            window_size,
            min_samples,
            center,
            List[Float64](),
            flags,
        )

    def rolling_rank(
        self,
        window_size: Int,
        method: String = "average",
        *,
        seed: Optional[Int] = None,
        min_samples: Int = -1,
        center: Bool = False,
    ) -> Self:
        """Rank (from 1) of each row's value among the valid values of
        its window: the current row and the window_size - 1 rows before
        it (center as for rolling_sum).

        method: average (Float64), min, max, dense or random (UInt32);
        random breaks ties uniformly, from `seed` when given. A null row,
        or fewer than min_samples valid values (default window_size),
        gives null. NaN ranks above every number.
        """
        var result = self._rolling(
            ROLLING_RANK, window_size, min_samples, center, List[Float64]()
        )
        var options = RollingOptions()
        options.center = center
        options.rank_method = method
        options.seed = seed
        result._nodes[len(result._nodes) - 1].text2 = pack_rolling_options(
            options
        )
        return result^

    def rolling_rank_by(
        self,
        by: Self,
        window_size: String,
        method: String = "average",
        *,
        seed: Optional[Int] = None,
        min_samples: Int = 1,
        closed: String = "right",
    ) -> Self:
        """Rank of each row's value within a Date/Datetime duration window
        ending at its time (any row order); methods and types as in
        rolling_rank. The window must hold the current row: closed is
        right or both."""
        var result = self._rolling_by(
            by, ROLLING_RANK_BY, window_size, closed, min_samples, 0
        )
        var options = RollingOptions()
        options.closed = closed
        options.rank_method = method
        options.seed = seed
        result._nodes[len(result._nodes) - 1].text2 = pack_rolling_options(
            options
        )
        return result^

    def rolling_rank_by(
        self,
        by: String,
        window_size: String,
        method: String = "average",
        *,
        seed: Optional[Int] = None,
        min_samples: Int = 1,
        closed: String = "right",
    ) -> Self:
        """Rank within a duration window (see rolling_rank_by)."""
        return self.rolling_rank_by(
            col(by),
            window_size,
            method,
            seed=seed,
            min_samples=min_samples,
            closed=closed,
        )

    def _rolling_by(
        self,
        by: Self,
        op: Int,
        window_size: String,
        closed: String,
        min_samples: Int,
        ddof: Int,
    ) -> Self:
        var result = self._binary(by, op)
        ref node = result._nodes[len(result._nodes) - 1]
        node.text = window_size
        node.text2 = closed
        node.floating = Float64(min_samples)
        node.min_count = ddof
        return result^

    def rolling_sum_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling sum over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            by, ROLLING_SUM_BY, window_size, closed, min_samples, 1
        )

    def rolling_sum_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling sum over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            col(by), ROLLING_SUM_BY, window_size, closed, min_samples, 1
        )

    def rolling_mean_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling mean over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            by, ROLLING_MEAN_BY, window_size, closed, min_samples, 1
        )

    def rolling_mean_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling mean over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            col(by), ROLLING_MEAN_BY, window_size, closed, min_samples, 1
        )

    def rolling_min_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling min over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            by, ROLLING_MIN_BY, window_size, closed, min_samples, 1
        )

    def rolling_min_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling min over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            col(by), ROLLING_MIN_BY, window_size, closed, min_samples, 1
        )

    def rolling_max_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling max over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            by, ROLLING_MAX_BY, window_size, closed, min_samples, 1
        )

    def rolling_max_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling max over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            col(by), ROLLING_MAX_BY, window_size, closed, min_samples, 1
        )

    def rolling_std_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
        ddof: Int = 1,
    ) -> Self:
        """Rolling std over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            by, ROLLING_STD_BY, window_size, closed, min_samples, ddof
        )

    def rolling_std_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
        ddof: Int = 1,
    ) -> Self:
        """Rolling std over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            col(by), ROLLING_STD_BY, window_size, closed, min_samples, ddof
        )

    def rolling_var_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
        ddof: Int = 1,
    ) -> Self:
        """Rolling var over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            by, ROLLING_VAR_BY, window_size, closed, min_samples, ddof
        )

    def rolling_var_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
        ddof: Int = 1,
    ) -> Self:
        """Rolling var over a Date/Datetime duration window (any row order)."""
        return self._rolling_by(
            col(by), ROLLING_VAR_BY, window_size, closed, min_samples, ddof
        )

    def rolling_median_by(
        self,
        by: Self,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling median over a Date/Datetime duration window (any row
        order); types as in rolling_median."""
        return self.rolling_quantile_by(
            by, window_size, 0.5, "linear", closed, min_samples
        )

    def rolling_median_by(
        self,
        by: String,
        window_size: String,
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling median over a Date/Datetime duration window (any row
        order); types as in rolling_median."""
        return self.rolling_quantile_by(
            col(by), window_size, 0.5, "linear", closed, min_samples
        )

    def rolling_quantile_by(
        self,
        by: Self,
        window_size: String,
        quantile: Float64,
        interpolation: String = "nearest",
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling quantile over a Date/Datetime duration window (any row
        order); interpolation and types as in rolling_quantile."""
        var result = self._rolling_by(
            by, ROLLING_QUANTILE_BY, window_size, closed, min_samples, 0
        )
        var options = RollingOptions()
        options.closed = closed
        options.quantile = quantile
        options.method = interpolation
        result._nodes[len(result._nodes) - 1].text2 = pack_rolling_options(
            options
        )
        return result^

    def rolling_quantile_by(
        self,
        by: String,
        window_size: String,
        quantile: Float64,
        interpolation: String = "nearest",
        closed: String = "right",
        min_samples: Int = 1,
    ) -> Self:
        """Rolling quantile over a Date/Datetime duration window (any row
        order); interpolation and types as in rolling_quantile."""
        return self.rolling_quantile_by(
            col(by),
            window_size,
            quantile,
            interpolation,
            closed,
            min_samples,
        )

    def _ewm(
        self,
        function: String,
        com: Float64,
        span: Float64,
        half_life: Float64,
        alpha: Float64,
        adjust: Bool,
        bias: Bool,
        min_samples: Int,
        ignore_nulls: Bool,
    ) -> Self:
        """An EWM node; alpha from the one smoothing option given (NaN and
        the reason in text2 otherwise, raised when bound)."""
        var given = 0
        var smoothing = Float64(FloatLiteral.nan)
        var problem = String("")
        if not isnan(com):
            given += 1
            smoothing = 1 / (1 + com)
            if not com >= 0:
                problem = "ewm requires com >= 0"
        if not isnan(span):
            given += 1
            smoothing = 2 / (span + 1)
            if not span >= 1:
                problem = "ewm requires span >= 1"
        if not isnan(half_life):
            given += 1
            smoothing = 1 - exp(-log(Float64(2)) / half_life)
            if not half_life > 0:
                problem = "ewm requires half_life > 0"
        if not isnan(alpha):
            given += 1
            smoothing = alpha
            if not (alpha > 0 and alpha <= 1):
                problem = "ewm requires 0 < alpha <= 1"
        if given != 1:
            problem = "ewm needs exactly one of com, span, half_life or alpha"
        if problem != "":
            smoothing = Float64(FloatLiteral.nan)
        var flags = 0
        if adjust:
            flags |= EWM_ADJUST
        if bias:
            flags |= EWM_BIAS
        if ignore_nulls:
            flags |= EWM_IGNORE_NULLS
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                EWM,
                len(nodes) - 1,
                text=function,
                integer=Int64(min_samples),
                floating=smoothing,
                min_count=flags,
                text2=problem,
            )
        )
        return Self(nodes^, self._name)

    def ewm_mean(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        adjust: Bool = True,
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) -> Self:
        """Exponentially weighted mean. Give exactly one of com (alpha = 1 /
        (1 + com)), span (2 / (span + 1)), half_life (1 - exp(-ln 2 /
        half_life)) or alpha. adjust weighs the values as an infinite
        series cut at the first one; without it each new value enters with
        weight alpha. A null row stays null and, unless ignore_nulls, ages
        the earlier values one step; rows before min_samples values are
        null. Float64 (Float32 and Float16 keep their type)."""
        return self._ewm(
            "mean",
            com,
            span,
            half_life,
            alpha,
            adjust,
            False,
            min_samples,
            ignore_nulls,
        )

    def ewm_var(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        adjust: Bool = True,
        bias: Bool = False,
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) -> Self:
        """Exponentially weighted variance (see ewm_mean); without bias it
        is corrected by the weights' effective sample size, and null until
        that correction is defined."""
        return self._ewm(
            "var",
            com,
            span,
            half_life,
            alpha,
            adjust,
            bias,
            min_samples,
            ignore_nulls,
        )

    def ewm_std(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        adjust: Bool = True,
        bias: Bool = False,
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) -> Self:
        """Square root of ewm_var."""
        return self._ewm(
            "std",
            com,
            span,
            half_life,
            alpha,
            adjust,
            bias,
            min_samples,
            ignore_nulls,
        )

    def ewm_sum(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) -> Self:
        """Exponentially weighted sum: each row adds its value to (1 -
        alpha) times the sum before it (see ewm_mean for the options)."""
        return self._ewm(
            "sum",
            com,
            span,
            half_life,
            alpha,
            True,
            False,
            min_samples,
            ignore_nulls,
        )

    def ewm_mean_by(self, by: Self, half_life: String) -> Self:
        """Exponentially weighted mean over a Date/Datetime index (any row
        order): between consecutive rows in time order the earlier result
        decays by 0.5^(elapsed / half_life). half_life is a fixed duration
        (no months). A row with a null value or time stays null."""
        var result = self._binary(by, EWM_BY)
        ref node = result._nodes[len(result._nodes) - 1]
        node.text = half_life
        node.text2 = "mean"
        return result^

    def ewm_mean_by(self, by: String, half_life: String) -> Self:
        return self.ewm_mean_by(col(by), half_life)

    def ewm_sum_by(self, by: Self, half_life: String) -> Self:
        """Exponentially weighted sum over a Date/Datetime index: the
        earlier sum decays by 0.5^(elapsed / half_life) and each row adds
        its value (see ewm_mean_by)."""
        var result = self._binary(by, EWM_BY)
        ref node = result._nodes[len(result._nodes) - 1]
        node.text = half_life
        node.text2 = "sum"
        return result^

    def ewm_sum_by(self, by: String, half_life: String) -> Self:
        return self.ewm_sum_by(col(by), half_life)

    def forward_fill(self, limit: Int = -1) -> Self:
        """Fill nulls with the last valid value, at most limit rows ahead
        (-1 means unlimited)."""
        return self._window(FORWARD_FILL, Int64(limit))

    def backward_fill(self, limit: Int = -1) -> Self:
        return self._window(BACKWARD_FILL, Int64(limit))

    def interpolate(self, method: String = "linear") -> Self:
        """Fill interior nulls from neighboring values. `linear` returns
        Float64; `nearest` preserves the input dtype. Leading and trailing
        nulls remain null."""
        return self._window(INTERPOLATE, text=method)

    def interpolate_by(self, by: Self) -> Self:
        """Linearly interpolate interior nulls using `by` as the x axis."""
        return self._binary(by, INTERPOLATE_BY)

    def cut(
        self,
        breaks: List[Float64],
        labels: List[String] = List[String](),
        left_closed: Bool = False,
        include_breaks: Bool = False,
    ) -> Self:
        """Bin numeric values at explicit sorted edges, including
        open-ended outer bins."""
        return self._bins(
            CUT, breaks, labels, left_closed, include_breaks, False
        )

    def bin_intervals(
        self,
        intervals: List[Float64],
        *,
        labels: List[String],
        right_closed: Bool = False,
    ) raises -> Self:
        """Assign each number to a bin, as an Enum of `labels`.

        `intervals` are strictly increasing, finite breakpoints, and
        there is one more bin than breakpoints (`[]` for a single bin).
        Bins are left-closed, `[a, b)`, or right-closed, `(a, b]`, with
        `right_closed`; the outer bins are open-ended. `labels` names the
        bins, one unique label each, and is the Enum's category order.
        Nulls stay null; NaN goes in the last bin. Values are compared as
        Float64, so integers beyond 2**53 in magnitude may land next to
        their bin. Repeated labels raise.
        """
        var label_type = DataType.enum(labels)
        return self._bins(
            CUT,
            intervals,
            labels,
            not right_closed,
            False,
            False,
            BINS_INDEX | BINS_ENUM,
        ).cast(label_type)

    def bin_intervals(
        self,
        intervals: List[Float64],
        *,
        labels: Bool,
        right_closed: Bool = False,
    ) -> Self:
        """`bin_intervals` with `labels=False`: each value's zero-based bin
        number as UInt32. `labels=True` raises when bound."""
        return self._bins(
            CUT,
            intervals,
            List[String](),
            not right_closed,
            False,
            False,
            BINS_INDEX | (BINS_INVALID_LABELS if labels else 0),
        )

    def hist(
        self, bins: List[Float64], *, include_breakpoint: Bool = False
    ) -> Self:
        """Count the values in each bin, keeping empty bins: one UInt32
        `count` row per bin, or a struct of `breakpoint` (the bin's upper
        edge, Float64) and `count` with `include_breakpoint`.

        `bins` are edges, which must increase; the first bin is closed at
        both ends and the others at the right only, `(a, b]`, and fewer
        than two edges give no rows. Nulls, NaN and values outside the
        edges are not counted. In `group_by().agg()` it gives a list per
        group.
        """
        var edges = String()
        for i in range(len(bins)):
            if i > 0:
                edges += SEP
            edges += String(bins[i])
        return self._hist(edges, -1, 2 | Int(include_breakpoint))

    def hist(
        self, *, bin_count: Int = 10, include_breakpoint: Bool = False
    ) -> Self:
        """`hist` over `bin_count` equal-width bins from the smallest finite
        value to the largest (a unit-wide range around a single value,
        [0, 1] with no values). NaN and the infinities are not counted."""
        return self._hist("", Int64(bin_count), Int(include_breakpoint))

    def _hist(self, edges: String, bin_count: Int64, flags: Int) -> Self:
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                EXPR_HIST,
                len(nodes) - 1,
                text=edges,
                integer=bin_count,
                min_count=flags,
            )
        )
        return Self(nodes^, self._name)

    def qcut(
        self,
        quantiles: List[Float64],
        labels: List[String] = List[String](),
        left_closed: Bool = False,
        include_breaks: Bool = False,
        allow_duplicates: Bool = False,
    ) -> Self:
        """Bin numeric values at linear quantiles of the non-null column. Duplicate edges raise unless `allow_duplicates` is true."""
        return self._bins(
            QCUT,
            quantiles,
            labels,
            left_closed,
            include_breaks,
            allow_duplicates,
        )

    def _bins(
        self,
        op: Int,
        values: List[Float64],
        labels: List[String],
        left_closed: Bool,
        include_breaks: Bool,
        allow_duplicates: Bool,
        flags: Int64 = 0,
    ) -> Self:
        var encoded = String()
        for i in range(len(values)):
            if i > 0:
                encoded += SEP
            encoded += String(values[i])
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                op,
                len(nodes) - 1,
                text=encoded,
                text2=_joined(labels),
                integer=(
                    Int64(left_closed)
                    + 2 * Int64(include_breaks)
                    + 4 * Int64(allow_duplicates)
                    + flags
                ),
            )
        )
        return Self(nodes^, self._name)

    def over(
        self,
        partition_by: String,
        *,
        order_by: String = "",
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        return self._over_ordered(
            [partition_by],
            [order_by] if order_by != "" else List[String](),
            descending,
            nulls_last,
            mapping_strategy,
        )

    def over(
        self,
        partition_by: List[String] = List[String](),
        *,
        order_by: String = "",
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        """Evaluate per partition, optionally ordered, with a result mapping.

        group_to_rows restores input rows; join broadcasts collected lists;
        explode emits partition results consecutively and may change height.
        Ties keep input order. NaN and null placement follow frame sorting.
        With only `order_by`, the whole frame is one partition.
        """
        return self._over_ordered(
            partition_by,
            [order_by] if order_by != "" else List[String](),
            descending,
            nulls_last,
            mapping_strategy,
        )

    def over(
        self,
        partition_by: String,
        *,
        order_by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        return self._over_ordered(
            [partition_by], order_by, descending, nulls_last, mapping_strategy
        )

    def over(
        self,
        partition_by: List[String],
        *,
        order_by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        return self._over_ordered(
            partition_by, order_by, descending, nulls_last, mapping_strategy
        )

    def over(
        self,
        *partition_by: String,
        order_by: String = "",
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        """`over` with the partition columns as separate arguments."""
        return self._over_ordered(
            variadic_strings(partition_by),
            [order_by] if order_by != "" else List[String](),
            descending,
            nulls_last,
            mapping_strategy,
        )

    def over(
        self,
        *partition_by: String,
        order_by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        """`over` with the partition columns as separate arguments."""
        return self._over_ordered(
            variadic_strings(partition_by),
            order_by,
            descending,
            nulls_last,
            mapping_strategy,
        )

    def over(
        self,
        *,
        order_by: List[String],
        descending: Bool = False,
        nulls_last: Bool = False,
        mapping_strategy: String = "group_to_rows",
    ) -> Self:
        """One globally ordered partition, accepting multiple ordering columns."""
        return self._over_ordered(
            List[String](), order_by, descending, nulls_last, mapping_strategy
        )

    def _over_ordered(
        self,
        partition_by: List[String],
        order_by: List[String],
        descending: Bool,
        nulls_last: Bool,
        mapping_strategy: String,
    ) -> Self:
        var mapping = Int64(0)
        if mapping_strategy == "join":
            mapping = OVER_JOIN
        elif mapping_strategy == "explode":
            mapping = OVER_EXPLODE
        elif mapping_strategy != "group_to_rows":
            mapping = OVER_MAPPING_MASK
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                OVER,
                len(nodes) - 1,
                text=_joined(order_by),
                text2=_joined(partition_by),
                min_count=len(order_by),
                integer=Int64(descending)
                + 2 * Int64(nulls_last)
                + OVER_GLOBAL * Int64(len(partition_by) == 0)
                + mapping,
            )
        )
        return Self(nodes^, self._name)

    def rolling(
        self,
        index_column: Self,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
    ) -> Self:
        """Aggregate, for each row, the rows whose index falls in a duration
        window: `col("x").mean().rolling("time", "2d")`.

        The window of a row at time t is (t - period, t], or, with `offset`,
        (t + offset, t + offset + period]. `closed` (left, right, both or
        none) says which of its ends belong to it. Durations are written as
        in `DataFrame.rolling`, which computes the same aggregations.

        An expression that reduces a window gives its one value; one that
        still has a value per row (a bare column, a running sum) gives the
        list of the window's values, as `DataFrame.rolling(...).agg` does.
        It can be used anywhere a column can: in arithmetic, beside other
        windows, in a filter, or under `over()`, where windows stay inside
        the partition. An `over()` inside the expression partitions each
        window's rows. The index must be a Date or Datetime without nulls,
        in ascending order (per partition under `over()`); any other index
        raises.
        """
        from dataframe.time.windows import negate_period

        var nodes = index_column._nodes.copy()
        var names: List[String] = [ROLLING_INDEX]
        var fields: List[Int] = [len(nodes) - 1]
        # A row's result is one value: its window's rows, when the
        # expression does not reduce them, as a list.
        var body = self._nodes.copy()
        if group_sequence_rows(self):
            body = self.implode()._nodes.copy()
        # Binding refuses a selector inside a horizontal reduction (see
        # ROLLING_AGG).
        var horizontal = False
        for i in range(len(body)):
            var op = body[i].op
            if op == OVER:
                # The columns it partitions and orders by are read by name.
                var reads = List[String]()
                if (body[i].integer & OVER_GLOBAL) == 0:
                    reads = split_names(body[i].text2)
                if body[i].min_count > 0:
                    reads.extend(split_names(body[i].text))
                for name in reads:
                    if name not in names:
                        nodes.append(_node(COL, text=name))
                        names.append(name)
                        fields.append(len(nodes) - 1)
            horizontal = horizontal or op == HORIZONTAL
            if op != COL and op != SELECTOR:
                continue
            var name = body[i].text if op == COL else String(ROLLING_SELECTED)
            if op == SELECTOR or name not in names:
                # A selector stays visible, so it expands as elsewhere.
                nodes.append(body[i].copy())
                names.append(name)
                fields.append(len(nodes) - 1)
            body[i] = _node(COL, text=name)
        var children = List[String](capacity=len(fields))
        for field in fields:
            children.append(String(field))
        nodes.append(
            _node(
                STRUCT_PACK,
                fields[0],
                text=join_names(names),
                text2=join_names(children),
            )
        )
        nodes.append(
            _node(
                ROLLING_AGG,
                len(nodes) - 1,
                text=encode_nodes(body),
                text2=join_names(
                    [
                        period,
                        offset.value() if offset else negate_period(period),
                        closed,
                    ]
                ),
                integer=Int64(horizontal and ROLLING_SELECTED in names),
            )
        )
        return Self(nodes^, self._name)

    def rolling(
        self,
        index_column: String,
        period: String,
        offset: Optional[String] = None,
        closed: String = "right",
    ) -> Self:
        """Aggregate a duration window per row over the named index column."""
        return self.rolling(col(index_column), period, offset, closed)

    def list(self) -> ListNamespace:
        """Operations on list columns."""
        return ListNamespace(self.copy())

    def arr(self) -> ArrNamespace:
        """Operations on array (fixed-size list) columns."""
        return ArrNamespace(self.copy())

    def implode(self) -> Self:
        """Gather values into one list: per group inside agg, otherwise one
        row holding every value, in input order (nulls included)."""
        return self._unary(IMPLODE)

    def struct(self) -> StructNamespace:
        """Struct operations: col("record").struct().field("a")."""
        return StructNamespace(self.copy())

    def str(self) -> StrNamespace:
        """String operations: col("name").str().to_uppercase()."""
        return StrNamespace(self.copy())

    def dt(self) -> DtNamespace:
        """Temporal operations: col("when").dt().year()."""
        return DtNamespace(self.copy())

    def bin(self) -> BinNamespace:
        """Binary operations: col("payload").bin().size()."""
        return BinNamespace(self.copy())

    def cat(self) -> CatNamespace:
        """Categorical and enum operations: col("size").cat().physical()."""
        return CatNamespace(self.copy())

    def min(self) -> Self:
        """Smallest non-null value. NaN is skipped, so it is the minimum
        only when every valid value is NaN."""
        return self._unary(MIN)

    def max(self) -> Self:
        """Largest non-null value. NaN is skipped, so it is the maximum
        only when every valid value is NaN."""
        return self._unary(MAX)

    def mean(self) -> Self:
        """Arithmetic mean of non-null values as Float64 (Float16 stays
        Float16, computed in Float64 and rounded once); null when empty.
        A Bool's mean is the share of true values."""
        return self._unary(MEAN)

    def first(self, *, ignore_nulls: Bool = False) -> Self:
        """First value, optionally skipping nulls; null for an empty selection."""
        return self.drop_nulls()._unary(FIRST) if ignore_nulls else self._unary(
            FIRST
        )

    def first(
        self, order_by: String, *, ignore_nulls: Bool = False
    ) raises -> Self:
        """First value in `order_by` order (ascending, nulls first, ties
        in input order): `sort_by(order_by).first()`."""
        return self.sort_by(order_by).first(ignore_nulls=ignore_nulls)

    def first(
        self, order_by: List[String], *, ignore_nulls: Bool = False
    ) raises -> Self:
        """First value in the order of several `order_by` columns."""
        if len(order_by) == 0:
            return self.first(ignore_nulls=ignore_nulls)
        if len(order_by) == 1:
            return self.first(order_by[0], ignore_nulls=ignore_nulls)
        return self.sort_by(order_by).first(ignore_nulls=ignore_nulls)

    def any_value(self, *, ignore_nulls: Bool = False) -> Self:
        """Any one value: here the first, or with ignore_nulls the first
        non-null; null for an empty selection."""
        return self.first(ignore_nulls=ignore_nulls)

    def last(self, *, ignore_nulls: Bool = False) -> Self:
        """Last value, optionally skipping nulls; null for an empty selection."""
        return self.drop_nulls()._unary(LAST) if ignore_nulls else self._unary(
            LAST
        )

    def last(
        self, order_by: String, *, ignore_nulls: Bool = False
    ) raises -> Self:
        """Last value in `order_by` order (ascending, nulls first, ties in
        input order): `sort_by(order_by).last()`."""
        return self.sort_by(order_by).last(ignore_nulls=ignore_nulls)

    def last(
        self, order_by: List[String], *, ignore_nulls: Bool = False
    ) raises -> Self:
        """Last value in the order of several `order_by` columns."""
        if len(order_by) == 0:
            return self.last(ignore_nulls=ignore_nulls)
        if len(order_by) == 1:
            return self.last(order_by[0], ignore_nulls=ignore_nulls)
        return self.sort_by(order_by).last(ignore_nulls=ignore_nulls)

    def n_unique(self, *, ignore_nulls: Bool = False) -> Self:
        """Distinct values, counting null once unless ignore_nulls=True.

        Ignoring nulls gives SQL COUNT(DISTINCT) semantics. NaNs are one
        value and -0.0 equals 0.0 in either mode.
        """
        return self._unary(N_UNIQUE, Int64(ignore_nulls))

    def std(self, ddof: Int = 1) -> Self:
        """Standard deviation; null when fewer than ddof + 1 values.
        Float64, or Float16 for a Float16 input (see mean)."""
        return self._unary(STD, Int64(ddof))

    def var(self, ddof: Int = 1) -> Self:
        """Variance; null when fewer than ddof + 1 values. Float64, or
        Float16 for a Float16 input (see mean)."""
        return self._unary(VAR, Int64(ddof))

    def median(self) -> Self:
        """The median of the valid values: Float32 or Float16 for an input
        of that type, Float64 for other numbers."""
        return self._quantile(MEDIAN, 0.5, "linear")

    def quantile(
        self, quantile: Float64, interpolation: String = "linear"
    ) -> Self:
        """Interpolation: nearest, lower, higher, midpoint, linear, or
        equiprobable (the smallest value with at least the fraction
        `quantile` of the values at or below it). The
        result is Float32 or Float16 for an input of that type, Float64 for
        other numbers."""
        return self._quantile(QUANTILE, quantile, interpolation)

    def _quantile(
        self, op: Int, quantile: Float64, interpolation: String
    ) -> Self:
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                op,
                len(nodes) - 1,
                text=interpolation,
                floating=quantile,
            )
        )
        return Self(nodes^, self._name)

    def len(self) -> Self:
        """Number of rows including nulls, as Int64."""
        return self._unary(LEN)

    def sum(self, min_count: Int = 0) -> Self:
        """Skip nulls; zero when empty unless fewer than min_count are valid.
        Integers of up to 32 bits, signed or unsigned, sum to Int64; Int64
        and UInt64 keep their type and raise on overflow. A Bool sum counts
        true values as UInt32."""
        var nodes = self._nodes.copy()
        nodes.append(_node(SUM, len(nodes) - 1, min_count=min_count))
        return Self(nodes^, self._name)

    def product(self) -> Self:
        """Product of the non-null values; 1 when there are none.

        Int64 for Bool and integers up to 32 bits, UInt64, Int64 and Float
        types keep theirs, decimals give Float64. Integer products raise on
        overflow."""
        return self._unary(PRODUCT)

    def arg_min(self) -> Self:
        """Index of the first minimum, as UInt32; nulls are skipped and NaN
        counts only when every value is NaN. Null for no values. Inside
        group_by().agg() or over(), the index is within the group."""
        return self._unary(ARG_MIN)

    def arg_max(self) -> Self:
        """Index of the first maximum; see arg_min."""
        return self._unary(ARG_MAX)

    def mode(self) -> Self:
        """Every most frequent value, ascending with null last (a null
        counts as a value). select() returns one row per mode; group_by()
        .agg() returns a list per group. Not available in over()."""
        return self._unary(MODE)

    def mode(self, *, keep: String) raises -> Self:
        """`mode` with keep="all" (every mode, as `mode()`) or keep="any"
        (one of them, here the first: a scalar per selection or group)."""
        if keep == "all":
            return self._unary(MODE)
        if keep == "any":
            return self._unary(MODE).list().first()
        raise Error("mode: keep must be 'all' or 'any', got " + keep)

    def value_counts(
        self,
        sort: Bool = False,
        parallel: Bool = False,
        name: String = "",
        normalize: Bool = False,
    ) -> Self:
        """Each distinct value (null included) with its count, as a struct of
        the value (named after this expression) and `name` ("count", or
        "proportion" when normalize gives Float64 shares; counts are UInt32).
        Ascending by value with null last, or by count descending (ties by
        value) when sort. select() returns one row per value; group_by()
        .agg() returns a list per group. Not available in over().
        `parallel` changes nothing: the engine decides how to split the
        counting across threads from the data, not from this flag."""
        var count_name = name
        if count_name.byte_length() == 0:
            count_name = "proportion" if normalize else "count"
        var nodes = self._nodes.copy()
        nodes.append(
            _node(
                VALUE_COUNTS,
                len(nodes) - 1,
                text=join_names([self._name, count_name]),
                integer=Int64(sort) + 2 * Int64(normalize),
            )
        )
        return Self(nodes^, self._name)

    def skew(self, bias: Bool = True) -> Self:
        """Sample skewness, Float64; bias=False applies the adjusted
        Fisher-Pearson correction (null below three values)."""
        return self._unary(SKEW, Int64(bias))

    def kurtosis(self, fisher: Bool = True, bias: Bool = True) -> Self:
        """Sample kurtosis, Float64: excess (normal is 0) when fisher,
        Pearson's otherwise; bias=False corrects for sample size (null
        below four values)."""
        return self._unary(KURTOSIS, Int64(bias) + 2 * Int64(fisher))

    def count(self) -> Self:
        """Number of non-null values, as Int64."""
        return self._unary(COUNT)


def _append_shifted(mut nodes: List[Node], other: List[Node], offset: Int):
    for node in other:
        var copied = node.copy()
        var children = node_children(copied)
        for k in range(len(children)):
            children[k] += offset
        _set_node_children(copied, children)
        nodes.append(copied^)


comptime _GROUPING_MARK = "\x01grouping:"


def grouping_id(names: List[String]) -> Expr:
    """Use inside the `agg` of `group_by_rollup`,
    `group_by_cube` or `group_by_grouping_sets`: an Int64 bit mask with one
    bit per name, the first name the highest bit, set to 1 when that key is
    aggregated away in the row (a subtotal) and 0 when the row groups by it.
    It tells a subtotal null from a null key value. Elsewhere it is an
    error: the expansion of the grouping sets replaces it with a literal
    for each set."""
    var label = String("grouping_id(")
    for i in range(len(names)):
        if i > 0:
            label += ", "
        label += names[i]
    label += ")"
    return Expr([_node(COL, text=_GROUPING_MARK + join_names(names))], label)


def grouping(name: String) -> Expr:
    """Return 1 in rows where key `a` is aggregated away
    (a subtotal row), else 0; Int64. See `grouping_id`."""
    var result = grouping_id([name])
    result._name = "grouping(" + name + ")"
    return result^


def is_grouping(expr: Expr) -> Bool:
    """Whether `expr` is a bare `grouping` or `grouping_id`."""
    return (
        len(expr._nodes) == 1
        and expr._nodes[0].op == COL
        and expr._nodes[0].text.startswith(_GROUPING_MARK)
    )


def has_grouping(expr: Expr) -> Bool:
    """Whether `expr` holds a `grouping` or `grouping_id` marker."""
    for node in expr._nodes:
        if node.op == COL and node.text.startswith(_GROUPING_MARK):
            return True
    return False


def grouping_value(expr: Expr, grouped: List[String]) -> Int64:
    """A bare grouping marker's bit mask for a row set that groups by
    exactly `grouped`."""
    var names = split_names(
        String(expr._nodes[0].text.removeprefix(_GROUPING_MARK))
    )
    var bits = Int64(0)
    for name in names:
        bits = bits * 2 + Int64(0 if name in grouped else 1)
    return bits


def variadic_strings(names: VariadicList[String, ...]) -> List[String]:
    """The arguments of a `*names: String` overload as a List."""
    var listed = List[String](capacity=len(names))
    for name in names:
        listed.append(name)
    return listed^


def variadic_cols(names: VariadicList[String, ...]) -> List[Expr]:
    """`col` of each argument of a `*names: String` overload."""
    var listed = List[Expr](capacity=len(names))
    for name in names:
        listed.append(col(name))
    return listed^


def variadic_exprs(exprs: VariadicList[Expr, ...]) -> List[Expr]:
    """The arguments of a `*exprs: Expr` overload as a List."""
    var listed = List[Expr](capacity=len(exprs))
    for expr in exprs:
        listed.append(expr.copy())
    return listed^


def all_predicates(predicates: List[Expr]) raises -> Expr:
    """The Kleene AND of the predicates, left to right, for the variadic
    `filter` and `when` forms. Raises on an empty list."""
    if len(predicates) == 0:
        raise Error("at least one predicate is required")
    var result = predicates[0].copy()
    for i in range(1, len(predicates)):
        result = result._binary(predicates[i], AND)
    return result^


def col(name: String) -> Expr:
    """One column, or a regex selector when name starts with ^ and ends with $."""
    if name.startswith("^") and name.endswith("$"):
        return _selector(SELECT_REGEX, name)
    return Expr([_node(COL, text=name)], name)


def _selector(
    kind: Int,
    items: String = "",
    index: Int = 0,
    dtypes: List[Optional[DataType]] = List[Optional[DataType]](),
) -> Expr:
    """Selector expressions start unnamed; expansion names each output."""
    return Expr(
        [
            _node(
                SELECTOR,
                min_count=kind,
                text2=items,
                integer=Int64(index),
                dtypes=dtypes,
            )
        ],
        "",
    )


# Operator items of a SELECT_SET spec.
comptime _SET_OR = "|"
comptime _SET_AND = "&"
comptime _SET_SUB = "-"
comptime _SET_XOR = "^"
comptime _SET_NOT = "~"


def selector_set(spec: String) -> Expr:
    """A selector from the `selectors` module, given its spec."""
    return _selector(SELECT_SET, spec)


def _set_spec(expression: Expr) -> Optional[String]:
    """The spec of a selector from the `selectors` module that nothing has
    been applied to yet, or None.

    `|`, `&`, `-`, `^` and `~` are set operations only between such
    selectors. Once a selector is part of a larger expression, renamed or
    aliased, it stands for its columns' values and those operators are
    Boolean or arithmetic again. Each set operation makes one selector
    node, so the rule that an expression holds at most one selector still
    applies after any number of them."""
    if len(expression._nodes) != 1 or expression._name.byte_length() > 0:
        return None
    ref node = expression._nodes[0]
    if (
        node.op != SELECTOR
        or node.min_count != SELECT_SET
        or node.text.byte_length() > 0
    ):
        return None
    return node.text2


# Name operations, as items of a selector node's `text`; each is followed
# by its arguments.
comptime _NAME_PREFIX = "p"  # prefix
comptime _NAME_SUFFIX = "s"  # suffix
comptime _NAME_LOWER = "l"
comptime _NAME_UPPER = "u"
comptime _NAME_REPLACE = "r"  # pattern, value, "1" when literal
comptime _NAME_MAP = "m"  # function address

comptime NameFunction = def(String) raises thin -> String
"""The function `Expr.name().map` calls on each output name."""


def _name_function_address(function: NameFunction) -> Int64:
    var held = function
    return Pointer(to=held).unsafe_bitcast[Int64]()[]


def _call_name_function(address: Int64, name: String) raises -> String:
    var held = address
    var function = Pointer(to=held).unsafe_bitcast[NameFunction]()[]
    return function(name)


def _replace_name(
    name: String, pattern: String, value: String, literal: Bool
) raises -> String:
    """`name` with every match of `pattern` replaced by `value`; unless
    `literal`, the pattern is a regex and `$1`/`${name}` in value expand."""
    var regex = cached_pattern(escape(pattern) if literal else pattern)
    var template = Template(regex, value, not literal)
    var matcher = Matcher(regex)
    var out = List[UInt8]()
    var bytes = Span[UInt8, ImmAnyOrigin](
        unsafe_ptr=name.unsafe_ptr().unsafe_origin_cast[ImmAnyOrigin](),
        length=name.byte_length(),
    )
    _ = matcher.replace(bytes, template, -1, out)
    return String(unsafe_from_utf8=out)


def apply_name_ops(ops: String, name: String) raises -> String:
    """`name` after the name operations in `ops`, in order."""
    if ops.byte_length() == 0:
        return name
    var items = split_names(ops)
    var result = name
    var at = 0
    while at < len(items):
        var op = items[at]
        if op == _NAME_PREFIX:
            result = items[at + 1] + result.copy()
            at += 2
        elif op == _NAME_SUFFIX:
            result = result + items[at + 1]
            at += 2
        elif op == _NAME_LOWER:
            result = result.lower()
            at += 1
        elif op == _NAME_UPPER:
            result = result.upper()
            at += 1
        elif op == _NAME_REPLACE:
            result = _replace_name(
                result, items[at + 1], items[at + 2], items[at + 3] == "1"
            )
            at += 4
        elif op == _NAME_MAP:
            result = _call_name_function(Int64(atol(items[at + 1])), result)
            at += 2
        else:
            raise Error("Unknown name operation: " + op)
    return result^


def _joined(items: List[String]) -> String:
    return join_names(items)


def col(names: List[String]) -> Expr:
    """Select several columns; operations apply to each one."""
    return _selector(SELECT_COLS, _joined(names))


def col(*names: String) -> Expr:
    """`col` with the names as separate arguments; one name is `col(name)`."""
    return col(variadic_strings(names))


def columns(pattern: String) -> Expr:
    """Columns matching a regular expression, in schema order.

    The pattern searches anywhere in each name; use ^ and $ to anchor it.
    This is a Mojo selector, not SQL.
    """
    return _selector(SELECT_REGEX, pattern)


def all() -> Expr:
    """Every column, in schema order."""
    return _selector(SELECT_ALL)


def exclude(names: List[String]) -> Expr:
    """Every column except the listed ones, in schema order."""
    return _selector(SELECT_EXCLUDE, _joined(names))


def exclude(*names: String) -> Expr:
    """`exclude` with the names as separate arguments."""
    return exclude(variadic_strings(names))


def by_dtype(dtypes: List[String]) -> Expr:
    """Columns whose dtype is listed, in schema order."""
    var parsed = List[Optional[DataType]](capacity=len(dtypes))
    for name in dtypes:
        parsed.append(_parse_dtype(name))
    return _selector(SELECT_DTYPE, _joined(dtypes), dtypes=parsed)


def by_dtype(dtypes: List[DataType]) -> Expr:
    """Columns whose dtype is listed, in schema order."""
    var names = List[String](capacity=len(dtypes))
    var parsed = List[Optional[DataType]](capacity=len(dtypes))
    for dtype in dtypes:
        names.append(dtype.name())
        parsed.append(dtype)
    return _selector(SELECT_DTYPE, _joined(names), dtypes=parsed)


def nth(index: Int) -> Expr:
    """The column at a position; negative positions count from the end."""
    return _selector(SELECT_NTH, "", index)


def nth(*indices: Int) -> Expr:
    """The columns at several positions, in the order given; negative
    positions count from the end and a position out of range raises when
    the expression is bound (`selectors.by_index`)."""
    if len(indices) == 1:
        return nth(indices[0])
    var items: List[String] = ["index", "1", String(len(indices))]
    for index in indices:
        items.append(String(index))
    return selector_set(join_names(items))


def first() -> Expr:
    """The first column in the schema."""
    return nth(0)


def last() -> Expr:
    """The last column in the schema."""
    return nth(-1)


def lit(value: Int64) -> Expr:
    """A typed scalar literal; it keeps its type, and mixed numeric operands
    promote as described in docs/dev/expressions.md."""
    return Expr([_node(LIT_INT, integer=value)], "literal")


def lit(value: Float64) -> Expr:
    return Expr([_node(LIT_FLOAT, floating=value)], "literal")


def _numeric_lit[D: DType](value: Scalar[D]) -> Expr:
    """A literal of a non-default numeric type. The node's text names the
    type; integers are held in `integer` (UInt64 by bit pattern) and floats
    in `floating` (exactly). Int and UInt (`Scalar[DType.int]`, which a
    bare integer such as `lit(15)` becomes) are 64-bit, so they take
    Int64 and UInt64."""
    comptime if D == DType.int:
        return _numeric_lit(value.cast[DType.int64]())
    elif D == DType.uint:
        return _numeric_lit(value.cast[DType.uint64]())
    elif D == DType.int64:
        return lit(rebind[Int64](value))
    elif D.is_floating_point():
        return Expr(
            [
                _node(
                    LIT_FLOAT,
                    floating=value.cast[DType.float64](),
                    text=String(D),
                    dtypes=[Optional(DataType.of(D))],
                )
            ],
            "literal",
        )
    elif is_wide(D):
        # 128-bit values keep their low word in `integer` and their signed
        # high word in `text2`, as wide decimal literals do.
        var wide = value.cast[DType.int128]()
        return Expr(
            [
                _node(
                    LIT_INT,
                    integer=wide.cast[DType.int64](),
                    text=String(D),
                    text2=String((wide >> 64).cast[DType.int64]()),
                    dtypes=[Optional(DataType.of(D))],
                )
            ],
            "literal",
        )
    else:
        return Expr(
            [
                _node(
                    LIT_INT,
                    integer=value.cast[DType.int64](),
                    text=String(D),
                    dtypes=[Optional(DataType.of(D))],
                )
            ],
            "literal",
        )


def lit[D: DType](value: Scalar[D]) -> Expr:
    """A literal of any numeric type, for code generic over DType."""
    return _numeric_lit(value)


def lit(value: Int8) -> Expr:
    return _numeric_lit(value)


def lit(value: Int16) -> Expr:
    return _numeric_lit(value)


def lit(value: Int32) -> Expr:
    return _numeric_lit(value)


def lit(value: UInt8) -> Expr:
    return _numeric_lit(value)


def lit(value: UInt16) -> Expr:
    return _numeric_lit(value)


def lit(value: UInt32) -> Expr:
    return _numeric_lit(value)


def lit(value: UInt64) -> Expr:
    return _numeric_lit(value)


def lit(value: Int128) -> Expr:
    return _numeric_lit(value)


def lit(value: UInt128) -> Expr:
    return _numeric_lit(value)


def lit(value: Float32) -> Expr:
    return _numeric_lit(value)


def lit(value: Float16) -> Expr:
    return _numeric_lit(value)


def lit(value: Bool) -> Expr:
    return Expr([_node(LIT_BOOL, integer=Int64(value))], "literal")


def lit(value: String) -> Expr:
    return Expr([_node(LIT_STRING, text=value)], "literal")


def lit(value: Int64, dtype: DataType) raises -> Expr:
    """A date/datetime/time/duration literal from its stored integer ticks."""
    if not dtype.is_temporal():
        raise Error("typed temporal lit requires a temporal dtype")
    if dtype.is_time() and (value < 0 or value >= 86400000000000):
        raise Error("time of day out of range")
    return Expr(
        [
            _node(
                LIT_INT,
                integer=value,
                text=dtype.name(),
                dtypes=[Optional(dtype)],
            )
        ],
        "literal",
    )


def lit(value: AnyValue) raises -> Expr:
    """A typed temporal scalar, including typed temporal nulls."""
    if not value.dtype().is_temporal():
        raise Error("lit(AnyValue) requires a temporal scalar")
    if value.is_null():
        return null(value.dtype().name())
    return lit(value.to_physical(), value.dtype())


def _no_default() -> Expr:
    """No expression: replace_strict without a default."""
    return Expr(List[Node](), "")


def _string_literals(values: List[String]) -> List[Expr]:
    var literals = List[Expr](capacity=len(values))
    for value in values:
        literals.append(lit(value))
    return literals^


def null(dtype: DataType) -> Expr:
    """A typed null literal of a DataType; null(name) takes a dtype name."""
    return Expr(
        [_node(LIT_NULL, text=String(dtype), dtypes=[dtype])], "literal"
    )


def null(dtype: String) -> Expr:
    """A typed null literal of any dtype name (see DataType.parse)."""
    return Expr(
        [_node(LIT_NULL, text=dtype, dtypes=[_parse_dtype(dtype)])], "literal"
    )


def corr(a: Expr, b: Expr, method: String = "pearson") -> Expr:
    """Correlation of the pairs (a, b), Float64, named after a. Rows where
    either side is null are dropped; method is "pearson" or "spearman"
    (Pearson on average ranks). NaN below two pairs."""
    var result = a._binary(b, CORR)
    result._nodes[len(result._nodes) - 1].text = method
    return result^


def cov(a: Expr, b: Expr, ddof: Int = 1) -> Expr:
    """Covariance of the pairs (a, b), Float64, named after a. Rows where
    either side is null are dropped; null with no pairs."""
    var result = a._binary(b, COV)
    result._nodes[len(result._nodes) - 1].integer = Int64(ddof)
    return result^


def _float32_exact(t: DataType) -> Bool:
    """Whether every value of type `t` is a Float32 value."""
    return (
        t == DataType.FLOAT32
        or t == DataType.FLOAT16
        or t == DataType.INT8
        or t == DataType.INT16
        or t == DataType.UINT8
        or t == DataType.UINT16
    )


def rolling_pair_float32(a: DataType, b: DataType) -> Bool:
    """Whether a rolling correlation of `a` and `b` is Float32: one side
    is Float32 and the other a type Float32 holds exactly. Otherwise it is
    Float64."""
    return (a == DataType.FLOAT32 or b == DataType.FLOAT32) and (
        _float32_exact(a) and _float32_exact(b)
    )


def _pair(a: Expr, b: Expr) -> Expr:
    """A struct of fields x and y from `a` and `b`, named after `a`: the
    two inputs of a rolling correlation as one window input."""
    var nodes = List[Node]()
    _append_shifted(nodes, a._nodes, 0)
    var first = len(nodes) - 1
    _append_shifted(nodes, b._nodes, len(nodes))
    var second = len(nodes) - 1
    nodes.append(
        _node(
            STRUCT_PACK,
            first,
            text=encode_name("x") + SEP + encode_name("y"),
            text2=String(first) + SEP + String(second),
        )
    )
    return Expr(nodes^, a._name)


def rolling_corr(
    a: Expr, b: Expr, *, window_size: Int, min_samples: Int = -1
) -> Expr:
    """Pearson correlation of the (a, b) pairs in the current row's
    window and the window_size - 1 rows before it, named after a.

    Pairs with a null side are skipped; fewer than min_samples pairs
    (default window_size), or fewer than two, give null. A window holding
    NaN or infinity is NaN, and so is one where a side is constant.
    Float64, or the inputs' float type when both are Float32 or Float16.
    """
    return _pair(a, b)._rolling(
        ROLLING_CORR, window_size, min_samples, False, List[Float64]()
    )


def rolling_corr(
    a: String, b: String, *, window_size: Int, min_samples: Int = -1
) -> Expr:
    """Rolling correlation of two columns (see rolling_corr)."""
    return rolling_corr(
        col(a), col(b), window_size=window_size, min_samples=min_samples
    )


def rolling_cov(
    a: Expr,
    b: Expr,
    *,
    window_size: Int,
    min_samples: Int = -1,
    ddof: Int = 1,
) -> Expr:
    """Covariance of the (a, b) pairs in each row's window (see
    rolling_corr): the sum of the pairs' products of deviations over
    pairs - ddof. Fewer than min_samples pairs, or none, give null."""
    return _pair(a, b)._rolling(
        ROLLING_COV, window_size, min_samples, False, List[Float64](), ddof
    )


def rolling_cov(
    a: String,
    b: String,
    *,
    window_size: Int,
    min_samples: Int = -1,
    ddof: Int = 1,
) -> Expr:
    """Rolling covariance of two columns (see rolling_cov)."""
    return rolling_cov(
        col(a),
        col(b),
        window_size=window_size,
        min_samples=min_samples,
        ddof=ddof,
    )


def _horizontal(
    exprs: List[Expr], kind: Int, ignore_nulls: Bool = True
) raises -> Expr:
    if len(exprs) == 0:
        raise Error(horizontal_name(kind) + " requires at least one expression")
    var nodes = exprs[0]._nodes.copy()
    for i in range(1, len(exprs)):
        var offset = len(nodes)
        _append_shifted(nodes, exprs[i]._nodes, offset)
        nodes.append(
            _node(
                HORIZONTAL_ARGS,
                offset - 1,
                len(nodes) - 1,
                integer=Int64(kind),
            )
        )
    nodes.append(
        _node(
            HORIZONTAL,
            len(nodes) - 1,
            integer=Int64(kind),
            min_count=Int(ignore_nulls),
        )
    )
    return Expr(nodes^, exprs[0]._name)


def sum_horizontal(exprs: List[Expr], ignore_nulls: Bool = True) raises -> Expr:
    """Sum of the inputs in each row, named after the first input.

    Inputs are cast to their common type first; an integer meeting a
    decimal becomes a decimal. Bool alone
    sums as UInt32. With ignore_nulls a null counts as zero, so a row of
    nulls sums to 0; without it any null makes the row null. Selectors
    among `exprs` expand into more inputs.
    """
    return _horizontal(exprs, H_SUM, ignore_nulls)


def sum_horizontal(*exprs: Expr, ignore_nulls: Bool = True) raises -> Expr:
    """`sum_horizontal` with the inputs as separate arguments."""
    return sum_horizontal(variadic_exprs(exprs), ignore_nulls)


def sum_horizontal(*names: String, ignore_nulls: Bool = True) raises -> Expr:
    """`sum_horizontal` of the named columns."""
    return sum_horizontal(variadic_cols(names), ignore_nulls)


def min_horizontal(exprs: List[Expr]) raises -> Expr:
    """Least input in each row, at the inputs' common type. Nulls and NaN
    are skipped; a row with no other value is null (NaN when only NaN).
    """
    return _horizontal(exprs, H_MIN)


def min_horizontal(*exprs: Expr) raises -> Expr:
    """`min_horizontal` with the inputs as separate arguments."""
    return min_horizontal(variadic_exprs(exprs))


def min_horizontal(*names: String) raises -> Expr:
    """`min_horizontal` of the named columns."""
    return min_horizontal(variadic_cols(names))


def max_horizontal(exprs: List[Expr]) raises -> Expr:
    """Greatest input in each row, at the inputs' common type. Nulls and
    NaN are skipped; a row with no other value is null (NaN when only NaN).
    """
    return _horizontal(exprs, H_MAX)


def max_horizontal(*exprs: Expr) raises -> Expr:
    """`max_horizontal` with the inputs as separate arguments."""
    return max_horizontal(variadic_exprs(exprs))


def max_horizontal(*names: String) raises -> Expr:
    """`max_horizontal` of the named columns."""
    return max_horizontal(variadic_cols(names))


def mean_horizontal(
    exprs: List[Expr], ignore_nulls: Bool = True
) raises -> Expr:
    """Mean of the inputs in each row: Float32 when their common type is
    Float32, otherwise Float64. With ignore_nulls the mean is over the
    row's non-null values, null when there are none; without it any null
    makes the row null."""
    return _horizontal(exprs, H_MEAN, ignore_nulls)


def mean_horizontal(*exprs: Expr, ignore_nulls: Bool = True) raises -> Expr:
    """`mean_horizontal` with the inputs as separate arguments."""
    return mean_horizontal(variadic_exprs(exprs), ignore_nulls)


def mean_horizontal(*names: String, ignore_nulls: Bool = True) raises -> Expr:
    """`mean_horizontal` of the named columns."""
    return mean_horizontal(variadic_cols(names), ignore_nulls)


def _nulls_read_as(exprs: List[Expr], value: Bool) -> List[Expr]:
    """Each input read as Bool with nulls replaced by `value`: what
    `any_horizontal`/`all_horizontal` combine with ignore_nulls=True."""
    var filled = List[Expr](capacity=len(exprs))
    for e in exprs:
        filled.append(e.cast(DataType.BOOL).fill_null(lit(value)))
    return filled^


def any_horizontal(
    exprs: List[Expr], *, ignore_nulls: Bool = False
) raises -> Expr:
    """Kleene OR across the inputs in each row: true if any is true, else
    null if any is null, else false. Numeric inputs read nonzero as true.
    ignore_nulls=True reads nulls as false, so the result is never null.
    A selector matching no columns gives a literal false."""
    if ignore_nulls:
        return _horizontal(_nulls_read_as(exprs, False), H_ANY)
    return _horizontal(exprs, H_ANY)


def any_horizontal(*exprs: Expr, ignore_nulls: Bool = False) raises -> Expr:
    """`any_horizontal` with the inputs as separate arguments."""
    return any_horizontal(variadic_exprs(exprs), ignore_nulls=ignore_nulls)


def any_horizontal(*names: String, ignore_nulls: Bool = False) raises -> Expr:
    """`any_horizontal` of the named columns."""
    return any_horizontal(variadic_cols(names), ignore_nulls=ignore_nulls)


def all_horizontal(
    exprs: List[Expr], *, ignore_nulls: Bool = False
) raises -> Expr:
    """Kleene AND across the inputs in each row: false if any is false,
    else null if any is null, else true. Numeric inputs read nonzero as
    true. ignore_nulls=True reads nulls as true, so the result is never
    null. A selector matching no columns gives a literal true."""
    if ignore_nulls:
        return _horizontal(_nulls_read_as(exprs, True), H_ALL)
    return _horizontal(exprs, H_ALL)


def all_horizontal(*exprs: Expr, ignore_nulls: Bool = False) raises -> Expr:
    """`all_horizontal` with the inputs as separate arguments."""
    return all_horizontal(variadic_exprs(exprs), ignore_nulls=ignore_nulls)


def all_horizontal(*names: String, ignore_nulls: Bool = False) raises -> Expr:
    """`all_horizontal` of the named columns."""
    return all_horizontal(variadic_cols(names), ignore_nulls=ignore_nulls)


def coalesce(exprs: List[Expr]) raises -> Expr:
    """First non-null value per row, left to right. Numeric inputs of
    different types promote to the type that holds all of them; other types
    must match."""
    if len(exprs) == 0:
        raise Error("coalesce requires at least one expression")
    var result = exprs[0].copy()
    for i in range(1, len(exprs)):
        result = result.fill_null(exprs[i])
    return result^


def coalesce(*exprs: Expr) raises -> Expr:
    """`coalesce` with the inputs as separate arguments."""
    return coalesce(variadic_exprs(exprs))


def coalesce(*names: String) raises -> Expr:
    """`coalesce` of the named columns."""
    return coalesce(variadic_cols(names))


def _conditional(
    condition: Expr, value: Expr, otherwise: Optional[Expr]
) -> Expr:
    var nodes = condition._nodes.copy()
    var predicate = len(nodes) - 1
    _append_shifted(nodes, value._nodes, len(nodes))
    var then = len(nodes) - 1
    var other = -1
    if otherwise:
        _append_shifted(nodes, otherwise.value()._nodes, len(nodes))
        other = len(nodes) - 1
    nodes.append(_node(WHEN, predicate, then, extra=other))
    return Expr(nodes^, value._name)


@fieldwise_init
struct When(Copyable):
    """A pending condition; call `then` to supply its value."""

    var _conditions: List[Expr]
    var _values: List[Expr]

    def then(self, value: String) -> Then:
        return self.then(lit(value))

    def then(self, value: Expr) -> Then:
        var values = self._values.copy()
        values.append(value.copy())
        return Then(self._conditions.copy(), values^)


@fieldwise_init
struct Then(Copyable):
    """A when/then chain; add branches with `when` or finish with `otherwise`.

    It converts implicitly to an Expr whose unmatched rows are null.
    """

    var _conditions: List[Expr]
    var _values: List[Expr]

    def when(self, condition: Expr) -> When:
        var conditions = self._conditions.copy()
        conditions.append(condition.copy())
        return When(conditions^, self._values.copy())

    def when(self, *predicates: Expr) raises -> When:
        """`when` with several predicates, all of which must hold."""
        return self.when(all_predicates(variadic_exprs(predicates)))

    def otherwise(self, value: String) -> Expr:
        return self.otherwise(lit(value))

    def otherwise(self, value: Expr) -> Expr:
        return self._build(Optional[Expr](value.copy()))

    def end(self) -> Expr:
        return self._build(Optional[Expr]())

    def alias(self, name: String) -> Expr:
        return self.end().alias(name)

    def _build(self, otherwise: Optional[Expr]) -> Expr:
        var last = len(self._conditions) - 1
        var result = _conditional(
            self._conditions[last], self._values[last], otherwise
        )
        for i in range(last - 1, -1, -1):
            result = _conditional(
                self._conditions[i],
                self._values[i],
                Optional[Expr](result^),
            )
        # The chain is named after its first value.
        result._name = self._values[0]._name
        return result^


def when(condition: Expr) -> When:
    """Start a conditional: when(p).then(a).when(q).then(b).otherwise(c).

    Predicates must be Bool; a null predicate falls through to the next
    branch. Every branch value must share one dtype.
    """
    return When([condition.copy()], List[Expr]())


def when(*predicates: Expr) raises -> When:
    """`when` with several predicates, all of which must hold (combined
    with `&`)."""
    return when(all_predicates(variadic_exprs(predicates)))


@fieldwise_init
struct BinNamespace(Copyable):
    """Binary expressions over raw bytes. Patterns are bytes, or a String
    standing for its UTF-8 bytes. Nulls propagate."""

    var _expr: Expr

    def _op(
        self,
        op: Int,
        text: String = "",
        integer: Int64 = 0,
        min_count: Int = 0,
    ) -> Expr:
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(
                op,
                len(nodes) - 1,
                text=text,
                integer=integer,
                min_count=min_count,
            )
        )
        return Expr(nodes^, self._expr._name)

    def contains(self, literal: List[UInt8]) -> Expr:
        """Whether the bytes contain `literal`."""
        return self._op(BIN_CONTAINS, pattern_text(Span(literal)))

    def contains(self, literal: String) -> Expr:
        return self._op(BIN_CONTAINS, pattern_text(literal.as_bytes()))

    def starts_with(self, prefix: List[UInt8]) -> Expr:
        return self._op(BIN_STARTS_WITH, pattern_text(Span(prefix)))

    def starts_with(self, prefix: String) -> Expr:
        return self._op(BIN_STARTS_WITH, pattern_text(prefix.as_bytes()))

    def ends_with(self, suffix: List[UInt8]) -> Expr:
        return self._op(BIN_ENDS_WITH, pattern_text(Span(suffix)))

    def ends_with(self, suffix: String) -> Expr:
        return self._op(BIN_ENDS_WITH, pattern_text(suffix.as_bytes()))

    def size(self, unit: String = "b") -> Expr:
        """Bytes per value as UInt32; with unit "kb", "mb", "gb" or "tb"
        (powers of 1024) as Float64."""
        return self._op(BIN_SIZE, unit)

    def slice(self, offset: Int, length: Int = -1) -> Expr:
        """Bytes [offset, offset + length); a negative offset counts from
        the end, length=-1 takes the rest, and parts out of range clip."""
        return self._op(BIN_SLICE, "", Int64(offset), length)

    def head(self, n: Int = 5) -> Expr:
        return self.slice(0, n)

    def tail(self, n: Int = 5) -> Expr:
        return self.slice(-n) if n > 0 else self.slice(0, 0)

    def get(self, index: Int, *, null_on_oob: Bool = False) -> Expr:
        """Byte `index` as UInt8 (negative counts from the end). An index
        outside a value raises, or is null with `null_on_oob`."""
        return self._op(BIN_GET, "", Int64(index), 1 if null_on_oob else 0)

    def encode(self, encoding: String) -> Expr:
        """The bytes as "hex" (lowercase) or "base64" text."""
        return self._op(BIN_ENCODE, encoding)

    def decode(self, encoding: String, strict: Bool = True) -> Expr:
        """Bytes holding "hex" or "base64" text, decoded. Invalid text
        raises when strict, or is null otherwise."""
        return self._op(BIN_DECODE, encoding, Int64(strict))


@fieldwise_init
struct NameNamespace(Copyable):
    """Output name operations.

    On an expression with a selector that names its outputs after the
    columns it matches, the operation is applied to each matched column's
    name when the selector expands. Otherwise it is applied to the
    expression's current output name, an alias included:
    `col("a").alias("b").name().suffix("_x")` is named "b_x". The
    operations compose in the order they are written.
    """

    var _expr: Expr

    def _selector_at(self) -> Int:
        """The selector naming this expression's outputs, or -1 when the
        expression has a name of its own."""
        if self._expr._name.byte_length() > 0:
            return -1
        for i in range(len(self._expr._nodes)):
            if is_expanding(self._expr._nodes[i].op):
                return i
        return -1

    def _with(self, var items: List[String]) raises -> Expr:
        var result = self._expr.copy()
        var at = self._selector_at()
        var ops = join_names(items)
        if at < 0:
            return result._renamed(apply_name_ops(ops, result._name))
        ref node = result._nodes[at]
        node.text = ops if node.text.byte_length() == 0 else (
            node.text + SEP + ops
        )
        return result^

    def _total(self, var items: List[String]) -> Expr:
        """`_with` for operations that cannot fail."""
        try:
            return self._with(items^)
        except:
            return self._expr.copy()

    def keep(self) -> Expr:
        """Name the output after the column the expression starts from,
        undoing aliases and earlier name operations. A selector's outputs
        take their columns' names again. An expression that starts from no
        column keeps its name."""
        var result = self._expr.copy()
        if len(result._nodes) == 0:
            return result^
        var op = result._nodes[0].op
        if op == COL:
            result = result._renamed(result._nodes[0].text)
        elif op == SELECTOR:
            result._nodes[0].text = ""
            result._name = ""
        return result^

    def map(self, function: NameFunction) raises -> Expr:
        """Name each output `function(name)`."""
        return self._with([_NAME_MAP, String(_name_function_address(function))])

    def prefix(self, prefix: String) -> Expr:
        return self._total([_NAME_PREFIX, prefix])

    def suffix(self, suffix: String) -> Expr:
        return self._total([_NAME_SUFFIX, suffix])

    def to_lowercase(self) -> Expr:
        """Lowercase each output name."""
        return self._total([_NAME_LOWER])

    def to_uppercase(self) -> Expr:
        """Uppercase each output name."""
        return self._total([_NAME_UPPER])

    def replace(
        self, pattern: String, value: String, *, literal: Bool = False
    ) raises -> Expr:
        """Replace every match of the regex `pattern` in each output name
        with `value`, where `$1` or `${name}` insert a capture group; with
        `literal`, both are plain text."""
        # Check the pattern now, so a selector's error is not deferred.
        _ = cached_pattern(escape(pattern) if literal else pattern)
        return self._with(
            [_NAME_REPLACE, pattern, value, "1" if literal else "0"]
        )


@fieldwise_init
struct CatNamespace(Copyable):
    """Categorical and enum expressions. The text operations read each
    row's label (computed once per distinct label) and give what the same
    `str()` operation gives on the labels."""

    var _expr: Expr

    def physical(self) -> Expr:
        """The codes that index the categories. An enum's codes are the
        positions of its categories as declared, as UInt8 for fewer than 256
        categories, UInt16 for fewer than 65,536, else UInt32. A
        categorical's codes are UInt32."""
        var nodes = self._expr._nodes.copy()
        nodes.append(_node(CAT_PHYSICAL, len(nodes) - 1))
        return Expr(nodes^, self._expr._name)

    def get_categories(self) -> Expr:
        """The distinct non-null labels present, as String, in order of first
        appearance (not every declared enum category)."""
        return (
            self._expr.unique(maintain_order=True)
            .drop_nulls()
            .cast(DataType.STRING)
        )

    def _labels(self) -> Expr:
        """The labels as String, for categoricals computed by an expression
        as well as columns."""
        return self._expr.cast(DataType.STRING)

    def len_bytes(self) -> Expr:
        """UTF-8 bytes of each label, as Int64."""
        return self._labels().str().len_bytes()

    def len_chars(self) -> Expr:
        """Unicode code points of each label, as Int64."""
        return self._labels().str().len_chars()

    def starts_with(self, prefix: String) -> Expr:
        return self._labels().str().starts_with(prefix)

    def ends_with(self, suffix: String) -> Expr:
        return self._labels().str().ends_with(suffix)

    def slice(self, offset: Int, length: Int = -1) -> Expr:
        """Code points [offset, offset + length) of each label, as String;
        a negative offset counts from the end."""
        return self._labels().str().slice(offset, length)


@fieldwise_init
struct StructNamespace(Copyable):
    """Struct expressions."""

    var _expr: Expr

    def field(self, name: String) -> Expr:
        """One field of a struct column, named after the field and null
        where the struct is null."""
        var nodes = self._expr._nodes.copy()
        nodes.append(_node(STRUCT_FIELD, len(nodes) - 1, text=name))
        return Expr(nodes^, name)

    def field(self, names: List[String]) -> Expr:
        """Several fields, one output each, named after the fields and in
        the struct's order whatever the order of `names` (as `unnest` for
        just these)."""
        return self._unnest(join_names(names))

    def unnest(self) -> Expr:
        """Every field as its own output, named after the field; null where
        the struct is null. Like a selector, it expands when the input's
        schema is known, so it can be followed by more operations
        (`unnest() * 2`) and by `name()` operations."""
        return self._unnest("")

    def _unnest(self, names: String) -> Expr:
        var nodes = self._expr._nodes.copy()
        nodes.append(_node(STRUCT_UNNEST, len(nodes) - 1, text2=names))
        return Expr(nodes^, "")

    def rename_fields(self, names: List[String]) -> Expr:
        """The struct with its fields renamed in order; `names` must name
        every field."""
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(STRUCT_RENAME, len(nodes) - 1, text=join_names(names))
        )
        return Expr(nodes^, self._expr._name)

    def with_fields(self, fields: List[Expr]) -> Expr:
        """The struct with fields added, or replaced where one of the same
        name exists. Inside `fields`, `field("a")` is this struct's field
        `a`; other expressions read the frame as usual. Each new field
        takes its expression's output name; two new fields may not share
        one. A null struct row stays null."""
        if len(fields) == 0:
            return self._expr.copy()
        var nodes = List[Node]()
        _append_shifted(nodes, self._expr._nodes, 0)
        var own = len(nodes) - 1
        var roots = String(own)
        var names = List[String]()
        for k in range(len(fields)):
            var offset = len(nodes)
            _append_shifted(nodes, fields[k]._nodes, offset)
            for i in range(offset, len(nodes)):
                if nodes[i].op == STRUCT_SELF_FIELD:
                    nodes[i] = _node(STRUCT_FIELD, own, text=nodes[i].text)
            roots += SEP + String(len(nodes) - 1)
            names.append(fields[k]._name)
        # The pack's own field names are positions, so new fields that
        # share a name reach the check in binding rather than the pack's.
        var positions = List[String]()
        for k in range(len(fields) + 1):
            positions.append(String(k))
        nodes.append(
            _node(STRUCT_PACK, own, text=join_names(positions), text2=roots)
        )
        nodes.append(
            _node(STRUCT_WITH_FIELDS, len(nodes) - 1, text=join_names(names))
        )
        return Expr(nodes^, self._expr._name)

    def json_encode(self) -> Expr:
        """Each struct row as JSON text, in the NDJSON writer's forms: a
        null struct is the text `null`, nested lists and structs keep their
        nulls, non-finite floats are null, and temporal and decimal values
        are strings."""
        var nodes = self._expr._nodes.copy()
        nodes.append(_node(STRUCT_JSON_ENCODE, len(nodes) - 1))
        return Expr(nodes^, self._expr._name)


@fieldwise_init
struct StrNamespace(Copyable):
    """String expressions. Character operations work on Unicode code points;
    there is no grapheme clustering or locale-specific case mapping. Nulls
    propagate.

    `contains`, `count_matches`, `extract`, `extract_all`, `replace`,
    `replace_all` and `split(literal=False)` take regular expressions in
    the supported syntax documented in docs/dev/expressions.md. A pattern that is plain text
    is searched as a substring."""

    var _expr: Expr

    def _op(
        self,
        op: Int,
        text: String = "",
        integer: Int64 = 0,
        min_count: Int = 0,
        text2: String = "",
    ) -> Expr:
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(
                op,
                len(nodes) - 1,
                text=text,
                integer=integer,
                min_count=min_count,
                text2=text2,
            )
        )
        return Expr(nodes^, self._expr._name)

    def len_chars(self) -> Expr:
        """Number of Unicode code points, as Int64."""
        return self._op(STR_LEN_CHARS)

    def len_bytes(self) -> Expr:
        """Number of UTF-8 bytes, as Int64."""
        return self._op(STR_LEN_BYTES)

    def to_uppercase(self) -> Expr:
        return self._op(STR_UPPER)

    def to_lowercase(self) -> Expr:
        return self._op(STR_LOWER)

    def strip_chars(self, characters: String = "") -> Expr:
        """Strip characters from both ends; empty means ASCII whitespace."""
        return self._op(STR_STRIP, characters, 0)

    def strip_chars_start(self, characters: String = "") -> Expr:
        return self._op(STR_STRIP, characters, 1)

    def strip_chars_end(self, characters: String = "") -> Expr:
        return self._op(STR_STRIP, characters, 2)

    def starts_with(self, prefix: String) -> Expr:
        return self._op(STR_STARTS_WITH, prefix)

    def ends_with(self, suffix: String) -> Expr:
        return self._op(STR_ENDS_WITH, suffix)

    def _rows(self, other: Expr, op: Int, integer: Int64) -> Expr:
        """A string operation whose argument is the same row of `other`."""
        var nodes = self._expr._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, other._nodes, offset)
        nodes.append(_node(op, offset - 1, len(nodes) - 1, integer=integer))
        return Expr(nodes^, self._expr._name)

    def starts_with(self, prefix: Expr) -> Expr:
        """Whether each string starts with the same row of `prefix`, a
        string expression (a column, or `lit` for one value). A null on
        either side gives null."""
        return self._rows(prefix, STR_MATCH_ROWS, 0)

    def ends_with(self, suffix: Expr) -> Expr:
        """Whether each string ends with the same row of `suffix`; see
        `starts_with(Expr)`."""
        return self._rows(suffix, STR_MATCH_ROWS, 1)

    def contains(
        self, pattern: String, literal: Bool = False, strict: Bool = True
    ) -> Expr:
        """Whether the regular expression matches anywhere in the string
        (with `literal`, whether the text occurs). An invalid pattern raises
        when `strict`, or gives null otherwise."""
        if literal:
            return self._op(STR_CONTAINS, pattern, 0)
        return self._op(STR_CONTAINS, pattern, Int64(1) if strict else Int64(2))

    def contains(
        self, pattern: Expr, literal: Bool = False, strict: Bool = True
    ) -> Expr:
        """Whether each string matches the same row of `pattern`, a string
        expression read as a regular expression (with `literal`, as text).
        A null on either side gives null. An invalid pattern raises when
        `strict`, or gives null for that row otherwise. Each distinct
        pattern is compiled once."""
        return self._rows(
            pattern,
            STR_MATCH_ROWS,
            Int64(2) if literal else (Int64(3) if strict else Int64(4)),
        )

    def extract(self, pattern: String, group_index: Int = 1) -> Expr:
        """Capture group `group_index` of the first match (0 is the whole
        match); null when nothing matches or the group took no part."""
        return self._op(STR_EXTRACT, pattern, Int64(group_index))

    def extract_groups(self, pattern: String) -> Expr:
        """First match as a struct of String captures, in capture order.

        Named groups keep their name; unnamed groups use their index as a
        string. A missing match gives null fields; a null input gives a
        null struct. A pattern without captures gives an empty struct.
        """
        return self._op(STR_EXTRACT_GROUPS, pattern)

    def escape_regex(self) -> Expr:
        """Escape regex metacharacters in every non-null string."""
        return self._op(STR_ESCAPE_REGEX)

    def extract_all(self, pattern: String) -> Expr:
        """Every non-overlapping match, as a list of strings."""
        return self._op(STR_EXTRACT_ALL, pattern)

    def like(self, pattern: String) -> Expr:
        """SQL LIKE: '%' matches any run of characters (including none) and
        '_' exactly one; every other character matches itself. There is no
        escape character. `like("%special%requests%")` is SQL's
        `LIKE '%special%requests%'`."""
        return self._op(STR_LIKE, pattern)

    def replace(
        self, pattern: String, value: String, literal: Bool = False, n: Int = 1
    ) -> Expr:
        """Replace the first `n` matches of the pattern. `value` may refer
        to capture groups as `$1`, `${1}`, `$name` or `${name}` (`$$` is a
        dollar sign), unless the pattern is literal. A pattern without
        ASCII punctuation is treated as literal. A regex `n` above 1 is
        not supported."""
        return self._op(
            STR_REPLACE, pattern, Int64(n), 1 if literal else 0, text2=value
        )

    def replace_all(
        self, pattern: String, value: String, literal: Bool = False
    ) -> Expr:
        """Replace every non-overlapping match, as `replace`."""
        return self._op(
            STR_REPLACE, pattern, -1, 1 if literal else 0, text2=value
        )

    def replace(
        self, pattern: String, value: Expr, literal: Bool = False, n: Int = 1
    ) -> Expr:
        """Replace the first `n` matches of the pattern with the same row
        of `value`, a string expression; a null on either side gives null.
        The pattern and `$` references in each value follow
        `replace(String, String)`."""
        return self._replace_rows(pattern, value, literal, n)

    def replace_all(
        self, pattern: String, value: Expr, literal: Bool = False
    ) -> Expr:
        """Replace every non-overlapping match with the same row of
        `value`, as `replace(String, Expr)`."""
        return self._replace_rows(pattern, value, literal, -1)

    def _replace_rows(
        self, pattern: String, value: Expr, literal: Bool, n: Int
    ) -> Expr:
        var nodes = self._expr._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, value._nodes, offset)
        nodes.append(
            _node(
                STR_REPLACE_ROWS,
                offset - 1,
                len(nodes) - 1,
                text=pattern,
                integer=Int64(n),
                min_count=1 if literal else 0,
            )
        )
        return Expr(nodes^, self._expr._name)

    def slice(self, offset: Int, length: Int = -1) -> Expr:
        """Code points [offset, offset + length); a negative offset counts
        from the end and length=-1 takes the rest. Out-of-range parts clip."""
        return self._op(STR_SLICE, "", Int64(offset), length)

    def head(self, n: Int = 5) -> Expr:
        """The first `n` code points of each string."""
        return self.slice(0, n)

    def tail(self, n: Int = 5) -> Expr:
        """The last `n` code points of each string."""
        return self.slice(-n) if n > 0 else self.slice(0, 0)

    def reverse(self) -> Expr:
        """Reverse code point order."""
        return self._op(STR_REVERSE)

    def pad_start(self, length: Int, fill_char: String = " ") -> Expr:
        """Left-pad to `length` code points; longer strings are unchanged."""
        return self._op(STR_PAD, fill_char, 0, length)

    def pad_end(self, length: Int, fill_char: String = " ") -> Expr:
        """Right-pad to `length` code points; longer strings are unchanged."""
        return self._op(STR_PAD, fill_char, 1, length)

    def strptime(
        self, dtype: DataType, format: String = "", strict: Bool = True
    ) -> Expr:
        """`strptime` with the target as a DataType (a date, datetime or
        time)."""
        return self.strptime(dtype.name(), format, strict)

    def strptime(
        self, dtype: String, format: String = "", strict: Bool = True
    ) -> Expr:
        """Parse text as "date", "datetime[unit]", or "time" using a
        strftime-style format (ISO 8601 when empty); unparseable text raises
        when strict, or is null otherwise."""
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(
                DT_STRPTIME,
                len(nodes) - 1,
                text=format,
                integer=Int64(strict),
                text2=dtype,
                dtypes=[_parse_dtype(dtype)],
            )
        )
        return Expr(nodes^, self._expr._name)

    def to_date(self, format: String = "") -> Expr:
        return self.strptime("date", format)

    def to_datetime(
        self, format: String = "", unit: String = "us", time_zone: String = ""
    ) -> Expr:
        """Parse as a datetime. A format with %z gives UTC-aware values;
        with `time_zone`, text without an offset is local time there."""
        if time_zone.byte_length() > 0:
            return self.strptime(
                "datetime[" + unit + ", " + time_zone + "]", format
            )
        return self.strptime("datetime[" + unit + "]", format)

    def to_time(self, format: String = "") -> Expr:
        """Parse as a time of day; with no format, ISO 8601 (`HH:MM`,
        `HH:MM:SS` or `HH:MM:SS.fff`). Unparseable text raises."""
        return self.strptime("time", format)

    def zfill(self, width: Int) -> Expr:
        """Left-pad with zeros, after a leading + or - sign."""
        return self._op(STR_PAD, "0", 2, width)

    def split(
        self,
        by: String,
        inclusive: Bool = False,
        literal: Bool = True,
        strict: Bool = True,
    ) -> Expr:
        """Split into a list of strings on a separator, or with
        `literal=False` on a regular expression's matches (an empty pattern
        splits into code points; an invalid one raises when `strict`, or
        gives null otherwise). With inclusive, each part but the last keeps
        its separator."""
        var mode = 0 if literal else (1 if strict else 2)
        return self._op(
            STR_SPLIT, by, Int64(1) if inclusive else Int64(0), mode
        )

    def split_exact(self, by: String, n: Int, inclusive: Bool = False) -> Expr:
        """Split on a literal separator into a struct of n + 1 String fields
        named field_0 to field_n. Parts past the last field are dropped and
        missing parts are null. An empty separator splits into code points.
        With inclusive, each part but the last keeps the separator."""
        return self._op(STR_SPLIT_FIELDS, by, Int64(inclusive), min_count=n + 1)

    def splitn(self, by: String, n: Int) -> Expr:
        """Split on a literal separator into at most n parts, as a struct of
        n String fields named field_0 onwards; the last field keeps the rest
        of the string, and missing parts are null."""
        return self._op(STR_SPLIT_FIELDS, by, 2, min_count=n)

    def to_titlecase(self) -> Expr:
        """Lowercase, then uppercase each letter following a character
        that is not alphabetic (a space, digit, or punctuation):
        "hello wORLD 1st" becomes "Hello World 1St"."""
        return self._op(STR_TITLECASE)

    def strip_prefix(self, prefix: String) -> Expr:
        """Remove the prefix once if the string starts with it."""
        return self._op(STR_STRIP_PREFIX, prefix)

    def strip_suffix(self, suffix: String) -> Expr:
        """Remove the suffix once if the string ends with it."""
        return self._op(STR_STRIP_SUFFIX, suffix)

    def find(self, pattern: String, literal: Bool = False) -> Expr:
        """Byte offset (UInt32) of the first occurrence of the pattern, or
        null when it does not occur; an empty pattern is found at 0. Offsets
        count bytes. The pattern is a regular expression unless `literal`."""
        return self._op(STR_FIND, pattern, Int64(literal))

    def count_matches(self, pattern: String, literal: Bool = False) -> Expr:
        """Number of non-overlapping occurrences (UInt32); an empty pattern
        matches at every code point boundary. The pattern is a regular
        expression unless `literal`."""
        return self._op(STR_COUNT_MATCHES, pattern, Int64(literal))

    def contains_any(
        self, patterns: List[String], ascii_case_insensitive: Bool = False
    ) -> Expr:
        """Whether any of the literal patterns occurs. With
        ascii_case_insensitive, ASCII letters match either case."""
        return self._op(
            STR_CONTAINS_ANY,
            pack_literals(patterns),
            Int64(ascii_case_insensitive),
        )

    def replace_many(
        self,
        patterns: List[String],
        replace_with: List[String],
        ascii_case_insensitive: Bool = False,
        leftmost: Bool = False,
    ) -> Expr:
        """Replace every occurrence of each literal pattern in one pass;
        `replace_with` holds one replacement per pattern, or one for all of
        them. Scanning left to right, the match that ends first wins, the
        longer one when two end together; with leftmost,
        the match that starts first wins, the earlier pattern when two start
        together."""
        return self._op(
            STR_REPLACE_MANY,
            pack_literals(patterns),
            Int64(ascii_case_insensitive) | (Int64(leftmost) << 1),
            text2=pack_literals(replace_with),
        )

    def replace_many(
        self,
        patterns: List[String],
        replace_with: String,
        ascii_case_insensitive: Bool = False,
        leftmost: Bool = False,
    ) -> Expr:
        """Replace every occurrence of each literal pattern with one string."""
        return self.replace_many(
            patterns, [replace_with], ascii_case_insensitive, leftmost
        )

    def encode(self, encoding: String) -> Expr:
        """The UTF-8 bytes as "hex" (lowercase) or "base64" text."""
        return self._op(STR_ENCODE, encoding)

    def decode(self, encoding: String, strict: Bool = True) -> Expr:
        """Decode "hex" or "base64" text into Binary. Invalid text raises
        when strict, or is null otherwise."""
        return self._op(STR_DECODE, encoding, Int64(strict))

    def json_path_match(self, path: String) -> Expr:
        """Extract the first JSONPath match as String; input null, missing
        matches, malformed JSON and selected JSON null become null.
        Invalid paths raise, including on empty input."""
        return self._op(STR_JSON_PATH, path)

    def json_decode(self, dtype: DataType) -> Expr:
        """Decode JSON into an explicitly typed scalar, list or struct.
        Invalid JSON or incompatible value kinds raise; missing struct
        fields and out-of-range numeric values become null."""
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(STR_JSON_DECODE, len(nodes) - 1, dtypes=[Optional(dtype)])
        )
        return Expr(nodes^, self._expr._name)

    def normalize(self, form: String = "NFC") -> Expr:
        """Unicode 17 NFC, NFD, NFKC or NFKD normalization. Nulls propagate;
        already-normalized chunks retain their existing storage."""
        return self._op(STR_NORMALIZE, form)

    def to_integer(self, base: Int = 10, strict: Bool = True) -> Expr:
        """Parse an optionally signed integer in base 2 to 36 as Int64.
        Unparseable or overflowing text raises when strict, or is null
        otherwise."""
        return self._op(STR_TO_INTEGER, "", Int64(strict), min_count=base)

    def to_decimal(self, *, scale: Int) -> Expr:
        """Parse as Decimal(38, scale): an optional sign, digits with an
        optional point, and an optional exponent ("1.5e3"). Digits past
        `scale` round half to even. Text that is not such a number is null;
        a number that does not fit 38 digits raises, naming the value."""
        return self._op(STR_TO_DECIMAL, min_count=scale)

    def join(self, delimiter: String = "", ignore_nulls: Bool = True) -> Expr:
        """Aggregate: every value joined into one string (per group inside
        agg). Nulls are skipped, or with ignore_nulls=False make the result
        null; no values give ""."""
        var joined = self._expr.implode().list().join(delimiter)
        if ignore_nulls:
            return joined^
        return (
            when(self._expr.null_count() == 0)
            .then(joined)
            .otherwise(null(DataType.STRING))
        )


@fieldwise_init
struct ListNamespace(Copyable):
    """Expressions on list columns. A null list gives a null result."""

    var _expr: Expr

    def _op(
        self,
        op: Int,
        text: String = "",
        integer: Int64 = 0,
        floating: Float64 = 0,
        min_count: Int = 0,
    ) -> Expr:
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(
                op,
                len(nodes) - 1,
                text=text,
                integer=integer,
                floating=floating,
                min_count=min_count,
            )
        )
        return Expr(nodes^, self._expr._name)

    def len(self) -> Expr:
        """Elements per list, as Int64."""
        return self._op(LIST_LEN)

    def get(self, index: Int) -> Expr:
        """Element at index (negative counts from the end); null when out
        of range."""
        return self._op(LIST_GET, integer=Int64(index))

    def first(self) -> Expr:
        return self.get(0)

    def last(self) -> Expr:
        return self.get(-1)

    def contains(self, value: String) -> Expr:
        """Whether a string list holds the value."""
        return self.contains(lit(value))

    def contains(self, item: Expr) -> Expr:
        """Whether each list holds the row's value of item, for any element
        type; a null item matches a null element. Numbers of different
        types compare by value; a bare literal takes the element type."""
        return self._binary(item, LIST_HAS)

    def contains(self, value: Bool) -> Expr:
        """Whether a Bool list holds the value."""
        return self.contains(lit(value))

    def contains(self, value: Int) -> Expr:
        """Whether a numeric list holds the value; the bare literal takes the
        element type."""
        return self._binary(Expr(value), LIST_HAS)

    def contains(self, value: Int64) -> Expr:
        """Whether an integer list holds the value."""
        return self.contains(lit(value))

    def contains(self, value: Float64) -> Expr:
        """Whether a float list holds the value."""
        return self._op(LIST_CONTAINS, floating=value, min_count=2)

    def join(self, separator: String, ignore_nulls: Bool = True) -> Expr:
        """Join a string list's elements, skipping null elements; with
        ignore_nulls=False a null element makes the row null."""
        return self._op(
            LIST_JOIN, text=separator, integer=Int64(not ignore_nulls)
        )

    def sum(self) -> Expr:
        return self._op(LIST_SUM)

    def min(self) -> Expr:
        return self._op(LIST_MIN)

    def max(self) -> Expr:
        return self._op(LIST_MAX)

    def mean(self) -> Expr:
        return self._op(LIST_MEAN)

    def median(self) -> Expr:
        """The median of each list's valid elements as Float64 (Float32 for
        Float32 elements); null when there are none."""
        return self._op(LIST_MEDIAN)

    def std(self, ddof: Int = 1) -> Expr:
        """The standard deviation of each list's valid elements as Float64;
        null when there are no more than ddof of them."""
        return self._op(LIST_STD, min_count=ddof)

    def var(self, ddof: Int = 1) -> Expr:
        """The variance of each list's valid elements as Float64; null when
        there are no more than ddof of them."""
        return self._op(LIST_VAR, min_count=ddof)

    def any(self) -> Expr:
        """Whether any valid element of a Bool list is true (false for an
        empty list)."""
        return self._op(LIST_ANY)

    def all(self) -> Expr:
        """Whether every valid element of a Bool list is true (true for an
        empty list)."""
        return self._op(LIST_ALL)

    def arg_min(self) -> Expr:
        """The position of each list's smallest valid element (the first
        on ties) as UInt32; null when there is none."""
        return self._op(LIST_ARG_MIN)

    def arg_max(self) -> Expr:
        """The position of each list's largest valid element (the first on
        ties; a number before NaN) as UInt32; null when there is none."""
        return self._op(LIST_ARG_MAX)

    def count_matches(self, item: Expr) -> Expr:
        """How many elements of each list equal the row's value of item, as
        UInt32; a null item counts null elements."""
        return self._binary(item, LIST_COUNT_MATCHES)

    def count_matches(self, value: String) -> Expr:
        return self.count_matches(lit(value))

    def eval(self, expr: Expr) -> Expr:
        """Evaluate expr over each list's elements, named by `element()`,
        giving a list per row. An aggregation gives a one-element list;
        a window (rank, cum_sum, shift, ...) runs within each list."""
        return self._op(LIST_EVAL, text=encode_nodes(expr._nodes))

    def _element_reduction(self, expr: Expr) -> Optional[Expr]:
        """The list reduction `element().<reduction>()` names, when there
        is one, so it runs as that reduction rather than per row group."""
        if len(expr._nodes) != 2:
            return None
        ref leaf = expr._nodes[0]
        ref top = expr._nodes[1]
        if leaf.op != COL or leaf.text != ELEMENT or top.left != 0:
            return None
        if top.right >= 0 or top.extra >= 0:
            return None
        if top.op == SUM and top.min_count == 0:
            return self.sum()
        if top.op == MEAN:
            return self.mean()
        if top.op == MIN:
            return self.min()
        if top.op == MAX:
            return self.max()
        if top.op == MEDIAN:
            return self.median()
        if top.op == STD:
            return self.std(Int(top.integer))
        if top.op == VAR:
            return self.var(Int(top.integer))
        if top.op == N_UNIQUE and top.integer == 0:
            return self.n_unique()
        if top.op == LEN:
            return self.len()
        return None

    def filter(self, predicate: Expr) -> Expr:
        """The elements of each list for which predicate, written with
        `element()`, is true."""
        return self._op(
            LIST_EVAL,
            text=encode_nodes(predicate._nodes),
            integer=LIST_EVAL_FILTER,
        )

    def agg(self, expr: Expr) -> Expr:
        """Like eval, but an aggregation gives its value itself rather than
        a one-element list."""
        var direct = self._element_reduction(expr)
        if direct:
            return direct.take()
        return self._op(
            LIST_EVAL, text=encode_nodes(expr._nodes), integer=LIST_EVAL_AGG
        )

    def to_struct(self, fields: List[String]) -> Expr:
        """A struct with one field per name holding each list's element at
        that position; null where the list is shorter, and a null struct
        for a null list."""
        return self._op(LIST_TO_STRUCT, text=_joined(fields))

    def to_array(self, width: Int) -> Expr:
        """Each list as an array of `width` elements: the same values with
        the width fixed by the type. A valid list of another length raises;
        a null list stays null."""
        return self._op(LIST_TO_ARRAY, integer=Int64(width))

    def explode(
        self, *, empty_as_null: Bool = False, keep_nulls: Bool = True
    ) -> Expr:
        """One row per element; see Expr.explode."""
        return self._expr.explode(
            empty_as_null=empty_as_null, keep_nulls=keep_nulls
        )

    def set_union(self, other: Expr) -> Expr:
        """The distinct elements of each list and other's list in the same
        row: this list's in order, then other's that it lacks. A null list
        on either side gives null; a null element is one value."""
        return self._binary(other, LIST_SET_UNION)

    def set_intersection(self, other: Expr) -> Expr:
        """The distinct elements of each list that other's list also holds,
        in this list's order."""
        return self._binary(other, LIST_SET_INTERSECTION)

    def set_difference(self, other: Expr) -> Expr:
        """The distinct elements of each list that other's list lacks, in
        this list's order."""
        return self._binary(other, LIST_SET_DIFFERENCE)

    def set_symmetric_difference(self, other: Expr) -> Expr:
        """The distinct elements in exactly one of the two lists: this
        list's first, then other's."""
        return self._binary(other, LIST_SET_SYMMETRIC_DIFFERENCE)

    def _binary(self, item: Expr, op: Int) -> Expr:
        var nodes = self._expr._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, item._nodes, offset)
        nodes.append(_node(op, offset - 1, len(nodes) - 1))
        return Expr(nodes^, self._expr._name)

    def unique(self, maintain_order: Bool = False) -> Expr:
        """The distinct elements of each list, one null at most. The order
        is unspecified unless maintain_order, which keeps each value's
        first position."""
        return self._op(LIST_UNIQUE, integer=Int64(maintain_order))

    def n_unique(self) -> Expr:
        """Distinct elements per list as Int64, a null element counting as
        one value."""
        return self._op(LIST_N_UNIQUE)

    def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Expr:
        """Sort each list's elements. NaN is the largest value; nulls go
        first unless nulls_last."""
        return self._op(
            LIST_SORT, integer=Int64(descending) | (Int64(nulls_last) << 1)
        )

    def reverse(self) -> Expr:
        """Each list's elements in reverse order."""
        return self._op(LIST_REVERSE)

    def slice(self, offset: Int, length: Int = -1) -> Expr:
        """The elements from offset (negative counts from the end) for
        length elements, or to the end when length is -1. Ranges past
        either end are cut short."""
        return self._op(LIST_SLICE, integer=Int64(offset), min_count=length)

    def head(self, n: Int = 5) -> Expr:
        """The first n elements of each list."""
        return self.slice(0, n)

    def tail(self, n: Int = 5) -> Expr:
        """The last n elements of each list."""
        return self.slice(-n, n)

    def gather(self, indices: List[Int], null_on_oob: Bool = False) -> Expr:
        """The elements at the given positions of each list (negative counts
        from the end). A position outside a list raises, or gives a null
        element with null_on_oob."""
        var encoded = List[String](capacity=len(indices))
        for index in indices:
            encoded.append(String(index))
        return self._op(
            LIST_GATHER,
            text=_joined(encoded),
            integer=Int64(null_on_oob),
            min_count=len(indices),
        )

    def gather_every(self, n: Int, offset: Int = 0) -> Expr:
        """Every nth element of each list, starting at position offset."""
        return self._op(LIST_GATHER_EVERY, integer=Int64(n), min_count=offset)

    def item(self, *, allow_empty: Bool = False) -> Expr:
        """The one element of each list. A list with more elements raises,
        as does an empty one unless `allow_empty` (then null)."""
        return self._op(LIST_ITEM, integer=Int64(allow_empty))

    def sample(
        self,
        n: Optional[Int] = None,
        *,
        fraction: Optional[Float64] = None,
        with_replacement: Bool = False,
        shuffle: Bool = False,
        seed: Optional[Int] = None,
    ) -> Expr:
        """A random sample of each list: `n` elements, or `fraction` of the
        list's length (rounded down), or one when neither is given. Elements
        keep their order unless `shuffle`. Without replacement a list
        shorter than the sample raises. With a seed the result repeats;
        each row draws from its own stream."""
        var flags = Int(with_replacement) | (Int(shuffle) << 1)
        return self._op(
            LIST_SAMPLE,
            String(seed.value()) if seed else "",
            Int64(n.value()) if n else -1,
            fraction.value() if fraction else -1.0,
            flags,
        )

    def drop_nulls(self) -> Expr:
        """Each list without its null elements."""
        return self._op(LIST_DROP_NULLS)

    def shift(self, n: Int = 1) -> Expr:
        """Move each list's elements n positions later (earlier when n is
        negative); vacated positions are null."""
        return self._op(LIST_SHIFT, integer=Int64(n))

    def diff(self, n: Int = 1) -> Expr:
        """Each element minus the one n positions earlier in its list (later
        when n is negative); null where there is none. Unsigned elements
        give the signed type of twice the width (Int64 for UInt64)."""
        return self._op(LIST_DIFF, integer=Int64(n))

    def concat(self, other: Expr) -> Expr:
        """Each list followed by other's list in the same row. A non-list
        other adds its value as one element; a null list gives null."""
        var nodes = self._expr._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, other._nodes, offset)
        nodes.append(_node(LIST_CONCAT, offset - 1, len(nodes) - 1))
        return Expr(nodes^, self._expr._name)

    def concat(self, other: List[Expr]) raises -> Expr:
        """Each list followed by every expression's value, in order."""
        var result = self._expr.copy()
        for item in other:
            result = result.list().concat(item)
        return result^


def arctan2(y: Expr, x: Expr) -> Expr:
    """The angle of the point (x, y) in radians, in [-pi, pi], as Float64,
    or Float32 when y is Float32 (x is cast to y's float type)."""
    var nodes = y._nodes.copy()
    var offset = len(nodes)
    _append_shifted(nodes, x._nodes, offset)
    nodes.append(_node(ARCTAN2, offset - 1, len(nodes) - 1))
    return Expr(nodes^, y._name)


def concat_str(
    exprs: List[Expr], separator: String = "", ignore_nulls: Bool = False
) raises -> Expr:
    """Join String expressions row-wise; any null input makes the row null.
    With ignore_nulls, null inputs are skipped along with their separator;
    a row whose inputs are all null is an empty string."""
    if len(exprs) == 0:
        raise Error("concat_str requires at least one expression")
    var result = exprs[0].copy()
    for i in range(1, len(exprs)):
        var nodes = result._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, exprs[i]._nodes, offset)
        nodes.append(
            _node(
                STR_CONCAT,
                offset - 1,
                len(nodes) - 1,
                text=separator,
                integer=Int64(ignore_nulls),
            )
        )
        result = Expr(nodes^, result._name)
    if ignore_nulls:
        return result.fill_null(lit(""))
    return result^


def concat_str(
    *exprs: Expr, separator: String = "", ignore_nulls: Bool = False
) raises -> Expr:
    """`concat_str` with the inputs as separate arguments."""
    return concat_str(
        variadic_exprs(exprs), separator=separator, ignore_nulls=ignore_nulls
    )


def concat_str(
    *names: String, separator: String = "", ignore_nulls: Bool = False
) raises -> Expr:
    """`concat_str` of the named columns."""
    return concat_str(
        variadic_cols(names), separator=separator, ignore_nulls=ignore_nulls
    )


def element() -> Expr:
    """The current element inside `list().eval`, `filter` or `agg`."""
    return col(ELEMENT)


def encode_nodes(nodes: List[Node]) -> String:
    """Nodes as one String, every field kept (floats by their bits), so an
    expression can ride inside another node; `decode_nodes` reverses it."""
    var items = List[String](capacity=len(nodes))
    for node in nodes:
        var fields = List[String]()
        fields.append(String(node.op))
        fields.append(String(node.left))
        fields.append(String(node.right))
        fields.append(node.text)
        fields.append(String(node.integer))
        fields.append(String(bitcast[DType.int64](node.floating)))
        fields.append(String(node.min_count))
        fields.append(String(node.extra))
        fields.append(node.text2)
        var dtypes = List[String]()
        for dtype in node.dtypes:
            # "!" marks a name that did not parse.
            dtypes.append(dtype.value().name() if dtype else "!")
        fields.append(join_names(dtypes))
        items.append(join_names(fields))
    return join_names(items)


def decode_nodes(text: String) raises -> List[Node]:
    var nodes = List[Node]()
    for item in split_names(text):
        var fields = split_names(item)
        if len(fields) != 10:
            raise Error("Malformed encoded expression")
        var dtypes = List[Optional[DataType]]()
        if fields[9].byte_length() > 0:
            for name in split_names(fields[9]):
                if name == "!":
                    dtypes.append(None)
                else:
                    dtypes.append(DataType.parse(name))
        nodes.append(
            _node(
                Int(fields[0]),
                Int(fields[1]),
                Int(fields[2]),
                text=fields[3],
                integer=Int64(Int(fields[4])),
                floating=bitcast[DType.float64](Int64(Int(fields[5]))),
                min_count=Int(fields[6]),
                extra=Int(fields[7]),
                text2=fields[8],
                dtypes=dtypes,
            )
        )
    return nodes^


def _vector_fold(left: Expr, right: Expr, kind: Int, arrays: Bool) -> Expr:
    var nodes = left._nodes.copy()
    var offset = len(nodes)
    _append_shifted(nodes, right._nodes, offset)
    nodes.append(
        _node(
            VECTOR_FOLD,
            offset - 1,
            len(nodes) - 1,
            integer=Int64(kind),
            min_count=1 if arrays else 0,
        )
    )
    return Expr(nodes^, left._name)


def array_inner_product(left: Expr, right: Expr) -> Expr:
    """The sum of the pairwise products of two arrays of the same width,
    per row. The elements are computed as Float64 when either side holds
    Float64, else as Float32 (one side must hold floats; cast integer
    arrays first). Different widths raise when the expression is bound,
    and a null element in a row raises; a null array gives null."""
    return _vector_fold(left, right, VECTOR_INNER_PRODUCT, True)


def array_cosine_similarity(left: Expr, right: Expr) -> Expr:
    """The cosine of the angle between two arrays of the same width, per
    row: their inner product over the product of their lengths, clamped
    to [-1, 1]. A zero, infinite or NaN vector has no direction and gives
    NaN. Types, nulls and errors as array_inner_product."""
    return _vector_fold(left, right, VECTOR_COSINE_SIMILARITY, True)


def array_distance(left: Expr, right: Expr) -> Expr:
    """The Euclidean distance between two arrays of the same width, per
    row. Types, nulls and errors as array_inner_product."""
    return _vector_fold(left, right, VECTOR_DISTANCE, True)


def list_inner_product(left: Expr, right: Expr) -> Expr:
    """The inner product of array_inner_product over lists (or arrays) of
    any numeric elements: integer and decimal elements are computed as
    Float64. The two lists of a row must be equally long or it raises;
    empty lists give 0."""
    return _vector_fold(left, right, VECTOR_INNER_PRODUCT, False)


def list_cosine_similarity(left: Expr, right: Expr) -> Expr:
    """The cosine similarity of array_cosine_similarity over lists, as
    list_inner_product; empty lists give null."""
    return _vector_fold(left, right, VECTOR_COSINE_SIMILARITY, False)


def list_distance(left: Expr, right: Expr) -> Expr:
    """The Euclidean distance of array_distance over lists, as
    list_inner_product; empty lists give 0."""
    return _vector_fold(left, right, VECTOR_DISTANCE, False)


def format(f_string: String, *args: Expr) raises -> Expr:
    """`format` with the expressions as separate arguments."""
    var exprs = List[Expr](capacity=len(args))
    for arg in args:
        exprs.append(arg.copy())
    return format(f_string, exprs)


def format(f_string: String, args: List[Expr]) raises -> Expr:
    """Text with each `{}` in f_string replaced by the next expression's
    value as String; any null input makes the row null."""
    var pieces = f_string.split("{}")
    if len(pieces) - 1 != len(args):
        raise Error(
            "format has "
            + String(len(pieces) - 1)
            + " placeholders but "
            + String(len(args))
            + " expressions"
        )
    var exprs = List[Expr]()
    for i in range(len(pieces)):
        if i > 0:
            exprs.append(args[i - 1].cast(DataType.STRING))
        if pieces[i].byte_length() > 0:
            exprs.append(lit(String(pieces[i])))
    if len(exprs) == 0:
        return lit(String(""))
    if len(args) == 0:
        return concat_str(exprs)
    # Named after the first expression, not a leading literal.
    return concat_str(exprs).alias(args[0]._name)


def concat_list(exprs: List[Expr]) raises -> Expr:
    """One list per row: the elements of every expression's list, in order.
    A non-list expression adds its value as one element, and any null list
    makes the row null."""
    if len(exprs) == 0:
        raise Error("concat_list requires at least one expression")
    return _list_chain(exprs, False)


def list(exprs: List[Expr]) raises -> Expr:
    """One list per row holding each expression's value as one element, in
    order, named after the first expression. Unlike concat_list, a list
    value is not spliced in: it becomes one element, so list inputs give a
    list of lists. A null value is a null element, so no row is null.
    Element types widen to one common type, as in concat_list."""
    if len(exprs) == 0:
        raise Error("list requires at least one expression")
    return _list_chain(exprs, True)


def list(*exprs: Expr) raises -> Expr:
    """`list` with the expressions as separate arguments."""
    return list(variadic_exprs(exprs))


def list(*names: String) raises -> Expr:
    """`list` of the named columns."""
    return list(variadic_cols(names))


def _list_chain(exprs: List[Expr], whole: Bool) raises -> Expr:
    """A left-deep chain of LIST_CONCAT nodes over exprs. The first node
    turns the first operand into a list; each later node appends the next
    operand to the list built so far. With `whole` (integer 1 on every
    node) the newest operand is always one element, even when it is a list,
    which is what `list` needs; without it a list operand is spliced, which
    is what `concat_list` needs. The left operand of a later node is the
    chain's own list, so it is always spliced."""
    var result = exprs[0].copy()
    var nodes = result._nodes.copy()
    if whole or len(exprs) == 1:
        # One operand still has to come out as a list.
        nodes.append(_node(LIST_CONCAT, len(nodes) - 1, integer=Int64(whole)))
    for i in range(1, len(exprs)):
        var offset = len(nodes)
        _append_shifted(nodes, exprs[i]._nodes, offset)
        nodes.append(
            _node(
                LIST_CONCAT,
                offset - 1,
                len(nodes) - 1,
                integer=Int64(whole),
            )
        )
    return Expr(nodes^, result._name)


def conjuncts(expr: Expr) -> List[Expr]:
    """The operands of the chain of `&` at the root of expr, left to right;
    expr alone when its root is another operator."""
    var parts = List[Expr]()
    _conjuncts(expr, len(expr._nodes) - 1, parts)
    return parts^


def _conjuncts(expr: Expr, index: Int, mut parts: List[Expr]):
    ref node = expr._nodes[index]
    if node.op == AND and node.left >= 0 and node.right >= 0:
        _conjuncts(expr, node.left, parts)
        _conjuncts(expr, node.right, parts)
    else:
        parts.append(subtree(expr, index))


def subtree(expr: Expr, root: Int) -> Expr:
    """The nodes reachable from root, renumbered, as a standalone Expr."""
    var keep = List[Bool](length=root + 1, fill=False)
    keep[root] = True
    for reverse in range(root + 1):
        var i = root - reverse
        if not keep[i]:
            continue
        ref node = expr._nodes[i]
        for child in node_children(node):
            keep[child] = True
    var position = List[Int](length=root + 1, fill=-1)
    var nodes = List[Node]()
    for i in range(root + 1):
        if keep[i]:
            position[i] = len(nodes)
            var copied = expr._nodes[i].copy()
            var children = node_children(copied)
            for k in range(len(children)):
                children[k] = position[children[k]]
            _set_node_children(copied, children)
            nodes.append(copied^)
    return Expr(nodes^, expr._name)


@fieldwise_init
struct ArrNamespace(Copyable):
    """Expressions on array (fixed-size list) columns: every valid row
    holds the same number of elements, the type's width. Each operation is
    the list operation of the same name over the array's rows, so results
    (types, null handling) match `.list()`. A null array gives a null
    result."""

    var _expr: Expr

    def _as_list(self, index: Int = 0, check: Bool = False) -> Expr:
        var nodes = self._expr._nodes.copy()
        nodes.append(
            _node(
                ARR_TO_LIST,
                len(nodes) - 1,
                integer=Int64(index),
                min_count=1 if check else 0,
            )
        )
        return Expr(nodes^, self._expr._name)

    def _list(self) -> ListNamespace:
        return ListNamespace(self._as_list())

    def to_list(self) -> Expr:
        """Each array as a list of the same elements."""
        return self._as_list()

    def len(self) -> Expr:
        """Elements per array (the width) as Int64; null for a null
        array."""
        return self._list().len()

    def get(self, index: Int, *, null_on_oob: Bool = False) -> Expr:
        """Element at index (negative counts from the end). An index
        outside the width raises when the expression is bound, unless
        null_on_oob, which gives null instead."""
        return ListNamespace(self._as_list(index, not null_on_oob)).get(index)

    def first(self) -> Expr:
        """The first element; null for a zero-width array."""
        return self._list().first()

    def last(self) -> Expr:
        """The last element; null for a zero-width array."""
        return self._list().last()

    def contains(self, item: Expr) -> Expr:
        """Whether each array holds the row's value of item; a null item
        matches a null element."""
        return self._list().contains(item)

    def contains(self, value: String) -> Expr:
        return self._list().contains(value)

    def contains(self, value: Bool) -> Expr:
        return self._list().contains(value)

    def contains(self, value: Int) -> Expr:
        return self._list().contains(value)

    def contains(self, value: Int64) -> Expr:
        return self._list().contains(value)

    def contains(self, value: Float64) -> Expr:
        return self._list().contains(value)

    def count_matches(self, item: Expr) -> Expr:
        """How many elements equal the row's value of item, as UInt32."""
        return self._list().count_matches(item)

    def count_matches(self, value: String) -> Expr:
        return self._list().count_matches(value)

    def join(self, separator: String, ignore_nulls: Bool = True) -> Expr:
        """Join a string array's elements, skipping null elements; with
        ignore_nulls=False a null element makes the row null."""
        return self._list().join(separator, ignore_nulls)

    def _as_array(self, lists: Expr) -> Expr:
        # lists keeps every row's length, so it is still an array of the
        # source's width.
        var nodes = lists._nodes.copy()
        var offset = len(nodes)
        _append_shifted(nodes, self._expr._nodes, offset)
        nodes.append(_node(ARR_FROM_LIST, offset - 1, len(nodes) - 1))
        return Expr(nodes^, lists._name)

    def dot(self, other: Expr) -> Expr:
        """The dot product of each row's array with other's array of the
        same width: the sum of the pairwise products, computed in the
        arrays' common element type and summed as `sum` sums (Int64 for
        smaller integers). A pair with a null element adds nothing; a null
        array on either side gives null. Integer or float elements only.
        A one-row other is a query vector for every row."""
        var nodes = self._as_list()._nodes.copy()
        var offset = len(nodes)
        _append_shifted(
            nodes, ArrNamespace(other.copy())._as_list()._nodes, offset
        )
        nodes.append(_node(LIST_PRODUCT, offset - 1, len(nodes) - 1))
        return ListNamespace(Expr(nodes^, self._expr._name)).sum()

    def sort(self, descending: Bool = False, nulls_last: Bool = False) -> Expr:
        """Sort each array's elements, keeping the array type. NaN is the
        largest value; nulls go first unless nulls_last."""
        return self._as_array(self._list().sort(descending, nulls_last))

    def reverse(self) -> Expr:
        """Each array's elements in reverse order, keeping the array
        type."""
        return self._as_array(self._list().reverse())

    def shift(self, n: Int = 1) -> Expr:
        """Move each array's elements n positions later (earlier when n is
        negative), keeping the array type; vacated positions are null."""
        return self._as_array(self._list().shift(n))

    def sum(self) -> Expr:
        """The sum of each array's valid elements (0 when none is valid),
        widened as Expr.sum widens."""
        return self._list().sum()

    def min(self) -> Expr:
        return self._list().min()

    def max(self) -> Expr:
        return self._list().max()

    def mean(self) -> Expr:
        return self._list().mean()

    def median(self) -> Expr:
        return self._list().median()

    def std(self, ddof: Int = 1) -> Expr:
        return self._list().std(ddof)

    def var(self, ddof: Int = 1) -> Expr:
        return self._list().var(ddof)

    def any(self) -> Expr:
        return self._list().any()

    def all(self) -> Expr:
        return self._list().all()

    def arg_min(self) -> Expr:
        return self._list().arg_min()

    def arg_max(self) -> Expr:
        return self._list().arg_max()

    def unique(self, maintain_order: Bool = False) -> Expr:
        """The distinct elements of each array, as a list (the count
        varies by row)."""
        return self._list().unique(maintain_order)

    def n_unique(self) -> Expr:
        """Distinct elements per array as Int64, a null element counting
        as one value."""
        return self._list().n_unique()

    def to_struct(self, fields: List[String]) -> Expr:
        """A struct with one field per name holding the element at that
        position."""
        return self._list().to_struct(fields)

    def explode(
        self, *, empty_as_null: Bool = False, keep_nulls: Bool = True
    ) -> Expr:
        """One row per element; see Expr.explode."""
        return self._expr.explode(
            empty_as_null=empty_as_null, keep_nulls=keep_nulls
        )


@fieldwise_init
struct DtNamespace(Copyable):
    """Temporal operations on date, datetime, time, and duration expressions.

    Fields use the proleptic Gregorian calendar. For a datetime with a time
    zone, fields, date, time, truncate, calendar offsets (d, w, mo, y) and
    strftime use local time in that zone; fixed offsets (h, m, s, ...) and
    duration arithmetic act on the UTC instant. Nulls propagate.
    """

    var _expr: Expr

    def _op(self, op: Int, text: String = "", text2: String = "") -> Expr:
        var nodes = self._expr._nodes.copy()
        nodes.append(_node(op, len(nodes) - 1, text=text, text2=text2))
        return Expr(nodes^, self._expr._name)

    def quarter(self) -> Expr:
        """Quarter, 1 through 4."""
        return self._op(DT_QUARTER)

    def week(self) -> Expr:
        """ISO week, 1 through 53; Monday starts the week."""
        return self._op(DT_WEEK)

    def iso_year(self) -> Expr:
        """ISO week-numbering year."""
        return self._op(DT_ISO_YEAR)

    def millisecond(self) -> Expr:
        """Milliseconds within the second."""
        return self._op(DT_MILLISECOND)

    def microsecond(self) -> Expr:
        """Microseconds within the second."""
        return self._op(DT_MICROSECOND)

    def century(self) -> Expr:
        """Century, with years 1 through 100 in century 1."""
        return self._op(DT_CENTURY)

    def millennium(self) -> Expr:
        """Millennium, with years 1 through 1000 in millennium 1."""
        return self._op(DT_MILLENNIUM)

    def month_start(self) -> Expr:
        """First day of the month, preserving the time of day."""
        return self._op(DT_MONTH_START)

    def month_end(self) -> Expr:
        """Last day of the month, preserving the time of day."""
        return self._op(DT_MONTH_END)

    def days_in_month(self) -> Expr:
        """Number of days in the local calendar month."""
        return self._op(DT_DAYS_IN_MONTH)

    def is_leap_year(self) -> Expr:
        """Whether the local calendar year is a leap year."""
        return self._op(DT_IS_LEAP_YEAR)

    def epoch(self, time_unit: String = "us") -> Expr:
        """UTC ticks since 1970 in d, s, ms, us or ns; floors negatives."""
        return self._op(DT_EPOCH, time_unit)

    def timestamp(self, time_unit: String = "us") -> Expr:
        """UTC timestamp in ms, us or ns."""
        return self._op(DT_EPOCH, time_unit, "timestamp")

    def round(self, every: String) -> Expr:
        """Round local time by shifting by half the interval, then
        truncating. Calendar months use a 28-day estimate; fixed-unit ties
        round forward.
        """
        return self._op(DT_ROUND, every)

    def with_time_unit(self, time_unit: String) -> Expr:
        """Retag datetime/duration ticks without rescaling them."""
        return self._op(DT_WITH_TIME_UNIT, time_unit)

    def combine(self, time: Expr, time_unit: String = "us") raises -> Expr:
        """Combine a local date with a time, retaining a datetime's zone."""
        return _temporal_pack(
            [self._expr.alias("base"), time.alias("time")],
            DT_COMBINE,
            time_unit,
        ).alias(self._expr._name)

    def replace(
        self,
        year: Expr = _no_default(),
        month: Expr = _no_default(),
        day: Expr = _no_default(),
        hour: Expr = _no_default(),
        minute: Expr = _no_default(),
        second: Expr = _no_default(),
        microsecond: Expr = _no_default(),
        ambiguous: String = "raise",
    ) raises -> Expr:
        """Replace selected local fields with scalars or expressions.

        Invalid dates and nonexistent local times raise. Ambiguous local
        times accept raise, earliest, latest or null.
        """
        var fields: List[Expr] = [self._expr.alias("base")]
        var names: List[String] = [
            "year",
            "month",
            "day",
            "hour",
            "minute",
            "second",
            "microsecond",
        ]
        var supplied: List[Expr] = [
            year.copy(),
            month.copy(),
            day.copy(),
            hour.copy(),
            minute.copy(),
            second.copy(),
            microsecond.copy(),
        ]
        for i in range(len(supplied)):
            if len(supplied[i]._nodes):
                fields.append(supplied[i].cast(DataType.INT64).alias(names[i]))
        return _temporal_pack(fields, DT_REPLACE, ambiguous).alias(
            self._expr._name
        )

    def is_business_day(
        self,
        week_mask: List[Bool] = [True, True, True, True, True, False, False],
        holidays: List[String] = List[String](),
    ) raises -> Expr:
        """Business-day membership; holidays are ISO date strings."""
        return self._op(
            DT_IS_BUSINESS_DAY, "", _business_options(week_mask, holidays)
        )

    def add_business_days(
        self,
        n: Expr,
        week_mask: List[Bool] = [True, True, True, True, True, False, False],
        holidays: List[String] = List[String](),
        roll: String = "raise",
    ) raises -> Expr:
        """Offset local dates, preserving time. Roll: raise/forward/backward."""
        return _temporal_pack(
            [self._expr.alias("base"), n.cast(DataType.INT64).alias("n")],
            DT_ADD_BUSINESS_DAYS,
            roll,
            _business_options(week_mask, holidays),
        ).alias(self._expr._name)

    def year(self) -> Expr:
        return self._op(DT_YEAR)

    def month(self) -> Expr:
        return self._op(DT_MONTH)

    def day(self) -> Expr:
        return self._op(DT_DAY)

    def hour(self) -> Expr:
        return self._op(DT_HOUR)

    def minute(self) -> Expr:
        return self._op(DT_MINUTE)

    def second(self) -> Expr:
        return self._op(DT_SECOND)

    def nanosecond(self) -> Expr:
        """Nanoseconds within the second."""
        return self._op(DT_NANOSECOND)

    def weekday(self) -> Expr:
        """ISO weekday: Monday is 1, Sunday is 7."""
        return self._op(DT_WEEKDAY)

    def ordinal_day(self) -> Expr:
        """Day of the year, starting at 1."""
        return self._op(DT_ORDINAL_DAY)

    def date(self) -> Expr:
        """The calendar date of a datetime."""
        return self._op(DT_DATE)

    def time(self) -> Expr:
        """The time of day of a datetime."""
        return self._op(DT_TIME)

    def truncate(self, every: String) -> Expr:
        """Round down to a multiple of every, such as "1d", "15m", "1w"
        (Monday-aligned), "1mo", "3mo", or "1y" (calendar-aligned)."""
        return self._op(DT_TRUNCATE, every)

    def offset_by(self, by: String) -> Expr:
        """Shift by an interval such as "2d", "-3h", "1mo" or "1y2mo";
        month shifts clamp to the last day of the target month."""
        return self._op(DT_OFFSET_BY, by)

    def total(self, unit: String) -> Expr:
        """A duration as a whole number of days, hours, minutes, seconds,
        milliseconds, microseconds, or nanoseconds (truncated), as Int64."""
        return self._op(DT_TOTAL, unit)

    def total_days(self) -> Expr:
        return self.total("days")

    def total_hours(self) -> Expr:
        return self.total("hours")

    def total_minutes(self) -> Expr:
        return self.total("minutes")

    def total_seconds(self) -> Expr:
        return self.total("seconds")

    def total_milliseconds(self) -> Expr:
        return self.total("milliseconds")

    def total_microseconds(self) -> Expr:
        return self.total("microseconds")

    def total_nanoseconds(self) -> Expr:
        return self.total("nanoseconds")

    def strftime(self, format: String) -> Expr:
        """Format as text; see dataframe/time/temporal.mojo for directives."""
        return self._op(DT_STRFTIME, format)

    def to_string(self, format: String) -> Expr:
        """Format as text; same as strftime."""
        return self.strftime(format)

    def replace_time_zone(
        self,
        time_zone: String,
        ambiguous: String = "raise",
        non_existent: String = "raise",
    ) -> Expr:
        """Read each datetime's wall-clock time as local time in
        `time_zone` (empty makes it naive), keeping the wall time and
        changing the instant. `ambiguous` ("raise", "earliest", "latest",
        "null") picks between the two instants when clocks fall back;
        `non_existent` ("raise", "null") handles times skipped when clocks
        spring forward."""
        return self._op(
            DT_REPLACE_TZ, time_zone, ambiguous + "," + non_existent
        )

    def convert_time_zone(self, time_zone: String) -> Expr:
        """The same instants shown in `time_zone`; naive input is read as
        UTC."""
        return self._op(DT_CONVERT_TZ, time_zone)


def field(name: String) -> Expr:
    """Inside `struct().with_fields(...)`: the field `name` of the struct
    being changed. Anywhere else binding raises."""
    return Expr([_node(STRUCT_SELF_FIELD, text=name)], name)


def as_struct(fields: List[Expr], name: String = "") raises -> Expr:
    """Pack expressions into one struct column; each field takes its
    expression's output name. The result is named after the first field
    unless `name` is given. Scalars broadcast to the row count."""
    if len(fields) == 0:
        raise Error("as_struct needs at least one field")
    var nodes = List[Node]()
    var roots = String()
    var names = String()
    var first = -1
    for i in range(len(fields)):
        var offset = len(nodes)
        _append_shifted(nodes, fields[i]._nodes, offset)
        var root = len(nodes) - 1
        if i == 0:
            first = root
        else:
            roots += SEP
            names += SEP
        roots += String(root)
        names += encode_name(fields[i]._name)
    nodes.append(_node(STRUCT_PACK, first, text=names, text2=roots))
    return Expr(nodes^, name if name != "" else fields[0]._name)


def struct_pack_children(node: Node) -> List[Int]:
    """The node indices of a STRUCT_PACK node's fields, in order."""
    var children = List[Int]()
    for part in node.text2.split(SEP):
        try:
            children.append(Int(String(part)))
        except:
            pass
    return children^


def struct_pack_names(node: Node) -> List[String]:
    return split_names(node.text)


def _temporal_pack(
    fields: List[Expr], op: Int, text: String = "", text2: String = ""
) raises -> Expr:
    return DtNamespace(as_struct(fields))._op(op, text, text2)


def date(year: Expr, month: Expr, day: Expr) raises -> Expr:
    """Construct dates from scalar or expression calendar fields."""
    return _temporal_pack(
        [
            year.cast(DataType.INT64).alias("year"),
            month.cast(DataType.INT64).alias("month"),
            day.cast(DataType.INT64).alias("day"),
        ],
        DT_BUILD,
        "date",
    ).alias("date")


def datetime(
    year: Expr,
    month: Expr,
    day: Expr,
    hour: Expr = 0,
    minute: Expr = 0,
    second: Expr = 0,
    microsecond: Expr = 0,
    time_unit: String = "us",
    time_zone: String = "",
) raises -> Expr:
    """Construct datetimes from local fields, raising for DST ambiguity."""
    return _temporal_pack(
        [
            year.cast(DataType.INT64).alias("year"),
            month.cast(DataType.INT64).alias("month"),
            day.cast(DataType.INT64).alias("day"),
            hour.cast(DataType.INT64).alias("hour"),
            minute.cast(DataType.INT64).alias("minute"),
            second.cast(DataType.INT64).alias("second"),
            microsecond.cast(DataType.INT64).alias("microsecond"),
        ],
        DT_BUILD,
        DataType.datetime(time_unit, time_zone).name(),
    ).alias("datetime")


def time(
    hour: Expr = 0, minute: Expr = 0, second: Expr = 0, microsecond: Expr = 0
) raises -> Expr:
    """Construct nanosecond times from scalar or expression fields."""
    return _temporal_pack(
        [
            hour.cast(DataType.INT64).alias("hour"),
            minute.cast(DataType.INT64).alias("minute"),
            second.cast(DataType.INT64).alias("second"),
            microsecond.cast(DataType.INT64).alias("microsecond"),
        ],
        DT_BUILD,
        "time",
    ).alias("time")


def duration(
    weeks: Expr = 0,
    days: Expr = 0,
    hours: Expr = 0,
    minutes: Expr = 0,
    seconds: Expr = 0,
    milliseconds: Expr = 0,
    microseconds: Expr = 0,
    nanoseconds: Expr = 0,
    time_unit: String = "us",
) raises -> Expr:
    """Fixed elapsed duration; calendar days are exactly 24 hours.

    Components finer than the unit truncate toward zero. Overflow raises.
    """
    var names: List[String] = [
        "weeks",
        "days",
        "hours",
        "minutes",
        "seconds",
        "milliseconds",
        "microseconds",
        "nanoseconds",
    ]
    var values: List[Expr] = [
        weeks.copy(),
        days.copy(),
        hours.copy(),
        minutes.copy(),
        seconds.copy(),
        milliseconds.copy(),
        microseconds.copy(),
        nanoseconds.copy(),
    ]
    var fields = List[Expr]()
    for i in range(len(values)):
        fields.append(values[i].cast(DataType.INT64).alias(names[i]))
    return _temporal_pack(
        fields, DT_BUILD, DataType.duration(time_unit).name()
    ).alias("duration")


def _business_options(
    week_mask: List[Bool], holidays: List[String]
) raises -> String:
    if len(week_mask) != 7:
        raise Error("week_mask must contain seven days, Monday first")
    var options = String()
    var any_day = False
    for enabled in week_mask:
        options += "1" if enabled else "0"
        any_day = any_day or enabled
    if not any_day:
        raise Error("week_mask must enable at least one day")
    for holiday in holidays:
        options += SEP + holiday
    return options^


def business_day_count(
    start: Expr,
    end: Expr,
    week_mask: List[Bool] = [True, True, True, True, True, False, False],
    holidays: List[String] = List[String](),
) raises -> Expr:
    """Count business dates, excluding end in either direction."""
    return _temporal_pack(
        [start.alias("base"), end.alias("end")],
        DT_BUSINESS_DAY_COUNT,
        "",
        _business_options(week_mask, holidays),
    ).alias("business_day_count")


def _set_struct_pack_children(mut node: Node, children: List[Int]):
    node.left = children[0]
    node.text2 = String()
    for k in range(len(children)):
        if k:
            node.text2 += SEP
        node.text2 += String(children[k])


def node_children(node: Node) -> List[Int]:
    """Every expression dependency, in operand order, including packed fields."""
    if node.op == STRUCT_PACK:
        return struct_pack_children(node)
    var children = List[Int]()
    for child in [node.left, node.right, node.extra]:
        if child >= 0:
            children.append(child)
    return children^


def _set_node_children(mut node: Node, children: List[Int]):
    """Replace dependencies in node_children order after an IR rewrite."""
    if node.op == STRUCT_PACK:
        _set_struct_pack_children(node, children)
        return
    var k = 0
    if node.left >= 0:
        node.left = children[k]
        k += 1
    if node.right >= 0:
        node.right = children[k]
        k += 1
    if node.extra >= 0:
        node.extra = children[k]
