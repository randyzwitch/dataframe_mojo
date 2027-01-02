"""Inventory public dataframe entry points using the same metadata as api_docs.py.

Run after pixi run docs-check. No GPU, package imports or third-party modules
are needed to regenerate the inventory from the resulting build/api.json.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import api_docs as api

OUT = api.ROOT / "build/metal-api-inventory.md"
GUIDE = api.ROOT / "docs/dev/metal-api.md"

# A rule names a provider route for some combinations of the call's arguments.
# Keep these positive lists narrow. New lazy operations default to unverified.
RULES = {
    "LazyTimeGroupBy": {"TimeFrame": "agg"},
    "LazyGroupingSets": {"GroupLevels": "agg"},
    "LazyFrame": {
        "WidenConcat": "concat",
        "FrameUnpack": "unnest",
        "Eager": "describe",
        "GroupLevels": "group_by_rollup group_by_grouping_sets group_by_cube",
        "PivotFirst": "pivot",
        "Overwrite": "update",
        "GridDays": "upsample",
        "DynamicTime": "group_by_dynamic",
        "Unpivot": "unpivot",
        "FrameExpand": "explode",
        "TimeFrame": "rolling",
        "Dispatch": "collect fetch profile",
        "Plan": "lazy explain collect_schema columns schema pipe __init__",
        "Region": "select select_exprs with_columns group_by",
        "Filter": "filter drop_nulls drop_nans",
        "Preview": "head limit slice tail gather_every",
        "Cardinality": "n_unique",
        "Reverse": "reverse",
        "Mask": "is_unique is_duplicated",
        "Distinct": "unique",
        "Order": "sort top_k bottom_k",
        "Join": "join join_asof",
        "Inequality": "join_where",
        "RowIndex": "with_row_index",
        "FrameCast": "cast",
        "FrameGather": "gather",
        "FilteredFields": "drop rename",
        "MergeRuns": "merge_sorted",
        "Product": "product",
        "Reduction": "sum mean count min max",
        "Moments": "std var",
        "Logical": "null_count",
        "Fused": "fill_null fill_nan",
        "Window": "shift",
        "Quantile": "median quantile",
        "Host": "sink_csv sink_parquet clear insert_column map_batches",
    },
    "LazyGroupBy": {
        "Host": "map_groups",
        "GroupEdges": "head tail",
        "GroupedQuantile": "median quantile",
        "Region": "agg",
        "Reduction": "len sum mean min max",
        "Ordered": "first last",
        "Distinct": "n_unique",
    },
    "Expr": {
        "Host": "map_batches map_elements rolling_map implode",
        "TimeDecay": "ewm_mean_by ewm_sum_by",
        "Digest": "approx_quantile",
        "Plan": "__init__ alias name pipe arr bin cat dt list str struct",
        "Predicate": (
            "__eq__ __ne__ __lt__ __le__ __gt__ __ge__ eq ne eq_missing ne_missing "
            "__and__ __or__ __invert__ and_ or_ not_ is_null is_not_null is_between is_in "
            "is_nan is_not_nan is_finite is_infinite"
        ),
        "Fused": (
            "__add__ __radd__ __sub__ __rsub__ __mul__ __rmul__ __truediv__ "
            "__rtruediv__ __floordiv__ __rfloordiv__ __mod__ __rmod__ __neg__ "
            "abs cast sign ceil floor truncate round clip clip_min clip_max fill_nan fill_null"
        ),
        "Projection": "sqrt cbrt cot exp log sin cos tan arcsin arccos arctan tanh sinh cosh arcsinh arccosh arctanh log1p log10 degrees radians",
        "Reduction": "sum count mean min max",
        "Logical": "len any all null_count has_nulls",
        "Ordered": "first last any_value arg_min arg_max",
        "SequenceFilter": "filter drop_nulls drop_nans",
        "SequencePage": "head tail slice",
        "Product": "product",
        "RunningProduct": "cum_prod",
        "ReverseShift": "__rlshift__ __rrshift__",
        "TimeRank": "rolling_rank_by",
        "Distinct": "n_unique unique unique_counts mode",
        "Moments": "std var",
        "Partition": "over",
        "Replace": "replace replace_strict",
        "Sample": "sample shuffle",
        "Close": "is_close",
        "Relative": "pct_change",
        "Expand": "explode",
        "Higher": "skew kurtosis",
        "RollingHigher": "rolling_skew rolling_kurtosis",
        "Coordinate": "interpolate_by",
        "TimeExpression": "rolling",
        "RepeatValues": "repeat_by",
        "NanExtrema": "nan_min nan_max",
        "Runs": "rle rle_id",
        "Frequency": "value_counts",
        "Insertion": "search_sorted",
        "AppendConstant": "extend_constant",
        "EntropySum": "entropy",
        "Weighted": "ewm_mean ewm_sum ewm_var ewm_std",
        "Sketch": "approx_n_unique",
        "ValueHash": "hash",
        "QuantileBins": "qcut",
        "Gather": "gather get",
        "Power": "pow __pow__ __rpow__",
        "Interpolation": "interpolate",
        "Histogram": "hist",
        "Intervals": "cut bin_intervals",
        "TimeWindow": "rolling_sum_by rolling_mean_by rolling_min_by rolling_max_by rolling_std_by rolling_var_by",
        "TimeQuantile": "rolling_quantile_by rolling_median_by",
        "Reverse": "reverse",
        "Window": "rolling_mean rolling_sum rolling_var rolling_std rolling_min rolling_max cum_count cum_sum cum_min cum_max diff shift rank forward_fill backward_fill",
        "Quantile": "median quantile",
        "LocalOrder": "rolling_median rolling_quantile rolling_rank peak_max peak_min",
        "BitMask": (
            "__lshift__ __rshift__ shift_left shift_right "
            "__xor__ __rxor__ xor __rand__ __ror__"
        ),
        "BitReduction": "bitwise_and bitwise_or bitwise_xor",
        "BitCount": (
            "bitwise_count_ones bitwise_count_zeros bitwise_leading_zeros "
            "bitwise_trailing_zeros bitwise_leading_ones bitwise_trailing_ones"
        ),
        "Order": "sort arg_sort sort_by top_k bottom_k top_k_by bottom_k_by min_by max_by",
        "Mask": "is_duplicated is_unique is_first_distinct is_last_distinct",
    },
    "DtNamespace": {
        "ReplaceDate": "replace",
        "Localize": "replace_time_zone",
        "FixedOffset": "offset_by",
        "WeekdayOffset": "add_business_days",
        "BuildStamp": "combine",
        "DateFormat": "strftime to_string",
        "Business": "is_business_day",
        "Epoch": "epoch timestamp",
        "Buckets": "round truncate",
        "Host": "convert_time_zone with_time_unit",
        "Duration": (
            "total total_days total_hours total_minutes total_seconds "
            "total_milliseconds total_microseconds total_nanoseconds"
        ),
        "Calendar": (
            "year month day quarter weekday hour minute second week iso_year "
            "ordinal_day century millennium days_in_month is_leap_year date time "
            "millisecond microsecond nanosecond month_start month_end"
        ),
    },
    "ListNamespace": {
        "ListWidth": "to_array",
        "NestedJoin": "join",
        "NestedFields": "to_struct",
        "ListConcat": "concat",
        "NestedSets": "set_union set_difference set_intersection set_symmetric_difference",
        "NestedGather": "gather",
        "SampleElements": "sample",
        "ElementPredicate": "eval filter agg",
        "CompactDistinct": "unique", "Expand": "explode", "ListItem": "item", "ListDiff": "diff", "NestedDistinct": "n_unique", "NestedOrder": "sort", "NestedMedian": "median", "ListCompact": "drop_nulls", "ListShift": "shift", "ListSlice": "slice head tail gather_every", "Positions": "len get first last", "NestedBool": "any all", "NestedInt": "min max arg_min arg_max sum mean", "NestedSearch": "contains count_matches", "NestedMoments": "std var", "ChildReverse": "reverse"},
    "ArrNamespace": {
        "Host": "to_list",
        "NestedJoin": "join",
        "NestedFields": "to_struct",
        "CompactDistinct": "unique", "Expand": "explode", "ListShift": "shift", "NestedDistinct": "n_unique", "NestedOrder": "sort", "NestedMedian": "median", "Dot": "dot", "Positions": "len get first last", "NestedBool": "any all", "NestedInt": "min max arg_min arg_max sum mean", "NestedSearch": "contains count_matches", "NestedMoments": "std var", "ChildReverse": "reverse"},
    "StructNamespace": {
        "EncodeRecord": "json_encode",
        "BuildRecord": "rename_fields",
        "UpdateRecord": "with_fields",
        "StructField": "field unnest"},
    "StrNamespace": {
        "ParseDecimal": "to_decimal",
        "JsonInteger": "json_decode",
        "JsonPath": "json_path_match",
        "Capture": "extract_groups",
        "Normalize": "normalize",
        "MultiPattern": "replace_many",
        "RegexEscape": "escape_regex",
        "SplitText": "split",
        "SplitFields": "split_exact splitn",
        "TitleText": "to_titlecase",
        "JoinText": "join",
        "ExtractLiteral": "extract extract_all",
        "Slices": "slice head tail",
        "Trim": "strip_prefix strip_suffix strip_chars strip_chars_start strip_chars_end",
        "Hex": "encode decode",
        "TextReverse": "reverse",
        "LiteralReplace": "replace replace_all",
        "Pad": "pad_start pad_end zfill",
        "ParseInt": "to_integer",
        "ParseDate": "to_date strptime",
        "ParseTime": "to_time",
        "ParseDatetime": "to_datetime",
        "Like": "like",
        "Text": "len_chars len_bytes starts_with ends_with contains contains_any find count_matches to_uppercase to_lowercase"
    },
    "BinNamespace": {"Hex": "encode decode", "Slices": "slice head tail", "Text": "size starts_with ends_with contains get"},
    "CatNamespace": {"Observed": "get_categories", "Codes": "physical", "Slices": "slice", "Text": "starts_with ends_with len_chars len_bytes"},
    "dataframe": {
        "BuildRecord": "as_struct",
        "UpdateRecord": "field",
        "FourQuadrant": "arctan2",
        "FormatPair": "format",
        "GroupLevels": "grouping grouping_id",
        "ElementPredicate": "element",
        "ListConcat": "concat_list",
        "ListPair": "list",
        "DateFields": "date",
        "Clock": "time datetime",
        "BuildDuration": "duration",
        "RowPosition": "int_range",
        "Concat": "concat_str",
        "Plan": "all first last nth by_dtype exclude columns col lit null sql",
        "Host": (
            "concat scan_csv scan_parquet scan_ipc scan_ndjson new_series from_dict "
            "from_dicts date_range datetime_range generate_temporary_column_name "
            "is_ordered_categorical memory_limit memory_usage set_memory_limit "
            "export_dlpack export_arrow export_arrow_series from_arrow import_arrow import_arrow_series "
            "read_csv to_csv_string write_csv parquet_backend_version parquet_library_candidates "
            "parquet_row_group_statistics read_parquet write_parquet write_geoparquet "
            "read_ipc read_ipc_stream read_ipc_schema write_ipc write_ipc_stream "
            "from_wkb to_wkb geometry_type crs bounding_box total_bounds read_geojson "
            "from_geojson read_shapefile read_json read_ndjson write_json write_ndjson"
        ),
        "Reduction": "min max mean sum",
        "Quantile": "median",
        "Horizontal": "sum_horizontal mean_horizontal min_horizontal max_horizontal any_horizontal all_horizontal",
        "Vector": (
            "array_inner_product array_distance array_cosine_similarity "
            "list_inner_product list_distance list_cosine_similarity"
        ),
        "Paired": "corr cov",
        "RollingPair": "rolling_corr rolling_cov",
        "Business": "business_day_count",
        "Fused": "when coalesce",
        "Logical": "len",
    },
    "DataFrame": {"Plan": "lazy"},
}

DEFAULTS = {
    "Plan": "selectors dtypes NameNamespace",
    "Fused": "When Then",
    "Eager": (
        "DataFrame GroupBy GroupingSets TimeGroupBy Series SeriesArr SeriesBin "
        "SeriesCat SeriesDt SeriesList SeriesStr SeriesStruct"
    ),
    "Host": (
        "AnyValue ArrowArray ArrowSchema BoolColumn Column ColumnIterator CsvBuffer "
        "CsvField CsvOptions CsvSchema DataType FeatureMatrix Field GeometryBounds GroupIndices "
        "ListColumn NamedRowIterator RowIterator RowView Schema SliceIterator "
        "StringBuilder StringColumn StructColumn"
    ),
    "Unmatched": (
        "dataframe Expr LazyFrame LazyGroupBy LazyGroupingSets LazyTimeGroupBy "
        "ArrNamespace BinNamespace CatNamespace DtNamespace ListNamespace "
        "StrNamespace StructNamespace"
    ),
}

ROUTES = {
    "WidenConcat": "Single-column Int32 with Int64, in either order. Device widening for at most 1,048,576 rows, host concatenation. Same-type append stays on the host.",
    "FrameUnpack": "One struct column with physical Int32 fields. Metal intersects the parent and child masks. The host preserves surrounding columns.",
    "TimeDecay": "Float32 with Date or Datetime clocks up to 16,384 rows. Stable Metal ordering when needed, fixed elapsed decay factors on the host, and device recurrence.",
    "Digest": "Int32 input up to 65,536 rows. Metal sorts batches of 800 valid values. Host t-digest compression, interpolation and rounding return Int32. Parallel CPU sketches may differ within the published rank bound.",
    "ListWidth": "Int32 lists with lengths matching the requested array width on valid rows. At most 1,048,576 output slots.",
    "ReplaceDate": "Replace one year, month or day on Date with an integer literal. Invalid dates and computed replacements decline.",
    "Localize": "Replace or remove Datetime zones using bounded transitions for fixed offsets, UTC and named region/city zones. Gap and fold handling uses the requested policy. Metadata-only changes can stay on the host.",
    "ParseDecimal": "Plain decimals on raw string storage. Up to 18 scaled digits, with host syntax checks and widening to Decimal(38, scale).",
    "JsonInteger": "Explicit Int64 output from integer tokens of up to 18 digits and optional minus sign. General JSON syntax stays on CPU.",
    "JsonPath": "Single $.identifier lookup in unescaped flat JSON objects. Host validation and device byte-range selection. At most 4 KiB per row, 16 MiB total.",
    "Capture": "One unnamed literal capture in a nonempty literal pattern. Metal locates matches. The host constructs a nullable struct.",
    "Normalize": "NFD for strings containing only U+0000 through U+00FF, U+0130 and U+4E00 through U+9FFF. NFC also accepts single marks on ASCII letters composing to Latin-1 or U+0130. Device transformation and host compaction, without general combining-mark reordering.",
    "EncodeRecord": "One or two Int32 fields with short, unescaped printable ASCII keys. Device formatting into 96-byte slots with host compaction.",
    "BuildRecord": "Pack two supported Float32 feature projections on the host in field order, with optional renaming. Metal computes the features.",
    "UpdateRecord": "Add one Int32 literal to a named Int32 field on the device. The host preserves parent validity and untouched fields.",
    "Host": "Storage, I/O, iteration, configuration or a host operation. A later region may run on Metal.",
    "Eager": "No Metal engine argument here. Look for the corresponding lazy expression before assuming a capability gap.",
    "Plan": "Builds or inspects a query, name or type. No device work implied.",
    "Dispatch": "Can request the provider. Actual execution is per region, including under forced execution.",
    "Region": "Groups expressions. Independent select and with_columns outputs can combine supported Float64 programs, casts, text and date features. Every output must be supported.",
    "Filter": "Native numeric predicates, supported Boolean forms and bounded Float32 NaN removal with nulls retained. Standalone comparisons of bounded Float64 expressions, including is_close, can filter flat payloads one tile at a time. Row gathering can finish on the host. Text or binary matches can combine with numeric comparisons and null tests in one device selection for direct Int32, Int64 or Float32 summaries.",
    "Predicate": "Inside a matched predicate program. Numeric types, literal bounds, null semantics and operand counts matter. Integer AND, OR and complement also allow direct projections. Default Int64 masks use the common integer type. A computed Float64 projection or standalone filter can end with one total-order comparison. Float64 inputs and computed expressions also support is_nan, is_not_nan, is_finite and is_infinite.",
    "Projection": "Approximate Float64 log, log(base), log10 and log1p with optional absolute value and negation on either side, native Float64 sqrt, including within the bounded arithmetic program, and Float32 sqrt, cbrt, guarded cotangent, exp, natural, binary or decimal log, log1p, hyperbolic and inverse hyperbolic functions, degrees, radians and inverse trig and range-checked sin, cos or tan in an eligible materialized projection. Explicit log bases must be distinct from one before conversion and in the positive normal Float32 range. Bases rounding to one retain CPU infinity and NaN behavior. Exceptional inputs can require checked CPU evaluation.",
    "Fused": "A value inside a supported aggregate or conditional. Selected single-source Float32 expressions also materialize. Direct Float64 column addition, subtraction, multiplication, division, negation, abs, sign, floor, ceil, truncate and zero-place round use integer bit operations on Metal. One Float64 expression can combine up to two columns with scalar literals within the 31-node and eight-value limits. Direct numeric casts between Int32, Int64 and Float32 have a separate projection route.",
    "Reduction": "Compatible numeric outputs or native and dictionary groups. One or two plain UTF-8 keys can use host label encoding before the Metal group scan. Direct counts can share the mixed-type validity scan. Direct Float64 summaries share extrema, positions, counts and totals across up to four inputs. Filtered and computed summaries support two Float64 columns and up to four distinct measures. Order-sensitive totals trigger CPU replay.",
    "Logical": "Supported Boolean or validity counts. Direct mixed-type counts and filters on nullness can combine up to 16 validity inputs, including parent rows of nested columns. Up to 16 supported text, binary or native predicate results can feed that mask together. Float64 summaries distinguish selected rows, valid measures and null measures, including after a filter. Null policy and column representation matter.",
    "Ordered": "First/last and positions, including supported drop-null compositions and direct column ordering. Includes binary64 comparison and positions within filtered Float64 summaries.",
    "Distinct": "Exact distinct counts or a stable sort of eligible key columns for frame deduplication, unique values, first-appearance frequencies and all modes. One UTF-8 subset key supports first-occurrence frame deduplication in input order.",
    "Moments": "Native variance and standard deviation with CPU adjudication when required. Direct Int32, Int64 and Float32 measures can use bounded windows with mixed filters or a finite budget.",
    "Order": "Eligible numeric, temporal or Boolean ticket sort, direct payload selection on column keys, single-key min_by or max_by, or bounded filtered Top-K. Preserve the original row on ties. With a device limit, general sorts can merge runs of mixed, fragmented keys on the host.",
    "Join": "Direct frame equality joins including same-width Int8 and Int16 keys, single-key and tuple semi/anti joins on supported native, dictionary and plain UTF-8 keys with host label encoding for plain text, or an as-of search over signed or unsigned integers through 64 bits, Float16, Float32, Float64 or supported temporal keys with optional scalar groups, host indexing for unsorted or nullable inputs and Metal matching. See the shape matrix.",
    "GroupEdges": "Stable Metal ticket sort followed by host selection in group encounter order for direct group head and tail.",
    "Partition": "Stable GPU sort by partition and optional order keys. Host scatter for direct first, last, length, count and cumulative count windows.",
    "Window": "Eligible integer rolling sums and means, unweighted Float16, Float32 and Float64 sums and means including multi-level frames, short Int32 variances and standard deviations, unweighted native numeric extrema including floating-point, decimal and 128-bit integer values, prefixes and differences, numeric shifts with an optional scalar literal, nonzero null-skipping shifts on Int32, Int64 or Float32, frame mean fill on a selected Int32 column, directional null fills on flat fields, or direct average, min, max, dense or ordinal ranks.",
    "Mask": "Stable GPU tickets and CPU equality produce duplicate or unique masks on eligible key tuples. First and last distinct use one expression key.",
    "Buckets": "Fixed periods and positive calendar months on Date or zone-free Datetime. Zoned truncate and round use bounded local intervals up to 366 days or 12 months. Whole weeks align to Monday. Calendar rounding shifts by 14 days per month before truncating.",
    "Epoch": "Direct UTC epoch or timestamp from Date or Datetime. Negative fractions round down. The host checks scale overflow. Zoned input keeps the UTC instant.",
    "Duration": "One native Duration projection to whole units from days through nanoseconds. Negative results truncate toward zero.",
    "LocalOrder": "Int32 peak comparisons. Unweighted fixed windows support native numeric medians, quantiles and ranks. Ranks also accept Boolean and temporal values. Metal selects the endpoints or tie interval locally through 32 rows or with wider Int32 kernels and indexes. The host interpolates and resolves seeded random ties. Indexed dense ranks support at most 715,827,882 rows.",
    "Calendar": "One calendar field on Date or Datetime, clock components on Time or Datetime, or the date or time part of a timestamp. Zoned extraction uses the local UTC offset from a bounded transition table. Zoned month boundaries also use the original daylight saving when localizing the result.",
    "BitMask": "One integer projection. Shifts require a nonnegative literal on the right. Masks accept a matching-width literal or Int64 on either side when the common width is at most 64 bits.",
    "BitReduction": "One native integer column. The host combines bounded GPU partials and returns null when no valid lane contributes.",
    "BitCount": "One direct projection of a bit-count expression on native signed or unsigned integer widths 8 through 64. Output is UInt32. Nulls and sliced validity are preserved.",
    "Horizontal": "Two matched Int32 or Int64 inputs for row-wise sum/min/max, two Int32 inputs for mean, or two Boolean inputs for any/all. Null policy follows the operator.",
    "SequenceFilter": "One direct column with a supported row predicate or null removal. Float32 drop_nans retains null rows. Host payload gathering remains possible.",
    "SequencePage": "Single direct head, tail or slice over supported row payloads, optionally after admitted filters. Mixed-length projections are excluded.",
    "Product": "Int32 or Int64 reductions. Metal run summaries are checked and merged on the host. Ambiguous signed boundaries or overflow require CPU replay.",
    "RunningProduct": "Int32 or Int64 to Int64, forward and reverse. Up to 65,536 rows per tile with ordered overflow checks.",
    "ReverseShift": "Bare integer on the left and an integer count column through 64 bits on the right. Int64 result. Explicit typed literals are excluded.",
    "TimeRank": "Sorted Date or Datetime clock including named zones, with right or both closure. Numeric, Boolean and temporal values support average, min, max, dense and seeded random ranks. The CPU uses the device tie interval for seeded draws. Indexed dense ranks support at most 715,827,882 rows.",
    "ListCompact": "Direct List(Int32) child null removal. Device counts and stable scatter with host parent offsets. Native non-repeating storage only.",
    "ListShift": "Direct List(Int32) or Array(Int32) signed shifts. Sliced bitmaps are supported. Chunked, repeated or composed input is excluded.",
    "Like": "UTF-8 SQL LIKE on native offsets and bytes with patterns up to 128 bytes. Excludes views and dictionary storage.",
    "ParseTime": "Empty format only, including strptime targeting Time. Hours and minutes, optional seconds and up to nine fractional digits. CPU strict diagnostic.",
    "Close": "Two direct unchunked Int32 or Float32 columns of the same dtype. Host Float64 comparison handles exceptional inputs and ambiguous tolerance boundaries for these dtypes. Native Float64 columns and supported expressions can instead use binary64 comparisons on Metal, including sliced and chunked inputs.",
    "FrameExpand": "One list or array column. GPU expands child and parent positions, then the host gathers supported sibling columns in source order.",
    "BuildDuration": "Direct Int32 fields and integer defaults with checked overflow. Host validates the full sum and device constructs ms, us or ns ticks in bounded batches.",
    "Branches": "Literal UTF-8 arms selected by a single Boolean column or an Int32 comparison to a literal.",
    "FrameFill": "Frame fill with one literal string on selected raw UTF-8 columns, including a selector resolving to supported columns.",
    "RollingHigher": "One signed or unsigned 8, 16 or 32-bit integer column, up to 128 rows per centered or trailing window across chunks. GPU tile sums and Float64 host correction.",
    "Unpivot": "Int32 index fields expanded by GPU, compatible numeric measures shared on host. At most 32 indices, 256 measures, 1,048,576 output rows and 64 MiB of index payload.",
    "CompactDistinct": "Int32 lists or arrays up to 64 children per row. Stable device compaction retains one null child and produces List(Int32).",
    "Coordinate": "Interpolate numeric values with a sorted non-null Int32 or Int64 axis. Device finds both neighbors and the host computes the Float64 result.",
    "NumberLabels": "Direct strict Int32 to UTF-8 lookup. Device produces codes and host assembles labels, up to one million rows and 64 MiB estimated output.",
    "RepeatValues": "Direct Int32 or Int64 source with literal or Int32 counts. Host checks list offsets and GPU expands at most 1,048,576 children.",
    "TimeExpression": "One direct rolling aggregate over a sorted Date or Datetime clock. Trailing and offset windows accept the frame range reducers.",
    "TimeFrame": "Rolling frames can use offsets, zoned clocks and stable host ordering within up to eight non-null Int32 groups. Validity counts include numeric and temporal measures plus ungrouped String and Binary. The range path accepts up to 16 direct measures including Int8/16/32/64 and UInt8/16/32/64 sums, means or extrema, temporal extrema, first positions of integer and temporal extrema, and packed Boolean any, all, sum, mean, extrema and counts, up to 65,536 rows per group. Overlapping Boolean summaries, counts and integer sums or means can share Metal prefix scans with host finishing. Overlapping integer or temporal extrema and their first positions can reuse aligned Metal reductions with host merging.",
    "Expand": "Direct explode projection for one list or array. At most 1,048,576 parents and as many physical Int32, Int64 or Float32 children. GPU span scan, ticket generation and typed gather.",
    "Higher": "One signed or unsigned 8, 16 or 32-bit integer column. Metal returns exact tile power sums. The host merges Float64 central moments and applies sample corrections. Rounding can differ from a sequential reduction.",
    "Clock": "Direct Int32 fields and integer defaults, with host validity and range checks. Nanosecond Time or naive Datetime in ms, us or ns.",
    "RowPosition": "Stable Metal sort and host scatter for int_range(len()).over(order_by=...) and ordered frame row indexes. Requires unit step starting at zero and global mapping back to input order.",
    "Concat": "Two native UTF-8 columns. Host sizes output and handles validity. Metal assembles at most 64 MiB of output from up to one million rows.",
    "ShiftText": "Single raw UTF-8 column with literal fill. At most one million rows, 64 MiB input and output each and 1 MiB fill. No ignore_nulls.",
    "OrderedDistinct": "Ordered frame unique with first or last winners. Stable Metal sort by subset and order keys, host subset equality and survivor selection.",
    "Relative": "Direct Int32 or Int64 percentage change over one native column. Checked Metal lag and subtraction, then host Float64 division.",
    "DateFormat": "Date to fixed-width UTF-8. Supports the default ISO format, literals, %%, %Y, %y, %m, %d, %e, %j and %u. Up to 128 format bytes and years 0000 through 9999.",
    "DateFields": "Date constructor on three native Int32 columns. Host field and null validation, device conversion to days.",
    "Cross": "Two direct native Int32 frames. At most 1,000,000 output rows and 64 MiB of payload. Metal derives source positions while gathering each output.",
    "ListItem": "Singleton rows in one physical list chunk. Metal checks cardinality and the host gathers selected children. Empty input rows follow allow_empty.",
    "ListDiff": "Direct native unchunked Int32 lists. Signed lag within each parent with checked Int32 subtraction.",
    "NestedMedian": "Direct Int32 lists and arrays up to 64 children. Metal selects middle values and the host divides the exact sum in Float64.",
    "OrderKeys": "Lexicographic min_by and max_by over a list of direct sortable column names or plain column expressions. First matching payload wins, including nulls.",
    "FilteredFields": "After an admitted filter, retain selected columns or project aliases. Name resolution stays on the host. A standalone drop or rename needs no kernel.",
    "MergeRuns": "Two nonempty sorted frames, one matching native integer key, stable nulls-first ordering, forced placement. Host order check and payload gathering with Metal merge tickets.",
    "Sample": "Seeded direct sampling and shuffling. The CPU sampler chooses indices and Metal gathers admitted native values. Up to 65,536 output rows.",
    "NanExtrema": "NaN-propagating extrema on direct Float32 and direct or computed Float64 measures. A Float32 signed zero tie can require CPU adjudication.",
    "NestedDistinct": "Direct Int32 list or array distinct counts including child nulls, up to 64 children per row.",
    "NestedOrder": "Direct Int32 list or array sort. Up to 64 children per row. Ascending or descending with independent null placement.",
    "ParseDatetime": "ISO Datetime, empty format, no target time zone, ms, us or ns precision. Explicit UTC offsets are applied. CPU strict diagnostic.",
    "TextFill": "Direct UTF-8 literal null fill. Up to 1 MiB per literal and 64 MiB worst-case added bytes. Native storage and bounded copy windows.",
    "TextMapping": "Direct UTF-8 replacement with string output or strict Int64 codes, including literal defaults. At most 256 literal entries, 64 KiB of mapping bytes and 4 KiB per output. GPU matching with host assembly.",
    "FrameGather": "Frame columns of Int32, Int64 or Float32 gathered by Int32 or Int64 indices. Each source column and one index tile must fit.",
    "TimeQuantile": "Median and quantile over fixed or calendar periods on sorted Date or Datetime clocks, including named zones, with native numeric values. Metal selects locally through 32 rows and uses the index for wider spans. Host interpolation follows the input precision.",
    "Power": "Direct checked Int32 and Int64 powers. Same-width inputs or representable integer literals. Negative exponents and overflow require CPU diagnostics.",
    "ListSlice": "Contiguous List(Int32) children. The host computes output offsets, Metal selects child positions, values and validity. Positive steps must fit UInt32.",
    "ParseDate": "ISO Date with empty format. For strptime targeting Time or Datetime see ParseTime or ParseDatetime. Four through six year digits with an optional sign. Strict diagnostics use the CPU parser on the first failed row.",
    "ParseInt": "Signed Int64 strings with ASCII digits in base 2 through 36. Byte-bounded windows over raw UTF-8 offsets and payloads. Invalid strings raise in strict mode or yield null.",
    "RowIndex": "Direct frame scan with a fresh name and representable Int64 offset and final index. Payloads are reused on the host.",
    "FrameCast": "Direct non-identity casts between Int32, Int64, Float32 and Float64 in independent feature projections. Strict conversion faults trigger CPU error handling.",
    "Gather": "Direct Int32 or Int64 source with an Int32, Int64 or UInt32 index column. The source must fit. Also supports scalar positions and up to 4,096 literal indices. Computed indices are excluded.",
    "Interpolation": "Nearest or linear on one Int32 column. Device scans find valid neighbors. CPU finishes linear interpolation in Float64.",
    "Pad": "Direct UTF-8 start, end and zero padding. The device counts code points and identifies a sign. Host assembly is limited to 64 MiB of projected growth.",
    "Inequality": "A single inequality on matching Int32 or Int64 keys. The optimizer must produce a range join with ascending valid points. The host gathers matching payloads after the device finds boundaries.",
    "Histogram": "Direct Int32 histogram with one to 256 bins. Bounds and breakpoints are computed on the host. Counting uses integer thresholds and shared counters across windows.",
    "Intervals": "Direct Int32 input with up to 4,096 finite, increasing breaks. Device bin indices and CPU labels, ordered enums or breakpoint structs.",
    "TimeWindow": "Sorted, non-null Date or Datetime clock including named zones. Calendar starts follow CPU wall-clock rules. Native numeric minima and maxima can use tiled segment trees. Int32 sums, means, variance and standard deviation support up to 65,536 rows and 4,096 rows per window.",
    "ChildReverse": "Reverse native contiguous Int32 list or array children, with rebased row boundaries and a device position search per output child.",
    "Observed": "Observed labels for a stable categorical or enum dictionary with up to 65,536 codes. Metal computes first positions, then the host orders and decodes present labels.",
    "Codes": "Comparison of categorical or enum physical codes with an Int64 literal. Reading the physical view alone is a host metadata operation.",
    "Frequency": "One direct integer column, including null. Device sort, then host group counting, optional frequency order and Float64 normalization.",
    "Insertion": "Sorted Int32 or Int64 with a matching query column, null or representable integer literal. Raw UTF-8 accepts a literal or matching column, up to 1,048,576 sorted rows and a 64 MiB packed arena.",
    "DynamicTime": "Sorted Date or Datetime, optionally partitioned by up to eight non-null Int32 keys. Fixed and calendar periods accept separate stride, offset, closure and label. Calendar ranges require a single stride family and at most 65,536 visited periods. Elapsed intervals align the first local boundary and advance by fixed ticks. Host forms labels and Metal reduces peers or ranges. Validity counts include numeric and temporal measures plus ungrouped String and Binary. Direct Int8/16/32/64 and UInt8/16/32/64 sums and means, with Int128 finishing for Int64 and UInt64. Extrema and their first positions cover these integers, Date, Datetime, Duration and Time. Ticks stay in the original unit and timezone. Boolean any, all, sum, mean, extrema and counts share packed reductions. Dynamic windows allow up to 65,536 rows and nonempty windows per group. Overlapping Boolean summaries, counts and integer sums or means can share Metal prefix scans with host finishing. Overlapping integer or temporal extrema and their first positions can reuse aligned Metal reductions with host merging.",
    "AppendConstant": "Extend an Int32 column with a literal or null, or a raw UTF-8 column with a string literal up to 16 MiB of output. At most 1,048,576 output rows.",
    "EntropySum": "Up to 1,048,576 nonnegative Int32 rows. Metal computes partial sums for normalization or a positive-row bitmap for raw entropy. Host logarithms use Float64.",
    "Overwrite": "Positional left update on two matching Int32 schemas. Supports either null overwrite policy, up to 64 columns and 8,000,000 cells. For a single Int32 key and payload, a host lookup maps unique right keys to device row selections.",
    "Sketch": "Direct Int32 approximate cardinality. Device computes each register and rank. The existing host sketch combines the results.",
    "ValueHash": "Hash direct Int32 values, including nulls, with a scalar seed. Computed operands decline.",
    "QuantileBins": "Up to 64 host-computed quantiles over 65,536 Int32 values. Device assigns bin codes with exact integer thresholds.",
    "WeekdayOffset": "Date and Int64 columns within Int32 bounds. Monday to Friday, forward or backward roll, no holidays.",
    "SampleElements": "Seeded fixed-size samples of Int32 lists. Host draws, device child gather, 1,048,576 total possible draws.",
    "SplitFields": "One ASCII delimiter. Metal marks matching bytes and the host builds up to 16 struct fields, including inclusive splits and final unsplit suffixes.",
    "TitleText": "Raw ASCII strings with a case boundary at every nonletter. Other inputs require Unicode handling on the host.",
    "JoinText": "Aggregate a single UTF-8 chunk with a delimiter and skip nulls. Up to 65,536 rows and 8 MiB of output. Host sizes, device fills.",
    "ExtractLiteral": "Literal whole matches and compiled regex programs through 64 instructions. Metal finds the first selected capture or every non-overlapping whole match. The host assembles String or List output.",
    "FormatPair": "Two raw UTF-8 columns and a template with two placeholders. Includes fixed prefix, separator and suffix.",
    "Weighted": "Unpartitioned Float32 exponential mean, sum, variance or standard deviation. One serial device recurrence across at most 16,384 rows, including null gaps.",
    "BuildStamp": "One Date and one Time column, producing naive timestamps in milliseconds, microseconds or nanoseconds with host range checks.",
    "GroupLevels": "Up to four grouping sets on one or two Int32 keys and one direct Int32 count or sum. Host assembles grouping markers, output columns and subtotal nulls.",
    "PivotFirst": "One Int32 index, pivot key and payload with explicit first aggregation. Host resolves cells for device gather through 32 labels and 262,144 rows.",
    "GridDays": "Daily Date grid with sorted unique dates per group and one Int32 payload. Optionally group by a non-null Int32 key with maintain_order=True. Device finds source rows over at most 65,536 days.",
    "NestedFields": "Project up to 32 named fields over contiguous Int32 list or array children. GPU gathers the element at each requested position.",
    "ElementPredicate": "Int32 list compared with a literal using greater-than in eval or filter. Direct element aggregation can lower to existing bounded list reductions, including sum.",
    "RegexEscape": "Raw UTF-8 literal escaping. Metal emits two slots per input byte and the host compacts the result.",
    "FourQuadrant": "Two direct Float32 columns. Bounded-ratio device angles with host handling for axes, nonfinite inputs and extreme exponents.",
    "FixedOffset": "Single physical Date or naive Datetime column with a fixed offset. Host range checks precede device tick arithmetic.",
    "StructField": "Select one or more physical Int32 fields from a nullable struct or expand all its Int32 fields. Metal intersects parent and child validity. Host copies values.",
    "MultiPattern": "Up to 32 case-sensitive UTF-8 literal patterns with either priority. Device finds matches and host assembles at most 1 MiB per window.",
    "SplitText": "Direct UTF-8 split. The ASCII fast path marks one-byte delimiters. Bounded regex programs cover inclusive, multibyte and regex separators, including empty regex code point splits. The host builds lists.",
    "ListPair": "Two direct Int32 or two List(Int32) columns. Each operand becomes one element, including nulls. At most 1,048,576 rows and 4,194,304 stored leaf values across both inputs.",
    "ListConcat": "Two direct Int32 lists or scalar columns, up to 1,048,576 parents and 4,194,304 source children. Host prepares offsets and tickets.",
    "NestedJoin": "Join raw UTF-8 children with a literal separator of up to 256 bytes. Metal computes lengths and null status. Host packs at most 64 MiB.",
    "NestedSets": "Paired Int32 lists with at most 64 combined items per row. Device flags membership and duplicates. Host gathers ordered results.",
    "NestedGather": "Int32 list, up to 1,024 literal indices and 4,194,304 source and result children. Host checks strict bounds before device gather.",
    "Business": "Weekday flags for Date or naive Datetime and signed business day counts for aligned Date columns. The CPU corrects for holidays.",
    "TextReverse": "Reverse Unicode scalar order per UTF-8 row in bounded byte windows, preserving the original byte counts.",
    "LiteralReplace": "Direct replacement with up to 256 bytes per argument. The nonempty literal path marks match starts. Bounded regex programs select whole matches and referenced groups on Metal. The host expands templates and assembles strings.",
    "Cardinality": "Count distinct rows on direct sortable keys. A host pass counts adjacent groups in the sorted Metal tickets, including null keys.",
    "GroupedQuantile": "One direct Int32 grouping column and one Int32 median or quantile. Stable device sort followed by host interpolation in encounter order.",
    "Runs": "Consecutive Int32 or Int64 runs. Metal finds the starts in overlapping windows. The host produces labels or length and first-value structs.",
    "Dot": "Two contiguous equal-width arrays of Int32 or Float32 elements with widths up to 4096. Checked product overflow or exceptional Float32 arithmetic can require CPU evaluation.",
    "Trim": "Direct trim of one UTF-8 affix or a set of code points at either or both ends. Literals up to 256 bytes, device bounds and host string assembly.",
    "Hex": "Encode or decode hexadecimal text or bytes in bounded windows, including nullable or strict malformed-input behavior. Standard padded Base64 uses bounded windows for encoding and decoding. Invalid input raises in strict mode or yields null.",
    "Preview": "One head, limit, slice, tail or gather_every after supported row filters. Device selection is windowed. Host ranks select the requested positions before payload gathering.",
    "Reverse": "Direct frame or column reversal with chunked native integers through 64 bits or Float16 and Float32. The device reverses values and validity in bounded windows.",
    "Replace": "For UTF-8 literals see TextMapping. An Int32 replace with at most 32 literal mappings. Strict replacement also needs a scalar literal default and explicit Int32 output.",
    "NestedMoments": "Int32 list or array std and var with nonnegative ddof. Metal accumulates exact sums and squared totals, with a host Float64 finish.",
    "RollingPair": "Two direct Int32 columns and a trailing window. Metal computes exact sums and products up to 1,024 rows per output. Wider windows use device differences and running Int128 totals on the host. The CPU finishes normalization in Float64.",
    "NestedSearch": "Up to 65,536 children per row. Look up or count Int32 or Boolean literals or typed nulls, or UTF-8 literals up to 256 bytes in raw strings. Float64 supports literal membership only.",
    "NestedBool": "Boolean lists or arrays with regular offsets. A GPU lane scans each nonempty child span, skipping null children. Null parents stay null.",
    "NestedInt": "Direct min, max, zero-based first extremum position, Int64 sum or Float64 mean for Int32 child runs of at most 65,536 entries. Sum returns zero for valid empty or all-null runs. Other reductions return null.",
    "Positions": "One direct list or array projection. GPU offsets drive lengths or host child gathers. Strict array bounds are checked before dispatch.",
    "Vector": "Two Float32 array columns or two uniform Float32 lists with matching widths of 1 to 4,096. Parent nulls propagate. No general ragged list or Float64 math.",
    "Slices": "GPU byte bounds for binary and UTF-8 slices. For categories Metal looks up host-computed label bounds. The host assembles the variable-length output.",
    "RowReplace": "Two raw UTF-8 columns with a fixed literal or bounded regex. Pattern and replacement values up to 256 bytes. Metal finds spans and captures. The host expands templates.",
    "RowText": "Two raw UTF-8 columns in a projection or a flat filter. Prefix, suffix, literal containment or regex containment with up to 128 distinct patterns and 4 MiB of programs. At most 65,536 bytes per source row and 256 per pattern.",
    "Text": "Bounded UTF-8 length, literal byte position and non-overlapping match count projections and byte-exact literal filters and Boolean projections including ordering, set membership and literal substring sets with optional ASCII folding. String character/byte lengths return Int64. Binary size in bytes returns UInt32 and indexed byte access returns UInt8. Binary literals and bounded categorical label lengths have separate paths. Lowercase and uppercase match Mojo 1.3 String.lower() and String.upper() across Unicode scalars on plain UTF-8 columns. Title case requires ASCII. Latin NFC supports runs of U+0300 through U+0314 after a supported first composition. Find, count and containment also admit a literal regex with at most one wildcard dot, one greedy plus on a literal scalar or a final repeated literal group such as (ab)+ or (?:ab)+ (256 bytes maximum). One Unicode class with up to 4,096 intervals supports literal surroundings, row anchors, Unicode properties, negation and positive greedy or lazy repeats with explicit bounds through 256. Whole-match predicates, find and count can also use a compiled regex program of up to 64 instructions and 8,192 alphabet intervals without zero-width cycles. Exact literal repetitions up to 256 expanded bytes can also use literal search. Whole exact repetitions of 1 to 16 nonempty literal alternatives use a table of at most 256 bytes and match at most 4,096 bytes. If one arm is a prefix of another, the longest and shortest match lengths can differ by at most 256 bytes. Group extraction, splitting and replacement have separate limits.",
    "Paired": "One repeated Int32 pair for Pearson or covariance outputs. Mixed predicates and finite budgets use bounded windows. CPU combines exact sums before centering.",
    "Quantile": "Direct global numeric median/quantile bundles over 13 native sort widths. Outputs sharing an input reuse a sort. CPU finishes interpolation.",
    "Unmatched": "No dedicated route identified for this operation. CPU work can coexist with accelerated neighbors.",
}

ROUTES["TimeWindow"] += (
    " Floating sums and means also support unordered and chunked non-null clocks."
    " The host orders timestamps and resolves calendar bounds. Metal reduces Float16,"
    " Float32 or Float64 values in binary64 segment tree order."
)


def signature_route(key, route, signature):
    """Exclude overloads that cannot express the candidate shape."""
    if key[0] == "StrNamespace" and key[1] in {
        "starts_with", "ends_with", "contains", "replace", "replace_all",
    } and ": Expr" in signature:
        return "RowReplace" if key[1] in {"replace", "replace_all"} else "RowText"
    if route == "RowIndex" and "order_by:" in signature:
        return "RowPosition"
    if route == "Replace" and "String" in signature:
        if "Dict[Int, String]" in signature:
            return "NumberLabels"
        return "TextMapping"
    if key == ("Expr", "fill_null") and "value: String" in signature:
        return "TextFill"
    if key[0] == "Expr" and route == "Predicate" and (
        "other: String" in signature or "other: List[String]" in signature
    ):
        return "Text"
    if key in {("Expr", "max_by"), ("Expr", "min_by")} and "by: List[" in signature:
        return "OrderKeys"
    if key in {("Expr", "fill_null"), ("LazyFrame", "fill_null")} and "strategy:" in signature:
        return "Window"
    if key in {
        ("Expr", "fill_null"), ("LazyFrame", "fill_null"),
        ("When", "then"), ("Then", "otherwise"),
    } and "value: String" in signature:
        return "FrameFill" if key[0] == "LazyFrame" else "Branches"
    if key == ("LazyFrame", "unique") and "order_by: String" in signature:
        return "OrderedDistinct"
    if key == ("Expr", "over") and "partition_by:" not in signature:
        return "RowPosition"
    if key == ("Expr", "shift") and "fill_value: String" in signature:
        return "ShiftText"
    if key == ("LazyFrame", "join") and "on:" not in signature:
        # The keyless overload requires how="cross".
        return "Cross"
    return route


def inventory(decl):
    table = api.index(decl)
    defaults = {owner: route for route, owners in DEFAULTS.items() for owner in owners.split()}
    overrides = {}
    for owner, rules in RULES.items():
        for route, names in rules.items():
            for name in names.split():
                key = owner, name
                if key in overrides or route not in ROUTES:
                    raise ValueError(f"Ambiguous or unknown route for {key}")
                overrides[key] = route
    items = []
    for name in api.exported_names():
        kind, obj = table[name]
        if kind == "function":
            items.append(("dataframe", obj))
        else:
            items.extend((name, item) for item in api.public_methods(obj))
    for owner in api.MODULES:
        items.extend((owner, f) for f in api.module_functions(decl, owner))
        items.extend((owner, a) for a in api.module_aliases(decl, owner))
    rows = []
    seen = set()
    for owner, item in items:
        key = owner, item["name"]
        if key in seen:
            raise ValueError(f"Duplicate API entry {key}")
        seen.add(key)
        route = overrides.get(key, defaults[owner])
        if "overloads" in item:
            for overload in api.overloads(item):
                signature = overload["signature"]
                rows.append((*key, signature_route(key, route, signature), signature))
        else:
            rows.append((*key, route, "comptime " + item["name"] + " = " + item["value"]))
    if stale := overrides.keys() - seen:
        raise ValueError(f"Stale Metal API rules {sorted(stale)}")
    return sorted(rows)


def review_marker(rows):
    # Summary counts cannot detect changing an argument type or default
    # on an existing overload. Include the exact exported rows in --check.
    serialized = json.dumps(sorted(rows), separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(serialized).hexdigest()
    return f"<!-- Ordered signature and route inventory SHA-256 {digest} -->"


def render(rows):
    counts = Counter(row[2] for row in rows)
    grouped = defaultdict(Counter)
    for owner, name, route, _ in rows:
        grouped[owner, route][name] += 1
    names = len({(owner, name) for owner, name, _, _ in rows})
    lines = [
        "# Metal routes across the public API",
        "",
        review_marker(rows),
        "",
        "Generated by `scripts/metal_api.py` from the CPU package's `mojo doc` metadata.",
        f"Includes {names:,} qualified names and {len(rows):,} signatures or module aliases.",
        "A number in parentheses counts overloads in that route. A name may have several routes.",
        "An operation with a Metal route has a candidate shape. This does not certify every overload,",
        "dtype or execution. Counts below describe the inventory. They cannot predict GPU use.",
        "See the [audit and verification guide](../docs/dev/metal-api.md) and [API signatures](../docs/api.md).",
        "",
        "| Route | Signatures or aliases | Interpretation |",
        "|---|---:|---|",
    ]
    for route, note in ROUTES.items():
        lines.append(f"| {route} | {counts[route]} | {note} |")
    for owner in sorted({o for o, _ in grouped}, key=lambda x: (x.casefold(), x)):
        lines += ["", f"## `{owner}`", ""]
        for route in ROUTES:
            entries = grouped.get((owner, route))
            if entries:
                fields = [f"`{name}`" + (f" ({n})" if n > 1 else "") for name, n in sorted(entries.items())]
                lines += [f"**{route}**", "", ", ".join(fields), ""]
    return "\n".join(lines).rstrip() + "\n"


def check_review(rows, guide):
    if review_marker(rows) not in guide.splitlines():
        raise SystemExit(
            "Public signatures or Metal routes changed. Review the generated "
            "inventory and update the marker and counts in docs/dev/metal-api.md."
        )
    counts = Counter(row[2] for row in rows)
    if counts["Unmatched"]:
        raise SystemExit("Review unmatched operations in the Metal API inventory")
    categories = {key: counts[key] for key in ("Eager", "Host", "Plan", "Dispatch")}
    categories["Planning"] = categories.pop("Plan")
    categories["Conditional"] = len(rows) - sum(categories.values())
    names = len({(owner, name) for owner, name, _, _ in rows})
    if f"{len(rows):,} signatures and aliases across {names:,} qualified names" not in " ".join(guide.split()):
        raise SystemExit("Update the public API totals in docs/dev/metal-api.md")
    for label, count in categories.items():
        if f"| {label} | {count:,} |" not in guide:
            raise SystemExit(f"Update the {label} count in docs/dev/metal-api.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--csv", type=Path, help="Also export one row per signature or alias")
    parser.add_argument(
        "--check", action="store_true",
        help="Check the reviewed guide and any existing local inventory",
    )
    args = parser.parse_args()
    rows = inventory(json.loads(args.metadata.read_text())["decl"])
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("owner", "name", "route", "signature"))
            writer.writerows(rows)
    content = render(rows)
    if args.check:
        check_review(rows, GUIDE.read_text())
        if OUT.exists() and OUT.read_text() != content:
            raise SystemExit("Regenerate build/metal-api-inventory.md with scripts/metal_api.py")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(content)


if __name__ == "__main__":
    main()
