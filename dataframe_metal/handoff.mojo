"""Regions the CPU executor hands to Metal (`LazyFrame._handoff_region`).

A region arrives as a plan over in-memory columns: one scan, the filters
directly above it, and the projection or aggregation the executor offered.
`supports` decides from the plan and the columns' types alone; `execute`
runs an accepted region and returns its columns. A declined region runs
on the CPU in the same query.

Accepted today: native numeric and Boolean/count reductions over bounded
predicate and value programs, globally or with native integer grouping keys.
Int32, Int64, Float32 and Bool predicate inputs retain their physical widths.
Native chunks map in place on Apple silicon. Direct grouped means also read
Float64 bit patterns and accumulate them in input order using integer operations.
"""
from std.memory import bitcast
from dataframe.expr import QCUT, NULL_COUNT
from dataframe.planning.model import AGG
from dataframe._native import METAL_OBJECTS, linked
from max.gpu.host import DeviceBuffer
from std.time import perf_counter_ns

from dataframe.devices import CPUExecutorChoice
from dataframe.execution_settings import is_device_memory_budget_error
from std.memory import ArcPointer
from dataframe.storage.column import Column
from dataframe.dtype import DataType
from dataframe.frame import DataFrame
from dataframe.lazy import LazyFrame
from .calibration import shape_keys, measured_costs
from dataframe.series import Series
from .filter_plan import FilterSum, plan_region, plan_handoff_sum
from .row_selection_layout import row_scan_frame
from .cast_columns import promotion_side, execute_promotion
from .feature_columns import (
    supports_features,
    execute_features,
    _single_feature,
    window_feature,
)
from dataframe.expr import LIST_CONTAINS
from .nested_fields import plan_nested_fields, execute_nested_fields
from .list_positions import plan_list_position, execute_list_position
from .array_metrics_plan import plan_array_metrics
from .array_dot_plan import plan_array_dot
from .array_dot import execute_array_dot
from .array_metrics import execute_array_metrics
from .horizontal_fields import supports_horizontal, execute_horizontal_fields
from .region_plan import normalize_region
from .row_filter_plan import (
    plan_row_filter,
    row_filter_key,
    row_filter_layout_keys,
)
from .row_filter_reduce import execute_row_filter
from .text_split import plan_text_split, execute_text_split
from .join_text import plan_join_text, execute_join_text
from .text_lengths import plan_text_length, execute_text_length
from .row_text import plan_row_text, execute_row_text
from .text_like import plan_text_like, execute_text_like
from .text_fill_null import (
    plan_text_fill_null,
    execute_text_fill_null,
)
from .text_replace import plan_text_replace, execute_text_replace
from .text_recode import plan_text_recode, execute_text_recode
from .parse_decimal import plan_parse_decimal, execute_parse_decimal
from .json_integer import plan_json_integer, execute_json_integer
from .json_member import plan_json_member, json_member_key, execute_json_member
from .string_concat import (
    plan_string_concat,
    string_concat_key,
    execute_string_concat,
)
from .text_branches import plan_text_branch, execute_text_branch
from .text_multiple import plan_text_multiple, execute_text_multiple
from .text_summary import (
    plan_text_summary,
    execute_text_summary,
    text_summary_key,
)
from .utf8_literal_predicate import (
    plan_utf8_filter,
    execute_utf8_filter,
    literal_key,
)
from .topk_plan import plan_topk, topk_key, topk_layout_keys
from .topk_reduce import execute_topk
from .materialize_projection import (
    plan_projection,
    execute_projection,
    projection_key,
)
from .general_sort_plan import (
    plan_general_sort,
    general_sort_key,
    general_sort_layout_keys,
)
from .date_offset import plan_date_offset, execute_date_offset
from .date_parts import plan_date_part, execute_date_part
from .date_format import plan_date_format, execute_date_format
from .date_combine import plan_date_combine, execute_date_combine
from .date_build import plan_date_build, execute_date_build
from .duration_build import plan_duration_build, execute_duration_build
from .time_grid import accepts_time_grid, execute_time_grid
from .interpolate_by import plan_interpolate_by, execute_interpolate_by
from .value_counts import (
    plan_value_counts,
    execute_value_counts,
    value_counts_key,
)
from .business_days_plan import plan_business_day
from .business_days import execute_business_day
from .central_stats import plan_central, execute_central
from .histogram import plan_histogram, execute_histogram
from .seen_categories import plan_seen_categories, execute_seen_categories
from .category_codes import (
    plan_category_code_compare,
    execute_category_code_compare,
)
from .row_index import plan_row_index, execute_row_index
from .text_integer import plan_text_integer, execute_text_integer
from .gather_values import (
    plan_gather_values,
    execute_gather_values,
    accepts_frame_gather,
    execute_frame_gather,
)
from .repeat_values import plan_repeat, execute_repeat
from .list_sample import plan_list_sample, execute_list_sample
from .list_explode import plan_list_explode, execute_list_explode
from .time_buckets import plan_time_bucket, execute_time_bucket, time_bucket_key
from .replace_maps import plan_replace_map, execute_replace_map, replace_map_key
from .number_labels import (
    plan_number_labels,
    number_labels_key,
    execute_number_labels,
)
from .grouped_quantiles import (
    plan_grouped_quantile,
    execute_grouped_quantile,
    grouped_quantile_key,
)
from .general_sort_reduce import execute_general_sort
from .merge_ordered_plan import plan_merge_ordered, merge_ordered_key
from .merge_ordered_reduce import execute_merge_ordered
from .rank_ordinal import plan_rank_ordinal, execute_rank_ordinal
from .grouping_levels import grouping_levels, execute_levels
from .group_edges import plan_group_edges, execute_group_edges
from .quantile import plan_quantile, execute_quantile, quantile_key
from .pivot import plan_pivot, execute_pivot
from .unpivot import plan_unpivot, execute_unpivot
from .update_rows import plan_update_rows, execute_update_rows
from .cross_join import plan_cross_join, execute_cross_join
from .equijoin import (
    plan_equijoin,
    equijoin_key,
    equijoin_layout_keys,
    execute_equijoin,
    plan_equijoin_group,
    execute_equijoin_group,
)
from .range_search import plan_range_search, execute_range_search
from .asof_search_plan import plan_asof_search
from .asof_search_reduce import execute_asof_search
from .join_filter_sum import (
    execute_join_filter_sum,
    filter_join_input,
    plan_join_filter_sum,
)
from .semijoin import (
    plan_semijoin,
    semijoin_key,
    semijoin_layout_keys,
    execute_semijoin,
)
from .int_bins import plan_int_bins, execute_int_bins
from .extend_plan import plan_extend
from .extend_reduce import execute_extend
from .row_shift_plan import plan_row_shift, row_shift_key
from .row_shift_reduce import execute_row_shift
from .search_sorted_plan import plan_search_sorted, search_sorted_key
from .search_sorted_reduce import execute_search_sorted
from .list_sets_plan import plan_list_sets
from .list_sets_reduce import execute_list_sets
from .nested_join_plan import plan_nested_join
from .nested_join import execute_nested_join
from .list_concat import plan_list_concat, execute_list_concat
from .list_reverse_plan import plan_list_reverse, list_reverse_key
from .list_reverse_reduce import execute_list_reverse
from .entropy_plan import plan_entropy, entropy_key
from .list_gather_plan import plan_list_gather, list_gather_key
from .list_gather_reduce import execute_list_gather
from .peak_plan import plan_peak, peak_key
from .entropy_reduce import execute_entropy
from .peak_reduce import execute_peak
from .row_rolling_plan import (
    plan_frame_mean,
    row_rolling_frame,
    plan_row_rolling,
    row_rolling_key,
    row_rolling_layout_keys,
)
from .row_rolling_reduce import execute_row_rolling
from .time_aggregate import plan_time_aggregate, execute_time_aggregate
from .accelerator.gpu.short_window import SHORT_WINDOW
from .rolling_by_plan import plan_rolling_by
from .rolling_by import execute_rolling_by
from .float_clock import plan_float_clock, execute_float_clock
from .clock_ewm import plan_clock_ewm, execute_clock_ewm
from .ewm import plan_ewm, execute_ewm
from .interpolation import plan_interpolation, execute_interpolation
from .double_chain import plan_double_chain, execute_double_chain
from .double_reduce import (
    plan_double_reductions,
    double_reduction_key,
    execute_double_reductions,
)
from .double_projection import (
    plan_double_projection,
    double_projection_key,
    execute_double_projection,
)
from .angles import plan_angles, execute_angles
from .close_columns import plan_close, execute_close
from .row_pair_plan import plan_row_pair
from .row_pair_reduce import execute_row_pair
from .run_projection_plan import plan_run_projection
from .run_projection_reduce import execute_run_projection
from .public_pairs import plan_pair_select, execute_pair_select
from .logical_plan import LogicalPlan, plan_logical, logical_key, finish_logical
from .selection_labels import has_fragmented_selection_inputs
from .json_records import supports_json, execute_json
from .build_record import record_fields, record_key, execute_record
from .record_update import supports_update, execute_update
from .struct_field import supports_field, execute_field
from .approx_distinct import plan_approx_distinct, execute_approx_distinct
from .hash_rows import plan_hash_rows, execute_hash_rows
from .integer_bits import plan_bit_counts, execute_bit_counts
from .reverse_shift_plan import plan_reverse_shift, reverse_shift_key
from .reverse_shift_reduce import execute_reverse_shift
from .ordered_plan import plan_ordered, ordered_key
from .mixed_ordered_plan import plan_mixed_ordered, mixed_ordered_key
from .ordered_segments import segmented_ordered_supported
from .rolling_extrema_plan import plan_rolling_extrema
from .rolling_extrema_reduce import execute_rolling_extrema
from .ordered_reduce import execute_ordered
from .distinct_plan import plan_distinct, distinct_key, chunked_distinct
from .distinct_properties import cardinality_key
from .distinct_reduce import execute_distinct
from .cross_sum import reduce_cross
from .multi_plan import plan_bundle, bundle_key
from .multi_reduce import execute_bundle
from .arithmetic_plan import plan_arithmetic, arithmetic_key
from .arithmetic_sum import execute_arithmetic
from .product import accepts_product, execute_product
from .integer_power_plan import plan_integer_power, integer_power_key
from .integer_power_reduce import execute_integer_power
from .cum_product_plan import plan_cum_product, cum_product_key
from .cum_product_reduce import execute_cum_product
from .composition_plan import plan_composition, composition_key
from .composition_reduce import execute_composition
from .extrema_plan import plan_extrema, extrema_key
from .extrema_reduce import execute_extrema
from .predicate_plan import plan_predicates, predicate_key
from .dictionary_group import plan_dictionary_group, execute_dictionary_group
from .dictionary_selection import (
    plan_dictionary_selection,
    execute_dictionary_selection,
)
from .dictionary_numeric import (
    plan_dictionary_numeric,
    execute_dictionary_numeric,
)
from .dictionary_properties import dictionary_properties, dictionary_stripe_key
from .group_plan import plan_grouped, grouped_key
from .fractional_mean_plan import plan_fractional_means
from .fractional_mean_reduce import execute_fractional_means
from .group_properties import sample_group_tuples
from .group_reduce import execute_grouped
from .chunked_numeric_reduce import (
    NUMERIC_SEGMENTED,
    NUMERIC_SINGLE_SPAN,
    native_numeric_layout,
)
from .predicate_reduce import execute_predicates
from .moment_plan import plan_moments, moment_key
from .logical_reduce import plan_packed_logical, execute_packed_logical
from .predicate_logical_plan import plan_predicate_logical
from .validity_summary import plan_validity_summary, execute_validity_summary
from .predicate_logical_reduce import (
    execute_predicate_logical,
    merge_predicate_logical,
)
from .moment_reduce import execute_global_moments_math
from .moment_group_reduce import execute_grouped_moments_math
from .accelerator.gpu.reduction_inputs import (
    HandoffTimings,
    _place_chunks,
    _check_ran,
    _chunk_partials,
)
from .accelerator.faults import data_fault
from .accelerator.gpu.filter_sum import (
    BLOCK_SIZE,
    float32_partials,
    integer_partials,
    split_total,
)
from .accelerator.gpu.query_scope import Scope, shared_service
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    upload_native,
    wrap_native,
)


def _logical_fallback(region: LazyFrame) raises -> Optional[LogicalPlan]:
    # Group kernels already collect row and validity counts. Lowering
    # NULL_COUNT to an extra conditional sum would use a field and stop
    # the direct-column paged retry. Use the same choice in support,
    # calibration and execution. Keep the general logical plan for other
    # combinations such as Kleene reductions.
    if len(region._plan._nodes) >= 2:
        ref root = region._plan._nodes[len(region._plan._nodes) - 1]
        if root.kind == AGG:
            for expr in root.exprs:
                if (
                    expr._nodes
                    and expr._nodes[len(expr._nodes) - 1].op == NULL_COUNT
                ):
                    if (
                        plan_grouped(region)
                        or plan_dictionary_numeric(region)
                        or plan_moments(region)
                    ):
                        return None
                    break
    return plan_logical(region)


def supports(
    region: LazyFrame,
    *,
    allow_join_group: Bool = True,
    allow_join_filter_sum: Bool = True,
) -> Bool:
    """Whether Metal runs `region`; never raises."""
    comptime if not METAL_TARGET:
        return False
    try:
        if (
            Bool(plan_row_filter(region, allow_page=True))
            or Bool(plan_text_split(region))
            or plan_join_text(region)
            or Bool(plan_text_length(region))
            or Bool(plan_row_text(region))
            or Bool(plan_text_like(region))
            or Bool(plan_text_fill_null(region))
            or Bool(plan_text_replace(region))
            or Bool(plan_text_recode(region))
            or Bool(plan_parse_decimal(region))
            or Bool(plan_json_integer(region))
            or Bool(plan_json_member(region))
            or Bool(plan_string_concat(region))
            or Bool(plan_text_branch(region))
            or Bool(plan_text_multiple(region))
            or Bool(plan_text_summary(region))
            or Bool(plan_validity_summary(region))
            or Bool(plan_utf8_filter(region))
            or Bool(plan_topk(region))
            or Bool(plan_business_day(region))
            or Bool(plan_date_offset(region))
            or Bool(plan_date_part(region))
            or Bool(plan_date_format(region))
            or Bool(plan_date_combine(region))
            or Bool(plan_date_build(region))
            or Bool(plan_duration_build(region))
            or accepts_time_grid(region)
            or Bool(plan_interpolate_by(region))
            or Bool(plan_value_counts(region))
            or Bool(plan_central(region))
            or Bool(plan_histogram(region))
            or Bool(plan_seen_categories(region))
            or Bool(plan_category_code_compare(region))
            or Bool(plan_row_index(region))
            or Bool(plan_gather_values(region))
            or Bool(plan_text_integer(region))
            or accepts_frame_gather(region)
            or Bool(plan_repeat(region))
            or Bool(plan_list_sample(region))
            or Bool(plan_list_explode(region))
            or Bool(plan_time_bucket(region))
            or Bool(plan_number_labels(region))
            or Bool(plan_replace_map(region))
            or Bool(plan_grouped_quantile(region))
            or Bool(plan_merge_ordered(region))
            or Bool(plan_general_sort(region))
            or Bool(plan_quantile(region))
            or Bool(plan_rank_ordinal(region))
            or Bool(len(grouping_levels(region)))
            or Bool(plan_group_edges(region))
            or Bool(plan_semijoin(region))
            or Bool(plan_pair_select(region))
            or plan_pivot(region)
            or Bool(plan_unpivot(region))
            or Bool(plan_update_rows(region))
            or Bool(plan_cross_join(region))
            or Bool(plan_equijoin(region))
            or Bool(plan_range_search(region))
            or Bool(plan_asof_search(region))
            or (allow_join_group and Bool(plan_equijoin_group(region)))
            or (allow_join_filter_sum and Bool(plan_join_filter_sum(region)))
            or Bool(plan_int_bins(region))
            or Bool(plan_extend(region))
            or Bool(plan_row_shift(region))
            or Bool(plan_search_sorted(region))
            or Bool(plan_list_sets(region))
            or Bool(plan_nested_join(region))
            or Bool(plan_list_concat(region))
            or Bool(plan_list_reverse(region))
            or Bool(plan_entropy(region))
            or Bool(plan_list_gather(region))
            or Bool(plan_peak(region))
            or Bool(plan_double_reductions(region))
            or Bool(plan_double_chain(region))
            or plan_double_projection(region)
            or plan_angles(region)
            or Bool(plan_close(region))
            or Bool(plan_row_pair(region))
            or Bool(plan_run_projection(region))
            or Bool(plan_time_aggregate(region))
            or Bool(plan_rolling_by(region))
            or Bool(plan_float_clock(region))
            or Bool(plan_clock_ewm(region))
            or Bool(plan_ewm(region))
            or Bool(plan_interpolation(region))
            or Bool(plan_frame_mean(region))
            or Bool(plan_row_rolling(region))
            or accepts_product(region)
            or Bool(plan_cum_product(region))
            or Bool(plan_integer_power(region))
            or Bool(plan_projection(region))
            or promotion_side(region) >= 0
            or supports_features(region)
        ):
            return True
        if (
            Bool(plan_distinct(region))
            or Bool(plan_reverse_shift(region))
            or supports_json(region)
            or len(record_fields(region)) > 0
            or supports_update(region)
            or supports_field(region)
            or Bool(plan_approx_distinct(region))
            or Bool(plan_hash_rows(region))
            or Bool(plan_bit_counts(region))
            or Bool(plan_ordered(region))
            or Bool(plan_rolling_extrema(region))
            or Bool(plan_mixed_ordered(region))
        ):
            return True
        if (
            supports_horizontal(region)
            or plan_array_dot(region)
            or plan_array_metrics(region)
            or plan_nested_fields(region)
            or plan_list_position(region)
        ):
            return True
        if plan_dictionary_selection(region):
            return True
        var logical = _logical_fallback(region)
        if logical:
            var ballot = plan_predicate_logical(region)
            if ballot:
                if not ballot.value().residual:
                    return True
                var residual = region.copy()
                residual._plan._nodes[
                    len(residual._plan._nodes) - 1
                ].exprs = ballot.value().residual.copy()
                return supports(
                    residual,
                    allow_join_group=allow_join_group,
                    allow_join_filter_sum=allow_join_filter_sum,
                )
            return supports(
                logical.value().region,
                allow_join_group=allow_join_group,
                allow_join_filter_sum=allow_join_filter_sum,
            )
        if plan_moments(region):
            return True
        var normalized = normalize_region(region)
        if not normalized:
            return False
        var selected = normalized.take()
        return (
            Bool(plan_handoff_sum(selected))
            or Bool(plan_bundle(selected))
            or Bool(plan_arithmetic(selected))
            or Bool(plan_composition(selected))
            or Bool(plan_extrema(selected))
            or Bool(plan_predicates(selected))
            or Bool(plan_grouped(selected))
            or Bool(plan_fractional_means(selected))
            or Bool(plan_dictionary_group(selected))
            or Bool(plan_dictionary_numeric(selected))
        )
    except:
        return False


def operator_key(plan: FilterSum) -> String:
    """The calibration key of an accepted region (`dataframe.placement`)."""
    if plan.filter_column != plan.column:
        return (
            "cross_filter_sum:"
            + plan.filter_dtype.name()
            + ":"
            + plan.dtype.name()
        )
    return (
        "filter_sum:"
        + plan.dtype.name()
        + (":filtered" if plan.filtered else ":plain")
    )


def region_key(region: LazyFrame) raises -> String:
    """Schema-only operator identity shared by placement and capture."""
    if promotion_side(region) >= 0:
        return String("concat_int32_int64:v1")
    if supports_features(region):
        # Do not reuse a cheap projection's calibration for a window.
        # Each window contributes its usual single-operator identity.
        var key = String()
        ref expressions = region._plan._nodes[1].exprs
        for i in range(len(expressions)):
            if len(expressions[i]._nodes) > 1:
                var one = _single_feature(region, expressions[i])
                if window_feature(one):
                    key += ":" + String(i) + "/" + _operator_region_key(one)
        if key.byte_length():
            return (
                String("window_features:v1:") + String(len(expressions)) + key
            )
        return String("feature_columns:v1")
    return _operator_region_key(region)


def _operator_region_key(region: LazyFrame) raises -> String:
    var window = plan_rolling_extrema(region)
    if window:
        if window.value().uses_tree():
            ref tree = window.value()
            return (
                String("rolling_tree:v1:")
                + tree.dtype.name()
                + ":width="
                + String(tree.width)
                + ":min="
                + String(Int(tree.minimum))
                + ":center="
                + String(Int(tree.center))
                + ":needed="
                + String(tree.needed)
            )
        if window.value().uses_order_keys() or window.value().uses_edges():
            return (
                (
                    String(
                        "rolling_edges:v1:width="
                    ) if window.value().uses_edges() else String(
                        "rolling_local:v1:width=" if window.value().width
                        <= SHORT_WINDOW else "rolling_index:v1:width="
                    )
                )
                + String(window.value().width)
                + ":rank="
                + window.value().rank
                + ":method="
                + window.value().method
                + ":min="
                + String(Int(window.value().minimum))
                + ":center="
                + String(Int(window.value().center))
                + ":needed="
                + String(window.value().needed)
                + (
                    (
                        ":native=" if window.value().width
                        <= SHORT_WINDOW else ":ordinal="
                    )
                    + window.value()
                    .dtype.name() if window.value()
                    .uses_order_keys()
                    and window.value().dtype != DataType.INT32 else String()
                )
            )
        if window.value().rank:
            return String("rolling_integer_rank:v1")
        if window.value().method:
            return String("rolling_integer_quantile:v1")
        return String("rolling_integer_extrema:v1")
    var row_filter = plan_row_filter(region, allow_page=True)
    if row_filter:
        return row_filter_key(row_filter.value())
    var row_text = plan_row_text(region)
    if row_text:
        ref spec = row_text.value()
        return (
            String("utf8_row_match:v1:mode=")
            + String(spec.mode)
            + ":project="
            + String(spec.project)
            + ":invert="
            + String(spec.invert)
        )
    var text_like = plan_text_like(region)
    if text_like:
        return String("utf8_text_like:v1")
    var text_fill = plan_text_fill_null(region)
    if text_fill:
        if not text_fill.value().select_only:
            return (
                String("utf8_fill_frame:v1:columns=")
                + String(len(text_fill.value().sources))
                + ":bound="
                + String(text_fill.value().output_bytes)
            )
        return String("utf8_fill_null:v1:literal_bytes=") + String(
            text_fill.value().literal.byte_length()
        )
    if plan_text_split(region):
        return String("text_split:v1")
    if plan_join_text(region):
        return String("join_text:v1")
    var length = plan_text_length(region)
    if length:
        if length.value().fill == "base64":
            return (
                String("base64:v1:")
                + String(length.value().op)
                + ":"
                + String(length.value().index)
            )
        if length.value().composes():
            return String("utf8_compose:v2")
        if length.value().expanded_case:
            return String("utf8_unicode_case:v1:") + String(length.value().op)
        if length.value().categorical:
            return String("category_length:v1:") + String(length.value().op)
        return String("text_length:v1:") + String(length.value().op)
    var string_mapping = plan_text_recode(region)
    if string_mapping:
        return (
            String("text_recode:v1:")
            + ("i64:" if string_mapping.value().codes else "")
            + String(len(string_mapping.value().keys))
            + (":strict" if string_mapping.value().strict else ":replace")
            + (":default" if string_mapping.value().has_default else "")
        )
    var decimal_plan = plan_parse_decimal(region)
    if decimal_plan:
        return (
            String("parse_decimal:v1:")
            + String(decimal_plan.value().scale)
            + ":"
            + String(decimal_plan.value().rows)
        )
    if plan_json_integer(region):
        return String("json_integer:v1:i64")
    var member = plan_json_member(region)
    if member:
        return json_member_key(member.value())
    var concatenation = plan_string_concat(region)
    if concatenation:
        return string_concat_key(concatenation.value())
    var branch = plan_text_branch(region)
    if branch:
        return (
            String("text_branch:v1:")
            + branch.value().dtype.name()
            + ":op="
            + String(branch.value().op)
            + ":yes="
            + String(branch.value().yes.byte_length())
            + ":no="
            + String(branch.value().no.byte_length())
        )
    var multiple = plan_text_multiple(region)
    if multiple:
        return (
            String("utf8_replace_many:v1:")
            + String(len(multiple.value().widths))
            + ":"
            + String(multiple.value().leftmost)
        )
    var replace = plan_text_replace(region)
    if replace:
        if replace.value().value_column:
            return (
                String("utf8_replace_rows:v1:width=")
                + String(len(replace.value().pattern))
                + ":output="
                + String(replace.value().value_width)
                + ":limit="
                + String(replace.value().limit)
            )
        return (
            String("utf8_replace_literal:v1:width=")
            + String(len(replace.value().pattern))
            + ":output="
            + String(replace.value().replacement.byte_length())
            + ":limit="
            + String(replace.value().limit)
        )
    var summary = plan_text_summary(region)
    if summary:
        return text_summary_key(summary.value())
    var utf8 = plan_utf8_filter(region)
    if utf8:
        return literal_key(utf8.value())
    var topk = plan_topk(region)
    if topk:
        return topk_key(region, topk.value())
    var business = plan_business_day(region)
    if business:
        ref plan = business.value()
        var key = String("business_day:v1:op=") + String(plan.op)
        key += ":mask=" + String(Int(plan.week_mask))
        key += (
            ":holidays="
            + String(len(plan.holidays))
            + ":ticks="
            + String(plan.per_day)
        )
        return key^
    var central = plan_central(region)
    if central:
        var central_type = (
            row_scan_frame(region, 0).column(central.value().source).dtype()
        )
        var central_key = (
            String("int32") if central_type
            == DataType.INT32 else central_type.name()
        )
        if central.value().width:
            return (
                String("central_rolling:v1:")
                + central_key
                + ":"
                + ("skew:" if central.value().skew else "kurtosis:")
                + String(central.value().width)
                + ":"
                + String(central.value().before)
                + ":"
                + String(central.value().needed)
            )
        return (
            String("central:v1:")
            + central_key
            + ":"
            + ("skew" if central.value().skew else "kurtosis")
        )
    var histogram = plan_histogram(region)
    if histogram:
        return (
            String("histogram:v1:int32:")
            + String(histogram.value().bins)
            + (":explicit" if histogram.value().edges else ":uniform")
            + (
                ":breakpoint" if histogram.value().include_breakpoint else ":count"
            )
        )
    var observed = plan_seen_categories(region)
    if observed:
        return (
            String("seen_categories:v1:")
            + observed.value().dtype.name()
            + ":"
            + String(observed.value().count)
        )
    var category_codes = plan_category_code_compare(region)
    if category_codes:
        return (
            String("category_code_compare:v1:")
            + category_codes.value().dtype.name()
            + ":"
            + String(category_codes.value().operation)
        )
    if plan_row_index(region):
        return String("row_index:v1:int64")
    if accepts_frame_gather(region):
        return String("gather_frame:v1")
    var repeated = plan_repeat(region)
    if repeated:
        return (
            String("repeat_by:v1:")
            + repeated.value().dtype.name()
            + ":literal="
            + String(Int(repeated.value().literal))
            + ":children="
            + String(repeated.value().total)
        )
    if plan_list_sample(region):
        return String("list_sample:v1:int32")
    var exploded = plan_list_explode(region)
    if exploded:
        return (
            String("list_explode:v1:")
            + exploded.value().dtype.name()
            + ":flags="
            + String(exploded.value().flags)
            + (
                ":frame:payloads="
                + String(
                    len(exploded.value().payload)
                ) if exploded.value().position
                >= 0 else String()
            )
        )
    var gather = plan_gather_values(region)
    if gather:
        return (
            String("gather_values:v1:")
            + (
                "sample:" if gather.value()
                .sampled else "literal:" if gather.value()
                .literal else "column:"
            )
            + gather.value().value_dtype.name()
            + ":"
            + gather.value().index_dtype.name()
            + ":"
            + String(gather.value().rows)
        )
    var integer_text = plan_text_integer(region)
    if integer_text:
        if integer_text.value().date:
            return String("iso_date:v1") + (
                ":strict" if integer_text.value().strict else ":lenient"
            )
        if integer_text.value().time:
            return String("iso_time:v1") + (
                ":strict" if integer_text.value().strict else ":lenient"
            )
        if integer_text.value().target.is_datetime():
            return (
                String("iso_datetime_")
                + integer_text.value().target.unit()
                + ":v1"
                + (":strict" if integer_text.value().strict else ":lenient")
            )
        return (
            String("text_integer:v1:")
            + String(integer_text.value().base)
            + (":strict" if integer_text.value().strict else ":lenient")
        )
    var date_format = plan_date_format(region)
    if date_format:
        return String("date_format_fixed:v1:width=") + String(
            date_format.value().width
        )
    var combined = plan_date_combine(region)
    if combined:
        return String("date_combine:v1:") + combined.value().dtype.name()
    var date_build = plan_date_build(region)
    if date_build:
        if date_build.value().is_datetime:
            return (
                String("datetime_build:v1:int32:")
                + date_build.value().dtype.name()
            )
        if date_build.value().is_time:
            return String("time_build:v1:int32")
        return String("date_build:v1:int32")
    var duration = plan_duration_build(region)
    if duration:
        return (
            String("duration_build:v1:int32:") + duration.value().dtype.name()
        )
    if accepts_time_grid(region):
        return String("daily_grid:v1")
    var interpolate_by = plan_interpolate_by(region)
    if interpolate_by:
        return (
            String("interpolate_by:v1:")
            + interpolate_by.value().axis_dtype.name()
        )
    if plan_date_offset(region):
        return String("date_offset:v1")
    var date_part = plan_date_part(region)
    if date_part:
        if date_part.value().zone:
            ref zone = date_part.value().zone.value()
            return (
                (
                    String("wall_clock_reinterpret:v1:source_transitions=")
                    + String(zone.source_transitions)
                    + ":target=" if zone.source_transitions else String(
                        "wall_clock:v1:"
                    )
                )
                + date_part.value().unit
                + ":policy="
                + String(zone.policy)
                + ":entries="
                + String(len(zone.table))
            )
        if date_part.value().replacement != 0:
            return (
                String("calendar_replace:v1:")
                + date_part.value().unit
                + ":"
                + String(date_part.value().replacement)
            )
        return String("calendar_field:v1:") + String(date_part.value().part)
    var counts = plan_value_counts(region)
    if counts:
        return value_counts_key(counts.value())
    var bucket = plan_time_bucket(region)
    if bucket:
        return time_bucket_key(bucket.value())
    var labels = plan_number_labels(region)
    if labels:
        return number_labels_key(labels.value())
    var recode = plan_replace_map(region)
    if recode:
        return replace_map_key(recode.value())
    var grouped_quantile = plan_grouped_quantile(region)
    if grouped_quantile:
        return grouped_quantile_key(grouped_quantile.value())
    var ordered_merge = plan_merge_ordered(region)
    if ordered_merge:
        return merge_ordered_key(ordered_merge.value())
    var general_sort = plan_general_sort(region)
    if general_sort:
        return general_sort_key(region, general_sort.value())
    var quantile = plan_quantile(region)
    if quantile:
        return quantile_key(quantile.value())
    from dataframe.planning.model import UNIQUE

    var ordinal = plan_rank_ordinal(region)
    if ordinal:
        if (
            len(region._plan._nodes) == 2
            and region._plan._nodes[1].kind == UNIQUE
        ):
            var input_frame = row_scan_frame(region, 0)
            if (
                input_frame.column(ordinal.value().column).dtype()
                == DataType.STRING
            ):
                return String("string_unique_first:v1:") + String(
                    input_frame._index(ordinal.value().column)
                )
        return (
            String("position_sort:v1:")
            + String(ordinal.value().op)
            + ":"
            + ordinal.value().method
            + (
                ":subset="
                + String(
                    ordinal.value().subset_size
                ) if ordinal.value().subset_size
                > 0 else String()
            )
            + ":"
            + general_sort_key(region, ordinal.value().sort)
        )
    var levels = grouping_levels(region)
    if len(levels):
        var identity = String("grouping_sets:v1")
        for level in levels:
            var matched = plan_grouped(level)
            if matched:
                identity += "|" + grouped_key(matched.value())
            else:
                identity += "|total:" + String(
                    level._plan._nodes[1].exprs[0]._nodes[1].op
                )
        return identity^
    var edges = plan_group_edges(region)
    if edges:
        return (
            String("group_edges:v1:")
            + general_sort_key(region, edges.value().sort)
            + (":tail:" if edges.value().tail else ":head:")
            + String(edges.value().count)
        )
    var semijoin = plan_semijoin(region)
    if semijoin:
        return semijoin_key(semijoin.value())
    var pair_select = plan_pair_select(region)
    if pair_select:
        return pair_select.value().key.copy()
    if plan_pivot(region):
        return String("pivot:v1:first:int32")
    var unpivot = plan_unpivot(region)
    if unpivot:
        return (
            String("unpivot:v1:int32:")
            + String(len(unpivot.value().index))
            + ":"
            + String(len(unpivot.value().measures))
        )
    if plan_update_rows(region):
        return String("update_rows_int32:v1")
    if plan_cross_join(region):
        return String("cross_join_int32:v1")
    var equijoin = plan_equijoin(region)
    if equijoin:
        return equijoin_key(region, equijoin.value())
    var searched = plan_search_sorted(region)
    if searched:
        return search_sorted_key(searched.value())
    var bins = plan_int_bins(region)
    if bins:
        var name = String("int32_explicit_bins:v1:edges=") + String(
            len(bins.value().thresholds)
        )
        if region._plan._nodes[1].exprs[0]._nodes[1].op == QCUT:
            name = String("int32_quantile_bins:v1:specs=") + String(
                len(bins.value().breaks)
            )
        return name + ":output=" + bins.value().dtype.name()
    var sets = plan_list_sets(region)
    if sets:
        return String("list_sets_int32:v1:") + String(sets.value().mode)
    var joined = plan_nested_join(region)
    if joined:
        return (
            String("nested_join:v1:")
            + joined.value().dtype.name()
            + ":"
            + String(joined.value().strict)
            + ":"
            + String(joined.value().separator.byte_length())
        )
    if plan_list_concat(region):
        ref operands = region._plan._nodes[1].exprs[0]._nodes
        if len(operands) == 4:
            if (
                row_scan_frame(region, 0)
                .column(operands[0].text)
                .dtype()
                .is_list()
            ):
                return String("nested_list_pair_int32:v1")
            return String("list_pair_int32:v1")
        return String("list_concat_int32:v1")
    var reversed_list = plan_list_reverse(region)
    if reversed_list:
        return list_reverse_key(reversed_list.value())
    if plan_extend(region):
        return String("extend_int32:v1")
    var gathered_list = plan_list_gather(region)
    if gathered_list:
        return list_gather_key(gathered_list.value())
    var shifted = plan_row_shift(region)
    if shifted:
        return row_shift_key(shifted.value())
    var entropy = plan_entropy(region)
    if entropy:
        return entropy_key(entropy.value())
    var peak = plan_peak(region)
    if peak:
        return peak_key(peak.value())
    var totals = plan_double_reductions(region)
    if totals:
        return double_reduction_key(totals.value())
    var chain = plan_double_chain(region)
    if chain:
        return chain.value().key.copy()
    if plan_double_projection(region):
        return double_projection_key(region)
    if plan_angles(region):
        return String("arctan2_f32:v1")
    var close_plan = plan_close(region)
    if close_plan:
        return String("column_is_close:v1:") + close_plan.value().dtype.name()
    if plan_row_pair(region):
        return String("rolling_int32_pair_exact:v1")
    if plan_run_projection(region):
        return String("integer_run_projection:v1")
    var temporal = plan_time_aggregate(region)
    if temporal:
        return temporal.value().key.copy()
    var rolling_by = plan_rolling_by(region)
    if rolling_by:
        ref plan = rolling_by.value()
        var clock_key = String(plan.offset)
        if plan.calendar:
            clock_key = String("calendar/") + plan.calendar.value().key
        if plan.tree_width:
            return (
                String("rolling_by_tree:v1:")
                + row_scan_frame(region, 0).column(plan.source).dtype().name()
                + ":op="
                + String(plan.op)
                + ":offset="
                + clock_key
                + ":min="
                + String(plan.min_samples)
                + ":closed="
                + String(Int(plan.closed_left))
                + String(Int(plan.closed_right))
            )
        return (
            (
                String(
                    "rolling_by_local:v1:width=" if plan.order_width
                    <= SHORT_WINDOW else "rolling_by_index:v1:width="
                )
                + String(plan.order_width)
                + ":op=" if plan.order_width else String("rolling_by:v1:op=")
            )
            + String(plan.op)
            + ":offset="
            + clock_key
            + ":min="
            + String(plan.min_samples)
            + ":ddof="
            + String(plan.ddof)
            + ":method="
            + String(plan.method)
            + ":q="
            + String(bitcast[DType.uint64](plan.quantile))
            + ":closed="
            + String(Int(plan.closed_left))
            + String(Int(plan.closed_right))
            + (
                (
                    ":native=" if plan.order_width
                    <= SHORT_WINDOW else ":ordinal="
                )
                + row_scan_frame(region, 0)
                .column(plan.source)
                .dtype()
                .name() if plan.order_width
                and row_scan_frame(region, 0).column(plan.source).dtype()
                != DataType.INT32 else String()
            )
        )
    var floating_clock = plan_float_clock(region)
    if floating_clock:
        ref fc = floating_clock.value()
        var key = (
            String("rolling_float_by:v1:")
            + fc.dtype.name()
            + ":"
            + fc.period
            + ":"
            + fc.closed
        )
        for expr in region._plan._nodes[1].exprs:
            key += (
                ":"
                + String(expr._nodes[2].op)
                + "/"
                + String(Int(expr._nodes[2].floating))
            )
        return key^
    var clock = plan_clock_ewm(region)
    if clock:
        return (
            String(
                "ewm_sum_by_f32:v2:" if clock.value().summed else "ewm_mean_by_f32:v2:"
            )
            + row_scan_frame(region, 0)
            .column(clock.value().index)
            .dtype()
            .name()
            + (":sort" if clock.value().order else ":ordered")
        )
    var weighted = plan_ewm(region)
    if weighted:
        return String("ewm_" + weighted.value().kind + "_f32:v1")
    var interpolated = plan_interpolation(region)
    if interpolated:
        return String(
            "interpolate_int32_nearest:v1" if interpolated.value().nearest else "interpolate_int32_linear:v1"
        )
    var fill_key = plan_frame_mean(region)
    if fill_key:
        return String("frame_mean_int32:v1:") + String(
            row_rolling_frame(region)._index(fill_key.value())
        )
    var rolling = plan_row_rolling(region)
    if rolling:
        return row_rolling_key(rolling.value())
    if accepts_product(region):
        return String("signed_product:v1")
    var cum_product = plan_cum_product(region)
    if cum_product:
        return cum_product_key(cum_product.value())
    var integer_power = plan_integer_power(region)
    if integer_power:
        return integer_power_key(integer_power.value())
    var projection = plan_projection(region)
    if projection:
        return projection_key(projection.value())
    var distinct = plan_distinct(region)
    if distinct:
        ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
        var key = distinct_key(distinct.value()) + cardinality_key(
            distinct.value(), frame
        )
        if distinct.value().keys:
            key += sample_group_tuples(
                frame, distinct.value().keys.value().names
            ).key()
        if chunked_distinct(distinct.value(), frame):
            key += ":chunk-native:v1"
        elif has_fragmented_selection_inputs(
            frame, distinct.value().inputs, distinct.value().keys
        ):
            key += ":segmented_classes:v1"
        return key^
    var reflected_shift = plan_reverse_shift(region)
    if reflected_shift:
        return reverse_shift_key(reflected_shift.value())
    if supports_json(region):
        return String("struct_json:i32:v1")
    if len(record_fields(region)):
        return record_key(region)
    if supports_update(region):
        return String("record_update:i32:v1")
    if supports_field(region):
        return String("struct_field:i32:v1")
    if plan_approx_distinct(region):
        return String("approx_distinct:v1:int32")
    if plan_hash_rows(region):
        return String("hash_rows:v1:int32")
    var bits = plan_bit_counts(region)
    if bits:
        if bits.value().reduces():
            return (
                String("bit_reduction:v1:")
                + bits.value().dtype.name()
                + ":"
                + String(bits.value().op)
            )
        return (
            (
                String(
                    "bit_transform:v1:"
                ) if bits.value().transform else String("bit_counts:v1:")
            )
            + bits.value().dtype.name()
            + ":"
            + String(bits.value().op)
        )
    var ordered = plan_ordered(region)
    if ordered:
        var key = ordered_key(ordered.value())
        ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
        if ordered.value().keys:
            key += sample_group_tuples(
                frame, ordered.value().keys.value().names
            ).key()
        if segmented_ordered_supported(region, ordered.value()):
            key += ":segmented_i32:v1"
        elif has_fragmented_selection_inputs(
            frame, ordered.value().inputs, ordered.value().keys
        ):
            key += ":segmented_selection:v1"
        return key^
    var mixed = plan_mixed_ordered(region)
    if mixed:
        var key = mixed_ordered_key(mixed.value())
        ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
        if mixed.value().ordered.keys:
            key += sample_group_tuples(
                frame, mixed.value().ordered.keys.value().names
            ).key()
        if has_fragmented_selection_inputs(
            frame, mixed.value().ordered.inputs, mixed.value().ordered.keys
        ):
            key += ":segmented_mixed:v1"
        return key^
    var nested = plan_nested_fields(region)
    if nested:
        return String("nested_fields:v1:") + String(len(nested.value().names))
    var position = plan_list_position(region)
    if position:
        if position.value().membership:

            if position.value().membership == LIST_CONTAINS:
                return String("list_float64_contains:v1")
            return (
                (
                    String("list_bool_membership:v1:") if position.value()
                    .bool_membership else String(
                        "list_utf8_membership:v1:"
                    ) if position.value()
                    .probe else String("list_int32_membership:v1:")
                )
                + String(position.value().membership)
                + (":null" if position.value().target_null else ":value")
            )
        if position.value().reduction:
            return String("list_int32_reduction:v1:") + String(
                position.value().reduction
            )
        if position.value().item:
            return String("list_position:v1:item:") + String(
                position.value().index
            )
        if position.value().truth:
            return String("list_truth:v1:") + (
                "all" if position.value().all else "any"
            )
        return String("list_position:v1:") + (
            "len" if position.value().lengths else "get"
        )
    var dot = plan_array_dot(region)
    if dot:
        return (
            String("array_dot:v1:width=")
            + String(dot.value().width)
            + ":dtype="
            + dot.value().dtype.name()
        )
    var metric = plan_array_metrics(region)
    if metric:
        return (
            String("array_metric:v1:kind=")
            + String(metric.value().kind)
            + ":width="
            + String(metric.value().width)
        )
    if supports_horizontal(region):
        for expression in region._plan._nodes[1].exprs:
            if (
                row_scan_frame(region, 0)
                .column(expression._nodes[0].text)
                .dtype()
                == DataType.BOOL
            ):
                return String("boolean_horizontal:v1")
        return String("integer_horizontal:v1")
    var selected_dictionary = plan_dictionary_selection(region)
    if selected_dictionary:
        return selected_dictionary.value().identity()
    var validity = plan_validity_summary(region)
    if validity:
        return validity.value().key(row_scan_frame(region, 0))
    var logical = _logical_fallback(region)
    if logical:
        var underlying = region_key(logical.value().region)
        return (
            logical_key(logical.value())
            + underlying if underlying else String()
        )
    var inequality = plan_range_search(region)
    if inequality:
        return (
            String("range_search:v1:")
            + inequality.value().dtype.name()
            + ":"
            + region._plan._nodes[2].text
            + ":point_left="
            + String(Int(inequality.value().point_left))
        )
    var asof = plan_asof_search(region)
    if asof:
        if asof.value().group_keys:
            var lhs = row_scan_frame(region, 0)
            var rhs = row_scan_frame(region, 1)
            var key = String("asof_search:v2")
            for name in asof.value().group_keys:
                key += ":by=" + lhs.column(name).dtype().name()
                key += "/" + rhs.column(name).dtype().name()
            return key^
        return String("asof_search:v1")
    var moments = plan_moments(region)
    if moments:
        var key = moment_key(moments.value())
        if moments.value().grouped:
            ref source = region._plan._frames[
                region._plan._nodes[0].source_slot()
            ]
            key += sample_group_tuples(
                source, moments.value().grouped.value().keys.names
            ).key()
        return key^
    var accepted = plan_handoff_sum(region)
    if accepted:
        return operator_key(accepted.value())
    var bundle = plan_bundle(region)
    if bundle:
        return bundle_key(bundle.value())
    var arithmetic = plan_arithmetic(region)
    if arithmetic:
        return arithmetic_key(arithmetic.value())
    var composed = plan_composition(region)
    if composed:
        return composition_key(composed.value())
    var extrema = plan_extrema(region)
    if extrema:
        return extrema_key(extrema.value())
    var dictionary = plan_dictionary_group(region)
    if dictionary:
        ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
        if (
            dictionary.value().needs_encoding()
            or not dictionary.value().single_sum
            or dictionary.value().maps
        ):
            return dictionary.value().grouped_key(region)
        var identity = String("dictionary_group_sum:v2:")
        if dictionary.value().dense_dictionary(frame.height()):
            identity = (
                "dictionary_single_sum:dense:v3:" if len(
                    dictionary.value().keys
                )
                == 1 else "dictionary_pair_sum:dense:v1:"
            )
        elif (
            frame.height() > 0
            and frame.height() < Int(Int32.max)
            and len(dictionary.value().keys) == 2
        ):
            identity = "dictionary_pair_sum:sparse:v2:"
        identity += frame.column(dictionary.value().inputs[0]).dtype().name()
        for labels in dictionary.value().dictionaries:
            identity += ":labels" + String(len(labels.dictionary()[]))
        if len(
            dictionary.value().keys
        ) == 1 and dictionary.value().dense_dictionary(frame.height()):
            identity += dictionary_stripe_key(frame, dictionary.value())
        else:
            identity += dictionary_properties(frame, dictionary.value())
        return (
            identity
            + ":min_count"
            + String(region._plan._nodes[1].exprs[0]._nodes[1].min_count)
        )
    var numeric_dictionary = plan_dictionary_numeric(region)
    if numeric_dictionary:
        return numeric_dictionary.value().identity()
    var means = plan_fractional_means(region)
    if means and means.value().wide:
        ref frame = region._plan._frames[region._plan._nodes[0].source_slot()]
        var keys: List[String] = [means.value().key.copy()]
        return means.value().identity() + sample_group_tuples(frame, keys).key()
    var grouped = plan_grouped(region)
    if grouped:
        ref source = region._plan._frames[region._plan._nodes[0].source_slot()]
        var sample = sample_group_tuples(source, grouped.value().keys.names)
        var key = grouped_key(grouped.value()) + sample.key()
        var layout = native_numeric_layout(region, grouped.value(), source)
        if layout:
            if sample.global_state():
                key += ":shared_group_output:v1"
            elif sample.samples < sample.population:
                # An underestimated small table can grow into shared scratch.
                key += ":shared_group_retry:v1"
        if layout == NUMERIC_SEGMENTED:
            key += ":chunked_native_numeric:v1"
        elif layout == NUMERIC_SINGLE_SPAN:
            key += ":single_span_numeric:v1"
        if means:
            key += ":ordered_mean_retry:v1"
        return key^
    if means:
        return means.value().identity()
    var predicates = plan_predicates(region)
    if predicates:
        return predicate_key(predicates.value())
    return String()


def layout_keys(
    region: LazyFrame, *, require_calibration: Bool = False
) raises -> Tuple[String, String]:
    """One operator/layout key for placement, capture and execution traces."""
    if plan_rolling_extrema(region):
        return (String(), String())
    var layout = region._resident_layout(True)
    if layout:
        var cached = layout.value()[].lookup()
        if cached:
            return cached.take()
    if plan_asof_search(region) or plan_range_search(region):
        return (String(), String())
    var keys = _derive_layout_keys(region, require_calibration)
    if layout and keys[0]:
        layout.value()[].publish(keys)
    return keys^


def _derive_layout_keys(
    region: LazyFrame, require_calibration: Bool
) raises -> Tuple[String, String]:
    if (
        promotion_side(region) >= 0
        or supports_features(region)
        or supports_horizontal(region)
        or plan_array_dot(region)
        or plan_array_metrics(region)
        or plan_nested_fields(region)
        or plan_list_position(region)
    ):
        return (String(), String())
    if plan_row_filter(region, allow_page=True):
        return row_filter_layout_keys(region)
    if (
        plan_join_text(region)
        or plan_text_length(region)
        or plan_text_replace(region)
        or plan_text_integer(region)
        or plan_row_text(region)
        or plan_text_like(region)
        or plan_text_fill_null(region)
        or plan_text_recode(region)
        or plan_parse_decimal(region)
        or plan_json_integer(region)
        or plan_json_member(region)
        or plan_string_concat(region)
        or plan_text_branch(region)
        or plan_text_split(region)
        or plan_text_multiple(region)
    ):
        return (String(), String())
    if plan_validity_summary(region):
        # No automatic crossover for this bitmap-only route yet.
        return (String(), String())
    if plan_utf8_filter(region) or plan_text_summary(region):
        # Payload bytes and match density determine the crossover. Avoid
        # an automatic estimate until both are represented in calibration.
        return (String(), String())
    var topk = plan_topk(region)
    if topk:
        return topk_layout_keys(region, topk.value())
    if (
        plan_business_day(region)
        or accepts_time_grid(region)
        or plan_interpolate_by(region)
        or plan_date_offset(region)
        or plan_date_part(region)
        or plan_date_format(region)
        or plan_date_combine(region)
        or plan_date_build(region)
        or plan_duration_build(region)
        or plan_value_counts(region)
        or plan_central(region)
        or plan_histogram(region)
        or plan_seen_categories(region)
        or plan_category_code_compare(region)
        or plan_row_index(region)
        or plan_gather_values(region)
        or accepts_frame_gather(region)
        or plan_repeat(region)
        or plan_list_sample(region)
        or plan_list_explode(region)
        or plan_time_bucket(region)
        or plan_number_labels(region)
        or plan_replace_map(region)
        or plan_grouped_quantile(region)
    ):
        return (String(), String())
    var ordered_merge = plan_merge_ordered(region)
    if ordered_merge:
        return shape_keys(region, merge_ordered_key(ordered_merge.value()))
    var general_sort = plan_general_sort(region)
    if general_sort:
        return general_sort_layout_keys(region, general_sort.value())
    var quantile = plan_quantile(region)
    if quantile:
        return shape_keys(region, quantile_key(quantile.value()))
    if (
        plan_rank_ordinal(region)
        or len(grouping_levels(region)) > 0
        or plan_group_edges(region)
        or plan_search_sorted(region)
    ):
        return (String(), String())
    var semijoin = plan_semijoin(region)
    if semijoin:
        return semijoin_layout_keys(region, semijoin.value())
    if plan_pair_select(region):
        return (String(), String())
    var equijoin = plan_equijoin(region)
    if equijoin:
        return equijoin_layout_keys(
            region, equijoin.value(), require_calibration=require_calibration
        )
    if (
        plan_extend(region)
        or plan_row_shift(region)
        or plan_entropy(region)
        or plan_peak(region)
        or Bool(plan_double_reductions(region))
        or Bool(plan_double_chain(region))
        or plan_double_projection(region)
        or plan_angles(region)
        or plan_close(region)
        or plan_row_pair(region)
        or plan_run_projection(region)
        or plan_nested_join(region)
        or plan_list_concat(region)
        or plan_list_reverse(region)
        or plan_list_sets(region)
        or plan_list_gather(region)
        or plan_int_bins(region)
    ):
        return (String(), String())
    if plan_time_aggregate(region) or plan_rolling_by(region):
        return (String(), String())
    if plan_float_clock(region):
        return (String(), String())
    if plan_ewm(region) or plan_clock_ewm(region):
        return (String(), String())
    if plan_interpolation(region):
        return (String(), String())
    if plan_frame_mean(region):
        return (String(), String())
    var rolling = plan_row_rolling(region)
    if rolling:
        return row_rolling_layout_keys(region, rolling.value())
    if accepts_product(region):
        return (String(), String())
    var cum_product = plan_cum_product(region)
    if cum_product:
        return shape_keys(region, cum_product_key(cum_product.value()))
    var integer_power = plan_integer_power(region)
    if integer_power:
        return shape_keys(region, integer_power_key(integer_power.value()))
    var projection = plan_projection(region)
    if projection:
        return shape_keys(region, projection_key(projection.value()))
    var moments = plan_moments(region)
    if moments:
        return shape_keys(moments.value().matching_region, region_key(region))
    var reflected_shift = plan_reverse_shift(region)
    if reflected_shift:
        return shape_keys(region, reverse_shift_key(reflected_shift.value()))
    if (
        supports_json(region)
        or len(record_fields(region))
        or supports_update(region)
        or supports_field(region)
        or plan_approx_distinct(region)
        or plan_hash_rows(region)
    ):
        return (String(), String())
    if plan_bit_counts(region):
        return (String(), String())
    var normalized = normalize_region(region)
    if not normalized:
        return (String(), String())
    var selected = normalized.take()
    var operator = region_key(selected)
    return shape_keys(selected, operator) if operator else (String(), String())


def layout_key(region: LazyFrame) raises -> String:
    if region._plan._retained_reduction:
        return region._plan._retained_reduction.value()[].key.copy()
    return layout_keys(region)[0]


def estimate_costs(
    region: LazyFrame,
    rows: Int,
    collect_request: Bool = False,
    cpu_executor: Optional[ArcPointer[CPUExecutorChoice]] = None,
) -> Tuple[String, Float64, Float64]:
    """Measured Metal cost only for this build, host, threads and layout."""
    try:
        var keys = layout_keys(region, require_calibration=True)
        var key = keys[0].copy()
        if not key:
            return (String(), Float64(-1), Float64(-1))
        if (
            key.startswith("distinct_reductions:v1:")
            and ":distinct_cardinality=uncertain" in key
        ):
            return (key^, Float64(-1), Float64(-1))
        var costs = measured_costs(
            key,
            rows,
            collect_request,
            cpu_executor,
            cpu_executor.value()[].pipeline_key
            + "|"
            + keys[1] if cpu_executor else String(),
        )
        return (key^, costs[0], costs[1])
    except:
        return (String(), Float64(-1), Float64(-1))


def estimate(region: LazyFrame, rows: Int) -> Tuple[String, Float64]:
    var costs = estimate_costs(region, rows)
    return (costs[0].copy(), costs[2])


def _enqueue_integer[
    dtype: DType, nullable: Bool, filtered: Bool
](
    plan: FilterSum,
    column: NativeColumn[dtype],
    scope: Scope,
    partials: Int,
    offset: Int,
    high: DeviceBuffer[DType.int64],
    low: DeviceBuffer[DType.uint64],
    counts: DeviceBuffer[DType.uint32],
    empty_bits: DeviceBuffer[DType.uint8],
) raises:
    """Queue one chunk; its owners and output roots survive the final wait."""
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        var bits = (
            column.validity().value().copy() if nullable else empty_bits.copy()
        )
        scope.context().enqueue_function[
            integer_partials[dtype, nullable, filtered]
        ](
            column.values(),
            UInt32(column.value_offset),
            bits,
            UInt32(column.validity_bit_offset),
            UInt32(column.length),
            UInt32(partials * BLOCK_SIZE),
            plan.low,
            plan.high,
            high,
            low,
            counts,
            UInt32(offset),
            grid_dim=partials,
            block_dim=BLOCK_SIZE,
        )
        scope.record_launches(1)


def _integer_launch[
    dtype: DType
](
    plan: FilterSum,
    columns: List[NativeColumn[dtype]],
    scope: Scope,
) raises -> Tuple[
    List[Scalar[DType.int64]], List[Scalar[DType.uint64]], List[UInt32]
]:
    """Queue all chunks into disjoint partial ranges; read back once.

    Keep every input, scratch buffer and host readback owner alive until
    synchronization, including when queueing or synchronization raises.
    """
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        var ctx = scope.context()
        var total_rows = 0
        for column in columns:
            total_rows += column.length
        var total_parts = 0
        for column in columns:
            total_parts += _chunk_partials(column.length, total_rows)
        var high = ctx.enqueue_create_buffer[DType.int64](total_parts)
        var low = ctx.enqueue_create_buffer[DType.uint64](total_parts)
        var counts = ctx.enqueue_create_buffer[DType.uint32](total_parts)
        var empty_bits = ctx.enqueue_create_buffer[DType.uint8](1)
        var first_parts = List[Scalar[DType.int64]](length=total_parts, fill=0)
        var second_parts = List[Scalar[DType.uint64]](
            length=total_parts, fill=0
        )
        var count_parts = List[UInt32](length=total_parts, fill=0)
        try:
            ctx.enqueue_memset(counts, UInt32.max)
            var offset = 0
            for column in columns:
                var partials = _chunk_partials(column.length, total_rows)
                if column.has_validity():
                    if plan.filtered:
                        _enqueue_integer[dtype, True, True](
                            plan,
                            column,
                            scope,
                            partials,
                            offset,
                            high,
                            low,
                            counts,
                            empty_bits,
                        )
                    else:
                        _enqueue_integer[dtype, True, False](
                            plan,
                            column,
                            scope,
                            partials,
                            offset,
                            high,
                            low,
                            counts,
                            empty_bits,
                        )
                elif plan.filtered:
                    _enqueue_integer[dtype, False, True](
                        plan,
                        column,
                        scope,
                        partials,
                        offset,
                        high,
                        low,
                        counts,
                        empty_bits,
                    )
                else:
                    _enqueue_integer[dtype, False, False](
                        plan,
                        column,
                        scope,
                        partials,
                        offset,
                        high,
                        low,
                        counts,
                        empty_bits,
                    )
                offset += partials
            ctx.enqueue_copy(first_parts.unsafe_ptr(), high)
            ctx.enqueue_copy(second_parts.unsafe_ptr(), low)
            ctx.enqueue_copy(count_parts.unsafe_ptr(), counts)
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            raise error^
        _check_ran(count_parts)
        return (first_parts^, second_parts^, count_parts^)


def _execute_frame_mean(
    region: LazyFrame, name: String, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var frame = row_rolling_frame(region)
    var source = frame.column(name)
    var times = HandoffTimings()
    if not frame.height():
        return (frame^, times^)
    var started = Int(perf_counter_ns())
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    var plan = FilterSum(name.copy(), name.copy(), DataType.INT32)
    var reduced = _integer_sum[DType.int32](
        plan, source, scope, zero_copy, times
    )
    scope.mark_success()
    var count = reduced[1]
    if count == 0 or count == frame.height():
        return (frame^, times^)
    started = Int(perf_counter_ns())
    # Match the scalar mean cast, including truncation toward zero.
    var average = Float64(Int64(reduced[0])) / Float64(count)
    var filled = List[Int32](capacity=len(source))
    for chunk in source.chunks():
        ref column = chunk._data[Column[Int32]]
        for row in range(len(chunk)):
            filled.append(
                column._get(row) if column._valid(row) else Int32(average)
            )
    var result = frame.with_column(Series(name, Column[Int32](filled^)))
    times.finish_ns += Int(perf_counter_ns()) - started
    return (result^, times^)


def _integer_sum[
    dtype: DType
](
    plan: FilterSum,
    series: Series,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Tuple[Int128, Int]:
    """The exact total of the kept values and how many were kept."""
    if len(series) == 0:
        return (Int128(0), 0)
    var started = Int(perf_counter_ns())
    var columns = _place_chunks[dtype](scope, series, zero_copy)
    timings.upload_ns = Int(perf_counter_ns()) - started
    return _resident_integer_sum[dtype](plan, columns^, scope, timings)


def _resident_integer_sum[
    dtype: DType
](
    plan: FilterSum,
    var columns: List[NativeColumn[dtype]],
    scope: Scope,
    mut timings: HandoffTimings,
) raises -> Tuple[Int128, Int]:
    var started = Int(perf_counter_ns())
    var parts = _integer_launch[dtype](plan, columns, scope)
    timings.kernel_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var total = Int128(0)
    var count = 0
    for p in range(len(parts[0])):
        comptime if split_total[dtype]():
            total += (parts[0][p].cast[DType.int128]() << 32) + parts[1][
                p
            ].cast[DType.int128]()
        else:
            total += parts[0][p].cast[DType.int128]()
        count += Int(parts[2][p])
    _ = columns^
    timings.finish_ns = Int(perf_counter_ns()) - started
    return (total, count)


def _enqueue_float32[
    nullable: Bool, filtered: Bool
](
    plan: FilterSum,
    column: NativeColumn[DType.float32],
    scope: Scope,
    partials: Int,
    offset: Int,
    sums: DeviceBuffer[DType.float32],
    compensations: DeviceBuffer[DType.float32],
    counts: DeviceBuffer[DType.uint32],
    empty_bits: DeviceBuffer[DType.uint8],
) raises:
    """Queue one chunk; its owners and output roots survive the final wait."""
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        var bits = (
            column.validity().value().copy() if nullable else empty_bits.copy()
        )
        scope.context().enqueue_function[float32_partials[nullable, filtered]](
            column.values(),
            UInt32(column.value_offset),
            bits,
            UInt32(column.validity_bit_offset),
            UInt32(column.length),
            UInt32(partials * BLOCK_SIZE),
            plan.low_float,
            plan.high_float,
            plan.inclusive,
            sums,
            compensations,
            counts,
            UInt32(offset),
            grid_dim=partials,
            block_dim=BLOCK_SIZE,
        )
        scope.record_launches(1)


def _float32_launch(
    plan: FilterSum,
    columns: List[NativeColumn[DType.float32]],
    scope: Scope,
) raises -> Tuple[
    List[Scalar[DType.float32]], List[Scalar[DType.float32]], List[UInt32]
]:
    """Queue all chunks into disjoint partial ranges; read back once.

    Keep every input, scratch buffer and host readback owner alive until
    synchronization, including when queueing or synchronization raises.
    """
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        var ctx = scope.context()
        var total_rows = 0
        for column in columns:
            total_rows += column.length
        var total_parts = 0
        for column in columns:
            total_parts += _chunk_partials(column.length, total_rows)
        var sums = ctx.enqueue_create_buffer[DType.float32](total_parts)
        var compensations = ctx.enqueue_create_buffer[DType.float32](
            total_parts
        )
        var counts = ctx.enqueue_create_buffer[DType.uint32](total_parts)
        var empty_bits = ctx.enqueue_create_buffer[DType.uint8](1)
        var first_parts = List[Scalar[DType.float32]](
            length=total_parts, fill=0
        )
        var second_parts = List[Scalar[DType.float32]](
            length=total_parts, fill=0
        )
        var count_parts = List[UInt32](length=total_parts, fill=0)
        try:
            ctx.enqueue_memset(counts, UInt32.max)
            var offset = 0
            for column in columns:
                var partials = _chunk_partials(column.length, total_rows)
                if column.has_validity():
                    if plan.filtered:
                        _enqueue_float32[True, True](
                            plan,
                            column,
                            scope,
                            partials,
                            offset,
                            sums,
                            compensations,
                            counts,
                            empty_bits,
                        )
                    else:
                        _enqueue_float32[True, False](
                            plan,
                            column,
                            scope,
                            partials,
                            offset,
                            sums,
                            compensations,
                            counts,
                            empty_bits,
                        )
                elif plan.filtered:
                    _enqueue_float32[False, True](
                        plan,
                        column,
                        scope,
                        partials,
                        offset,
                        sums,
                        compensations,
                        counts,
                        empty_bits,
                    )
                else:
                    _enqueue_float32[False, False](
                        plan,
                        column,
                        scope,
                        partials,
                        offset,
                        sums,
                        compensations,
                        counts,
                        empty_bits,
                    )
                offset += partials
            ctx.enqueue_copy(first_parts.unsafe_ptr(), sums)
            ctx.enqueue_copy(second_parts.unsafe_ptr(), compensations)
            ctx.enqueue_copy(count_parts.unsafe_ptr(), counts)
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            raise error^
        _check_ran(count_parts)
        return (first_parts^, second_parts^, count_parts^)


def _float32_sum(
    plan: FilterSum,
    series: Series,
    scope: Scope,
    zero_copy: Bool,
    mut timings: HandoffTimings,
) raises -> Tuple[Float64, Int]:
    """The compensated total of the kept values and how many were kept."""
    if len(series) == 0:
        return (Float64(0), 0)
    var started = Int(perf_counter_ns())
    var columns = _place_chunks[DType.float32](scope, series, zero_copy)
    timings.upload_ns = Int(perf_counter_ns()) - started
    return _resident_float32_sum(plan, columns^, scope, timings)


def _resident_float32_sum(
    plan: FilterSum,
    var columns: List[NativeColumn[DType.float32]],
    scope: Scope,
    mut timings: HandoffTimings,
) raises -> Tuple[Float64, Int]:
    var started = Int(perf_counter_ns())
    var parts = _float32_launch(plan, columns, scope)
    timings.kernel_ns = Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    var total = Float64(0)
    var count = 0
    for p in range(len(parts[0])):
        total += (
            parts[0][p].cast[DType.float64]()
            - parts[1][p].cast[DType.float64]()
        )
        count += Int(parts[2][p])
    _ = columns^
    timings.finish_ns = Int(perf_counter_ns()) - started
    return (total, count)


def execute_timed(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    """Run an accepted region on Metal and report where the time went.
    With `zero_copy` (the default) the GPU reads every native chunk and
    its bitmap in place; without it the column is copied, for comparison."""
    comptime if METAL_OBJECTS:
        return linked[_ExecuteTimedEntry, "dataframe_native_execute_timed"]()(
            region, zero_copy
        )
    else:
        return _impl_execute_timed(region, zero_copy)


def _impl_execute_timed(
    region: LazyFrame, zero_copy: Bool = True
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if not METAL_TARGET:
        raise Error("Metal hand-off requires an Apple Metal compilation target")
    else:
        if plan_row_filter(region, allow_page=True):
            return execute_row_filter(region, zero_copy)
        if plan_row_text(region):
            return execute_row_text(region)
        if plan_text_like(region):
            return execute_text_like(region, zero_copy)
        if plan_text_split(region):
            return execute_text_split(region)
        if plan_join_text(region):
            return execute_join_text(region)
        if plan_text_length(region):
            return execute_text_length(region)
        var text_fill = plan_text_fill_null(region)
        if text_fill:
            return execute_text_fill_null(region, text_fill.value())
        var string_mapping = plan_text_recode(region)
        if string_mapping:
            return execute_text_recode(region, string_mapping.value())
        var decimal_plan = plan_parse_decimal(region)
        if decimal_plan:
            return execute_parse_decimal(region, decimal_plan.value())
        var integer_json = plan_json_integer(region)
        if integer_json:
            return execute_json_integer(region, integer_json.value())
        var member = plan_json_member(region)
        if member:
            return execute_json_member(region, member.value())
        var concatenation = plan_string_concat(region)
        if concatenation:
            return execute_string_concat(region, concatenation.value())
        var branch = plan_text_branch(region)
        if branch:
            return execute_text_branch(region, branch.value())
        var multiple = plan_text_multiple(region)
        if multiple:
            return execute_text_multiple(region, multiple.value())
        var replace = plan_text_replace(region)
        if replace:
            return execute_text_replace(region, replace.value())
        var summary = plan_text_summary(region)
        if summary:
            return execute_text_summary(region, summary.value())
        var utf8 = plan_utf8_filter(region)
        if utf8:
            return execute_utf8_filter(region, utf8.value())
        if plan_topk(region):
            return execute_topk(region, zero_copy)
        if plan_business_day(region):
            return execute_business_day(region, zero_copy)
        if plan_central(region):
            return execute_central(region, zero_copy)
        if plan_histogram(region):
            return execute_histogram(region, zero_copy)
        var observed = plan_seen_categories(region)
        if observed:
            return execute_seen_categories(region, observed.value(), zero_copy)
        if plan_category_code_compare(region):
            return execute_category_code_compare(region, zero_copy)
        if plan_row_index(region):
            return execute_row_index(region)
        if accepts_frame_gather(region):
            return execute_frame_gather(region, zero_copy)
        if plan_repeat(region):
            return execute_repeat(region)
        if plan_list_sample(region):
            return execute_list_sample(region, zero_copy)
        if plan_list_explode(region):
            return execute_list_explode(region, zero_copy)
        if plan_gather_values(region):
            return execute_gather_values(region, zero_copy)
        if plan_text_integer(region):
            return execute_text_integer(region, zero_copy)
        if plan_date_format(region):
            return execute_date_format(region, zero_copy)
        if accepts_time_grid(region):
            return execute_time_grid(region)
        var interpolate_by = plan_interpolate_by(region)
        if interpolate_by:
            return execute_interpolate_by(region, interpolate_by.value())
        if plan_date_offset(region):
            return execute_date_offset(region, zero_copy)
        if plan_date_part(region):
            return execute_date_part(region, zero_copy)
        if plan_date_combine(region):
            return execute_date_combine(region, zero_copy)
        if plan_date_build(region):
            return execute_date_build(region, zero_copy)
        var duration = plan_duration_build(region)
        if duration:
            return execute_duration_build(region)
        var counts = plan_value_counts(region)
        if counts:
            return execute_value_counts(region, counts.value(), zero_copy)
        if plan_time_bucket(region):
            return execute_time_bucket(region, zero_copy)
        var labels = plan_number_labels(region)
        if labels:
            return execute_number_labels(region, labels.value(), zero_copy)
        if plan_replace_map(region):
            return execute_replace_map(region, zero_copy)
        var grouped_quantile = plan_grouped_quantile(region)
        if grouped_quantile:
            return execute_grouped_quantile(
                region, grouped_quantile.value(), zero_copy
            )
        if plan_merge_ordered(region):
            return execute_merge_ordered(region, zero_copy)
        if plan_general_sort(region):
            return execute_general_sort(region, zero_copy)
        var quantile = plan_quantile(region)
        if quantile:
            return execute_quantile(region, quantile.value(), zero_copy)
        if plan_rank_ordinal(region):
            return execute_rank_ordinal(region, zero_copy)
        var levels = grouping_levels(region)
        if len(levels):
            return execute_levels(region, levels, zero_copy)
        var edges = plan_group_edges(region)
        if edges:
            return execute_group_edges(region, edges.value(), zero_copy)
        if plan_semijoin(region):
            return execute_semijoin(region, zero_copy)
        if accepts_product(region):
            return execute_product(region, zero_copy)
        var cum_product = plan_cum_product(region)
        if cum_product:
            return execute_cum_product(region, zero_copy)
        var integer_power = plan_integer_power(region)
        if integer_power:
            return execute_integer_power(region, zero_copy)
        var projection = plan_projection(region)
        if projection:
            return execute_projection(region, projection.value(), zero_copy)
        var side = promotion_side(region)
        if side >= 0:
            return execute_promotion(region, side, zero_copy)
        if supports_features(region):
            return execute_features(region, zero_copy)
        if plan_pivot(region):
            return execute_pivot(region, zero_copy)
        if plan_unpivot(region):
            return execute_unpivot(region, zero_copy)
        if plan_update_rows(region):
            return execute_update_rows(region, zero_copy)
        if plan_cross_join(region):
            return execute_cross_join(region, zero_copy)
        if plan_equijoin(region):
            return execute_equijoin(region, zero_copy)
        var paired = plan_pair_select(region)
        if paired:
            return execute_pair_select(region, paired.value(), zero_copy)
        var joined_sum = plan_join_filter_sum(region)
        if joined_sum:
            var plan = joined_sum.take()
            var reduced: Optional[Tuple[DataFrame, HandoffTimings]]
            try:
                reduced = execute_join_filter_sum(region, plan, zero_copy)
            except error:
                if not is_device_memory_budget_error(error):
                    raise error^
                # A sparse join can materialize fewer rows than the extra
                # native inputs the resident reduction needs to hold.
                reduced = None
            if reduced:
                return reduced.take()
            var started = Int(perf_counter_ns())
            var filtered_join = filter_join_input(plan)
            var filtering_ns = Int(perf_counter_ns()) - started
            var joined = execute_equijoin(filtered_join, zero_copy)
            var tail = region._plan.with_input(joined[0]).push(
                region._plan._nodes[len(region._plan._nodes) - 1].copy()
            )
            var result = _impl_execute_timed(
                LazyFrame(_context=tail^), zero_copy
            )
            result[1].context_ns += joined[1].context_ns
            result[1].upload_ns += joined[1].upload_ns
            result[1].kernel_ns += joined[1].kernel_ns
            result[1].finish_ns += filtering_ns + joined[1].finish_ns
            return result^
        var inequality = plan_range_search(region)
        if inequality:
            return execute_range_search(region, inequality.value(), zero_copy)
        if plan_asof_search(region):
            return execute_asof_search(region, zero_copy)
        var joined_group = plan_equijoin_group(region)
        if joined_group:
            return execute_equijoin_group(
                region, joined_group.take(), zero_copy
            )
        if plan_search_sorted(region):
            return execute_search_sorted(region, zero_copy)
        var bins = plan_int_bins(region)
        if bins:
            return execute_int_bins(region, bins.value(), zero_copy)
        if plan_list_sets(region):
            return execute_list_sets(region, zero_copy)
        if plan_nested_join(region):
            return execute_nested_join(region)
        if plan_list_concat(region):
            return execute_list_concat(region, zero_copy)
        if plan_list_reverse(region):
            return execute_list_reverse(region, zero_copy)
        if plan_extend(region):
            return execute_extend(region, zero_copy)
        if plan_list_gather(region):
            return execute_list_gather(region, zero_copy)
        if plan_row_shift(region):
            return execute_row_shift(region, zero_copy)
        if plan_entropy(region):
            return execute_entropy(region, zero_copy)
        if plan_peak(region):
            return execute_peak(region, zero_copy)
        var totals = plan_double_reductions(region)
        if totals:
            return execute_double_reductions(region, totals.value(), zero_copy)
        var chain = plan_double_chain(region)
        if chain:
            return execute_double_chain(region, chain.value())
        if plan_double_projection(region):
            return execute_double_projection(region, zero_copy)
        if plan_angles(region):
            return execute_angles(region, zero_copy)
        var close_plan = plan_close(region)
        if close_plan:
            return execute_close(region, close_plan.value(), zero_copy)
        if plan_row_pair(region):
            return execute_row_pair(region, zero_copy)
        if plan_run_projection(region):
            return execute_run_projection(region, zero_copy)
        if plan_time_aggregate(region):
            return execute_time_aggregate(region, zero_copy)
        if plan_rolling_by(region):
            return execute_rolling_by(region, zero_copy)
        var floating_clock = plan_float_clock(region)
        if floating_clock:
            return execute_float_clock(region, floating_clock.value())
        var clock = plan_clock_ewm(region)
        if clock:
            return execute_clock_ewm(region, clock.value())
        var weighted = plan_ewm(region)
        if weighted:
            return execute_ewm(region, weighted.value())
        var interpolated = plan_interpolation(region)
        if interpolated:
            return execute_interpolation(region, interpolated.value())
        var fill_key = plan_frame_mean(region)
        if fill_key:
            return _execute_frame_mean(region, fill_key.value(), zero_copy)
        if plan_row_rolling(region):
            return execute_row_rolling(region, zero_copy)
        if plan_rolling_extrema(region):
            return execute_rolling_extrema(region, zero_copy)
        if plan_distinct(region):
            return execute_distinct(region, zero_copy)
        var reflected_shift = plan_reverse_shift(region)
        if reflected_shift:
            return execute_reverse_shift(region, zero_copy)
        if supports_json(region):
            return execute_json(region)
        if len(record_fields(region)):
            return execute_record(region, zero_copy)
        if supports_update(region):
            return execute_update(region)
        if supports_field(region):
            return execute_field(region)
        var sketch = plan_approx_distinct(region)
        if sketch:
            return execute_approx_distinct(region, sketch.value(), zero_copy)
        var hashes = plan_hash_rows(region)
        if hashes:
            return execute_hash_rows(region, hashes.value(), zero_copy)
        var bits = plan_bit_counts(region)
        if bits:
            return execute_bit_counts(region, bits.value(), zero_copy)
        if Bool(plan_ordered(region)) or Bool(plan_mixed_ordered(region)):
            return execute_ordered(region, zero_copy)
        if plan_array_dot(region):
            return execute_array_dot(region, zero_copy)
        if plan_nested_fields(region):
            return execute_nested_fields(region, zero_copy)
        if plan_list_position(region):
            return execute_list_position(region)
        if plan_array_metrics(region):
            return execute_array_metrics(region, zero_copy)
        if supports_horizontal(region):
            return execute_horizontal_fields(region, zero_copy)
        var selected_dictionary = plan_dictionary_selection(region)
        if selected_dictionary:
            return execute_dictionary_selection(
                region, selected_dictionary.value(), zero_copy
            )
        var validity = plan_validity_summary(region)
        if validity:
            return execute_validity_summary(region, validity.value())
        var logical = _logical_fallback(region)
        if logical:
            var packed = plan_packed_logical(region)
            if packed:
                return execute_packed_logical(region, packed.value(), zero_copy)
            var ballot = plan_predicate_logical(region)
            if ballot:
                var plan = ballot.take()
                var result = execute_predicate_logical(region, plan, zero_copy)
                if not plan.residual:
                    return result^
                var residual = region.copy()
                residual._plan._nodes[
                    len(residual._plan._nodes) - 1
                ].exprs = plan.residual.copy()
                var extra = execute_timed(residual, zero_copy)
                var started = Int(perf_counter_ns())
                var merged = merge_predicate_logical(plan, result[0], extra[0])
                var timings = result[1].copy()
                timings.context_ns += extra[1].context_ns
                timings.upload_ns += extra[1].upload_ns
                timings.kernel_ns += extra[1].kernel_ns
                timings.finish_ns += (
                    extra[1].finish_ns + Int(perf_counter_ns()) - started
                )
                return (merged^, timings^)
            var lowered = logical.value().region.copy()
            lowered._plan._device_memory_limit = (
                region._plan._device_memory_limit
            )
            lowered._plan._device_observation = region._plan._device_observation
            var result = execute_timed(lowered, zero_copy)
            var started = Int(perf_counter_ns())
            var finished = finish_logical(logical.value(), result[0])
            var timings = result[1].copy()
            timings.finish_ns += Int(perf_counter_ns()) - started
            return (finished^, timings^)
        var moments = plan_moments(region)
        if moments:
            if moments.value().grouped:
                return execute_grouped_moments_math(region, zero_copy)
            return execute_global_moments_math(region, zero_copy)
        var normalized = normalize_region(region)
        if not normalized:
            raise Error(
                "Metal unsupported [handoff]: row expressions cannot be fused"
            )
        var selected = normalized.take()
        selected._plan._device_memory_limit = region._plan._device_memory_limit
        selected._plan._device_observation = region._plan._device_observation
        var result = _execute_on_device(selected, zero_copy)
        _ = selected^
        return result^


def _execute_on_device(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    comptime if METAL_OBJECTS:
        return linked[
            _ExecuteOnDeviceEntry, "dataframe_native_execute_on_device"
        ]()(region, zero_copy)
    else:
        return _impl_execute_on_device(region, zero_copy)


def _impl_execute_on_device(
    region: LazyFrame, zero_copy: Bool
) raises -> Tuple[DataFrame, HandoffTimings]:
    var dictionary = plan_dictionary_group(region)
    if dictionary:
        return execute_dictionary_group(region, dictionary.value(), zero_copy)
    var numeric_dictionary = plan_dictionary_numeric(region)
    if numeric_dictionary:
        return execute_dictionary_numeric(
            region, numeric_dictionary.value(), zero_copy
        )
    var means = plan_fractional_means(region)
    if means and means.value().wide:
        return execute_fractional_means(region, means.value(), zero_copy)
    var grouped = plan_grouped(region)
    if grouped:
        return execute_grouped(region, zero_copy)
    if means:
        return execute_fractional_means(region, means.value(), zero_copy)
    var accepted = plan_handoff_sum(region)
    if not accepted:
        if plan_extrema(region):
            return execute_extrema(region, zero_copy)
        if plan_bundle(region):
            return execute_bundle(region, zero_copy)
        if plan_arithmetic(region):
            return execute_arithmetic(region, zero_copy)
        if plan_composition(region):
            return execute_composition(region, zero_copy)
        if plan_predicates(region):
            return execute_predicates(region, zero_copy)
        return execute_composition(region, zero_copy)
    var plan = accepted.take()
    var timings = HandoffTimings()
    var frame = region._plan._frames[
        region._plan._nodes[0].source_slot()
    ].copy()
    var series = frame.column(plan.column)
    if len(series) >= Int(Int32.max):
        raise Error("Metal unsupported [handoff]: 2**31 or more rows")
    var started = Int(perf_counter_ns())
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    _ = scope.context()
    timings.context_ns = Int(perf_counter_ns()) - started
    var integer = Int128(0)
    var floating = Float64(0)
    var count: Int
    if plan.filter_column != plan.column:
        var result = reduce_cross(plan, frame, scope, zero_copy, timings)
        integer = result[0]
        floating = result[1]
        count = result[2]
    elif plan.dtype == DataType.FLOAT32:
        var result = _float32_sum(plan, series, scope, zero_copy, timings)
        floating = result[0]
        count = result[1]
    else:
        var result: Tuple[Int128, Int]
        if plan.dtype == DataType.INT32:
            result = _integer_sum[DType.int32](
                plan, series, scope, zero_copy, timings
            )
        else:
            result = _integer_sum[DType.int64](
                plan, series, scope, zero_copy, timings
            )
        integer = result[0]
        count = result[1]
    var result_frame = _sum_frame(plan, integer, floating, count)
    scope.mark_success()
    return (result_frame^, timings^)


def _sum_frame(
    plan: FilterSum, integer: Int128, floating: Float64, count: Int
) raises -> DataFrame:
    var valid = count >= plan.min_count
    var output: Series
    if plan.dtype == DataType.FLOAT32:
        output = Series(
            plan.output,
            Column[Float32]([floating.cast[DType.float32]()], [valid]),
        )
    else:
        # An Int32 sum is Int64, as an Int64 sum is (`DataType.sum_type`).
        if integer > Int128(Int64.max) or integer < Int128(Int64.min):
            raise data_fault("int64 expression sum overflow")
        output = Series(
            plan.output, Column[Int64]([integer.cast[DType.int64]()], [valid])
        )
    return DataFrame([output^])


def execute(
    region: LazyFrame, *, allow_budget_fallback: Bool = False
) raises -> DataFrame:
    """Run an accepted region on Metal; its columns."""
    from .retained_placement import execute_retained

    if region._plan._retained_reduction:
        return execute_retained(
            region, allow_budget_fallback=allow_budget_fallback
        )
    if region._plan._device_observation:
        region._plan._device_observation.value()[].provider = "metal"
    var result = execute_timed(region)
    result[1].record(region._plan._device_observation)
    return result[0].copy()


comptime _ExecuteTimedEntry = def(LazyFrame, Bool) raises thin -> Tuple[
    DataFrame, HandoffTimings
]


comptime _ExecuteOnDeviceEntry = def(LazyFrame, Bool) raises thin -> Tuple[
    DataFrame, HandoffTimings
]
