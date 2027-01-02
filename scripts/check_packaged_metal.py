"""Check public Metal profiles and automatic placement against macOS packages.

The source checkout deliberately disables calibration. Build the same modules
as a release and require the running provider to report the package identity
before entering any test with a development-build guard.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "placement-package"
BINARY = OUTPUT / "placements"


def contracts():
    cases = {}
    for path in sorted((ROOT / "tests/execution_modes").glob("test_*.mojo")):
        name = None
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("def "):
                name = line[4:].partition("(")[0]
            if "if not runtime_build_id().startswith(" in line:
                if not name or not re.fullmatch("test_[a-zA-Z0-9_]+", name):
                    raise ValueError(f"Unrecognized calibration guard in {path}")
                if name in cases:
                    raise ValueError(f"Duplicate calibration contract {name}")
                cases[name] = ".".join(path.relative_to(ROOT).with_suffix("").parts)
    if not cases:
        raise ValueError("No guarded calibration contracts were found")
    # Exercise budget handling and replay with the same packaged provider.
    cases.update({
        "test_metal_clock_ewm":
            "tests.execution_modes.test_metal_clock_ewm",
        "test_metal_clock_ewm_declines":
            "tests.execution_modes.test_metal_clock_ewm",
        "test_metal_clock_ewm_timestamp_order_and_chunks":
            "tests.execution_modes.test_metal_clock_ewm",
        "test_metal_clock_ewm_shuffled_dates_and_close_ticks":
            "tests.execution_modes.test_metal_clock_ewm",
        "test_metal_asof_mixed_group_index_and_stable_duplicates":
            "tests.execution_modes.test_metal_asof_search",
        "test_metal_plain_string_groups_preserve_labels_and_order":
            "tests.execution_modes.test_metal_dictionary_group",
        "test_metal_plain_string_group_domain_limits":
            "tests.execution_modes.test_metal_dictionary_group",
        "test_metal_asof_nullable_clock_and_group_boundaries":
            "tests.execution_modes.test_metal_asof_search",
        "test_metal_integer_higher_moments_across_chunks":
            "tests.execution_modes.test_metal_rolling_central",
        "test_metal_rolling_central_clips_windows_and_preserves_halo":
            "tests.execution_modes.test_metal_rolling_central",
        "test_metal_rolling_central_limits_and_constant_windows":
            "tests.execution_modes.test_metal_rolling_central",
        "test_metal_central_fisher_bias_nulls_and_extremes":
            "tests.execution_modes.test_metal_central_stats",
        "test_metal_central_windows_and_large_offset":
            "tests.execution_modes.test_metal_central_stats",
        "test_metal_asof_nearest_nulls_interrupt_duplicates":
            "tests.execution_modes.test_metal_asof_search",
        "test_metal_asof_native_integers_preserve_distances":
            "tests.execution_modes.test_metal_asof_search",
        "test_metal_asof_tiles_reuse_the_right_index":
            "tests.execution_modes.test_metal_asof_search",
        "test_metal_asof_floating_clocks_and_tolerance":
            "tests.execution_modes.test_metal_asof_search",
        "test_metal_window_order_float_bits_ties_and_limits":
            "tests.execution_modes.test_metal_rolling_extrema",
        "test_metal_window_order_native_precision_and_rank_domains":
            "tests.execution_modes.test_metal_rolling_extrema",
        "test_metal_zoned_buckets_match_local_time_across_windows":
            "tests.execution_modes.test_metal_time_buckets",
        "test_metal_zoned_month_boundaries_resolve_gaps_and_folds":
            "tests.execution_modes.test_metal_date_parts",
        "test_metal_zoned_date_fields_across_transitions":
            "tests.execution_modes.test_metal_date_parts",
        "test_metal_zoned_calendar_and_elapsed_windows":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_calendar_clock_tiles_index_and_budget":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_calendar_ranges_variable_days_and_clamped_offsets":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_time_uint64":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_time_narrow_integers":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_shared_time_extrema":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_time_prefix_ranges":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_time_prefix_large_overlap":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_time_window_valid_counts":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_time_window_arg_extrema":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_int64_time_windows":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_boolean_time_ranges":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_rolling_window_ranges":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_dynamic_window_pages":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_dynamic_temporal_extrema":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_dynamic_overlapping_ranges_and_boundary_rules":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_dynamic_elapsed_sparse_and_repeated_hours":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_calendar_dynamic_daylight_and_month_groups":
            "tests.execution_modes.test_metal_time_aggregate",
        "test_metal_rolling_repeated_hour_and_clamped_timestamps":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_calendar_window_clamping_and_statistics":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_calendar_round_cutoffs_limits_and_nulls":
            "tests.execution_modes.test_metal_time_buckets",
        "test_metal_calendar_window_index_and_extremes":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_window_order_sorted_clock_mixed_values":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_wide_fixed_measurements_share_trees":
            "tests.execution_modes.test_metal_row_rolling",
        "test_metal_half_fixed_measurements_keep_dtype_and_empty_rules":
            "tests.execution_modes.test_metal_row_rolling",
        "test_metal_rolling_float_tree_order_chunks_and_tiles":
            "tests.execution_modes.test_metal_row_rolling",
        "test_metal_tree_fixed_extrema_nan_ties_and_memory":
            "tests.execution_modes.test_metal_rolling_extrema",
        "test_metal_tree_extrema_exact_wide_and_narrow_values":
            "tests.execution_modes.test_metal_rolling_extrema",
        "test_metal_tree_clock_extrema_edges_ties_and_tiles":
            "tests.execution_modes.test_metal_rolling_by",
        "test_metal_short_window_order_tiles_seed_and_cutoff":
            "tests.execution_modes.test_metal_rolling_extrema",
        "test_metal_float_clock_ties_nulls_and_source_order":
            "tests.execution_modes.test_metal_float_clock",
        "test_metal_float_clock_tree_levels_and_late_budget":
            "tests.execution_modes.test_metal_float_clock",
        "test_metal_short_clock_order_tiles_and_duplicates":
            "tests.execution_modes.test_metal_rolling_by",
        "run_walkthrough": "apple_metal",
        "test_metal_membership_tuple_preserves_positions_and_bounds":
            "tests.execution_modes.test_metal_semijoin",
        "test_metal_membership_labels_nan_signed_zero_and_null_components":
            "tests.execution_modes.test_metal_semijoin",
        "test_metal_window_features_preserve_sources_and_routing":
            "tests.execution_modes.test_metal_feature_columns",
        "test_metal_double_summary_extrema_special_values_and_ties":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_double_summary_filtered_positions_and_partial_widths":
            "tests.execution_modes.test_metal_double_reduce",
        "test_resident_mixed_float64_shares_packed_counts":
            "tests.execution_modes.test_metal_double_reduce",
        "test_resident_mixed_float64_numeric_text_and_pairs":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_resident_double_reductions_packed_windows":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_resident_double_reductions_sensitive_totals":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_double_chain_shared_mask_reordered_fields_and_exact_partials":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_double_chain_programs_nulls_declines_and_empty":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_double_chain_replays_order_sensitive_and_nonfinite_outputs":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_mixed_validity_counts":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_mixed_validity_budgets":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_matching_typed_comparison_bounds":
            "tests.execution_modes.test_metal_predicates",
        "test_metal_predicate_validity_counts":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_predicate_validity_nested_and_temporal":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_base64_decode_rows":
            "tests.execution_modes.test_metal_text_lengths",
        "test_metal_base64_decode_binary_alphabet":
            "tests.execution_modes.test_metal_text_lengths",
        "test_metal_base64_encode_rows":
            "tests.execution_modes.test_metal_text_lengths",
        "test_metal_text_validity_summary_counts":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_binary_validity_windows":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_validity_summary_mixed_counts":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_validity_summary_parent_bits_and_constants":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_validity_summary_budget_and_placement":
            "tests.execution_modes.test_metal_validity_summary",
        "test_metal_windowed_pair_summaries":
            "tests.execution_modes.test_metal_public_pairs",
        "test_metal_windowed_pair_edges":
            "tests.execution_modes.test_metal_public_pairs",
        "test_metal_public_lazy_pair_select_matches_cpu_with_nullable_filtered_pairs":
            "tests.execution_modes.test_metal_public_pairs",
        "test_metal_public_pair_select_rejects_unmatched_or_non_int32_inputs":
            "tests.execution_modes.test_metal_public_pairs",
        "test_metal_windowed_moment_int64_extremes":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_windowed_moments":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_windowed_moment_boundaries":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_mixed_filter_summaries":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_mixed_filter_summary_boundaries":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_text_summary_reuses_device_flags_for_all_fields":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_text_summary_preflight_and_fallback":
            "tests.execution_modes.test_metal_text_summary",
        "test_metal_resident_summary_checked_conditions":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_summary_typed_windows":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_numeric_bitmap_boundaries":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_row_text":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_row_text_limits":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_mixed_summary_windows":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_sum_minimum_scratch":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_numeric_grid_windows":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_bitmap_float_proof":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_windowed_float_proof":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_packed_pair_windows":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_count_windows":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_validity_all_layouts":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_validity_pages_and_transfers":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_counts_all_snapshot_layouts":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_counts_reuse_validity_and_bound_downloads":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_boolean_truth_tables":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_boolean_reuses_slots_within_budget":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_filtered_summary_reuses_selection":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_filtered_summary_moments_nulls_and_budget":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_intersects_text_and_numeric_masks":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_predicate_chain_windows_and_preflight":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_text_predicate_selection_and_ranking":
            "tests.execution_modes.test_metal_resident",
        "test_metal_resident_text_predicate_transfers_and_budget":
            "tests.execution_modes.test_metal_resident",
        "test_metal_regex_replace_templates":
            "tests.execution_modes.test_metal_text_replace",
        "test_metal_regex_replacement_column":
            "tests.execution_modes.test_metal_text_replace",
        "test_metal_regex_replace_budget":
            "tests.execution_modes.test_metal_text_replace",
        "test_metal_list_concat_slices_and_nulls":
            "tests.execution_modes.test_metal_list_concat",
        "test_metal_list_concat_empty_and_declines":
            "tests.execution_modes.test_metal_list_concat",
        "test_metal_literal_replacement_columns_preserve_row_alignment":
            "tests.execution_modes.test_metal_text_replace",
        "test_metal_literal_replacement_limits_unicode_aliases_and_nulls":
            "tests.execution_modes.test_metal_text_replace",
        "test_metal_row_regex_patterns":
            "tests.execution_modes.test_metal_row_text",
        "test_metal_row_regex_preflight":
            "tests.execution_modes.test_metal_row_text",
        "test_metal_row_text_independent_slices_and_nulls":
            "tests.execution_modes.test_metal_row_text",
        "test_metal_row_text_preflights_late_pairs":
            "tests.execution_modes.test_metal_row_text",
        "test_metal_regex_match_lists":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_match_window_budget":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_capture_priority_names_and_empty_strings":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_capture_budget_and_parent_validity":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_find_trailing_dot":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_long_repetitions":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_variable_choices":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_repeated_choices":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_fixed_regex_literals":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_program_priorities_and_empty_matches":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_regex_program_budget_and_declines":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_unicode_class_repeats_and_properties":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_ascii_class_regex_groups_anchors_and_suffixes":
            "tests.execution_modes.test_metal_utf8_literal_predicate",
        "test_metal_disk_merge_stability_and_prefixes":
            "tests.execution_modes.test_metal_sort_runs",
        "test_metal_disk_merge_rank_order_and_io":
            "tests.execution_modes.test_metal_sort_runs",
        "test_metal_sort_runs_fragmented_boolean_and_float_keys":
            "tests.execution_modes.test_metal_sort_runs",
        "test_metal_sort_runs_global_ranks_and_group_consumers":
            "tests.execution_modes.test_metal_sort_runs",
        "test_metal_general_sort_fragmented_lexicographic_full_and_bounded":
            "tests.execution_modes.test_metal_general_sort",
        "test_metal_calibration_validates_all_identity_dimensions_and_layouts":
            "tests.execution_modes.test_metal_handoff",
        "test_metal_composed_fault_budget_declines_before_launch":
            "tests.execution_modes.test_metal_composed_fault_budget",
        "test_metal_adjudication_preserves_discarded_gpu_attempt":
            "tests.execution_modes.test_metal_reporting",
        "test_metal_plain_text_membership_windows":
            "tests.execution_modes.test_metal_semijoin",
        "test_metal_plain_text_joins_share_ids_across_chunks":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_group_partitions_nullable_wide_keys":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_resident_grouped_partition_order":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_partition_skew":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_partition_moments":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_packed_predicate_budget":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_text_keys":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_binary_keys":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_text_capacity":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_conditional_values":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_typed_values":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_selection_retry":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_selection_moments":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_moments_reuse_scan":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_moment_limits_and_faults":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_logical_keys":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_repeated_labels":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_dictionary_boundaries":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_filters_and_tuples":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_resident_grouped_capacity_and_preflight":
            "tests.execution_modes.test_metal_resident_group",
        "test_metal_grouped_null_counts_share_selected_validity":
            "tests.execution_modes.test_metal_grouped_reductions",
        "test_metal_direct_group_spills_source_positions_under_budget":
            "tests.execution_modes.test_metal_grouped_reductions",
        "test_metal_direct_group_beyond_one_table_in_input_order":
            "tests.execution_modes.test_metal_grouped_reductions",
        "test_metal_join_selected_mixed_group_statistics":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_group_surpasses_one_table":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_group_spills_and_replays_tickets":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_group_retries_in_join_order":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_group_spilled_text_build_and_empty":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_string_domain_windows":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_build_staging_boundary":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_spills_build_and_probe":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_spill_unmatched_and_late_hits":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_reuses_build_across_probe_windows":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_streams_payload_pages":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_page_order_rejects_cross_page_errors":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_join_validation_empty_and_late_fanout_budget":
            "tests.execution_modes.test_metal_equijoin",
        "test_metal_filtered_double_topk_profile_uses_ranked_tickets":
            "tests.execution_modes.test_metal_topk",
        "test_metal_topk_native_order_for_snapshots_and_scans":
            "tests.execution_modes.test_metal_topk",
        "test_metal_resident_large_topk_keeps_original_tickets":
            "tests.execution_modes.test_metal_topk",
        "test_metal_equijoin_output_windows_split_duplicate_ranges":
            "tests.execution_modes.test_metal_equijoin_pairs",
        "test_metal_filtered_topk_budget_replays_after_partial_ranking":
            "tests.execution_modes.test_metal_topk",
        "test_metal_implicit_null_sum_requires_a_native_range_and_one_output":
            "tests.execution_modes.test_metal_conditionals",
        "test_metal_implicit_null_sum_uses_filtered_scan_for_nullable_chunks":
            "tests.execution_modes.test_metal_conditionals",
        "test_metal_binary64_reductions_chunked_and_bounded":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_binary64_reductions_empty_null_and_subnormal":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_binary64_reductions_replay_sensitive_totals":
            "tests.execution_modes.test_metal_double_reduce",
        "test_metal_binary64_logarithm_bases_and_small_increments":
            "tests.execution_modes.test_metal_double_projection",
        "test_metal_binary64_log_sign_masks_and_program_keys":
            "tests.execution_modes.test_metal_double_projection",
        "test_metal_binary64_logarithm_exact_powers_and_domains":
            "tests.execution_modes.test_metal_double_projection",
        "test_metal_binary64_projection_values_and_chunk_alignment":
            "tests.execution_modes.test_metal_double_projection",
        "test_metal_binary64_close_tolerance_neighbors":
            "tests.execution_modes.test_metal_double_projection",
        "test_metal_binary64_comparison_placement_and_budget":
            "tests.execution_modes.test_metal_double_projection",
        "test_metal_binary64_fused_program_placement_and_replay":
            "tests.execution_modes.test_metal_double_projection",
        "test_combined_memory_pressure_and_readback_recovery":
            "tests.execution_modes.test_mojo_gpu_scratch_pool",
    })
    return cases


def execution_contracts(cases, root=ROOT):
    """Include the execution groups wherever the test modules live."""
    selected = cases.copy()
    for path in sorted((root / "tests").rglob("test_*.mojo")):
        source = path.read_text(encoding="utf-8")
        if not re.search(r"^# contract-group: execution\.[\w.]+$", source, re.M):
            continue
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        found = set()
        for line in source.splitlines():
            if not line.startswith("def test_"):
                continue
            match = re.fullmatch(r"def (test_\w+)\(\)(?: raises)?:", line.rstrip())
            if not match:
                raise ValueError(f"Unsupported contract in {path}: {line}")
            name = match[1]
            if name in found or selected.get(name, module) != module:
                raise ValueError(f"Duplicate execution contract {name} in {path}")
            found.add(name)
            selected[name] = module
        if not found:
            raise ValueError(f"No execution contracts in {path}")
    if len(selected) == len(cases):
        raise ValueError("No additional execution contracts found")
    return selected


def build_driver(cases, *, execution=False):
    lines = [
        "from std.sys import argv",
        "from metal_api_profile import run_audit",
        "from dataframe_metal.accelerator.gpu.identity import runtime_build_id",
    ]
    lines.extend(f"from {module} import {name}" for name, module in cases.items())
    lines.extend([
        "",
        "def main() raises:",
        "    var args = argv()",
        "    var actual = runtime_build_id()",
        '    if not actual.startswith("dataframe-mojo-metal-v2;cpu="):',
        '        raise Error("Missing Metal package identity")',
        '    if len(args) == 2 and String(args[1]) == "--strict":',
        "        run_audit()",
        "        return",
        '    if len(args) != 3 or actual != String(args[1]):',
        '        raise Error("Expected the built Metal package, found ", actual)',
        "    var name = String(args[2])",
    ])
    for name in cases:
        lines.extend([f'    if name == "{name}":', f"        {name}()", "        return"])
    lines.append('    raise Error("Unknown contract ", name)')
    driver = OUTPUT / "placements.mojo"
    driver.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Like metal_validation_receipt.py, isolate transitive test imports from
    # the checkout. The driver and the tests must resolve the same packages.
    with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
        harness = Path(directory)
        shutil.copytree(ROOT / "tests", harness / "tests")
        if execution:
            # Some execution tests import benchmark fixture builders.
            shutil.copytree(ROOT / "benchmarks", harness / "benchmarks")
        # Both examples import the same isolated release modules.
        # Do not put the checkout on the compiler search path.
        for example in ("metal_api_profile.mojo", "apple_metal.mojo"):
            shutil.copyfile(ROOT / "examples" / example, harness / example)
        subprocess.run(
            ["mojo", "build", "-O2", "-j", "1", "--target-accelerator=metal:1",
             "-I", OUTPUT, "-I", harness, driver, "-o", BINARY],
            cwd=harness, check=True,
        )


def verify(cases, *, fixture_dir=None):
    metadata = json.loads((OUTPUT / "provider.json").read_text(encoding="utf-8"))
    identity = metadata["runtime_build_id"]
    print(f"Metal package {identity}", flush=True)
    env = dict(os.environ)
    env.pop("DATAFRAME_ACCEL_MEMORY_LIMIT", None)
    env["DATAFRAME_HANDOFF_CALIBRATION"] = ""
    if fixture_dir is not None:
        env["COVERAGE_TEST_TMP"] = str(fixture_dir)
    failed = []
    for name in cases:
        # Warmup history and context creation must never leak into the next case.
        print(f"Running {name}", flush=True)
        result = subprocess.run([BINARY, identity, name], env=env, cwd=ROOT)
        if result.returncode:
            failed.append(name)
        else:
            print(f"Passed {name}", flush=True)
    if failed:
        raise SystemExit(f"Failed packaged Metal contracts: {failed}")
    print(f"Passed all {len(cases)} packaged Metal placement contracts", flush=True)
    # The identical binary just checked its identity against provider.json
    # in each process. The example requires exactly one --strict argument.
    log = OUTPUT / "metal-api.log"
    print(f"Running strict public profiles. Output goes to {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        subprocess.run([BINARY, "--strict"], env=env, cwd=ROOT, stdout=stream, check=True)
    subprocess.run(
        [sys.executable, ROOT / "scripts/metal_profile_report.py", log],
        cwd=ROOT, check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execution", action="store_true",
        help="also run every execution contract against the same packages",
    )
    args = parser.parse_args()
    cases = contracts()
    if args.execution:
        cases = execution_contracts(cases)
    print(f"Selected {len(cases)} packaged contracts", flush=True)
    subprocess.run(
        [sys.executable, ROOT / "scripts/build_package.py", "--output", OUTPUT,
         "--provider", "metal"],
        cwd=ROOT, check=True,
    )
    build_driver(cases, execution=args.execution)
    if args.execution:
        with tempfile.TemporaryDirectory(dir=OUTPUT) as directory:
            verify(cases, fixture_dir=directory)
    else:
        verify(cases)


if __name__ == "__main__":
    main()
