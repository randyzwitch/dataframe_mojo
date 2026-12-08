"""Float64 tolerance rules shared by the CPU and Metal answer checks.

Unordered row comparison with bounded Float64 tolerance matching, the
numerical policy file format, and the Parquet dtype check for exported
answers. The CPU suite answers (suite_answers.py) and the Apple numeric
audit (apple/bench_apple.py numeric-audit) both use it.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from typing import Any, Iterable, Sequence


DEFAULT_RTOL = 1e-9
DEFAULT_ATOL = 1e-12
POLICY_FORMAT = "dataframe-metal-numerical-policy-v1"
EXPECTED_SOURCES = {
    "benchmarks/suites/h2o.mojo", "benchmarks/suites/pdsh.mojo", "benchmarks/suites/tpcds.mojo"
}


def _float_token(value: float) -> tuple[str, Any]:
    if math.isnan(value):
        return ("nan", None)
    if value == 0.0:
        return ("zero", 0.0)
    return ("float", value)


def _exact_token(value: Any) -> tuple[type, Any]:
    """Hashable exact identity, with DataFrame-style NaN and signed-zero equality."""
    if type(value) is float:
        return (float, _float_token(value))
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"exact comparison value is unhashable: {type(value).__name__}") from exc
    return (type(value), value)


def _close_value(left: Any, right: Any, rtol: float, atol: float) -> bool:
    if left is None or right is None:
        return left is None and right is None
    if type(left) is not float or type(right) is not float:
        raise ValueError("tolerant columns require Float64 values or nulls")
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    if math.isinf(left) or math.isinf(right):
        return left == right
    # Explicitly symmetric threshold; signed zeros compare equal.
    return abs(left - right) <= max(atol, rtol * max(abs(left), abs(right)))


def _perfect_match(expected: Sequence[tuple[Any, ...]], actual: Sequence[tuple[Any, ...]],
                   tolerant_positions: Sequence[int], rtol: float, atol: float,
                   remaining_pairs: int) -> tuple[bool, int, bool]:
    """Find a bipartite perfect matching using iterative augmenting BFS."""
    adjacency: list[list[int]] = []
    pairs = 0
    for left_row in expected:
        neighbors = []
        for right_index, right_row in enumerate(actual):
            pairs += 1
            if pairs > remaining_pairs:
                return False, pairs - 1, True
            if all(_close_value(left_row[i], right_row[i], rtol, atol) for i in tolerant_positions):
                neighbors.append(right_index)
        adjacency.append(neighbors)

    left_match: list[int | None] = [None] * len(expected)
    right_match: list[int | None] = [None] * len(actual)
    for root in range(len(expected)):
        queue = deque([root])
        seen_left = {root}
        parent_right: dict[int, int] = {}
        free_right = None
        while queue and free_right is None:
            left = queue.popleft()
            for right in adjacency[left]:
                if right in parent_right:
                    continue
                parent_right[right] = left
                mate = right_match[right]
                if mate is None:
                    free_right = right
                    break
                if mate not in seen_left:
                    seen_left.add(mate)
                    queue.append(mate)
        if free_right is None:
            return False, pairs, False
        right = free_right
        while True:
            left = parent_right[right]
            previous_right = left_match[left]
            left_match[left] = right
            right_match[right] = left
            if previous_right is None:
                break
            right = previous_right
    return True, pairs, False


def compare_rows(
    expected: Iterable[Sequence[Any]],
    actual: Iterable[Sequence[Any]],
    columns: Sequence[str],
    tolerant_columns: Iterable[str],
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_candidate_pairs: int = 1_000_000,
) -> dict[str, Any]:
    """Compare unordered row multisets, tolerating only named Float64 columns.

    Exact fields partition rows first. Within each exact-key bucket, approximate
    float rows are compared by bipartite perfect matching so nontransitive
    closeness cannot make greedy pairing accept or reject the wrong multiset.
    The candidate-pair budget is global; exhaustion returns ``unverified``.
    """
    if not math.isfinite(rtol) or rtol < 0 or not math.isfinite(atol) or atol < 0:
        raise ValueError("rtol and atol must be finite nonnegative values")
    if type(max_candidate_pairs) is not int or max_candidate_pairs < 0:
        raise ValueError("max_candidate_pairs must be a nonnegative integer")
    names = list(columns)
    if len(set(names)) != len(names):
        raise ValueError("columns must be unique")
    tolerant = set(tolerant_columns)
    unknown = tolerant - set(names)
    if unknown:
        raise ValueError(f"unknown tolerant columns: {sorted(unknown)}")
    tol_positions = [i for i, name in enumerate(names) if name in tolerant]
    exact_positions = [i for i, name in enumerate(names) if name not in tolerant]

    def materialize(rows: Iterable[Sequence[Any]], label: str) -> list[tuple[Any, ...]]:
        result = []
        for index, row in enumerate(rows):
            if not isinstance(row, (tuple, list)) or len(row) != len(names):
                raise ValueError(f"{label} row {index} width does not match columns")
            values = tuple(row)
            for pos in tol_positions:
                value = values[pos]
                if value is not None and type(value) is not float:
                    raise ValueError(f"{label} row {index} tolerant column {names[pos]} is not Float64 or null")
            result.append(values)
        return result

    left = materialize(expected, "expected")
    right = materialize(actual, "actual")
    if len(left) != len(right):
        return {"status": "different", "compared_rows": min(len(left), len(right)),
                "expected_rows": len(left), "actual_rows": len(right), "candidate_pairs": 0,
                "reason": "row_count_mismatch"}

    def bucketize(rows: Sequence[tuple[Any, ...]]) -> dict[tuple[Any, ...], list[tuple[Any, ...]]]:
        buckets: dict[tuple[Any, ...], list[tuple[Any, ...]]] = defaultdict(list)
        for row in rows:
            key = tuple(_exact_token(row[i]) for i in exact_positions)
            buckets[key].append(row)
        return buckets

    left_buckets, right_buckets = bucketize(left), bucketize(right)
    if set(left_buckets) != set(right_buckets):
        return {"status": "different", "compared_rows": len(left), "expected_rows": len(left),
                "actual_rows": len(right), "candidate_pairs": 0, "reason": "exact_key_mismatch"}
    for key in left_buckets:
        if len(left_buckets[key]) != len(right_buckets[key]):
            return {"status": "different", "compared_rows": len(left), "expected_rows": len(left),
                    "actual_rows": len(right), "candidate_pairs": 0, "reason": "exact_key_multiplicity_mismatch"}

    budget_left = max_candidate_pairs
    total_pairs = 0
    for key, left_group in left_buckets.items():
        right_group = right_buckets[key]
        if not tol_positions:
            continue
        matched, pairs, exhausted = _perfect_match(left_group, right_group, tol_positions, rtol, atol, budget_left)
        total_pairs += pairs
        budget_left -= pairs
        if exhausted:
            return {"status": "unverified", "compared_rows": 0, "expected_rows": len(left),
                    "actual_rows": len(right), "candidate_pairs": total_pairs,
                    "reason": "candidate_pair_budget_exceeded"}
        if not matched:
            return {"status": "different", "compared_rows": len(left), "expected_rows": len(left),
                    "actual_rows": len(right), "candidate_pairs": total_pairs,
                    "reason": "no_tolerant_perfect_matching"}
    return {"status": "equal", "compared_rows": len(left), "expected_rows": len(left),
            "actual_rows": len(right), "candidate_pairs": total_pairs, "reason": None}


def validate_policy(policy: Any) -> dict[str, Any]:
    if not isinstance(policy, dict) or policy.get("format") != POLICY_FORMAT:
        raise ValueError("policy has unsupported format")
    if type(policy.get("rtol")) not in (int, float) or type(policy.get("atol")) not in (int, float):
        raise ValueError("policy rtol/atol must be numeric")
    if policy["rtol"] != DEFAULT_RTOL or policy["atol"] != DEFAULT_ATOL:
        raise ValueError("policy tolerances must be exactly rtol=1e-9 and atol=1e-12")
    if policy.get("comparison") != "abs(a-b) <= max(atol, rtol * max(abs(a), abs(b)))":
        raise ValueError("policy comparison expression is unsupported")
    pins = policy.get("source_sha256")
    if not isinstance(pins, dict) or set(pins) != EXPECTED_SOURCES:
        raise ValueError("policy must pin exactly the H2O, PDS-H, and TPC-DS source files")
    for path, digest in pins.items():
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid source hash for {path}")
    cases = policy.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise ValueError("policy cases must be a nonempty object")
    for identity, columns in cases.items():
        if not isinstance(identity, str) or identity.count("/") != 1 or not all(identity.split("/")):
            raise ValueError(f"invalid policy case identity {identity!r}")
        if not isinstance(columns, list) or not columns or any(not isinstance(col, str) or not col for col in columns):
            raise ValueError(f"policy columns for {identity} must be a nonempty string list")
        if len(set(columns)) != len(columns):
            raise ValueError(f"duplicate policy column for {identity}")
    return policy


def _physical_dtype_matches(name: str, arrow_type: Any, pa: Any) -> bool:
    aliases = {
        "string": lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
        "bool": pa.types.is_boolean,
        "int8": pa.types.is_int8, "int16": pa.types.is_int16,
        "int32": pa.types.is_int32, "int64": pa.types.is_int64,
        "uint8": pa.types.is_uint8, "uint16": pa.types.is_uint16,
        "uint32": pa.types.is_uint32, "uint64": pa.types.is_uint64,
        "float32": pa.types.is_float32, "float64": pa.types.is_float64,
        "date": lambda t: pa.types.is_date32(t) or pa.types.is_date64(t),
    }
    if name in aliases:
        return aliases[name](arrow_type)
    match = re.fullmatch(r"(?:decimal32|decimal64|decimal128|decimal)\[(\d+),(\d+)\]", name)
    if match:
        # Parquet retains decimal precision/scale; Arrow may materialize the
        # value in native narrow storage or decimal128. The original Mojo
        # storage dtype remains exact in the hash-verified sidecar comparison.
        return (pa.types.is_decimal(arrow_type) and getattr(arrow_type, "bit_width", 128) in (32, 64, 128)
                and arrow_type.precision == int(match.group(1)) and arrow_type.scale == int(match.group(2)))
    match = re.fullmatch(r"datetime\[(s|ms|us|ns)\]", name)
    if match:
        return pa.types.is_timestamp(arrow_type) and arrow_type.unit == match.group(1)
    raise ValueError(f"unsupported logical dtype for physical Parquet check: {name}")
