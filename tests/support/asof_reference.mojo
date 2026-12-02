"""Quadratic as-of selection by independent ordering and exact distances.

`reference_asof`'s nearest requires nonnull finite right keys; null-position
scan cases are literal fixtures verified against pinned Polars 1.44.2, and
`reference_nearest_scan` replays Polars' ordered nearest scan with null keys
in place.
"""
from std.math import abs, isnan
from std.testing import assert_equal, assert_true
from dataframe import DataFrame
from tests.support.coverage_compare import assert_value


def _less[D: DType](a: Scalar[D], b: Scalar[D]) -> Bool:
    comptime if D.is_floating_point():
        return a < b or (not isnan(a) and isnan(b))
    else:
        return a < b


def reference_asof[
    D: DType
](
    left: List[Scalar[D]],
    right: List[Scalar[D]],
    lv: List[Bool],
    rv: List[Bool],
    lg: List[Int],
    rg: List[Int],
    strategy: String,
    exact: Bool,
    limited: Bool = False,
    integer_bound: Int128 = 0,
    float_bound: Float64 = 0,
) -> List[Int]:
    var result = List[Int]()
    for i in range(len(left)):
        var best = -1
        if lv[i] and lg[i] >= 0:
            for j in range(len(right)):
                if not rv[j] or rg[j] != lg[i] or rg[j] < 0:
                    continue
                var less = _less[D](right[j], left[i])
                var greater = _less[D](left[i], right[j])
                var equal = not less and not greater
                if equal and not exact:
                    continue
                if (strategy == "backward" and greater) or (
                    strategy == "forward" and less
                ):
                    continue
                if limited:
                    comptime if D.is_floating_point():
                        if not (
                            abs(Float64(left[i]) - Float64(right[j]))
                            <= float_bound
                        ):
                            continue
                    else:
                        if (
                            abs(Int128(left[i]) - Int128(right[j]))
                            > integer_bound
                        ):
                            continue
                if best < 0:
                    best = j
                    continue
                if strategy == "backward":
                    if not _less[D](right[j], right[best]):
                        best = j
                elif strategy == "forward":
                    if _less[D](right[j], right[best]):
                        best = j
                else:
                    var closer: Bool
                    var tied: Bool
                    comptime if D.is_floating_point():
                        var candidate = abs(
                            Float64(right[j]) - Float64(left[i])
                        )
                        var previous = abs(
                            Float64(right[best]) - Float64(left[i])
                        )
                        closer = candidate < previous
                        tied = candidate == previous
                    else:
                        var candidate = abs(Int128(right[j]) - Int128(left[i]))
                        var previous = abs(
                            Int128(right[best]) - Int128(left[i])
                        )
                        closer = candidate < previous
                        tied = candidate == previous
                    if closer or (tied and not _less[D](right[j], right[best])):
                        best = j
        result.append(best)
    return result^


def assert_asof_rows(
    actual: DataFrame,
    left: DataFrame,
    right: DataFrame,
    selected: List[Int],
    names: List[String],
    right_names: List[String],
) raises:
    assert_equal(actual.columns(), names)
    assert_equal(actual.height(), left.height())
    assert_equal(len(selected), left.height())
    for name in left.columns():
        assert_true(actual.column(name).dtype() == left.column(name).dtype())
        for row in range(left.height()):
            assert_value(actual.item(row, name), left.item(row, name))
    for index in range(len(right_names)):
        var name = right_names[index]
        var output_name = names[len(left.columns()) + index]
        assert_true(
            actual.column(output_name).dtype() == right.column(name).dtype()
        )
        for row in range(left.height()):
            if selected[row] < 0:
                assert_true(actual.item(row, output_name).is_null())
            else:
                assert_value(
                    actual.item(row, output_name),
                    right.item(selected[row], name),
                )


def reference_nearest_scan(
    left: List[Int64],
    right: List[Int64],
    lv: List[Bool],
    rv: List[Bool],
    lg: List[Int],
    rg: List[Int],
    exact: Bool,
    limited: Bool = False,
    bound: Int128 = 0,
) -> List[Int]:
    """Nearest as-of rows by the ordered scan of Polars' nearest kernel,
    restarted for every left row. Each group's right rows are taken in
    input order with null keys in place, so the right keys must ascend
    within each group (nulls anywhere); a negative group never matches."""
    var groups = 0
    for g in rg:
        groups = max(groups, g + 1)
    var members = List[List[Int]](length=groups, fill=List[Int]())
    for j in range(len(right)):
        if rg[j] >= 0:
            members[rg[j]].append(j)
    var result = List[Int]()
    for i in range(len(left)):
        var best = -1
        if lv[i] and lg[i] >= 0 and lg[i] < groups:
            ref rows = members[lg[i]]
            var n = len(rows)
            var value = left[i]
            # The first non-null key above the left key.
            var upper = 0
            while upper < n:
                if rv[rows[upper]] and right[rows[upper]] > value:
                    break
                upper += 1
            if (
                exact
                and upper > 0
                and rv[rows[upper - 1]]
                and right[rows[upper - 1]] == value
            ):
                best = rows[upper - 1]
            else:
                # Later rows with an equal key extend the candidate.
                while (
                    upper + 1 < n
                    and rv[rows[upper]]
                    and rv[rows[upper + 1]]
                    and right[rows[upper + 1]] == right[rows[upper]]
                ):
                    upper += 1
                var smaller = -1
                for cursor in range(upper):
                    if not rv[rows[cursor]]:
                        continue
                    if right[rows[cursor]] >= value:
                        break
                    smaller = rows[cursor]
                best = smaller
                if upper < n:
                    var candidate = rows[upper]
                    if best < 0 or abs(
                        Int128(right[candidate]) - Int128(value)
                    ) <= abs(Int128(value) - Int128(right[best])):
                        best = candidate
            if (
                best >= 0
                and limited
                and abs(Int128(value) - Int128(right[best])) > bound
            ):
                best = -1
        result.append(best)
    return result^
