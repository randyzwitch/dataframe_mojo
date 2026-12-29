"""Price both input geometries and observed duplicate fanout, including payload gather."""

from std.collections import Dict
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.join_type import JOIN_FULL, JOIN_INNER, JOIN_LEFT, JOIN_RIGHT
from dataframe.placement import calibration_path
from .equijoin_plan import (
    EquiJoinPlan,
    equijoin_key,
    _key_supported,
    needs_join_labels,
)
from .group_key_format import KEY_TYPES
from .group_keys import sample_key_word
from .row_selection_layout import gather_layout, row_scan_frame


comptime EXACT_BUILD_LIMIT = 4096
comptime FANOUT_SAMPLE_ROWS = 256


def _sample_tuple(columns: List[Series], row: Int) raises -> Optional[String]:
    var key = String()
    for col in columns:
        var value = col.get(row)
        if value.is_null():
            return None
        var token: String
        if col.dtype() == DataType.STRING:
            token = value.string()
        else:
            token = String(sample_key_word(value, col.dtype()))
        key += String(token.byte_length()) + ":" + token
    return key^


def _fanout(
    build: DataFrame,
    probe: DataFrame,
    bk: List[String],
    pk: List[String],
    outer: Bool,
    full: Bool = False,
) raises -> String:
    # Use an exact bounded build histogram. Sampling the build alone could
    # miss a hot duplicate key and price a cross product as a sparse gather.
    if (
        not build.height()
        or not probe.height()
        or build.height() > EXACT_BUILD_LIMIT
        or (full and probe.height() > EXACT_BUILD_LIMIT)
    ):
        return String()
    var b = List[Series]()
    var p = List[Series]()
    for i in range(len(bk)):
        b.append(build.column(bk[i]))
        p.append(probe.column(pk[i]))
    var frequencies = Dict[String, Int]()
    for i in range(build.height()):
        var key = _sample_tuple(b, i)
        if key:
            ref count = frequencies.setdefault(key.value(), 0)
            count += 1
    # A full join appends right rows that never matched. Only an exact
    # probe pass can determine this tail, including duplicates and nulls.
    var sample = probe.height() if full else min(
        FANOUT_SAMPLE_ROWS, probe.height()
    )
    var unmatched = build.height()
    var output = 0
    var hit = 0
    var largest = 0
    for i in range(sample):
        var key = _sample_tuple(p, (2 * i + 1) * probe.height() // (2 * sample))
        var count = frequencies.get(key.value(), 0) if key else 0
        if full:
            # A negative frequency has been matched by an earlier probe.
            # Its multiplicity still contributes to each Cartesian product.
            if count > 0:
                unmatched -= count
                frequencies[key.value()] = -count
            count = abs(count)
        hit += Int(count > 0)
        largest = max(count, largest)
        output += max(Int(outer), count)
    if full:
        return (
            ":full_exact_v1:domain="
            + String(len(frequencies))
            + ":matched="
            + String(hit)
            + ":unmatched_build="
            + String(unmatched)
            + ":output="
            + String(output + unmatched)
            + ":peak="
            + String(largest)
        )
    return (
        ":domain="
        + String(len(frequencies))
        + ":matched16="
        + String((16 * hit + sample // 2) // sample)
        + ":output16="
        + String((16 * output + sample // 2) // sample)
        + ":peak="
        + String(largest)
    )


def _dense_build_start[D: DType](source: Series) -> Optional[UInt64]:
    """Prove an ordered, consecutive build range without constructing a table."""
    var start = UInt64(0)
    var offset = 0
    for part in source.chunks():
        if not len(part):
            continue
        if not part._data.isa[Column[Scalar[D]]]():
            return None
        ref column = part._data[Column[Scalar[D]]]
        if column.null_count():
            return None
        var values = column.unsafe_values()
        if not offset:
            start = UInt64(values[unsafe_offset=0])
            # Unsigned differences also cover signed ranges across zero.
            # Verify the final value fits before checking all positions.
            if UInt64(Scalar[D].max) - start < UInt64(len(source) - 1):
                return None
        var difference = UInt64(0)
        for at in range(len(column)):
            difference |= (UInt64(values[unsafe_offset=at]) - start) ^ UInt64(
                offset + at
            )
        if difference:
            return None
        offset += len(column)
    return Optional(start)


def _dense_left_work(build: Series, probe: Series) raises -> String:
    var first = Optional[UInt64]()
    comptime for k in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[k]
        comptime if D.is_integral() and D != DType.bool:
            if build.dtype() == DataType.of(D):
                first = _dense_build_start[D](build)
    if not first:
        return String()
    var sample = min(FANOUT_SAMPLE_ROWS, len(probe))
    var hits = 0
    var start = first.value()
    for i in range(sample):
        var key = probe.get((2 * i + 1) * len(probe) // (2 * sample))
        if not key.is_null():
            var distance = UInt64(sample_key_word(key, probe.dtype())) - start
            hits += Int(distance < UInt64(len(build)))
    return (
        ":dense_build_v1:build16="
        + String((16 * len(build) + len(probe) // 2) // len(probe))
        + ":matched16="
        + String((16 * hits + sample // 2) // sample)
    )


def equijoin_layout_keys(
    region: LazyFrame, plan: EquiJoinPlan, *, require_calibration: Bool = False
) raises -> Tuple[String, String]:
    var left = row_scan_frame(region, plan.left_scan)
    var right = row_scan_frame(region, plan.right_scan)
    var full = plan.how == JOIN_FULL
    if full and (
        max(left.height(), right.height()) > EXACT_BUILD_LIMIT
        or len(plan.left_keys) > 4
        or (require_calibration and not calibration_path())
    ):
        return (String(), String())
    var dictionaries = String()
    for i in range(len(plan.left_keys)):
        var a = left.column(plan.left_keys[i])
        var b = right.column(plan.right_keys[i])
        if not _key_supported(a) or not _key_supported(b):
            return (String(), String())
        if a.dtype() == DataType.STRING:
            # Keep the exact two-sided pass bounded to fixed-width keys.
            # A raw key also needs host interning on both sides. Never
            # reuse calibration for pre-encoded dictionary inputs.
            if full or needs_join_labels(a) or needs_join_labels(b):
                return (String(), String())
            var owners = Dict[Int, Int]()
            for side in range(2):
                var col = b.copy() if side else a.copy()
                dictionaries += ":dict_side=" + String(side)
                for part in col.chunks():
                    if not len(part):
                        continue
                    ref stored = part._data[StringColumn]._codes.value()[]
                    var labels = stored.dtype.dictionary()
                    var owner = Int(labels.ptr())
                    var ordinal = owners.get(owner, -1)
                    if ordinal < 0:
                        ordinal = len(owners)
                        owners[owner] = ordinal
                    dictionaries += (
                        "/"
                        + String(ordinal)
                        + "."
                        + String(len(labels[]))
                        + "."
                        + String(len(labels[].bytes[]))
                    )
    var work: String
    var dense_build = (
        plan.how == JOIN_LEFT and right.height() > EXACT_BUILD_LIMIT
    )
    if dense_build:
        # This price scales with the preserved probe population. A proven
        # unique build bounds output at exactly one row per probe.
        if (
            plan.left_scan != 0
            or len(plan.left_keys) != 1
            or plan.validation
            or not left.height()
            or (require_calibration and not calibration_path())
        ):
            return (String(), String())
        work = _dense_left_work(
            right.column(plan.right_keys[0]), left.column(plan.left_keys[0])
        )
    elif plan.how == JOIN_RIGHT:
        work = _fanout(left, right, plan.left_keys, plan.right_keys, True)
    else:
        work = _fanout(
            right,
            left,
            plan.right_keys,
            plan.left_keys,
            plan.how != JOIN_INNER,
            full,
        )
    if not work:
        return (String(), String())
    var lk = gather_layout(left, plan.left_keys)
    var rk = gather_layout(right, plan.right_keys)
    var lo = gather_layout(left, plan.left_output)
    var ro = gather_layout(right, plan.right_output)
    if not lk[0] or not rk[0] or not lo[0] or not ro[0]:
        return (String(), String())
    var key = (
        equijoin_key(region, plan)
        + ":anchor=first_scan"
        + (
            "" if dense_build else ":other_rows="
            + String(right.height() if plan.left_scan == 0 else left.height())
        )
        + work
        + dictionaries
    )
    return (
        key + lk[0] + rk[0] + lo[0] + ro[0],
        key + lk[1] + rk[1] + lo[1] + ro[1],
    )
