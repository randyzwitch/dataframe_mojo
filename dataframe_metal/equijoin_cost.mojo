"""Price both input geometries and observed duplicate fanout, including payload gather."""

from std.collections import Dict
from dataframe import DataFrame, DataType, LazyFrame, Series, StringColumn
from dataframe.join_type import JOIN_INNER, JOIN_RIGHT
from .equijoin_plan import EquiJoinPlan, equijoin_key, _key_supported
from .group_keys import sample_key_word
from .row_selection_layout import gather_layout, row_scan_frame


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
) raises -> String:
    # Use an exact bounded build histogram. Sampling the build alone could
    # miss a hot duplicate key and price a cross product as a sparse gather.
    if not build.height() or not probe.height() or build.height() > 4096:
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
    var sample = min(256, probe.height())
    var output = 0
    var hit = 0
    var largest = 0
    for i in range(sample):
        var key = _sample_tuple(p, (2 * i + 1) * probe.height() // (2 * sample))
        var count = frequencies.get(key.value(), 0) if key else 0
        hit += Int(count > 0)
        largest = max(count, largest)
        output += max(Int(outer), count)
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


def equijoin_layout_keys(
    region: LazyFrame, plan: EquiJoinPlan
) raises -> Tuple[String, String]:
    var left = row_scan_frame(region, plan.left_scan)
    var right = row_scan_frame(region, plan.right_scan)
    var dictionaries = String()
    for i in range(len(plan.left_keys)):
        var a = left.column(plan.left_keys[i])
        var b = right.column(plan.right_keys[i])
        if not _key_supported(a) or not _key_supported(b):
            return (String(), String())
        if a.dtype() == DataType.STRING:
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
    if plan.how == JOIN_RIGHT:
        work = _fanout(left, right, plan.left_keys, plan.right_keys, True)
    else:
        work = _fanout(
            right, left, plan.right_keys, plan.left_keys, plan.how != JOIN_INNER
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
        + ":anchor=first_scan:other_rows="
        + String(right.height() if plan.left_scan == 0 else left.height())
        + work
        + dictionaries
    )
    return (
        key + lk[0] + rk[0] + lo[0] + ro[0],
        key + lk[1] + rk[1] + lo[1] + ro[1],
    )
