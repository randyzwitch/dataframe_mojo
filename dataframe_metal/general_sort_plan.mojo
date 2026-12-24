"""Physical requirements and placement keys for a lexicographic ticket sort."""

from dataframe import Column, DataType, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from dataframe.planning.model import SCAN_FRAME, SORT
from .row_selection_layout import gather_layout, row_scan_frame

comptime SORT_DTYPES: Array[DType, 13] = [
    DType.int8,
    DType.uint8,
    DType.int16,
    DType.uint16,
    DType.int32,
    DType.uint32,
    DType.int64,
    DType.uint64,
    DType.int128,
    DType.uint128,
    DType.float16,
    DType.float32,
    DType.float64,
]


@fieldwise_init
struct SortField(Copyable, Movable):
    var name: String
    var dtype: DataType
    var descending: Bool
    var nulls_last: Bool
    var class_plane: Bool
    var plane: Int


@fieldwise_init
struct GeneralSort(Copyable, Movable):
    var fields: List[SortField]
    var planes: Int
    var limit: Int
    var maintain_order: Bool
    var compact: Bool


def sort_key_span_supported[D: DType](chunk: Series) -> Bool:
    if not len(chunk):
        return True
    if not chunk._data.isa[Column[Scalar[D]]]():
        return False
    ref physical = chunk._data[Column[Scalar[D]]]
    if not physical._data.repeats() and not physical._bits.repeats():
        return True
    # A fully constant span maps one value. Taking a pointer to either
    # repeating owner of a partially constant span would expand it first.
    if not physical.is_constant():
        return False
    return (
        not physical._bits.repeats()
        or physical._bits.repeated() == 0
        or physical._bits.repeated() == 255
    )


def plan_general_sort(region: LazyFrame) raises -> Optional[GeneralSort]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref node = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or node.kind != SORT
        or node.left != 0
        or not node.sort_keys()
        or len(node.sort_options()) != 2 * len(node.sort_keys())
        or node.sort_limit() < -1
    ):
        return None
    var frame = row_scan_frame(region, 0)
    # UInt32.max is a padding ticket. At exactly UInt32.max rows the
    # greatest real ticket is still UInt32.max - 1.
    if frame.height() > Int(UInt32.max):
        return None
    var fields = List[SortField]()
    var planes = 0
    # Codes share one allocation and stride. A 32-bit key may need all
    # ranks, so reserve the wider encoding if any such key has validity.
    var compact = True
    for i in range(len(node.sort_keys())):
        ref name = node.sort_keys()[i]
        if name not in frame.columns():
            return None
        var source = frame.column(name)
        var dtype = source.dtype()
        # Only temporal logical types compare exactly like their signed
        # physical ticks. Keep the logical dtype for calibration and gather.
        var encoding = dtype.physical() if dtype.is_temporal() else dtype
        if encoding.bit_width() > 32:
            compact = False
        var supported = False
        var class_plane = False
        if dtype == DataType.BOOL:
            supported = True
            for chunk in source.chunks():
                if not len(chunk):
                    continue
                if not chunk._data.isa[BoolColumn]():
                    return None
                ref packed = chunk._data[BoolColumn]
                if packed._data.repeats() or packed._bits.repeats():
                    if not packed.is_constant():
                        return None
                    var byte = packed._data.repeated()
                    if byte != 0 and byte != 255:
                        return None
                    if packed._bits.repeats():
                        var validity = packed._bits.repeated()
                        if validity != 0 and validity != 255:
                            return None
        comptime for t in range(len(SORT_DTYPES)):
            comptime D = SORT_DTYPES[t]
            if encoding == DataType.of(D):
                supported = True
                for chunk in source.chunks():
                    if not len(chunk):
                        continue
                    if not sort_key_span_supported[D](chunk):
                        return None
                    ref physical = chunk._data[Column[Scalar[D]]]
                    if dtype.bit_width() == 32 and len(physical._bits[]):
                        compact = False
                    if dtype.bit_width() >= 64 and len(physical._bits[]):
                        class_plane = True
        if not supported:
            return None
        fields.append(
            SortField(
                name.copy(),
                dtype,
                node.sort_descending(i),
                node.sort_nulls_last(i),
                class_plane,
                planes,
            )
        )
        planes += 1 + Int(dtype.bit_width() == 128) + Int(class_plane)
        if planes > Int(UInt32.max):
            return None
    return GeneralSort(
        fields^, planes, node.sort_limit(), node.maintain_order, compact
    )


def general_sort_key(region: LazyFrame, plan: GeneralSort) raises -> String:
    var frame = row_scan_frame(region, 0)
    var key = (
        String("lexicographic_sort:v1:limit=")
        + String(plan.limit)
        + ":maintain_order="
        + String(Int(plan.maintain_order))
    )
    for field in plan.fields:
        key += (
            ":key="
            + String(frame._index(field.name))
            + "/"
            + field.dtype.name()
            + "/desc="
            + String(Int(field.descending))
            + "/nulls_last="
            + String(Int(field.nulls_last))
        )
    return key^


def general_sort_layout_keys(
    region: LazyFrame, plan: GeneralSort
) raises -> Tuple[String, String]:
    var frame = row_scan_frame(region, 0)
    var payload = gather_layout(frame, frame.columns())
    if not payload[0] or not payload[1]:
        return (String(), String())
    var device = general_sort_key(region, plan)
    if plan.compact:
        device += ":codes=32"
    var family = device.copy()
    for field in plan.fields:
        var s = frame.column(field.name)
        device += ":class=" + String(Int(field.class_plane))
        var shape = ":chunks=" + String(s.n_chunks())
        for chunk in s.chunks():
            shape += "/" + String(
                (len(chunk) * 16 + len(s) // 2) // max(1, len(s))
            )
        family += shape
    return (device + payload[0], family + payload[1])
