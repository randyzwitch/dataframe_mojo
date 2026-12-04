"""Physical payload work for the final host gather in row-producing regions."""
from dataframe import DataFrame, LazyFrame, Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column, SCALAR_DTYPES
from dataframe.storage.string import StringColumn
from .accelerator.gpu.erased_input import single_native_span


def row_scan_frame(region: LazyFrame, index: Int) raises -> DataFrame:
    """Resolve a validated in-memory scan's exact logical columns."""
    ref scan = region._plan._nodes[index]
    ref frame = region._plan._frames[scan.source_slot()]
    if scan.scan_projection():
        return frame.select(scan.scan_projection())
    return frame.copy()


def gather_supported(frame: DataFrame, names: List[String]) raises -> Bool:
    for name in names:
        if (
            name not in frame.columns()
            or frame.column(name).dtype().is_nested()
        ):
            return False
    return True


def _payload_kind(chunk: Series) -> Tuple[String, Int, Bool]:
    if chunk._data.isa[BoolColumn]():
        ref b = chunk._data[BoolColumn]
        return ("bits", b._offset % 8, len(b._bits[]) > 0)
    if chunk._data.isa[StringColumn]():
        ref s = chunk._data[StringColumn]
        var width = 0
        if len(chunk):
            if s.is_constant():
                width = len(s.constant_bytes()) if s.constant_valid() else 0
            elif s._is_view_storage():
                # Variable-length views may come from many nonadjacent buffers.
                # Inspect a bounded, deterministic cross-section per chunk.
                var n = min(len(chunk), 32)
                var total = 0
                for i in range(n):
                    total += s._byte_length(i * len(chunk) // n)
                width = (total + n - 1) // n
            else:
                width = (s._value_bytes() + len(chunk) - 1) // len(chunk)
        var bucket = 0
        while width > 0:
            bucket += 1
            width >>= 1
        var kind = String("view" if s._is_view_storage() else "bytes")
        kind += (
            ":codes=" + String(Int(Bool(s._codes))) + ":width=" + String(bucket)
        )
        return (kind^, s._offset % 8, len(s._bits[]) > 0)
    comptime for i in range(len(SCALAR_DTYPES)):
        comptime D = SCALAR_DTYPES[i]
        if chunk._data.isa[Column[Scalar[D]]]():
            ref c = chunk._data[Column[Scalar[D]]]
            return ("fixed", c._offset % 8, len(c._bits[]) > 0)
    return ("", 0, False)


def gather_layout(
    frame: DataFrame, names: List[String]
) raises -> Tuple[String, String]:
    """Name-free GPU and CPU signatures of the payload columns in output order."""
    if not gather_supported(frame, names):
        return (String(), String())
    var device = String(":gather_v1")
    var family = device.copy()
    for name in names:
        var col = frame.column(name)
        var dtype = ":" + col.dtype().name()
        device += (
            dtype
            + ":chunks="
            + String(col.n_chunks())
            + ":span="
            + String(Int(single_native_span(col)))
        )
        family += dtype
        var seen = List[String]()
        for chunk in col.chunks():
            var info = _payload_kind(chunk)
            if not info[0]:
                return (String(), String())
            var shape = (
                info[0]
                + "/bitmap="
                + String(Int(info[2]))
                + "/constant="
                + String(Int(chunk.is_constant()))
            )
            if shape not in seen:
                seen.append(shape.copy())
                family += "/" + shape
            device += (
                "/"
                + shape
                + "/offset="
                + String(info[1])
                + "/fraction="
                + String((len(chunk) * 16 + len(col) // 2) // max(1, len(col)))
            )
    return (device^, family^)
