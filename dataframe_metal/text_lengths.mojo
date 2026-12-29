"""Direct one-expression Metal string length, binary size and byte projection."""
from dataframe import (
    Column,
    DataFrame,
    DataType,
    LazyFrame,
    Series,
    StringColumn,
)
from dataframe.expr import (
    CAST,
    COL,
    STR_LEN_CHARS,
    STR_LEN_BYTES,
    STR_SLICE,
    BIN_SLICE,
    BIN_SIZE,
    BIN_GET,
    BIN_ENCODE,
    BIN_DECODE,
    STR_ENCODE,
    STR_DECODE,
    STR_UPPER,
    STR_LOWER,
    STR_TITLECASE,
    STR_PAD,
    STR_ESCAPE_REGEX,
    STR_NORMALIZE,
    STR_REVERSE,
)
from dataframe.text.bytes import _Bytes
from dataframe.storage.string import StringBuilder
from dataframe.text.functions import _end_row
from .text_trim import is_text_trim, trim_pattern
from .accelerator.gpu.text_trim import text_trim_bounds
from .accelerator.gpu.text_padding import padding_descriptors
from .text_escape import compact_escape
from .accelerator.gpu.base64_encode import base64_rows
from .accelerator.gpu.base64_decode import decode_base64_rows
from .accelerator.gpu.text_case import case_utf8
from .accelerator.gpu.text_escape import (
    escape_bytes,
    latin_decompose,
    latin_compose,
    _latin_pair,
)
from .text_padding import assemble_padding
from unicode_mojo.transform import codepoint_slice_bounds
from dataframe.lazy import SCAN_FRAME, SELECT
from .accelerator.gpu.query_scope import (
    Scope,
    checked_add,
    checked_mul,
    shared_service,
)
from .accelerator.faults import data_fault
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.typed_storage import _NativeReservation
from .accelerator.gpu.text_reverse import reverse_utf8
from .accelerator.gpu.text_lengths import (
    text_lengths,
    category_lengths,
    text_case,
    hex_rows,
    text_slice_bounds,
)
from .accelerator.gpu.reduction_inputs import HandoffTimings
from unicode_mojo.utf8 import unsafe_codepoint_width
from std.time import perf_counter_ns
from dataframe.storage.column import _copy_validity
from .row_selection_layout import row_scan_frame
from .text_windows import (
    TEXT_BYTE_LENGTH_WINDOW,
    TEXT_CASE_WINDOW,
    UNICODE_UPPER_WINDOW,
    BASE64_WINDOW,
    BASE64_DECODE_WINDOW,
    HEX_ENCODE_WINDOW,
    HEX_DECODE_WINDOW,
    text_output_bytes,
    TEXT_CHAR_LENGTH_WINDOW,
    TextWindow,
    text_windows,
)


@fieldwise_init
struct TextLengthPlan(Copyable, Movable):
    var source: String
    var output: String
    var op: Int
    var categorical: Bool
    var index: Int64
    var null_on_oob: Bool
    var length: Int
    var fill: String
    var expanded_case: Bool

    def composes(self) -> Bool:
        return self.op == STR_NORMALIZE and self.fill == "NFC"


comptime _CODE_DTYPES: Array[DType, 3] = [
    DType.uint8,
    DType.uint16,
    DType.uint32,
]


def _eligible_codes(series: Series) -> Bool:
    var dtype = series.dtype()
    if not dtype.is_categorical() or not dtype.has_dictionary():
        return False
    var labels = dtype.dictionary()
    if labels[].grows or len(labels[]) > 4096 or len(labels[].bytes) > 1048576:
        return False
    comptime for i in range(len(_CODE_DTYPES)):
        comptime D = _CODE_DTYPES[i]
        if dtype.code_type() == DataType.of(D):
            if not len(series):
                return True
            if not series._data.isa[Column[Scalar[D]]]():
                return False
            ref codes = series._data[Column[Scalar[D]]]
            return not codes._data.repeats() and not codes._bits.repeats()
    return False


def _category_lengths[
    D: DType
](
    scope: Scope,
    source: Series,
    plan: TextLengthPlan,
    mut times: HandoffTimings,
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Category lengths require Metal")
    else:
        var started = Int(perf_counter_ns())
        ref codes = source._data[Column[Scalar[D]]]
        var labels = source.dtype().dictionary()
        var count = len(labels[])
        var rows = len(source)
        var table_bytes = 8 * max(count, 1)
        var owned = table_bytes + rows * (
            8 + source.dtype().code_type().bit_width() // 8
        )
        var staging = table_bytes + rows * 8
        var reservation = _NativeReservation(
            scope, owned + staging, owned=owned, staging=staging
        )
        var lengths = List[Int64](length=max(1, count), fill=0)
        # Count UTF-8 scalar values once per label. No row strings are
        # materialized, even when a long label occurs many times.
        for i in range(count):
            var label = labels[].get(i).as_bytes()
            if plan.op == STR_SLICE:
                var left, right = codepoint_slice_bounds(
                    labels[].get(i), Int(plan.index), plan.length
                )
                var base = labels[].offsets[i]
                lengths[i] = ((base + Int64(left)) << 32) | (
                    base + Int64(right)
                )
            elif plan.op == STR_LEN_BYTES:
                lengths[i] = Int64(len(label))
            else:
                for byte in label:
                    if (byte & 0xC0) != 0x80:
                        lengths[i] += 1
        var ctx = scope.context()
        var ids = ctx.enqueue_create_buffer[D](rows)
        var table = ctx.enqueue_create_buffer[DType.int64](len(lengths))
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var host = List[Int64](unsafe_uninit_length=rows)
        try:
            scope.enqueue_upload(ctx, ids, codes.unsafe_values())
            scope.enqueue_upload(ctx, table, lengths.unsafe_ptr())
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            ctx.enqueue_function[category_lengths[D]](
                ids,
                table,
                output,
                UInt32(rows),
                UInt32(count),
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            scope.record_launches()
            scope.enqueue_download(ctx, output, host.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (lengths^, ids^, table^, output^, host^, reservation^)
            raise error^
        _ = (lengths^, ids^, table^, output^, reservation^)
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        # Null codes carry unspecified values and must never be dereferenced
        # without bounds checks, even for an empty dictionary.
        for i in range(rows):
            if host[i] < 0 and codes.is_valid(i):
                raise data_fault("Invalid category code")
        var bits = _copy_validity(codes._bits[], codes._offset, rows)
        if plan.op == STR_SLICE:
            var bytes = List[UInt8]()
            var offsets = List[Int64](capacity=rows + 1)
            offsets.append(0)
            for row in range(rows):
                if codes.is_valid(row):
                    var left = Int(host[row] >> 32)
                    var right = Int(host[row] & 0xFFFF_FFFF)
                    if left < 0 or left > right or right > len(labels[].bytes):
                        raise Error("Invalid category slice")
                    for at in range(left, right):
                        bytes.append(labels[].bytes[at])
                offsets.append(Int64(len(bytes)))
            var sliced = Series(
                plan.output,
                StringColumn(
                    bytes=bytes^, offsets=offsets^, bits=bits^, length=rows
                ),
            )
            times.finish_ns += Int(perf_counter_ns()) - started
            return sliced^
        var result = Series(
            plan.output.copy(), Column[Int64](values=host^, bits=bits^)
        )
        times.finish_ns += Int(perf_counter_ns()) - started
        return result^


def _composable_letter(base: UInt8, tail: UInt8) -> Bool:
    # The first mark must yield Latin-1 or U+0130.
    var letter = Int(base | 32)
    var mark = Int(tail) - 128
    if letter == 97:
        return mark in [0, 1, 2, 3, 8, 10]
    if letter == 99:
        return mark == 39
    if letter in [101, 105, 117]:
        return mark in [0, 1, 2, 8] or (base == 73 and mark == 7)
    if letter == 110:
        return mark == 3
    if letter == 111:
        return mark in [0, 1, 2, 3, 8]
    return letter == 121 and (mark == 1 or (base == 121 and mark == 8))


def _text_scalars_supported(
    part: Series,
    op: Int,
    compose: Bool,
    mut expanded: Bool,
) -> Bool:
    if not len(part):
        return True
    if not part._data.isa[StringColumn]():
        return False
    ref text = part._data[StringColumn]
    if (
        text._is_view_storage()
        or text._codes
        or text._offsets.repeats()
        or text._bytes.repeats()
        or text._bits.repeats()
    ):
        return False
    for row in range(len(text)):
        if text._valid(row):
            var raw = text._row_bytes(row)
            var at = 0
            while at < len(raw):
                var lead = raw[at]
                if lead < 128:
                    at += 1
                    continue
                if op == STR_TITLECASE:
                    return False
                # String storage guarantees valid UTF-8. Latin-1 has only
                # same-width lowercase mappings. Unified ideographs in
                # U+4E00..U+9FFF are uncased and already in NFD.
                var width = unsafe_codepoint_width(lead)
                if at + width > len(raw):
                    return False
                if op == STR_UPPER:
                    expanded = True
                    at += width
                    continue
                if compose and lead == 0xCC and at > 0:
                    if _composable_letter(raw[at - 1], raw[at + 1]):
                        at += width
                    elif not (
                        at >= 2
                        and raw[at - 2] == 0xC3
                        and _latin_pair(raw[at - 1])[0] != 0
                        and 0x80 <= raw[at + 1] <= 0x94
                    ):
                        return False
                    # U+0300..0314 all have combining class 230. The
                    # first can compose again. Remaining marks are blocked
                    # by equal class or cannot combine with this result.
                    while (
                        at + 1 < len(raw)
                        and raw[at] == 0xCC
                        and 0x80 <= raw[at + 1] <= 0x94
                    ):
                        at += 2
                    continue
                if not (
                    lead == 0xC2
                    or lead == 0xC3
                    or (lead == 0xE4 and raw[at + 1] >= 0xB8)
                    or (lead >= 0xE5 and lead <= 0xE9)
                ):
                    if op == STR_NORMALIZE and not (
                        lead == 0xC4 and raw[at + 1] == 0xB0
                    ):
                        return False
                    expanded = True
                at += width
    return True


def plan_text_length(region: LazyFrame) raises -> Optional[TextLengthPlan]:
    if len(region._plan._nodes) != 2:
        return None
    ref scan = region._plan._nodes[0]
    ref select = region._plan._nodes[1]
    if (
        scan.kind != SCAN_FRAME
        or scan.source_failure
        or select.kind != SELECT
        or select.left != 0
        or len(select.exprs) != 1
    ):
        return None
    ref expr = select.exprs[0]
    if len(expr._nodes) == 3:
        ref source = expr._nodes[0]
        ref cast = expr._nodes[1]
        ref root = expr._nodes[2]
        if (
            source.op != COL
            or cast.op != CAST
            or cast.left != 0
            or len(cast.dtypes) != 1
            or not cast.dtypes[0]
            or cast.dtypes[0].value() != DataType.STRING
            or root.left != 1
            or root.right >= 0
            or root.op not in [STR_LEN_CHARS, STR_LEN_BYTES, STR_SLICE]
            or (root.op == STR_SLICE and root.min_count < -1)
        ):
            return None
        var frame = row_scan_frame(region, 0)
        if source.text not in frame.columns() or frame.height() >= Int(
            Int32.max
        ):
            return None
        var column = frame.column(source.text)
        if not column.dtype().is_categorical():
            return None
        for part in column.chunks():
            if not _eligible_codes(part):
                return None
        return TextLengthPlan(
            source.text.copy(),
            expr._name.copy(),
            root.op,
            True,
            root.integer,
            False,
            root.min_count,
            String(),
            False,
        )
    if len(expr._nodes) != 2:
        return None
    ref source = expr._nodes[0]
    ref root = expr._nodes[1]
    if source.op != COL or root.left != 0 or root.right >= 0:
        return None
    if root.op in [STR_SLICE, BIN_SLICE] and root.min_count < -1:
        return None
    if root.op in [STR_ENCODE, STR_DECODE, BIN_ENCODE, BIN_DECODE] and (
        root.text not in ["hex", "base64"]
        or (root.integer != 0 and root.integer != 1)
    ):
        return None
    var binary = root.op in [BIN_SLICE, BIN_GET, BIN_ENCODE, BIN_DECODE] or (
        root.op == BIN_SIZE and root.text == "b"
    )
    if root.op == STR_PAD:
        # Let CPU binding diagnose invalid widths and multi-scalar fills.
        # Zero width is an identity, so there is no device work to offer.
        if (
            root.min_count <= 0
            or root.min_count > 65536
            or root.integer < 0
            or root.integer > 2
            or root.text.byte_length() > 4
            or len(root.text.codepoints()) != 1
        ):
            return None
    var trim = is_text_trim(root.op)
    if trim and (
        root.text.byte_length() > 256 or root.integer < 0 or root.integer > 2
    ):
        return None
    if (
        not binary
        and not trim
        and root.op
        not in [
            STR_ENCODE,
            STR_DECODE,
            STR_LEN_CHARS,
            STR_LEN_BYTES,
            STR_SLICE,
            STR_UPPER,
            STR_LOWER,
            STR_TITLECASE,
            STR_REVERSE,
            STR_ESCAPE_REGEX,
            STR_NORMALIZE,
            STR_PAD,
        ]
    ):
        return None
    var frame = row_scan_frame(region, 0)
    if source.text not in frame.columns() or frame.height() >= Int(Int32.max):
        return None
    if root.op == STR_PAD:
        # Bound worst-case extra host payload across every output chunk,
        # including an input defined entirely by valid empty strings.
        var extra = checked_mul(root.min_count, root.text.byte_length())
        if checked_mul(frame.height(), extra) > 67108864:
            return None
    var dtype = frame.column(source.text).dtype()
    if root.op == STR_NORMALIZE:
        if dtype != DataType.STRING or root.text not in ["NFD", "NFC"]:
            return None
    var case_op = root.op in [STR_UPPER, STR_LOWER, STR_TITLECASE]
    if case_op or root.op == STR_NORMALIZE:
        if dtype != DataType.STRING:
            return None
        var expanded = False
        for part in frame.column(source.text).chunks():
            if not _text_scalars_supported(
                part,
                root.op,
                root.op == STR_NORMALIZE and root.text == "NFC",
                expanded,
            ):
                return None
        return TextLengthPlan(
            source.text.copy(),
            expr._name.copy(),
            root.op,
            False,
            0,
            False,
            0,
            root.text.copy() if root.op == STR_NORMALIZE else String(),
            expanded and case_op,
        )
    if dtype != (DataType.BINARY if binary else DataType.STRING):
        return None
    for part in frame.column(source.text).chunks():
        if not len(part):
            continue
        if not part._data.isa[StringColumn]():
            return None
        ref text = part._data[StringColumn]
        # Each endpoint occupies 32 bits in a device result. Binary
        # payloads stay on the host so the window budget alone does not
        # bound the length of an individual row.
        if (trim or root.op in [BIN_SLICE, STR_SLICE]) and len(
            text._bytes
        ) >= Int(Int32.max):
            return None
        if (
            text._is_view_storage()
            or text._codes
            or text._offsets.repeats()
            or text._bytes.repeats()
            or text._bits.repeats()
        ):
            return None
    return TextLengthPlan(
        source.text.copy(),
        expr._name.copy(),
        root.op,
        False,
        root.integer,
        root.min_count == 1,
        root.min_count,
        root.text.copy() if root.op
        in [
            STR_PAD,
            STR_ENCODE,
            BIN_ENCODE,
            STR_DECODE,
            BIN_DECODE,
        ] else String(),
        False,
    )


def _decoded_hex(
    column: StringColumn, plan: TextLengthPlan, data: List[UInt8], size: Int
) raises -> Series:
    var rows = len(column)
    var offsets = column.unsafe_offsets().unsafe_offset(
        column.validity_offset()
    )
    var result = StringBuilder(rows, size // 2)
    for i in range(rows):
        if not column._valid(i):
            result.append_null()
            continue
        if data[size // 2 + i] == 2:
            raise Error("Invalid string row offsets")
        if data[size // 2 + i] == 0:
            if plan.index == 1:
                raise data_fault(
                    "invalid `hex` encoding found; try setting `strict=False` to ignore"
                )
            result.append_null()
            continue
        var left = Int(offsets[unsafe_offset=i] - offsets[]) // 2
        var right = Int(offsets[unsafe_offset=i + 1] - offsets[]) // 2
        result._bytes.extend(Span(data)[left:right])
        _end_row(result)
    return Series(plan.output, result^.finish()).with_dtype(DataType.BINARY)


def _decoded_base64(
    column: StringColumn,
    plan: TextLengthPlan,
    data: List[UInt8],
    lengths: List[Int64],
) raises -> Series:
    var offsets = column.unsafe_offsets().unsafe_offset(
        column.validity_offset()
    )
    var result = StringBuilder(len(column), len(data))
    for row in range(len(column)):
        if not column._valid(row):
            result.append_null()
            continue
        var count = Int(lengths[row])
        if count == -1:
            if plan.index == 1:
                raise data_fault(
                    "invalid `base64` encoding found; try setting `strict=False` to ignore"
                )
            result.append_null()
            continue
        var left = 3 * (Int(offsets[unsafe_offset=row] - offsets[]) // 4)
        if count < 0 or left < 0 or left > len(data) - count:
            raise Error("Invalid Base64 row bounds")
        result._bytes.extend(Span(data)[left : left + count])
        _end_row(result)
    return Series(plan.output, result^.finish()).with_dtype(DataType.BINARY)


def _byte_projection(
    mode: Int,
    scope: Scope,
    column: StringColumn,
    plan: TextLengthPlan,
    mut times: HandoffTimings,
) raises -> Series:
    var started = Int(perf_counter_ns())
    var rows = len(column)
    var row_offset = column.validity_offset()
    var source_offsets = column.unsafe_offsets().unsafe_offset(row_offset)
    var first = Int(source_offsets[])
    var last = Int(source_offsets[unsafe_offset=rows])
    if first < 0 or last < first or last > len(column._bytes):
        raise Error("Invalid string offsets")
    var count = last - first
    var buffer_bytes = max(1, count)
    var offsets_bytes = checked_mul(rows + 1, 8)
    var staging = text_output_bytes(rows, count, mode)
    var extra = offsets_bytes if mode == BASE64_WINDOW else 0
    if mode == BASE64_DECODE_WINDOW:
        extra = checked_mul(rows, 8)
    var device = checked_add(
        checked_add(offsets_bytes, extra),
        checked_add(buffer_bytes, max(1, staging)),
    )
    var reservation = _NativeReservation(
        scope,
        checked_add(device, checked_add(staging, extra)),
        owned=device,
        staging=checked_add(staging, extra),
    )
    var ctx = scope.context()
    var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1 + extra // 8)
    var data = ctx.enqueue_create_buffer[DType.uint8](buffer_bytes)
    var output = ctx.enqueue_create_buffer[DType.uint8](max(1, staging))
    var host_bytes = List[UInt8](length=staging, fill=0)
    var result_offsets = List[Int64]()
    if mode == BASE64_WINDOW:
        result_offsets.reserve(rows + 1)
        result_offsets.append(0)
        for row in range(rows):
            var width = (
                source_offsets[unsafe_offset=row + 1]
                - source_offsets[unsafe_offset=row]
            )
            if width < 0 or width > Int64(count):
                raise Error("Invalid Base64 input offsets")
            result_offsets.append(result_offsets[row] + ((width + 2) // 3) * 4)
        if result_offsets[rows] > Int64(staging):
            raise Error("Invalid Base64 output size")
    elif mode == BASE64_DECODE_WINDOW:
        result_offsets.resize(rows, fill=0)
    elif mode != HEX_DECODE_WINDOW:
        result_offsets.reserve(rows + 1)
        var scale = Int64(
            3 if mode
            == UNICODE_UPPER_WINDOW else (2 if mode == HEX_ENCODE_WINDOW else 1)
        )
        for row in range(rows + 1):
            result_offsets.append(
                (source_offsets[unsafe_offset=row] - Int64(first)) * scale
            )
    try:
        if mode == BASE64_WINDOW:
            var input_starts = starts.create_sub_buffer[DType.int64](
                0, rows + 1
            )
            var output_starts = starts.create_sub_buffer[DType.int64](
                rows + 1, rows + 1
            )
            ctx.enqueue_copy(input_starts, source_offsets)
            ctx.enqueue_copy(output_starts, result_offsets.unsafe_ptr())
        elif mode == BASE64_DECODE_WINDOW:
            var input_starts = starts.create_sub_buffer[DType.int64](
                0, rows + 1
            )
            ctx.enqueue_copy(input_starts, source_offsets)
        else:
            ctx.enqueue_copy(starts, source_offsets)
        if count:
            ctx.enqueue_copy(data, column.unsafe_bytes().unsafe_offset(first))
        scope.record_upload(
            offsets_bytes + (extra if mode == BASE64_WINDOW else 0) + count
        )
        times.upload_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        if plan.op == STR_REVERSE:
            ctx.enqueue_function[reverse_utf8](
                starts,
                data,
                UInt32(rows),
                Int64(count),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        elif plan.composes():
            ctx.enqueue_function[latin_compose](
                starts,
                data,
                UInt32(rows),
                Int64(count),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        elif plan.op == STR_NORMALIZE:
            ctx.enqueue_function[latin_decompose](
                data,
                Int64(count),
                output,
                grid_dim=max(1, (count + 255) // 256),
                block_dim=256,
            )
        elif mode == UNICODE_UPPER_WINDOW:
            ctx.enqueue_function[case_utf8[True]](
                data,
                Int64(count),
                output,
                grid_dim=max(1, (count + 255) // 256),
                block_dim=256,
            )
        elif plan.expanded_case:
            ctx.enqueue_function[case_utf8[False]](
                data,
                Int64(count),
                output,
                grid_dim=max(1, (count + 255) // 256),
                block_dim=256,
            )
        elif plan.op == STR_ESCAPE_REGEX:
            ctx.enqueue_function[escape_bytes](
                data,
                Int64(count),
                output,
                grid_dim=max(1, (count + 255) // 256),
                block_dim=256,
            )
        elif mode == BASE64_DECODE_WINDOW:
            ctx.enqueue_memset(output, UInt8(0))
            ctx.enqueue_function[decode_base64_rows](
                starts,
                data,
                UInt32(rows),
                Int64(count),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
            var sizes = starts.create_sub_buffer[DType.int64](rows + 1, rows)
            scope.enqueue_download(ctx, sizes, result_offsets.unsafe_ptr())
        elif mode == BASE64_WINDOW:
            ctx.enqueue_memset(output, UInt8(0))
            ctx.enqueue_function[base64_rows](
                starts,
                data,
                UInt32(rows),
                Int64(count),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        elif mode == TEXT_CASE_WINDOW:
            ctx.enqueue_function[text_case](
                starts,
                data,
                UInt32(rows),
                Int64(count),
                UInt32(plan.op == STR_UPPER),
                UInt32(plan.op == STR_TITLECASE),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        else:
            if mode == HEX_DECODE_WINDOW:
                # Malformed rows can leave gaps between decoded byte spans.
                ctx.enqueue_memset(output, UInt8(0))
            ctx.enqueue_function[hex_rows](
                starts,
                data,
                UInt32(rows),
                Int64(count),
                UInt32(mode == HEX_DECODE_WINDOW),
                output,
                grid_dim=(rows + 255) // 256,
                block_dim=256,
            )
        scope.record_launches()
        if staging:
            scope.enqueue_download(ctx, output, host_bytes.unsafe_ptr())
        scope.synchronize()
    except error:
        try:
            scope.synchronize()
        except:
            pass
        _ = (
            starts^,
            data^,
            output^,
            host_bytes^,
            result_offsets^,
            reservation^,
        )
        raise error^
    _ = (starts^, data^, output^, reservation^)
    times.kernel_ns += Int(perf_counter_ns()) - started
    started = Int(perf_counter_ns())
    if mode == BASE64_DECODE_WINDOW:
        var decoded = _decoded_base64(column, plan, host_bytes, result_offsets)
        times.finish_ns += Int(perf_counter_ns()) - started
        return decoded^
    if mode == HEX_DECODE_WINDOW:
        var decoded = _decoded_hex(column, plan, host_bytes, count)
        times.finish_ns += Int(perf_counter_ns()) - started
        return decoded^
    if plan.composes() or plan.expanded_case:
        var written = 0
        var start = 0
        for row in range(1, len(result_offsets)):
            var end = Int(result_offsets[row])
            for slot in range(start, end):
                if host_bytes[slot] != 0xFF:
                    host_bytes[written] = host_bytes[slot]
                    written += 1
            result_offsets[row] = Int64(written)
            start = end
        host_bytes.resize(written, fill=0)
    elif plan.op == STR_NORMALIZE:
        var written = 0
        var start = 0
        for row in range(1, len(result_offsets)):
            var end = Int(result_offsets[row])
            for slot in range(start, end, 2):
                var extra = host_bytes[slot + 1]
                host_bytes[written] = host_bytes[slot]
                written += 1
                if extra:
                    host_bytes[written] = extra
                    written += 1
            result_offsets[row] = Int64(written)
            start = end
        host_bytes.resize(written, fill=0)
    if mode == BASE64_WINDOW:
        host_bytes.resize(Int(result_offsets[rows]), fill=0)
    if plan.op == STR_ESCAPE_REGEX:
        compact_escape(host_bytes, result_offsets)
    var bits = _copy_validity(column._bits[], row_offset, rows)
    var result = Series(
        plan.output,
        StringColumn(
            bytes=host_bytes^,
            offsets=result_offsets^,
            bits=bits^,
            length=rows,
        ),
    )
    times.finish_ns += Int(perf_counter_ns()) - started
    return result^


def _lengths(
    scope: Scope,
    column: StringColumn,
    plan: TextLengthPlan,
    mut times: HandoffTimings,
    row_start: Int,
    row_count: Int,
    pattern: List[UInt8],
) raises -> Series:
    comptime if not METAL_TARGET:
        raise Error("Text length requires Metal")
    else:
        var started = Int(perf_counter_ns())
        var rows = row_count
        var offset = column.validity_offset() + row_start
        var offsets = column.unsafe_offsets().unsafe_offset(offset)
        var first = Int(offsets[])
        var last = Int(offsets[unsafe_offset=rows])
        if first < 0 or last < first or last > len(column._bytes):
            raise Error("Invalid string offsets")
        var characters = plan.op in [STR_LEN_CHARS, STR_SLICE, STR_PAD] or Bool(
            pattern
        )
        # Byte-length queries never upload the payload.
        var count = last - first if characters or plan.op == BIN_GET else 0
        var device = checked_add(checked_mul(2 * rows + 1, 8), max(1, count))
        device = checked_add(device, len(pattern))
        var staging = checked_mul(rows, 8)
        var output_bytes = 0
        if plan.op == STR_PAD:
            var expansion = checked_mul(plan.length, plan.fill.byte_length())
            var payload = checked_add(count, checked_mul(rows, expansion))
            var metadata = checked_add(
                checked_mul(rows + 1, 8), (rows + 7) // 8
            )
            output_bytes = checked_add(payload, metadata)
        var reservation = _NativeReservation(
            scope,
            checked_add(checked_add(device, staging), output_bytes),
            owned=device,
            staging=staging,
            output=output_bytes,
        )
        var ctx = scope.context()
        var starts = ctx.enqueue_create_buffer[DType.int64](rows + 1)
        var data = ctx.enqueue_create_buffer[DType.uint8](max(1, count))
        var output = ctx.enqueue_create_buffer[DType.int64](rows)
        var needle = ctx.enqueue_create_buffer[DType.uint8](
            len(pattern)
        ) if pattern else data.copy()
        var result = List[Int64](length=rows, fill=0)
        try:
            ctx.enqueue_copy(starts, offsets)
            if count:
                ctx.enqueue_copy(
                    data, column.unsafe_bytes().unsafe_offset(first)
                )
            if pattern:
                ctx.enqueue_copy(needle, pattern.unsafe_ptr())
            scope.record_upload((rows + 1) * 8 + count + len(pattern))
            times.upload_ns += Int(perf_counter_ns()) - started
            started = Int(perf_counter_ns())
            if pattern:
                ctx.enqueue_function[text_trim_bounds](
                    starts,
                    data,
                    needle,
                    UInt32(rows),
                    UInt32(len(pattern)),
                    Int64(count),
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            elif plan.op == STR_PAD:
                ctx.enqueue_function[padding_descriptors](
                    starts,
                    data,
                    UInt32(rows),
                    Int64(plan.length),
                    UInt32(plan.index == 2),
                    Int64(count),
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            elif plan.op in [STR_SLICE, BIN_SLICE]:
                ctx.enqueue_function[text_slice_bounds](
                    starts,
                    data,
                    UInt32(rows),
                    UInt32(characters),
                    plan.index,
                    Int64(plan.length),
                    Int64(last - first),
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            else:
                ctx.enqueue_function[text_lengths](
                    starts,
                    data,
                    UInt32(rows),
                    UInt32(characters),
                    UInt32(plan.op == BIN_GET),
                    plan.index,
                    Int64(last - first),
                    output,
                    grid_dim=(rows + 255) // 256,
                    block_dim=256,
                )
            scope.record_launches()
            scope.enqueue_download(ctx, output, result.unsafe_ptr())
            scope.synchronize()
        except error:
            try:
                scope.synchronize()
            except:
                pass
            _ = (starts^, data^, needle^, output^, result^, reservation^)
            raise error^
        times.kernel_ns += Int(perf_counter_ns()) - started
        started = Int(perf_counter_ns())
        _ = (starts^, data^, needle^, output^)
        if Int64(-1) in result:
            raise Error("Invalid string row offsets")
        if plan.op == STR_PAD:
            var padded = assemble_padding(
                column,
                plan.output,
                row_start,
                result,
                plan.fill,
                plan.index == 1,
                plan.length,
            )
            _ = (result^, reservation^)
            times.finish_ns += Int(perf_counter_ns()) - started
            return padded^
        _ = reservation^
        if plan.op == BIN_GET:
            # The device uses -2 for out-of-bounds, distinct from a malformed
            # offset (-1) and all 256 bytes. Null inputs never raise.
            var values = List[UInt8](length=rows, fill=0)
            var valid = List[Bool](length=rows, fill=False)
            for i in range(rows):
                if not column._valid(row_start + i):
                    continue
                if result[i] == -2:
                    if plan.null_on_oob:
                        continue
                    raise data_fault(
                        "bin.get index is out of bounds; use null_on_oob=True to get"
                        " null instead"
                    )
                values[i] = UInt8(result[i])
                valid[i] = True
            var bytes = Series(plan.output, Column[UInt8](values^, valid))
            times.finish_ns += Int(perf_counter_ns()) - started
            return bytes^
        var bits = _copy_validity(column._bits[], offset, rows)
        var answer: Series
        if pattern or plan.op in [STR_SLICE, BIN_SLICE]:
            var bytes = List[UInt8]()
            var ends = List[Int64](capacity=rows + 1)
            ends.append(0)
            var source = _Bytes(column)
            for i in range(rows):
                if column._valid(row_start + i):
                    var row = source.get(row_start + i)
                    var left = Int(result[i] >> 32)
                    var right = Int(result[i] & 0xFFFF_FFFF)
                    if left < 0 or left > right or right > len(row):
                        raise Error("Invalid text slice")
                    bytes.extend(row[left:right])
                ends.append(Int64(len(bytes)))
            answer = Series(
                plan.output,
                StringColumn(
                    bytes=bytes^, offsets=ends^, bits=bits^, length=rows
                ),
            )
            if plan.op == BIN_SLICE:
                answer = answer.with_dtype(DataType.BINARY)
        elif plan.op == BIN_SIZE:
            var sizes = List[UInt32](capacity=rows)
            for n in result:
                sizes.append(UInt32(n))
            answer = Series(
                plan.output, Column[UInt32](values=sizes^, bits=bits^)
            )
        else:
            answer = Series(
                plan.output, Column[Int64](values=result^, bits=bits^)
            )
        times.finish_ns += Int(perf_counter_ns()) - started
        return answer^


def execute_text_length(
    region: LazyFrame,
) raises -> Tuple[DataFrame, HandoffTimings]:
    var matched = plan_text_length(region)
    if not matched:
        raise Error("Metal text length did not accept this region")
    var plan = matched.take()
    var source = row_scan_frame(region, 0).column(plan.source)
    if not len(source):
        if is_text_trim(plan.op) or plan.op in [
            STR_ENCODE,
            BIN_ENCODE,
            STR_SLICE,
            STR_UPPER,
            STR_LOWER,
            STR_TITLECASE,
            STR_REVERSE,
            STR_ESCAPE_REGEX,
            STR_NORMALIZE,
            STR_PAD,
        ]:
            return (
                DataFrame([Series(plan.output, StringColumn(List[String]()))]),
                HandoffTimings(),
            )
        var dtype = DataType.UINT32 if plan.op == BIN_SIZE else DataType.INT64
        if plan.op == BIN_GET:
            dtype = DataType.UINT8
        if plan.op in [BIN_SLICE, STR_DECODE, BIN_DECODE]:
            dtype = DataType.BINARY
        return (
            DataFrame([Series.full_null(plan.output, dtype, 0)]),
            HandoffTimings(),
        )
    var times = HandoffTimings()
    var started = Int(perf_counter_ns())
    var scope = Scope(
        budget=region._plan.device_memory_limit(),
        service=shared_service(),
        observation=region._plan._device_observation,
    )
    _ = scope.context()
    times.context_ns = Int(perf_counter_ns()) - started
    var parts = List[Series]()
    if plan.categorical:
        for part in source.chunks():
            if not len(part):
                continue
            comptime for i in range(len(_CODE_DTYPES)):
                comptime D = _CODE_DTYPES[i]
                if part.dtype().code_type() == DataType.of(D):
                    for start in range(0, len(part), 65536):
                        var chunk = part.slice(
                            start, min(len(part) - start, 65536)
                        )
                        parts.append(
                            _category_lengths[D](scope, chunk, plan, times)
                        )
        var answer = DataFrame([Series._from_chunks(parts)])
        scope.mark_success()
        return (answer^, times^)
    var windows = List[List[TextWindow]]()
    var memory = scope.info()
    var available = max(0, memory[2] - memory[0]) if memory[2] >= 0 else -1
    var mode = (
        TEXT_CHAR_LENGTH_WINDOW if plan.op
        in [
            STR_LEN_CHARS,
            STR_SLICE,
            BIN_GET,
            STR_PAD,
        ] else TEXT_BYTE_LENGTH_WINDOW
    )
    var expansion = 0
    if plan.op == STR_PAD:
        expansion = checked_mul(plan.length, plan.fill.byte_length())
    var pattern = List[UInt8]()
    if is_text_trim(plan.op):
        ref root = region._plan._nodes[1].exprs[0]._nodes[1]
        pattern = trim_pattern(plan.op, plan.index, root.text)
        mode = TEXT_CHAR_LENGTH_WINDOW
        # Reuse the slice window's payload and packed endpoint budget. The
        # extra literal buffer survives until this window synchronizes.
        if available >= 0:
            available = max(0, available - len(pattern))
    if pattern or plan.op in [STR_SLICE, BIN_SLICE, STR_REVERSE, STR_PAD]:
        available = min(available, 1048576) if available >= 0 else 1048576
    # Reversing scalar order preserves every row's byte length, so the
    # case conversion budget and offsets also describe the reverse result.
    if plan.expanded_case:
        # Uppercase U+0390 needs six output bytes for two input bytes.
        mode = (
            UNICODE_UPPER_WINDOW if plan.op == STR_UPPER else HEX_ENCODE_WINDOW
        )
    elif plan.composes() or plan.op in [
        STR_UPPER,
        STR_LOWER,
        STR_TITLECASE,
        STR_REVERSE,
    ]:
        mode = TEXT_CASE_WINDOW
    elif plan.op in [STR_ENCODE, BIN_ENCODE, STR_ESCAPE_REGEX, STR_NORMALIZE]:
        mode = BASE64_WINDOW if plan.fill == "base64" else HEX_ENCODE_WINDOW
    elif plan.op in [STR_DECODE, BIN_DECODE]:
        mode = (
            BASE64_DECODE_WINDOW if plan.fill == "base64" else HEX_DECODE_WINDOW
        )
    for part in source.chunks():
        windows.append(
            text_windows(part._data[StringColumn], available, mode, expansion)
        )
    var chunk = 0
    for part in source.chunks():
        for window in windows[chunk]:
            if mode in [
                TEXT_CASE_WINDOW,
                UNICODE_UPPER_WINDOW,
                HEX_ENCODE_WINDOW,
                HEX_DECODE_WINDOW,
                BASE64_WINDOW,
                BASE64_DECODE_WINDOW,
            ]:
                var portion = part._data[StringColumn].slice(
                    window.start, window.rows
                )
                parts.append(
                    _byte_projection(mode, scope, portion, plan, times)
                )
                continue
            parts.append(
                _lengths(
                    scope,
                    part._data[StringColumn],
                    plan,
                    times,
                    window.start,
                    window.rows,
                    pattern,
                )
            )
        chunk += 1
    var result = DataFrame([Series._from_chunks(parts)])
    scope.mark_success()
    return (result^, times^)
