"""Linear preflight for byte-bounded windows over Arrow string offsets."""
from dataframe import StringColumn
from .accelerator.gpu.row_selection import TICKET_BLOCK
from .accelerator.gpu.query_scope import checked_add, checked_mul

comptime UTF8_FILTER_WINDOW = 0
comptime TEXT_CHAR_LENGTH_WINDOW = 1
comptime TEXT_BYTE_LENGTH_WINDOW = 2
comptime TEXT_CASE_WINDOW = 3
comptime HEX_ENCODE_WINDOW = 4
comptime HEX_DECODE_WINDOW = 5
comptime TEXT_INTEGER_WINDOW = 6
comptime TEXT_FILL_NULL_WINDOW = 7
comptime BASE64_WINDOW = 8
comptime UNICODE_UPPER_WINDOW = 9
comptime TEXT_SUMMARY_WINDOW = 10
comptime REGEX_MATCHES_WINDOW = 11
comptime BASE64_DECODE_WINDOW = 12


def summary_blocks(rows: Int) -> Int:
    return min(1024, (rows + 1023) // 1024)


def text_output_bytes(rows: Int, bytes: Int, mode: Int) raises -> Int:
    if mode == BASE64_DECODE_WINDOW:
        return 3 * (bytes // 4)
    if mode == BASE64_WINDOW:
        # At most two padding input bytes per nonempty row.
        return checked_mul(
            checked_add(bytes, checked_mul(2, min(rows, bytes))) // 3, 4
        )
    if mode == UNICODE_UPPER_WINDOW:
        return checked_mul(bytes, 3)
    if mode == HEX_ENCODE_WINDOW:
        return checked_mul(bytes, 2)
    if mode == HEX_DECODE_WINDOW:
        # One status byte per row and space for every complete pair.
        return checked_add(rows, bytes // 2)
    return bytes


@fieldwise_init
struct TextWindow(Copyable):
    var start: Int
    var rows: Int


def _window_bytes(
    rows: Int,
    bytes: Int,
    bit_offset: Int,
    has_bitmap: Bool,
    mode: Int,
    literal_bytes: Int,
    result_words: Int = 1,
) raises -> Int:
    var offsets = checked_mul(checked_add(rows, 1), 8)
    if mode in [UTF8_FILTER_WINDOW, TEXT_SUMMARY_WINDOW, REGEX_MATCHES_WINDOW]:
        var bitmap = (
            checked_add(checked_add(bit_offset, rows), 7)
            // 8 if has_bitmap else 1
        )
        if mode == TEXT_SUMMARY_WINDOW:
            # Keep flags for the window while uploading one numeric field
            # at a time. Allow eight value bytes and two validity bytes per
            # row including bitmap repacking. Each block returns up to 160
            # bytes including exact Float32 bins. Charge both sides of the
            # transfer and a six-word segment descriptor.
            var input_bytes = checked_add(offsets, checked_mul(rows, 14))
            input_bytes = checked_add(input_bytes, max(1, bytes))
            input_bytes = checked_add(input_bytes, max(1, bitmap))
            input_bytes = checked_add(input_bytes, max(1, literal_bytes))
            return checked_add(input_bytes, 96 + 320 * summary_blocks(rows))
        # A projection needs a staging word per output word. Filters
        # need one flag and at most one ticket plus block counts.
        # Match lists reserve one additional boundary per input byte.
        var units = (
            checked_add(rows, bytes) if mode == REGEX_MATCHES_WINDOW else rows
        )
        var base = checked_add(offsets, checked_mul(units, 8 * result_words))
        base = checked_add(base, max(1, bytes))
        base = checked_add(base, max(1, bitmap))
        base = checked_add(base, max(1, literal_bytes))
        if mode == REGEX_MATCHES_WINDOW:
            return base
        var blocks = (rows + TICKET_BLOCK - 1) // TICKET_BLOCK
        return checked_add(base, checked_mul(blocks, 4))
    if mode == TEXT_FILL_NULL_WINDOW:
        var bitmap = max(
            1,
            checked_add(checked_add(bit_offset, rows), 7)
            // 8 if has_bitmap else 1,
        )
        var input = max(1, bytes)
        var literal = max(1, literal_bytes)
        var output = max(
            1, checked_add(bytes, checked_mul(rows, literal_bytes))
        )
        var owned = checked_add(
            checked_mul(offsets, 2),
            checked_add(
                input, checked_add(bitmap, checked_add(literal, output))
            ),
        )
        return checked_add(owned, checked_add(output, offsets))
    if mode == BASE64_DECODE_WINDOW:
        var result = text_output_bytes(rows, bytes, mode)
        # Offsets and input bytes on device. A length per row and the
        # decoded byte span each have a device and a host buffer.
        var device = checked_add(offsets, max(1, bytes))
        device = checked_add(device, max(1, result))
        return checked_add(checked_add(device, result), checked_mul(rows, 16))
    if mode == BASE64_WINDOW:
        var result = text_output_bytes(rows, bytes, mode)
        # Input and output offsets on device, output offsets on host.
        var total = checked_add(checked_mul(offsets, 3), max(1, bytes))
        return checked_add(total, checked_add(max(1, result), result))
    if mode in [
        TEXT_CASE_WINDOW,
        UNICODE_UPPER_WINDOW,
        HEX_ENCODE_WINDOW,
        HEX_DECODE_WINDOW,
    ]:
        var result = text_output_bytes(rows, bytes, mode)
        var device = checked_add(offsets, max(1, bytes))
        return checked_add(checked_add(device, max(1, result)), result)
    if mode == TEXT_INTEGER_WINDOW:
        var bitmap = (
            checked_add(checked_add(bit_offset, rows), 7)
            // 8 if has_bitmap else 1
        )
        # Device offsets, payload, bitmap, values and two status bytes.
        # Readback keeps the values, statuses and one mask byte per row.
        return checked_add(
            checked_add(offsets, max(1, bytes)),
            checked_add(bitmap, checked_mul(rows, 21)),
        )
    if mode == TEXT_CHAR_LENGTH_WINDOW:
        var base = checked_add(
            checked_add(offsets, max(1, bytes)), checked_mul(rows, 16)
        )
        if literal_bytes:
            # Padding needs at most the source span and a full-width fill
            # per row, plus the rebased offsets and validity bitmap.
            var extra = checked_add(bytes, checked_mul(rows, literal_bytes))
            return checked_add(
                base, checked_add(extra, offsets + (rows + 7) // 8)
            )
        return base
    return checked_add(offsets + 1, checked_mul(rows, 16))


def text_windows(
    column: StringColumn,
    available: Int,
    mode: Int,
    literal_bytes: Int = 0,
    result_words: Int = 1,
) raises -> List[TextWindow]:
    """Greedily size contiguous windows from exact row byte spans.

    A complete span takes two offset reads. A row that cannot fit fails
    during preflight, before callers submit any device work.
    """
    var rows = len(column)
    var result = List[TextWindow]()
    if rows == 0:
        return result^
    if mode < UTF8_FILTER_WINDOW or mode > BASE64_DECODE_WINDOW:
        raise Error("Invalid bounded text window mode")
    var offsets = column.unsafe_offsets()
    var base_row = column.validity_offset()
    var span_first = Int(offsets[unsafe_offset=base_row])
    var span_last = Int(offsets[unsafe_offset=base_row + rows])
    if (
        span_first < 0
        or span_last < span_first
        or span_last > len(column._bytes)
    ):
        raise Error("Invalid string offsets")
    var bitmap = (
        mode
        in [
            UTF8_FILTER_WINDOW,
            REGEX_MATCHES_WINDOW,
            TEXT_SUMMARY_WINDOW,
            TEXT_INTEGER_WINDOW,
            TEXT_FILL_NULL_WINDOW,
        ]
        and len(column._bits) > 0
    )
    if (
        available < 0
        or _window_bytes(
            rows,
            span_last - span_first,
            base_row % 8,
            bitmap,
            mode,
            literal_bytes,
            result_words,
        )
        <= available
    ):
        result.append(TextWindow(0, rows))
        return result^
    var start = 0
    while start < rows:
        var first = Int(offsets[unsafe_offset=base_row + start])
        if first < 0 or first > len(column._bytes):
            raise Error("Invalid string offsets")
        var end = start
        var previous = first
        while end < rows:
            var next = Int(offsets[unsafe_offset=base_row + end + 1])
            if next < previous or next > len(column._bytes):
                raise Error("Invalid string offsets")
            var count = end - start + 1
            var bytes = next - first
            var bit_offset = (base_row + start) % 8
            var required = _window_bytes(
                count,
                bytes,
                bit_offset,
                bitmap,
                mode,
                literal_bytes,
                result_words,
            )
            if required > available:
                break
            end += 1
            previous = next
        if end == start:
            raise Error("Metal device memory budget cannot fit one text row")
        result.append(TextWindow(start, end - start))
        start = end
    return result^
