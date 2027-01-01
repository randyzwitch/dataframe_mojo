"""Native storage tags and canonical IEEE key words for tuple equality."""

# The first five tags match the existing NumericView value ABI. Boolean
# values have their own packed bit offset, independent of their validity.
comptime KEY_TYPES: Array[DType, 12] = [
    DType.int32,
    DType.int64,
    DType.float32,
    DType.bool,
    DType.float64,
    DType.uint8,
    DType.uint16,
    DType.uint32,
    DType.uint64,
    DType.float16,
    DType.int8,
    DType.int16,
]
# Append tags so existing descriptors keep the same meaning.
comptime INT8_TAG = 10
comptime INT16_TAG = 11
comptime EXTENDED_KEY = UInt64(1) << 63
# Bits 38 through 62 of an extended UInt32 key can point to a
# snapshot's packed canonical-code table. Ordinary UInt32 keys use zero.
comptime ALIAS_OFFSET_SHIFT = 38
comptime ALIAS_OFFSET_LIMIT = 1 << 25
# Only contiguous resident group keys use a byte payload and a UInt32
# directory in place of the ordinary value and validity buffers.
comptime TEXT_KEY_TAG = 12
comptime TEXT_KEY = EXTENDED_KEY | (UInt64(TEXT_KEY_TAG) << 34) | UInt64(2)
comptime TEXT_COUNT_FLAG = UInt32(4)


@always_inline
def float_key_word[width: Int](bits: UInt64) -> UInt64:
    comptime SIGN = UInt64(1) << UInt64(width - 1)
    comptime INF = UInt64(
        0x7C00 if width
        == 16 else 0x7F80_0000 if width
        == 32 else 0x7FF0_0000_0000_0000
    )
    var magnitude = bits & (SIGN - 1)
    if magnitude == 0:
        return 0
    if magnitude > INF:
        return INF + 1
    return bits
