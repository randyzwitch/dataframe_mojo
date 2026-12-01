"""Scalar pairs for kernels which bind two independent native spans."""


@always_inline
def pair_words(left: UInt32, right: UInt32) -> UInt64:
    return UInt64(left) | (UInt64(right) << 32)


@always_inline
def span_word[second: Bool](pair: UInt64) -> UInt32:
    comptime if second:
        return UInt32(pair >> 32)
    else:
        return UInt32(pair)
