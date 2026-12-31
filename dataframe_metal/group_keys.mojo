"""Schema-only native tuple keys for broader grouped reductions."""
from std.memory import bitcast
from dataframe import AnyValue, DataFrame, DataType
from .group_key_format import KEY_TYPES, EXTENDED_KEY, float_key_word

comptime MAX_GROUP_KEYS = 4


@fieldwise_init
struct GroupKeys(Copyable, Movable):
    var names: List[String]
    var dtypes: List[DataType]


def group_key_tag(dtype: DataType) -> Int:
    if dtype == DataType.BOOL:
        return 3
    comptime for i in range(len(KEY_TYPES)):
        comptime D = KEY_TYPES[i]
        comptime if D != DType.bool:
            if dtype == DataType.of(D):
                return i
    return -1


def tuple_descriptor(
    dtype: DataType,
    tag: Int,
    nullable: Bool,
    bit_offset: Int,
    value_bit_offset: Int,
    rows: Int,
) raises -> UInt64:
    if (
        tag < 0
        or group_key_tag(dtype) != tag
        or bit_offset < 0
        or rows < 0
        or bit_offset > Int(UInt32.max) - rows
        or value_bit_offset < 0
        or value_bit_offset > (7 if tag == 3 else 0)
    ):
        raise Error("Metal tuple key has invalid native metadata")
    var word = (UInt64(nullable) << 1) | (UInt64(bit_offset) << 2)
    if tag < 2:
        # Preserve the integer ABI, including bits 34+ for dictionary lookup.
        return word | UInt64(tag)
    return (
        word
        | EXTENDED_KEY
        | (UInt64(tag) << 34)
        | (UInt64(value_bit_offset) << 38)
    )


def sample_key_word(value: AnyValue, dtype: DataType) raises -> Int64:
    """Use the same equivalence classes as the GPU in bounded host samples."""
    if dtype == DataType.INT32:
        return Int64(value.int32())
    if dtype == DataType.INT64:
        return value.int64()
    if dtype == DataType.BOOL:
        return Int64(value.bool())
    comptime for tag in range(2, len(KEY_TYPES)):
        comptime D = KEY_TYPES[tag]
        comptime if D != DType.bool:
            if dtype == DataType.of(D):
                var x = value.numeric[D]()
                comptime if D == DType.float16:
                    return Int64(
                        float_key_word[16](UInt64(bitcast[DType.uint16](x)))
                    )
                elif D == DType.float32:
                    return Int64(
                        float_key_word[32](UInt64(bitcast[DType.uint32](x)))
                    )
                elif D == DType.float64:
                    return bitcast[DType.int64](
                        float_key_word[64](bitcast[DType.uint64](x))
                    )
                elif D == DType.int8 or D == DType.int16:
                    return Int64(x)
                else:
                    return bitcast[DType.int64](UInt64(x))
    raise Error("Unsupported native Metal tuple key")


def compile_group_keys(
    names: List[String],
    frame: DataFrame,
    *,
    resident: Bool = False,
) raises -> Optional[GroupKeys]:
    if len(names) == 0 or len(names) > MAX_GROUP_KEYS:
        return None
    var dtypes = List[DataType]()
    for i in range(len(names)):
        if names[i] not in frame.columns():
            return None
        for previous in range(i):
            if names[previous] == names[i]:
                return None
        var dtype = frame.column(names[i]).dtype()
        if resident and dtype in [DataType.STRING, DataType.BINARY]:
            dtypes.append(dtype)
            continue
        if resident:
            # Only the equality descriptor sees physical storage. Leave the
            # logical schema intact for measure and predicate binding.
            if dtype.is_categorical():
                if not dtype.has_dictionary():
                    return None
                var labels = dtype.dictionary()
                if labels[].grows or labels[].canonical:
                    return None
            dtype = dtype.physical()
        if group_key_tag(dtype) < 0:
            return None
        dtypes.append(dtype)
    return GroupKeys(names.copy(), dtypes^)
