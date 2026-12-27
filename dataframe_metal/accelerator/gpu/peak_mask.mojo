"""Native Int32 local peak masks with CPU three-valued null semantics."""
from max.gpu import global_idx
from std.memory import Pointer

comptime ReadValidity = Pointer[UInt8, UntrackedOrigin[mut=False]]
comptime WriteBytes = Pointer[UInt8, MutUntrackedOrigin]


def peak_mask_int32(
    values: Pointer[Int32, UntrackedOrigin[mut=False]],
    input_validity: ReadValidity,
    output_values: WriteBytes,
    output_validity: WriteBytes,
    rows: UInt32,
    value_offset: Int64,
    bit_offset: Int64,
    nullable: UInt32,
    maximum: UInt32,
):
    var row = global_idx.x
    if row < Int(rows):
        var pos = Int64(row)
        var valid = True
        if nullable != 0:
            var bit = Int(bit_offset + pos)
            valid = (
                input_validity[unsafe_offset=bit // 8]
                & (UInt8(1) << UInt8(bit % 8))
            ) != 0
        var result = False
        if valid:
            var value = values[unsafe_offset=Int(value_offset + pos)]
            var left_known = True
            var left = True
            if row == 0:
                left = value > 0 if maximum != 0 else value < 0
            else:
                var before_valid = True
                if nullable != 0:
                    var bit = Int(bit_offset + pos - 1)
                    before_valid = (
                        input_validity[unsafe_offset=bit // 8]
                        & (UInt8(1) << UInt8(bit % 8))
                    ) != 0
                if before_valid:
                    var before = values[
                        unsafe_offset=Int(value_offset + pos - 1)
                    ]
                    left = value > before if maximum != 0 else value < before
                else:
                    left_known = False
            var right_known = True
            var right = True
            if row + 1 == Int(rows):
                right = value > 0 if maximum != 0 else value < 0
            else:
                var after_valid = True
                if nullable != 0:
                    var bit = Int(bit_offset + pos + 1)
                    after_valid = (
                        input_validity[unsafe_offset=bit // 8]
                        & (UInt8(1) << UInt8(bit % 8))
                    ) != 0
                if after_valid:
                    var after = values[
                        unsafe_offset=Int(value_offset + pos + 1)
                    ]
                    right = value > after if maximum != 0 else value < after
                else:
                    right_known = False
            if (left_known and not left) or (right_known and not right):
                result = False
            elif left_known and right_known:
                result = True
            else:
                valid = False
        output_values[unsafe_offset=row] = UInt8(result)
        output_validity[unsafe_offset=row] = UInt8(valid)
