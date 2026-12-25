"""Native byte/packed-bit input windows and their independent validity offsets."""
from max.gpu.host import DeviceBuffer
from ...group_key_format import INT8_TAG, INT16_TAG
from std.memory import ArcPointer
from dataframe.storage.dictionary_domain import DictionaryCodeMap


struct NumericView(Copyable, Movable):
    var values: DeviceBuffer[DType.uint8]
    var bits: DeviceBuffer[DType.uint8]
    var bit_offset: Int
    var rows: Int
    var tag: Int
    var nullable: Bool
    var value_bit_offset: Int

    def __init__(
        out self,
        var values: DeviceBuffer[DType.uint8],
        var bits: DeviceBuffer[DType.uint8],
        bit_offset: Int,
        rows: Int,
        tag: Int,
        nullable: Bool,
        value_bit_offset: Int = 0,
    ):
        self.values = values^
        self.bits = bits^
        self.bit_offset = bit_offset
        self.rows = rows
        self.tag = tag
        self.nullable = nullable
        self.value_bit_offset = value_bit_offset

    def view(self, start: Int, length: Int) raises -> Self:
        if (
            start < 0
            or length < 0
            or start > self.rows
            or length > self.rows - start
        ):
            raise Error("Metal native input window is out of bounds")
        if self.tag == 3:
            var first = self.value_bit_offset + start
            return Self(
                self.values.create_sub_buffer[DType.uint8](
                    first // 8, (first % 8 + length + 7) // 8
                ),
                self.bits.copy(),
                self.bit_offset + start if self.nullable else 0,
                length,
                self.tag,
                self.nullable,
                first % 8,
            )
        var width = 4
        if self.tag == 1 or self.tag == 4 or self.tag == 8:
            width = 8
        elif self.tag == 5 or self.tag == INT8_TAG:
            width = 1
        elif self.tag == 6 or self.tag == 9 or self.tag == INT16_TAG:
            width = 2
        return Self(
            self.values.create_sub_buffer[DType.uint8](
                start * width, length * width
            ),
            self.bits.copy(),
            self.bit_offset + start if self.nullable else 0,
            length,
            self.tag,
            self.nullable,
        )


def intersect_numeric_views(
    inputs: List[List[NumericView]],
    rows: Int,
    mappings: List[ArcPointer[DictionaryCodeMap]] = List[
        ArcPointer[DictionaryCodeMap]
    ](),
) raises -> List[List[NumericView]]:
    """Split input views at the union of their column chunk boundaries."""
    var positions = List[Int](length=len(inputs), fill=0)
    var offsets = List[Int](length=len(inputs), fill=0)
    var segments = List[List[NumericView]]()
    var consumed = 0
    while consumed < rows:
        var length = rows - consumed
        for i in range(len(inputs)):
            if positions[i] >= len(inputs[i]):
                raise Error("Metal reduction columns have different lengths")
            length = min(length, inputs[i][positions[i]].rows - offsets[i])
        # Adjacent native windows may share code buffers even when their
        # dictionary owners differ. Keep a single local dictionary per launch.
        for mapping in mappings:
            if mapping[].values:
                var span = mapping[].span(consumed)
                if span >= len(mapping[].ends):
                    raise Error("Metal dictionary map does not cover its rows")
                length = min(length, mapping[].ends[span] - consumed)
        var segment = List[NumericView]()
        for i in range(len(inputs)):
            segment.append(inputs[i][positions[i]].view(offsets[i], length))
            offsets[i] += length
            if offsets[i] == inputs[i][positions[i]].rows:
                positions[i] += 1
                offsets[i] = 0
        segments.append(segment^)
        consumed += length
    return segments^
