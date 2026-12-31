"""Bounded scratch layout shared by general grouped host/device paths."""
comptime GROUP_CAPACITY_FAULT = UInt32(0x8000_0000)
comptime GROUP_CAPACITY_RETRY = "Metal grouped capacity retry required"
comptime GENERAL_GROUP_LIMIT = 65536
comptime GENERAL_TABLE_LIMIT = GENERAL_GROUP_LIMIT * 2
# Word 9 uses its low 32 bits for field and moment flags.
comptime DROP_NULL_GROUP_KEYS = UInt64(1) << 32
# Bits 40..55 encode an eight-bit mask and value for the high hash byte.
# The low hash bits still distribute keys within a partition's table.
comptime GROUP_PARTITION_SHIFT = 40
comptime GROUP_PARTITION_SKIP = UInt32.max - 1
comptime GROUP_CONTROL_WORDS = 4
comptime GROUP_VALUE_WORDS = 32
comptime GROUP_MOMENT_WORDS = 80


struct GroupLayout(Copyable, Movable):
    var capacity: Int
    var fields: Int
    var blocks: Int
    var global_state: Bool
    var value_words: Int

    @always_inline
    def __init__(
        out self,
        capacity: Int,
        fields: Int,
        blocks: Int,
        global_state: Bool,
        value_words: Int = GROUP_VALUE_WORDS,
    ):
        self.capacity = capacity
        self.fields = fields
        self.blocks = blocks
        self.global_state = global_state
        self.value_words = value_words

    @always_inline
    def state_blocks(self) -> Int:
        return 1 if self.global_state else self.blocks

    @always_inline
    def table_offset(self) -> Int:
        return GROUP_CONTROL_WORDS

    @always_inline
    def first_offset(self) -> Int:
        return self.table_offset() + self.capacity

    @always_inline
    def rows_offset(self) -> Int:
        return self.first_offset() + self.capacity

    @always_inline
    def states_offset(self) -> Int:
        return self.rows_offset() + self.capacity * self.state_blocks()

    @always_inline
    def entries(self) -> Int:
        return self.capacity * self.state_blocks() * self.fields

    @always_inline
    def words(self) -> Int:
        return self.states_offset() + self.entries() * self.value_words

    @always_inline
    def resolved_values(self) -> Int:
        return self.entries() * 2

    def check(self) raises:
        if (
            self.value_words != GROUP_VALUE_WORDS
            and self.value_words != GROUP_MOMENT_WORDS
        ):
            raise Error(
                "Metal group state width does not match a supported layout"
            )
        if (
            self.capacity < 512
            or self.capacity > GENERAL_TABLE_LIMIT
            or (self.capacity & (self.capacity - 1))
        ):
            raise Error(
                "Metal group table capacity must be a bounded power of two"
            )
        if (
            self.fields < 1
            or self.fields > 4
            or self.blocks < 1
            or self.blocks > 128
        ):
            raise Error("Metal group layout has invalid field or launch counts")
        if not self.global_state and self.capacity > 512:
            raise Error(
                "Metal per-workgroup state requires a low-cardinality table"
            )
