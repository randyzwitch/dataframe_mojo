"""Where the columns of a list are, by name.

A column is found by name by comparing the name with each column's in
turn, which costs the list's length. For one name that is the cheapest
way there is. A step that looks up a name for each of its expressions
pays it once per expression: K expressions over a K-column frame make K
scans, K squared comparisons, and a frame of thousands of columns spends
its time there rather than on its rows.

`ColumnNames` finds names in one list for such a step. Its table is one
pass over the list that records where each name is, in open-addressing
slots of column positions probed with the name's bytes: no name is
copied, building it takes one hash per column, and a lookup then takes one
hash and one probe sequence, whatever the width.

The table is not free, and most lists are narrow and asked for a few
names: hashing every name of such a list costs more than the few scans it
replaces. So `ColumnNames` starts by scanning, counts the names it has
compared, and builds the table only when those comparisons have cost as
much as building it would have. Before that point the table could not
have paid for itself; after it, the scans so far cost no more than the
table, so the whole is never more than about twice the cheaper of the
two, at any width and any number of lookups.
"""
from std.memory import Pointer

from dataframe.kernels.distinct_statistics import _hash_bytes
from dataframe.series import Series


@always_inline
def _name_hash(name: String) -> UInt64:
    var bytes = Span[UInt8, ImmAnyOrigin](
        unsafe_ptr=Pointer[UInt8, ImmAnyOrigin](
            unsafe_from_address=Int(name.unsafe_ptr())
        ),
        length=name.byte_length(),
    )
    return _hash_bytes(bytes)


# What putting one name in the table costs, in name comparisons of a scan.
# A scan's comparison of two different names nearly always ends at their
# lengths or their first bytes. The table reads and mixes every byte of the
# name, writes a slot, and shares in allocating the slots: about eight such
# comparisons. It is an estimate of the two costs, not a width at which
# anything switches: a narrow list asked for many names builds its table
# too, only later than a wide one.
comptime _COMPARISONS_PER_ENTRY = 8


struct ColumnNames(Copyable, Movable):
    """Finds columns of one list by name: by scanning until the scans have
    cost what a table of the names' positions costs, through the table
    after. It holds positions, not names: every `find` is given the same
    list (or one with the same names at the same positions).

    `find` changes it (the count, then the table), so one is used from one
    thread: the code that plans or sets up a step, not its workers."""

    # Column positions, -1 for an empty slot; a power of two of them, at
    # least twice the columns, so probe sequences stay short. Empty until
    # the table is built.
    var slots: List[Int32]
    var mask: Int
    # Names compared by scans so far; not counted once the table is built.
    var compared: Int

    def __init__(out self):
        self.slots = List[Int32]()
        self.mask = 0
        self.compared = 0

    def built(self) -> Bool:
        """Whether lookups go through the table."""
        return len(self.slots) > 0

    def _build(mut self, columns: List[Series]):
        var n = len(columns)
        var capacity = 1
        while capacity < 2 * n:
            capacity <<= 1
        self.mask = capacity - 1
        self.slots = List[Int32](length=capacity, fill=-1)
        for i in range(n):
            ref name = columns[i]._name
            var slot = Int(_name_hash(name) & UInt64(self.mask))
            while True:
                var held = Int(self.slots[slot])
                if held < 0:
                    self.slots[slot] = Int32(i)
                    break
                if columns[held]._name == name:
                    # A repeated name: the first column of that name is
                    # the one a scan finds.
                    break
                slot = (slot + 1) & self.mask

    def find(mut self, columns: List[Series], name: String) -> Int:
        """The position of the first column named `name` in `columns`; -1
        when there is none."""
        if len(self.slots) == 0:
            var n = len(columns)
            var found = -1
            for j in range(n):
                if columns[j]._name == name:
                    found = j
                    break
            self.compared += found + 1 if found >= 0 else n
            if n > 0 and self.compared > _COMPARISONS_PER_ENTRY * n:
                self._build(columns)
            return found
        var slot = Int(_name_hash(name) & UInt64(self.mask))
        while True:
            var held = Int(self.slots[slot])
            if held < 0:
                return -1
            if held < len(columns) and columns[held]._name == name:
                return held
            slot = (slot + 1) & self.mask
