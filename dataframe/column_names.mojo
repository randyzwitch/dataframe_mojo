"""Where the columns of a list are, by name.

A column is found by name by comparing the name with each column's in
turn, which costs the list's length. For one name that is the cheapest
way there is. A step that looks up a name for each of its expressions
pays it once per expression: K expressions over a K-column frame make K
scans, K squared comparisons, and a frame of thousands of columns spends
its time there rather than on its rows.

`ColumnNames` is one pass over the list that records where each name is,
in an open-addressing table of column positions probed with the name's
bytes: no name is copied, building it takes one hash per column, and a
lookup takes one hash and one probe sequence, whatever the width. Code
that looks up many names in one list builds it once.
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


struct ColumnNames(Copyable, Movable):
    """The position of each name in one list of columns. It holds
    positions, not names: `find` is given the same list again (or one with
    the same names at the same positions), and compares against it."""

    # Column positions, -1 for an empty slot; a power of two of them, at
    # least twice the columns, so probe sequences stay short.
    var slots: List[Int32]
    var mask: Int

    def __init__(out self, columns: List[Series]):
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

    def find(self, columns: List[Series], name: String) -> Int:
        """The position of the column named `name` in `columns`, the list
        this was built from; -1 when there is none."""
        var slot = Int(_name_hash(name) & UInt64(self.mask))
        while True:
            var held = Int(self.slots[slot])
            if held < 0:
                return -1
            if held < len(columns) and columns[held]._name == name:
                return held
            slot = (slot + 1) & self.mask
