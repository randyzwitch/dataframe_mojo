"""Replay bounded pages of input rows or joined pairs for grouped reduction."""

from std.memory import ArcPointer, bitcast
from dataframe import Column, Series, DataType
from .accelerator.faults import data_fault
from .ticket_file import TicketFile, TICKET_PAGE


struct GroupTickets(Movable):
    """Keep small selections in memory. Spill no payload or group state."""

    var columns: List[Series]
    var split: Int
    var direct: Bool
    var partitioned: Bool
    var width: Int
    var rows: Int
    var pending: List[List[UInt32]]
    var files: List[TicketFile]

    def __init__(
        out self,
        columns: List[Series],
        split: Int,
        fields: Int,
        budget: Int,
        *,
        partitioned: Bool = False,
        direct: Bool = False,
    ):
        self.columns = columns.copy()
        self.split = split
        self.direct = direct
        self.partitioned = partitioned
        # Leave room for the hash table, both ticket arrays, and copies
        # of the widest native values plus validity on host and device.
        self.width = max(1, min(TICKET_PAGE, budget // (4 * (8 + 18 * fields))))
        self.rows = 0
        self.pending = List[List[UInt32]]()
        for _ in range(1 if direct else 3 if partitioned else 2):
            self.pending.append(List[UInt32](capacity=self.width))
        self.files = List[TicketFile]()

    def _flush(mut self) raises:
        if not self.files:
            for _ in range(len(self.pending)):
                self.files.append(TicketFile())
        for i in range(len(self.files)):
            self.files[i].append(self.pending[i])
            self.pending[i].clear()

    def append(mut self, a: Span[UInt32, _], b: Span[UInt32, _]) raises:
        if len(a) != len(b) or self.rows + len(a) >= Int(Int32.max):
            raise data_fault("Metal retained grouping has too many input rows")
        var i = 0
        while i < len(a):
            if len(self.pending[0]) == self.width:
                self._flush()
            var end = min(len(a), i + self.width - len(self.pending[0]))
            self.pending[0].extend(a[i:end])
            self.pending[1].extend(b[i:end])
            i = end
        self.rows += len(a)

    def finish(mut self) raises -> Int:
        if not self.files:
            return 0
        self._flush()
        for i in range(len(self.files)):
            self.files[i].finish()
            if self.files[i].length != self.rows:
                raise Error("Incomplete Metal grouped tickets")
        return self.rows * 4 * len(self.files)

    def page(self, side: Int, first: Int) raises -> List[UInt32]:
        # A standalone scan needs no initial file or row vector. After
        # a split its source ticket also gives the original row order.
        if self.direct:
            if not self.partitioned:
                var generated = List[UInt32]()
                for row in range(first, min(first + self.width, self.rows)):
                    generated.append(UInt32(row))
                return generated^
            return self._read(0, first)
        return self._read(side, first)

    def _read(self, side: Int, first: Int) raises -> List[UInt32]:
        if not self.files:
            return self.pending[side].copy()
        var rows = min(self.rows - first, self.width)
        var tickets = List[UInt32](length=rows, fill=0)
        self.files[side].read(first, tickets, rows)
        return tickets^

    def values[
        D: DType
    ](self, column: Int, tickets: List[UInt32]) raises -> Series:
        # Gather only referenced columns, even if their original backing
        # allocations exceed the device budget. Keep constants compact on input.
        ref original = self.columns[column]
        var source = original.numeric[D]()
        var data = List[Scalar[D]](capacity=len(tickets))
        var valid = List[Bool](capacity=len(tickets))
        for ticket in tickets:
            var i = Int(ticket)
            if i >= len(source):
                raise Error("Metal grouped ticket outside source")
            if source.is_constant():
                var present = source.constant_valid()
                valid.append(present)
                data.append(
                    source.constant_value() if present else Scalar[D](0)
                )
            else:
                valid.append(source.is_valid(i))
                data.append(
                    source._get(i) if source.is_valid(i) else Scalar[D](0)
                )
        return Series(original.name(), Column[Scalar[D]](data^, valid))

    def keys(
        self, column: Int, order: List[Int], first: List[UInt32]
    ) raises -> Series:
        var indices = self.locate(Int(column >= self.split), order, first)
        for index in indices:
            if index >= len(self.columns[column]):
                raise Error("Invalid Metal grouped key ticket")
        return self.columns[column].take(indices)

    def locate(
        self, side: Int, order: List[Int], first: List[UInt32]
    ) raises -> List[Int]:
        # First appearances are in ascending join order. Read each needed
        # page at most once per grouping key, including after a table retry.
        var indices = List[Int](capacity=len(order))
        var page = List[UInt32]()
        var base = -1
        for slot in order:
            var row = Int(first[slot])
            if row >= self.rows or row < base:
                raise Error("Invalid Metal grouped first position")
            if base < 0 or row >= base + len(page):
                base = (row // self.width) * self.width
                page = self.page(side, base)
            var ticket = Int(page[row - base])
            indices.append(ticket)
        return indices^

    def _push(mut self, probe: UInt32, build: UInt32, original: UInt32) raises:
        if len(self.pending[0]) == self.width:
            self._flush()
        self.pending[0].append(probe)
        if not self.direct:
            self.pending[1].append(build)
            self.pending[2].append(original)
        self.rows += 1

    def _key(
        self, column: Int, probe: UInt32, build: UInt32
    ) raises -> Tuple[Bool, UInt64]:
        var row = Int(probe if column < self.split else build)
        ref source = self.columns[column]
        if row >= len(source):
            raise Error("Invalid Metal group partition ticket")
        comptime for d in range(2):
            comptime D = DType.int32 if d == 0 else DType.int64
            if source.dtype() == DataType.of(D):
                ref col = source._data[Column[Scalar[D]]]
                if col.is_constant():
                    if col.constant_valid():
                        return (
                            True,
                            bitcast[DType.uint64](Int64(col.constant_value())),
                        )
                elif col.is_valid(row):
                    return (True, bitcast[DType.uint64](Int64(col._get(row))))
                return (False, UInt64(0))
        raise Error("Unsupported Metal group partition key")

    def _split_bit(self, keys: List[Int]) raises -> Tuple[Int, UInt64]:
        # A capacity fault proves that two distinct keys exist. Use a
        # differing bit of the exact keys rather than a second hash. Zero
        # denotes the validity bit, which distinguishes null from zero.
        var initial = List[Tuple[Bool, UInt64]]()
        for base in range(0, self.rows, self.width):
            var a = self.page(0, base)
            var b = List[UInt32]() if self.direct else self.page(1, base)
            for i in range(len(a)):
                for k in range(len(keys)):
                    var value = self._key(
                        keys[k], a[i], UInt32(0) if self.direct else b[i]
                    )
                    if not base and not i:
                        initial.append(value)
                    elif value[0] != initial[k][0]:
                        return (keys[k], UInt64(0))
                    elif value[1] != initial[k][1]:
                        var bits = value[1] ^ initial[k][1]
                        return (keys[k], bits & (UInt64(0) - bits))
        raise Error("Cannot split a single Metal join group")

    def partition(
        mut self,
        keys: List[Int],
        fields: Int,
        budget: Int,
        mut stack: List[ArcPointer[Self]],
    ) raises -> Int:
        var column, mask = self._split_bit(keys)
        var children = List[ArcPointer[Self]]()
        for _ in range(2):
            children.append(
                ArcPointer(
                    Self(
                        self.columns,
                        self.split,
                        fields,
                        budget,
                        partitioned=True,
                        direct=self.direct,
                    )
                )
            )
        for base in range(0, self.rows, self.width):
            var a = self.page(0, base)
            var b = List[UInt32]() if self.direct else self.page(1, base)
            var original = List[UInt32]()
            if self.partitioned and not self.direct:
                original = self.page(2, base)
            for i in range(len(a)):
                var valid, value = self._key(
                    column, a[i], UInt32(0) if self.direct else b[i]
                )
                var which = Int(Bool(value & mask) if mask else valid)
                var pos = original[i] if original else UInt32(base + i)
                children[which][]._push(
                    a[i], UInt32(0) if self.direct else b[i], pos
                )
        if (
            not children[0][].rows
            or not children[1][].rows
            or children[0][].rows + children[1][].rows != self.rows
        ):
            raise Error("Incomplete Metal group partition")
        var written = children[0][].finish() + children[1][].finish()
        # Process the smaller child first. Each nested pair of open
        # siblings then has at most half its parent's number of rows.
        var small = Int(children[0][].rows > children[1][].rows)
        stack.append(children[1 - small].copy())
        stack.append(children[small].copy())
        self.files.clear()
        self.pending.clear()
        return written


comptime GroupPages = Optional[ArcPointer[GroupTickets]]
