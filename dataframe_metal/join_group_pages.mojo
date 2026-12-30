"""Replay bounded inner-join ticket pages for grouped reduction."""

from std.memory import ArcPointer
from dataframe import Column, Series
from .accelerator.faults import data_fault
from .ticket_file import TicketFile, TICKET_PAGE


struct GroupTickets(Movable):
    """Keep small selections in memory. Spill no payload or group state."""

    var columns: List[Series]
    var split: Int
    var width: Int
    var rows: Int
    var pending: List[List[UInt32]]
    var files: List[TicketFile]

    def __init__(
        out self, columns: List[Series], split: Int, fields: Int, budget: Int
    ):
        self.columns = columns.copy()
        self.split = split
        # Leave room for the hash table, both ticket arrays, and copies
        # of the widest native values plus validity on host and device.
        self.width = max(1, min(TICKET_PAGE, budget // (4 * (8 + 18 * fields))))
        self.rows = 0
        self.pending = List[List[UInt32]]()
        for _ in range(2):
            self.pending.append(List[UInt32](capacity=self.width))
        self.files = List[TicketFile]()

    def _flush(mut self) raises:
        if not self.files:
            self.files.append(TicketFile())
            self.files.append(TicketFile())
        for i in range(2):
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
        for i in range(2):
            self.files[i].finish()
            if self.files[i].length != self.rows:
                raise Error("Incomplete Metal grouped join tickets")
        return self.rows * 8

    def page(self, side: Int, first: Int) raises -> List[UInt32]:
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
                raise Error("Metal grouped join ticket outside source")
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
        # First appearances are in ascending join order. Read each needed
        # page at most once per grouping key, including after a table retry.
        var indices = List[Int](capacity=len(order))
        var page = List[UInt32]()
        var base = -1
        for slot in order:
            var row = Int(first[slot])
            if row >= self.rows or row < base:
                raise Error("Invalid Metal grouped join first position")
            if base < 0 or row >= base + len(page):
                base = (row // self.width) * self.width
                page = self.page(Int(column >= self.split), base)
            var ticket = Int(page[row - base])
            if ticket >= len(self.columns[column]):
                raise Error("Invalid Metal grouped join key ticket")
            indices.append(ticket)
        return self.columns[column].take(indices)


comptime GroupPages = Optional[ArcPointer[GroupTickets]]
