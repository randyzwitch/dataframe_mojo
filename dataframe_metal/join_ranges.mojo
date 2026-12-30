"""Spool exact match ranges, without expanding duplicate pairs on disk."""
from .ticket_file import TicketFile, TICKET_PAGE


def _put_offset(mut words: List[UInt32], value: Int):
    words.append(UInt32(value))
    words.append(UInt32(value >> 32))


def _offset(words: List[UInt32], at: Int) -> Int:
    return Int(words[at]) | (Int(words[at + 1]) << 32)


struct JoinRanges(Movable):
    """Each probe owns a linked list of matching spans in source order."""

    var file: TicketFile
    var heads: List[Int]
    var matches: Int

    def __init__(out self, rows: Int) raises:
        self.file = TicketFile()
        self.heads = List[Int](length=rows, fill=0)
        self.matches = 0

    def add(
        mut self,
        base: Int,
        mut order: List[UInt32],
        starts: List[UInt32],
        ends: List[UInt32],
        count: Int,
    ) raises:
        # Visit build slices backwards. Prepending each match then restores
        # the original build order, including ties across slice boundaries.
        if len(starts) != len(self.heads) or len(ends) != len(starts):
            raise Error("Invalid spilled Metal join range count")
        for i in range(len(order)):
            if Int(order[i]) >= len(order):
                raise Error("Invalid spilled Metal join order")
            order[i] += UInt32(base)
        var offset = self.file.length
        self.file.append(order)
        var records = List[UInt32]()
        var previous = 0
        for row in range(len(starts)):
            var start = Int(starts[row])
            var n = Int(ends[row]) - previous
            previous += n
            if not n and starts[row] == UInt32.max:
                continue
            if n <= 0 or start > len(order) - n:
                raise Error("Invalid spilled Metal join range")
            # Zero is the end marker. Every record follows a nonempty order.
            var link = self.file.length + len(records)
            _put_offset(records, self.heads[row])
            _put_offset(records, offset + start)
            records.append(UInt32(n))
            self.heads[row] = link
            if len(records) >= TICKET_PAGE:
                self.file.append(records)
                records.clear()
        if previous != count:
            raise Error("Incomplete spilled Metal join ranges")
        self.file.append(records)
        self.matches += previous

    def span_at(
        self, link: Int, mut record: List[UInt32]
    ) raises -> Tuple[Int, Int, Int]:
        self.file.read(link, record, 5)
        var following = _offset(record, 0)
        var start = _offset(record, 2)
        var count = Int(record[4])
        if (
            following < 0
            or following >= link
            or start < 0
            or not count
            or start > link - count
        ):
            raise Error("Invalid spilled Metal join link")
        return (following, start, count)
