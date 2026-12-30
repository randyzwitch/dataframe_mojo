"""Anonymous, query-local storage for sorted UInt32 row positions."""
from std.ffi import external_call


comptime TICKET_PAGE = 4096


struct TicketFile(Movable):
    # Exclusive ownership keeps the stream open during the merge and closes
    # it on every exit path. tmpfile removes the file on close.
    var _stream: Int
    var length: Int

    def __init__(out self) raises:
        var stream = external_call["tmpfile", Int]()
        if not stream:
            raise Error("Cannot create temporary Metal ticket file")
        self._stream = stream
        self.length = 0

    def __deinit__(deinit self):
        _ = external_call["fclose", Int32](self._stream)

    def append(mut self, tickets: List[UInt32]) raises:
        if not tickets:
            return
        var written = external_call["fwrite", Int](
            tickets.unsafe_ptr(), Int(4), len(tickets), self._stream
        )
        if written != len(tickets):
            raise Error("Short write to temporary Metal ticket file")
        self.length += written

    def finish(self) raises:
        # A buffered write may report an I/O failure only at flush.
        if external_call["fflush", Int32](self._stream) != 0:
            raise Error("Cannot flush temporary Metal ticket file")

    def read(self, start: Int, mut output: List[UInt32], count: Int) raises:
        if (
            start < 0
            or count < 0
            or count > len(output)
            or start > self.length - count
        ):
            raise Error("Invalid temporary Metal ticket file range")
        if not count:
            return
        if (
            external_call["fseek", Int32](
                self._stream, Int64(start) * 4, Int32(0)
            )
            != 0
        ):
            raise Error("Cannot seek temporary Metal ticket file")
        var received = external_call["fread", Int](
            output.unsafe_ptr(), Int(4), count, self._stream
        )
        if received != count:
            raise Error("Short read from temporary Metal ticket file")


struct TicketReader(Movable):
    var page: List[UInt32]
    var cursor: Int
    var remaining: Int
    var index: Int
    var loaded: Bool

    def __init__(out self, start: Int, count: Int):
        self.page = List[UInt32](length=min(TICKET_PAGE, count), fill=0)
        self.cursor = start
        self.remaining = count
        self.index = 0
        self.loaded = False

    def front(mut self, source: TicketFile) raises -> UInt32:
        if not self.loaded:
            source.read(
                self.cursor, self.page, min(len(self.page), self.remaining)
            )
            self.loaded = True
        return self.page[self.index]

    def advance(mut self):
        self.remaining -= 1
        self.index += 1
        if self.index == len(self.page):
            self.cursor += self.index
            self.index = 0
            self.loaded = False
