"""The ordered dictionary and local-code translations of immutable chunks."""
from std.memory import ArcPointer
from dataframe.dtype import CategoricalDictionary, DataType
from .buffer import _Buffer


struct DictionaryCodeMap(Copyable, Movable):
    # Ends are exclusive logical row offsets. A descriptor stores the local
    # label count above a one-based lookup offset (zero means identity).
    var ends: List[Int]
    var descriptors: List[UInt64]
    var values: List[UInt32]

    def __init__(out self):
        self.ends = List[Int]()
        self.descriptors = List[UInt64]()
        self.values = List[UInt32]()

    def span(self, row: Int) -> Int:
        var lo = 0
        var hi = len(self.ends)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if self.ends[mid] <= row:
                lo = mid + 1
            else:
                hi = mid
        return lo


struct DictionarySnapshot(Copyable, Movable):
    # Holding the buffers makes supported writes detach even when the
    # dictionary itself is shared (as it is while a Parquet scan grows).
    var source: ArcPointer[CategoricalDictionary]
    var bytes: _Buffer[UInt8]
    var offsets: _Buffer[Int64]
    var scan: Optional[ArcPointer[Int]]
    var fixed: Bool

    def __init__(out self, source: ArcPointer[CategoricalDictionary]):
        self.source = source
        self.bytes = source[].bytes.copy()
        self.offsets = source[].offsets.copy()
        self.scan = source[].scan.copy()
        self.fixed = source[].fixed

    def current(self) -> Bool:
        ref source = self.source[]
        return (
            not source.grows
            and not source.canonical
            and source.fixed == self.fixed
            and source.bytes.ptr() == self.bytes.ptr()
            and source.offsets.ptr() == self.offsets.ptr()
            and Bool(source.scan) == Bool(self.scan)
            and (
                not self.scan
                or source.scan.value().ptr() == self.scan.value().ptr()
            )
        )


@fieldwise_init
struct ChunkDictionaryTranslation(Movable):
    var dtype: DataType
    var mapping: ArcPointer[DictionaryCodeMap]
    var sources: List[DictionarySnapshot]

    def current(self) -> Bool:
        for source in self.sources:
            if not source.current():
                return False
        return True
