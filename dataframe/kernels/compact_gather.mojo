"""Materialize selected rows using compact, prevalidated UInt32 indices."""
from dataframe.kernels.scalar_gather import gather_compact_scalars
from dataframe.parallel import Job, partitions, run_jobs, worker_count
from dataframe.series import Series
from dataframe.storage.column import Column, SCALAR_DTYPES


def _gather_chunked_scalars[
    D: DType
](source: Series, rows: Span[UInt32, _]) raises -> Series:
    ref chunks = source._chunked.value()[]
    var values = List[Scalar[D]](unsafe_uninit_length=len(rows))
    var bits = List[UInt8](length=(len(rows) + 7) // 8, fill=0)
    var saw_null = False
    var owner = 0
    var start = 0
    var end = chunks.ends[0]
    for i in range(len(rows)):
        var row = Int(rows[i])
        if row < start or row >= end:
            var lo = 0
            var hi = len(chunks.ends)
            while lo < hi:
                var mid = lo + (hi - lo) // 2
                if row < chunks.ends[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            owner = lo
            start = 0 if owner == 0 else chunks.ends[owner - 1]
            end = chunks.ends[owner]
        ref column = chunks.arrays[owner][Column[Scalar[D]]]
        var offset = row - start
        values[i] = column._get(offset)
        if column._valid(offset):
            bits[i >> 3] |= UInt8(1) << UInt8(i & 7)
        else:
            saw_null = True
    if not saw_null:
        bits = List[UInt8]()
    return Series._wrap(
        source.name(), Column[Scalar[D]](values=values^, bits=bits^)
    )


def _gather_block(
    source: Series, rows: Span[UInt32, _], base: Int = 0
) raises -> Series:
    if source.is_constant():
        return source._constant_resized(len(rows))
    comptime for D in SCALAR_DTYPES:
        if source._data.isa[Column[Scalar[D]]]():
            var result: Series
            if source.is_chunked():
                result = _gather_chunked_scalars[D](source, rows)
            else:
                result = Series._wrap(
                    source.name(),
                    gather_compact_scalars[D](
                        source._data[Column[Scalar[D]]], rows, base
                    ),
                )
            result._dtype = source._dtype
            result._field_metadata = source._field_metadata
            return result^
    # Variable-width and packed storage use the existing gather on bounded
    # ranges. Retaining the pieces avoids rechunking unselected source data.
    comptime tile_rows = 16384
    var pieces = List[Series]()
    for start in range(0, len(rows), tile_rows):
        var end = min(start + tile_rows, len(rows))
        var indices = List[Int](capacity=end - start)
        for i in range(start, end):
            indices.append(Int(rows[i]) - base)
        if source.is_chunked():
            pieces.append(source._take_from_chunks(indices))
        else:
            pieces.append(source.take(indices))
    return pieces[0].copy() if len(pieces) == 1 else Series._from_chunks(pieces)


struct _CompactGatherJob[origin: Origin[mut=False]](Job):
    var source: Series
    var rows: Span[UInt32, Self.origin]
    var ordered: Bool
    var result: Series

    def __init__(
        out self, source: Series, rows: Span[UInt32, Self.origin], ordered: Bool
    ):
        self.source = source.copy()
        self.rows = rows
        self.ordered = ordered
        self.result = source.copy()

    def run(mut self) raises:
        if not self.ordered or not self.source.is_chunked():
            self.result = _gather_block(self.source, self.rows)
            return
        var pieces = List[Series]()
        var offset = 0
        var first = 0
        for chunk in self.source.chunks():
            if first == len(self.rows):
                break
            var end = offset + len(chunk)
            var lo = first
            var hi = len(self.rows)
            while lo < hi:
                var middle = lo + (hi - lo) // 2
                if Int(self.rows[middle]) < end:
                    lo = middle + 1
                else:
                    hi = middle
            if lo > first:
                # Strictly increasing tickets covering a full chunk can
                # keep its existing payload owner.
                if lo - first == len(chunk):
                    pieces.append(chunk.copy())
                else:
                    pieces.append(
                        _gather_block(chunk, self.rows[first:lo], offset)
                    )
            first = lo
            offset = end
        self.result = Series._from_chunks(pieces)


def take_compact[
    origin: Origin[mut=False]
](
    columns: List[Series], rows: Span[UInt32, origin], ordered: Bool
) raises -> List[Series]:
    """Gather nonempty, bounds-checked tickets. Jobs borrow until all join."""
    var workers = worker_count(len(rows))
    var jobs = List[_CompactGatherJob[origin]]()
    var counts = List[Int](capacity=len(columns))
    for column in columns:
        # Keep each ordered physical chunk whole when possible.
        var parts = 1
        if not column.is_constant() and (
            not ordered or not column.is_chunked()
        ):
            parts = max(1, workers // max(1, len(columns)))
        var bounds = partitions(len(rows), parts, 8)
        for part in range(len(bounds) - 1):
            jobs.append(
                _CompactGatherJob[origin](
                    column, rows[bounds[part] : bounds[part + 1]], ordered
                )
            )
        counts.append(len(bounds) - 1)
    if workers > 1 and len(jobs) > 1:
        run_jobs(jobs)
    else:
        for i in range(len(jobs)):
            jobs[i].run()
    var output = List[Series](capacity=len(columns))
    var first = 0
    for count in counts:
        if count == 1:
            output.append(jobs[first].result.copy())
        else:
            var pieces = List[Series](capacity=count)
            for i in range(first, first + count):
                pieces.append(jobs[i].result.copy())
            output.append(Series._from_chunks(pieces))
        first += count
    return output^
