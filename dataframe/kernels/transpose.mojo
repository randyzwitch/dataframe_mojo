"""Transposition: input row r becomes output column r, whose cell c is
input column c's cell r.

Every input column holds one type by the time it gets here. Output columns
are independent of one another, so they split into contiguous ranges, one
task each. A fixed-width type reads its cells straight from the input
buffers; any other type (strings, booleans, nested values) is first stacked
into one column, input column after input column, so that output column r
is the gather of rows r, r + height, r + 2 * height, and so on.
"""
from std.memory import Pointer

from dataframe.parallel import Job, partitions, run_jobs, worker_count
from dataframe.series import Series
from dataframe.storage.column import Column, SCALAR_DTYPES


struct _FixedTransposeJob[D: DType](Job):
    """Output columns [first, last) from fixed-width inputs."""

    var inputs: Int
    var names: Int
    var output: List[Series]
    var first: Int
    var last: Int

    def __init__(out self, inputs: Int, names: Int, first: Int, last: Int):
        self.inputs = inputs
        self.names = names
        self.output = List[Series](capacity=last - first)
        self.first = first
        self.last = last

    def run(mut self) raises:
        ref inputs = Pointer[List[Series], MutAnyOrigin](
            unsafe_from_address=self.inputs
        )[]
        ref names = Pointer[List[String], MutAnyOrigin](
            unsafe_from_address=self.names
        )[]
        var width = len(inputs)
        var dtype = inputs[0].dtype()
        var nulls = False
        for column in inputs:
            if column._data[Column[Scalar[Self.D]]].null_count() > 0:
                nulls = True
        for r in range(self.first, self.last):
            var values = List[Scalar[Self.D]](unsafe_uninit_length=width)
            for c in range(width):
                values[c] = inputs[c]._data[Column[Scalar[Self.D]]]._get(r)
            if nulls:
                var valid = List[Bool](unsafe_uninit_length=width)
                for c in range(width):
                    valid[c] = inputs[c]._data[Column[Scalar[Self.D]]]._valid(r)
                var column = Series(
                    names[r], Column[Scalar[Self.D]](values^, valid)
                )
                if column.dtype() != dtype:
                    column = column.with_dtype(dtype)
                self.output.append(column^)
            else:
                var column = Series(names[r], Column[Scalar[Self.D]](values^))
                if column.dtype() != dtype:
                    column = column.with_dtype(dtype)
                self.output.append(column^)


struct _GatherTransposeJob(Job):
    """Output columns [first, last) gathered from the stacked inputs."""

    var stacked: Int
    var names: Int
    var output: List[Series]
    var width: Int
    var height: Int
    var first: Int
    var last: Int

    def __init__(
        out self,
        stacked: Int,
        names: Int,
        width: Int,
        height: Int,
        first: Int,
        last: Int,
    ):
        self.stacked = stacked
        self.names = names
        self.output = List[Series](capacity=last - first)
        self.width = width
        self.height = height
        self.first = first
        self.last = last

    def run(mut self) raises:
        ref stacked = Pointer[Series, MutAnyOrigin](
            unsafe_from_address=self.stacked
        )[]
        ref names = Pointer[List[String], MutAnyOrigin](
            unsafe_from_address=self.names
        )[]
        var rows = List[Int](length=self.width, fill=0)
        for r in range(self.first, self.last):
            for c in range(self.width):
                rows[c] = c * self.height + r
            self.output.append(stacked.take(rows).renamed(names[r]))


def fixed_width(column: Series) -> Bool:
    """Whether `column` keeps its cells in one fixed-width buffer, which
    the transposition reads directly."""
    comptime for D in SCALAR_DTYPES:
        if column._data.isa[Column[Scalar[D]]]():
            return True
    return False


def transpose_columns(
    inputs: List[Series], stacked: Series, names: List[String]
) raises -> List[Series]:
    """Output column r, named `names[r]`, from cell r of every input, all
    of one type and contiguous. `stacked` is the inputs one after another,
    which the types without a fixed-width layout gather from."""
    var height = len(names)
    var output = List[Series](capacity=height)
    if height == 0:
        return output^
    var workers = min(worker_count(height * len(inputs)), height)
    var bounds = partitions(height, workers, 1)
    comptime for D in SCALAR_DTYPES:
        if inputs[0]._data.isa[Column[Scalar[D]]]():
            var jobs = List[_FixedTransposeJob[D]](capacity=workers)
            for w in range(workers):
                if bounds[w + 1] > bounds[w]:
                    jobs.append(
                        _FixedTransposeJob[D](
                            Int(Pointer(to=inputs)),
                            Int(Pointer(to=names)),
                            bounds[w],
                            bounds[w + 1],
                        )
                    )
            run_jobs(jobs)
            for w in range(len(jobs)):
                var part = List[Series]()
                swap(part, jobs[w].output)
                output.extend(part^)
            return output^
    var jobs = List[_GatherTransposeJob](capacity=workers)
    for w in range(workers):
        if bounds[w + 1] > bounds[w]:
            jobs.append(
                _GatherTransposeJob(
                    Int(Pointer(to=stacked)),
                    Int(Pointer(to=names)),
                    len(inputs),
                    height,
                    bounds[w],
                    bounds[w + 1],
                )
            )
    run_jobs(jobs)
    for w in range(len(jobs)):
        var part = List[Series]()
        swap(part, jobs[w].output)
        output.extend(part^)
    return output^
