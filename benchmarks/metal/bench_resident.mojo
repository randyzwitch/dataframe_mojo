"""Serial, answer-checked resident queries. Run with DATAFRAME_THREADS=4."""
from std.time import perf_counter_ns
from std.math import sqrt
from std.sys import argv
from dataframe import Column, DataFrame, DataType, ListColumn, Series, col
from dataframe.expr import VECTOR_COSINE_SIMILARITY
from dataframe.kernels.list_vector import vector_fold
from dataframe.parallel import Job, configured_workers, run_jobs
from dataframe_metal.embeddings import ResidentEmbeddings
from dataframe_metal.resident import ResidentFrame

comptime K = 10


def _array(var values: List[Float32], width: Int) raises -> Series:
    var offsets = List[Int64]()
    for i in range(len(values) // width + 1):
        offsets.append(Int64(i * width))
    var column = ListColumn(offsets^, Series("f", Column[Float32](values^)))
    return Series("vectors", column^).cast(
        DataType.array(DataType.FLOAT32, width)
    )


@fieldwise_init
struct _Score(Job):
    var vectors: Series
    var query: Series
    var scores: List[Float32]
    var packed: Bool

    def run(mut self) raises:
        if self.packed:
            # A second CPU baseline reads the query once without broadcasting
            # a whole column. This loop assumes the fixture's dense layout.
            var lists = self.vectors.list_column()
            var x = lists.child().float32()
            var y = self.query.list_column().child().float32()
            var yy = Float32(0)
            for j in range(len(y)):
                yy += y._get(j) * y._get(j)
            for row in range(len(lists)):
                var base = lists._start(row)
                var dot = Float32(0)
                var xx = Float32(0)
                for j in range(len(y)):
                    var v = x._get(base + j)
                    dot += v * y._get(j)
                    xx += v * v
                self.scores.append(dot / sqrt(xx * yy))
            return
        var scores = vector_fold(
            self.vectors,
            self.query,
            VECTOR_COSINE_SIMILARITY,
            True,
            DataType.FLOAT32,
        )
        self.scores = scores.float32().to_list()


def _cpu(
    vectors: Series, query: List[Float32], packed: Bool = False
) raises -> Tuple[List[Int64], List[Float32]]:
    var tasks = List[_Score]()
    var workers = configured_workers()
    var one = _array(query.copy(), len(query))
    for i in range(workers):
        var start = len(vectors) * i // workers
        var end = len(vectors) * (i + 1) // workers
        tasks.append(
            _Score(
                vectors.slice(start, end - start),
                one.copy(),
                List[Float32](),
                packed,
            )
        )
    run_jobs(tasks)
    var ids = List[Int64](length=K, fill=-1)
    var best = List[Float32](length=K, fill=-2)
    var row = 0
    for j in range(len(tasks)):
        ref task = tasks[j]
        for score in task.scores:
            if score > best[K - 1]:
                var i = K - 1
                while i and score > best[i - 1]:
                    best[i] = best[i - 1]
                    ids[i] = ids[i - 1]
                    i -= 1
                best[i] = score
                ids[i] = Int64(row)
            row += 1
    return (ids^, best^)


def _search(rows: Int, width: Int, reps: Int) raises:
    var data = List[Float32](length=rows * width, fill=0)
    # Small integers keep dot products and squared norms exact.
    var state = UInt32(7)
    for i in range(len(data)):
        state = state * UInt32(1664525) + UInt32(1013904223)
        data[i] = Float32(Int(state >> 28) - 8)
    var vectors = _array(data^, width)
    var start = perf_counter_ns()
    var index = ResidentEmbeddings(vectors)
    var setup = perf_counter_ns() - start
    print("setup_ns", setup, "matrix_bytes", index.transfers()[0])
    var packed = List[Float32]()
    var expected = List[Int64]()
    for rep in range(reps + 1):
        var query = List[Float32]()
        for j in range(width):
            query.append(Float32((j * 31 + rep * 7) % 17 - 8))
        var cpu: Tuple[List[Int64], List[Float32]]
        var hits: DataFrame
        var cpu_ns: Int
        var gpu_ns: Int
        if rep % 2:
            start = perf_counter_ns()
            cpu = _cpu(vectors, query)
            cpu_ns = Int(perf_counter_ns() - start)
            start = perf_counter_ns()
            hits = index.search(query, K)
            gpu_ns = Int(perf_counter_ns() - start)
        else:
            start = perf_counter_ns()
            hits = index.search(query, K)
            gpu_ns = Int(perf_counter_ns() - start)
            start = perf_counter_ns()
            cpu = _cpu(vectors, query)
            cpu_ns = Int(perf_counter_ns() - start)
        start = perf_counter_ns()
        var dense = _cpu(vectors, query, True)
        var dense_ns = perf_counter_ns() - start
        if dense[0] != cpu[0]:
            raise Error("Packed CPU rows disagree with vector_fold")
        if hits.column("row").int64().to_list() != cpu[0]:
            raise Error("Resident search returned different rows")
        for i in range(K):
            if abs(hits.column("score").float32().value(i) - cpu[1][i]) > 1e-5:
                raise Error("Resident search returned different scores")
        print(
            "search",
            rep,
            "cpu_ns",
            cpu_ns,
            "metal_ns",
            gpu_ns,
            "dense_ns",
            dense_ns,
        )
        if rep:
            packed.extend(query^)
            expected.extend(cpu[0].copy())
    var before = index.transfers()
    start = perf_counter_ns()
    var batch = index.search(packed, K)
    var batch_ns = perf_counter_ns() - start
    if batch.column("row").int64().to_list() != expected:
        raise Error("Batched search returned different rows")
    var after = index.transfers()
    print(
        "batch_ns",
        batch_ns,
        "uploads",
        after[0] - before[0],
        "downloads",
        after[1] - before[1],
        "waits",
        after[3] - before[3],
    )


def _reductions(rows: Int, reps: Int) raises:
    var values = List[Int64](length=rows, fill=0)
    for i in range(rows):
        values[i] = Int64(i % 128)
    var f = DataFrame([Series("x", Column[Int64](values^))])
    var start = perf_counter_ns()
    var cached = ResidentFrame(f)
    print("snapshot_ns", perf_counter_ns() - start)
    for rep in range(reps + 1):
        var threshold = rep % 64
        var expression = col("x").sum()
        var predicate = col("x") >= threshold
        start = perf_counter_ns()
        var result = cached.select(expression, predicate=predicate.copy())
        var elapsed = perf_counter_ns() - start
        start = perf_counter_ns()
        var fresh = ResidentFrame(f)
        var reference = fresh.select(expression, predicate=predicate.copy())
        var fresh_ns = perf_counter_ns() - start
        var expected = Int64(
            rows // 128 * (127 + threshold) * (128 - threshold) // 2
        )
        if (
            not result.equals(reference)
            or result.column("x").int64().value(0) != expected
        ):
            raise Error("Filtered sum mismatch")
        print("sum", rep, "fresh_ns", fresh_ns, "resident_ns", elapsed)
    print("snapshot_transfers", cached.transfers())


def main() raises:
    var args = argv()
    var rows = Int(args[1]) if len(args) > 1 else 65536
    var width = Int(args[2]) if len(args) > 2 else 768
    var reps = Int(args[3]) if len(args) > 3 else 5
    if (
        rows < K
        or width < 16
        or width > 4096
        or reps < 1
        or rows > (Int(Int32.max) - 1) // width
    ):
        raise Error(
            "Expected at least 10 rows, width 16..4096 and positive repetitions"
        )
    print("rows", rows, "width", width, "workers", configured_workers())
    _search(rows, width, reps)
    _reductions(1048576, reps)
