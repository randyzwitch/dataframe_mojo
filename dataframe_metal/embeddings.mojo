"""Repeated exact scans of a dense Float32 embedding column on Metal."""

from std.math import isfinite
from std.memory import bitcast
from dataframe import (
    Column,
    DataFrame,
    DataType,
    FeatureMatrix,
    Series,
)
from .accelerator.gpu.embedding import COSINE, DISTANCE, DOT, score_rows
from .accelerator.gpu.query_scope import (
    Scope,
    ScopeMemory,
    checked_add,
    checked_mul,
)
from .accelerator.gpu.target import METAL_TARGET
from .accelerator.gpu.topk import NO_TICKET, TOPK_LANES
from .accelerator.gpu.typed_storage import (
    NativeColumn,
    _NativeReservation,
    upload_float32,
    wrap_native,
)
from .resident import _new_scope
from .resident_rank import RankBuffers


def _check_value(value: Float32) raises:
    # Up to 4096 terms keep both squared norms and their product normal.
    if (
        not isfinite(value)
        or abs(value) > 1e6
        or (value != 0 and abs(value) < 1e-6)
    ):
        raise Error(
            "Expected finite Float32 values, zero or magnitude in [1e-6, 1e6]"
        )


def _check_matrix(values: Column[Float32]) raises:
    # A positive range check also rejects NaNs. Do not round the last load
    # up into the next row of a slice or beyond the backing allocation.
    comptime W = 16
    var i = 0
    var data = values.unsafe_values()
    var low = SIMD[DType.float32, W](1e-6)
    var high = SIMD[DType.float32, W](1e6)
    var zeros = SIMD[DType.float32, W](0)
    while i + W <= len(values):
        var v = abs(data.unsafe_load[width=W](i))
        if not (v.eq(zeros) | (v.ge(low) & v.le(high))).reduce_and():
            raise Error(
                "Expected finite Float32 values, zero or magnitude in [1e-6, 1e6]"
            )
        i += W
    while i < len(values):
        _check_value(values._get(i))
        i += 1


def _score(key: UInt64, descending: Bool) -> Float32:
    # select_topk_runs sign-extends Int32, flips the UInt64 sign bit and
    # complements descending keys. Only the low 32 bits carry the score.
    var word = (~key if descending else key).cast[DType.uint32]()
    var bits = bitcast[DType.int32](word)
    return bitcast[DType.float32](bits ^ Int32.max if bits < 0 else bits)


struct ResidentEmbeddings(Movable):
    """Own one immutable device snapshot for independent or batched searches."""

    # The mapping is valid only while its host allocation is retained.
    var _source: Optional[Series]
    var _matrix: NativeColumn[DType.float32]
    var _width: Int

    def __init__(
        out self,
        vectors: Series,
        *,
        memory_limit_bytes: Int = -1,
        zero_copy: Bool = True,
    ) raises:
        var dtype = vectors.dtype()
        if not dtype.is_array() or dtype.inner() != DataType.FLOAT32:
            raise Error("Expected a fixed-width Float32 array column")
        var width = dtype.width()
        if (
            width < 1
            or width > 4096
            or checked_mul(len(vectors), width) >= Int(Int32.max)
        ):
            raise Error("Invalid embedding matrix dimensions")
        if vectors.null_count():
            raise Error("Null embedding rows are unsupported")
        var scope = _new_scope(memory_limit_bytes)
        _ = scope.check(len(vectors) * width * 4)
        var lists = vectors.rechunk().list_column()
        var child = lists.child().slice(lists._start(0), len(vectors) * width)
        self = Self(
            _child=child^,
            rows=len(vectors),
            width=width,
            scope=scope,
            zero_copy=zero_copy,
        )

    def __init__(
        out self,
        *,
        var _child: Series,
        rows: Int,
        width: Int,
        scope: Scope,
        zero_copy: Bool,
    ) raises:
        var child = _child^
        if len(child) != rows * width or child.null_count():
            raise Error("Expected dense non-null embedding elements")
        var values = child.float32()
        _check_matrix(values)
        var mapped = Optional[NativeColumn[DType.float32]]()
        # Foreign buffers may have writable aliases. Only map shared,
        # immutable dataframe storage and keep its owner through teardown.
        if zero_copy and len(values) and not values._data.is_borrowed():
            try:
                mapped = wrap_native[DType.float32](scope, child)
            except:
                # Whole Metal pages can exceed a tight budget even when
                # the logical matrix fits. The copy checks the same scope.
                mapped = None
        self._width = width
        if mapped:
            self._source = child^
            self._matrix = mapped.take()
        else:
            self._source = None
            self._matrix = upload_float32(scope, child)

    @staticmethod
    def from_matrix(
        matrix: FeatureMatrix[DType.float32],
        *,
        memory_limit_bytes: Int = -1,
        zero_copy: Bool = True,
    ) raises -> Self:
        """Build from a row-major Float32 FeatureMatrix.

        The matrix values stay shared when zero_copy is true and their storage
        permits mapping. Column-major matrices are rejected because embedding
        rows must be contiguous.
        """
        var shape = matrix.shape()
        var rows = shape[0]
        var width = shape[1]
        var strides = matrix.strides()
        if width < 1 or width > 4096 or rows * width >= Int(Int32.max):
            raise Error("Invalid embedding matrix dimensions")
        if width > 1 and rows > 1 and strides[1] != 1:
            raise Error("Expected row-major Float32 feature matrix")
        var scope = _new_scope(memory_limit_bytes)
        _ = scope.check(rows * width * 4)
        return Self(
            _child=Series("value", matrix.values()),
            rows=rows,
            width=width,
            scope=scope,
            zero_copy=zero_copy,
        )

    def __deinit__(deinit self):
        _ = self._matrix^
        _ = self._source^

    def is_zero_copy(self) -> Bool:
        """Whether Metal reads the validated child column in place."""
        return Bool(self._source)

    def memory_info(self) -> ScopeMemory:
        return self._matrix.scope().memory_info()

    def transfers(self) -> Tuple[Int, Int, Int, Int]:
        """Cumulative upload and download bytes, launches and waits."""
        return self._matrix.scope().transfers()

    def search(
        mut self,
        queries: List[Float32],
        k: Int,
        *,
        metric: String = "cosine",
        mask: Optional[List[UInt8]] = None,
    ) raises -> DataFrame:
        """Search packed queries. Return query, row and score in best-first order.

        A byte mask filters original rows for the entire batch. Cosine omits
        zero vectors. Equal scores keep source order. No query uploads the
        matrix again. Each call drains exactly once for nonempty work.
        """
        if k < 1 or k > TOPK_LANES:
            raise Error("Search k must be in [1, 128]")
        if len(queries) % self._width or len(queries) >= Int(Int32.max):
            raise Error("Expected complete query vectors")
        var mode = COSINE
        if metric == "distance":
            mode = DISTANCE
        elif metric == "inner_product":
            mode = DOT
        elif metric != "cosine":
            raise Error("Unknown embedding metric")
        var rows = self._matrix.length // self._width
        if mask and len(mask.value()) != rows:
            raise Error("Expected one mask byte per embedding")
        for value in queries:
            _check_value(value)
        var batch = len(queries) // self._width
        var limit = min(rows, k)
        var query_ids = List[Int64]()
        var row_ids = List[Int64]()
        var scores = List[Float32]()
        if rows and batch:
            var result = self._rank(queries, mask, batch, rows, limit, mode)
            for i in range(batch):
                for j in range(limit):
                    var at = i * limit + j
                    var row = result[0][at]
                    if row == NO_TICKET:
                        break
                    if Int(row) >= rows:
                        raise Error("Invalid embedding row from Metal")
                    query_ids.append(Int64(i))
                    row_ids.append(Int64(row))
                    scores.append(_score(result[1][at], mode != DISTANCE))
        return DataFrame(
            [
                Series("query", Column[Int64](query_ids^)),
                Series("row", Column[Int64](row_ids^)),
                Series("score", Column[Float32](scores^)),
            ]
        )

    def _rank(
        self,
        queries: List[Float32],
        mask: Optional[List[UInt8]],
        batch: Int,
        rows: Int,
        k: Int,
        mode: Int,
    ) raises -> Tuple[List[UInt32], List[UInt64]]:
        comptime if not METAL_TARGET:
            raise Error("Resident search requires Metal")
        else:
            var scope = self._matrix.scope()
            var count = checked_mul(batch, k)
            var staging = checked_mul(count, 12)
            var mask_bytes = rows if mask else 1
            var scratch = checked_add(8 * rows + mask_bytes, len(queries) * 4)
            var reservation = _NativeReservation(
                scope, checked_add(staging, scratch), staging=staging
            )
            var ctx = scope.context()
            var input = ctx.enqueue_create_buffer[DType.float32](len(queries))
            var allowed = ctx.enqueue_create_buffer[DType.uint8](mask_bytes)
            var encoded = ctx.enqueue_create_buffer[DType.int32](rows)
            var selected = ctx.enqueue_create_buffer[DType.uint32](rows)
            var rank = RankBuffers(scope, rows, k)
            var matrix = self._matrix.values().create_sub_buffer[DType.float32](
                self._matrix.value_offset, self._matrix.length
            )
            var tickets = List[UInt32](length=count, fill=NO_TICKET)
            var ranked = List[UInt64](length=count, fill=0)
            try:
                scope.enqueue_upload(ctx, input, queries.unsafe_ptr())
                if mask:
                    scope.enqueue_upload(
                        ctx, allowed, mask.value().unsafe_ptr()
                    )
                for q in range(batch):
                    ctx.enqueue_function[score_rows](
                        matrix,
                        input,
                        allowed,
                        encoded,
                        selected,
                        Int32(rows),
                        Int32(self._width),
                        Int32(q * self._width),
                        Int32(mode),
                        Int32(Bool(mask)),
                        grid_dim=(rows + TOPK_LANES - 1) // TOPK_LANES,
                        block_dim=TOPK_LANES,
                    )
                    scope.record_launches()
                    rank.enqueue[DType.int32](
                        encoded,
                        allowed,
                        mode != DISTANCE,
                        selected=selected.copy(),
                    )
                    scope.enqueue_download(
                        ctx,
                        rank.ids.create_sub_buffer[DType.uint32](0, k),
                        tickets.unsafe_ptr().unsafe_offset(q * k),
                    )
                    scope.enqueue_download(
                        ctx,
                        rank.keys.create_sub_buffer[DType.uint64](0, k),
                        ranked.unsafe_ptr().unsafe_offset(q * k),
                    )
                scope.synchronize()
            except error:
                scope.synchronize()
                _ = (
                    input^,
                    allowed^,
                    encoded^,
                    selected^,
                    rank^,
                    reservation^,
                    tickets^,
                    ranked^,
                )
                raise error^
            _ = (input^, allowed^, encoded^, selected^, rank^, reservation^)
            return (tickets^, ranked^)
