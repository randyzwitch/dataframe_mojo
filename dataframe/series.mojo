"""Runtime-tagged, named columns without per-element type erasure."""
from dataframe.storage.address import optional_pointer
from dataframe.kernels.scalar_gather import gather_scalars
from dataframe.storage.allocation import check_memory
from dataframe.storage.buffer import _Buffer
from dataframe.storage.dictionary_domain import ChunkDictionaryTranslation
from std.sys import size_of
from dataframe.storage.retained import RetainedBuffers
from dataframe.storage.field_metadata import (
    _equal_metadata,
    _without_extensions,
)
from dataframe.geo.wkb import GeometryBounds
from dataframe.geo.geometry import (
    geometry_type,
    crs,
    bounding_box,
    total_bounds,
)
from .dtype import CODE_DTYPES, CategoricalDictionary, DataType, NUMERIC_DTYPES
from std.utils import Variant
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column, SCALAR_DTYPES, _copy_validity
from dataframe.storage.nested import ListColumn, StructColumn, _fields_at
from dataframe.storage.string import StringCodes, StringColumn
from dataframe.storage.string_view import StringViewStorage
from .value import AnyValue
from .udf import RollingFunction
from .io.arrow import ArrowArray, ArrowSchema
from .display import render_series
from .parallel import (
    Job,
    Pool,
    configured_workers,
    in_shared_task,
    partitions,
    round_width,
    run_jobs,
    schedule_running,
    set_shared_task,
    worker_count,
)
from std.atomic import Atomic
from std.memory import ArcPointer, Pointer, unsafe_memcpy
from dataframe.kernels.cast import cast_series
from .expr import Expr, _no_default, col, lit, when
from .series_namespaces import (
    SeriesArr,
    SeriesBin,
    SeriesCat,
    SeriesStruct,
    SeriesDt,
    SeriesList,
    SeriesStr,
)
from .frame import DataFrame
from .trace import trace_path
from dataframe.kernels.comparison_sort import KeyOrder, comparison_arg_sort
from dataframe.kernels.search_sorted import (
    SIDE_ANY,
    SIDE_LEFT,
    SIDE_RIGHT,
    search_sorted as search_sorted_values,
)

# Storage holds Column[Scalar[D]] for each D in NUMERIC_DTYPES, BoolColumn
# (bit-packed values),
# and StringColumn (Arrow large_utf8). Type-agnostic methods (length, take,
# slice, append) loop over FixedElements; numeric kernels loop over
# NUMERIC_DTYPES so each iteration sees a concrete Scalar[D]. Adding a
# numeric type means extending NUMERIC_DTYPES and both lists below.
comptime FixedElements = Variant[
    Int64,
    Float64,
    Int8,
    Int16,
    Int32,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float32,
    Int128,
    Float16,
    UInt128,
]
comptime Storage = Variant[
    Column[Int64],
    Column[Float64],
    BoolColumn,
    StringColumn,
    Column[Int8],
    Column[Int16],
    Column[Int32],
    Column[UInt8],
    Column[UInt16],
    Column[UInt32],
    Column[UInt64],
    Column[Float32],
    Column[Int128],
    Column[Float16],
    Column[UInt128],
    ListColumn,
    StructColumn,
]


@fieldwise_init
struct _MergedCache(Movable):
    """The contiguous array a chunked series rechunks into, made once.

    Parquet tables arrive in row-group chunks, and joins, kernels and gathers
    each rechunk the same key or value column, each a full copy. The chunks
    never change, so the first merge is kept and reused. `state` is 0 (empty), 1
    (one caller is filling it) or 2 (ready); a caller that loses the race to
    fill it merges its own copy without storing it."""

    var state: Atomic[Int64]
    var merged: Optional[Storage]
    var translation_state: Atomic[Int64]
    var saved_translation: Optional[ArcPointer[ChunkDictionaryTranslation]]

    def __init__(out self):
        self.state = Atomic[Int64](0)
        self.merged = None
        self.translation_state = Atomic[Int64](0)
        self.saved_translation = None

    def translation(
        mut self,
    ) -> Optional[ArcPointer[ChunkDictionaryTranslation]]:
        # Readers take an owned snapshot and inspect the immutable mappings
        # outside the lock. A concurrent caller can always build its own.
        var ready = Int64(2)
        if self.translation_state.load() == 0:
            return None
        while not self.translation_state.compare_exchange(ready, 1):
            ready = 2
        var saved = self.saved_translation.copy()
        self.translation_state.store(2)
        return saved^

    def publish_translation(
        mut self, translation: ArcPointer[ChunkDictionaryTranslation]
    ):
        var state = self.translation_state.load()
        if state != 1 and self.translation_state.compare_exchange(state, 1):
            self.saved_translation = translation
            self.translation_state.store(2)


struct _SeriesChunks(Copyable, Deinitable, Movable):
    var arrays: List[Storage]
    var ends: List[Int]
    var cache: ArcPointer[_MergedCache]

    def __init__(out self, var arrays: List[Storage], var ends: List[Int]):
        self.arrays = arrays^
        self.ends = ends^
        self.cache = ArcPointer(_MergedCache())


def _int_literals(values: List[Int]) -> List[Expr]:
    var literals = List[Expr](capacity=len(values))
    for value in values:
        literals.append(lit(value))
    return literals^


def _storage_shares_buffers(a: Storage, b: Storage) -> Bool:
    """Whether two arrays read the same Arrow buffers; list and struct
    arrays never report sharing."""
    comptime for i in range(len(FixedElements.Ts)):
        comptime E: Copyable & Deinitable = FixedElements.Ts[i]
        if a.isa[Column[E]]():
            return b.isa[Column[E]]() and a[Column[E]]._shares_buffers_with(
                b[Column[E]]
            )
    if a.isa[BoolColumn]():
        return b.isa[BoolColumn]() and a[BoolColumn]._shares_buffers_with(
            b[BoolColumn]
        )
    if a.isa[StringColumn]():
        return b.isa[StringColumn]() and a[StringColumn]._shares_buffers_with(
            b[StringColumn]
        )
    return False


def _storage_joined(a: Storage, b: Storage) -> Optional[Storage]:
    """`b` appended to `a` as one array, when `b` is the window of the same
    value and validity buffers that starts where `a` ends (two windows of
    one column, adjacent): a wider window over those buffers, nothing
    copied. None otherwise."""
    comptime for i in range(len(FixedElements.Ts)):
        comptime E: Copyable & Deinitable = FixedElements.Ts[i]
        if a.isa[Column[E]]():
            if not b.isa[Column[E]]():
                return None
            ref x = a[Column[E]]
            ref y = b[Column[E]]
            if not x._shares_buffers_with(y) or x._offset + x._length != (
                y._offset
            ):
                return None
            var joined = x.copy()
            joined._length += y._length
            return Storage(joined^)
    if a.isa[BoolColumn]() and b.isa[BoolColumn]():
        ref x = a[BoolColumn]
        ref y = b[BoolColumn]
        if not x._shares_buffers_with(y) or x._offset + x._length != y._offset:
            return None
        var joined = x.copy()
        joined._length += y._length
        return Storage(joined^)
    if a.isa[StringColumn]() and b.isa[StringColumn]():
        ref x = a[StringColumn]
        ref y = b[StringColumn]
        # A repeated value is not a window of its buffers' rows, and codes
        # carried from different sources number different dictionaries.
        if (
            x.is_constant()
            or y.is_constant()
            or not x._shares_buffers_with(y)
            or x._offset + x._length != y._offset
            or Bool(x._codes) != Bool(y._codes)
        ):
            return None
        if x._codes and x._codes.value().ptr() != y._codes.value().ptr():
            return None
        var joined = x.copy()
        joined._length += y._length
        return Storage(joined^)
    return None


def _same_saved_codes(a: Storage, b: Storage) -> Bool:
    if not a.isa[StringColumn]() or not b.isa[StringColumn]():
        return False
    ref x = a[StringColumn]._codes
    ref y = b[StringColumn]._codes
    return Bool(x) == Bool(y) and (not x or x.value().ptr() == y.value().ptr())


def _storage_same_view(a: Storage, b: Storage) -> Bool:
    """The same visible rows, not merely the same backing allocations."""
    if not _storage_shares_buffers(a, b):
        return False
    comptime for i in range(len(FixedElements.Ts)):
        comptime E: Copyable & Deinitable = FixedElements.Ts[i]
        if a.isa[Column[E]]():
            ref x = a[Column[E]]
            ref y = b[Column[E]]
            return x._offset == y._offset and x._length == y._length
    if a.isa[BoolColumn]():
        ref x = a[BoolColumn]
        ref y = b[BoolColumn]
        return x._offset == y._offset and x._length == y._length
    if a.isa[StringColumn]():
        ref x = a[StringColumn]
        ref y = b[StringColumn]
        return (
            x._offset == y._offset
            and x._length == y._length
            and x._bits.ptr() == y._bits.ptr()
        )
    return False


struct _ChunkCodesJob(Job):
    """One string chunk's dictionary codes as a categorical chunk; a
    gathered chunk gathers its codes here. The caller has checked that the
    chunk carries codes."""

    var chunk: Series
    var result: Series

    def __init__(out self, chunk: Series):
        self.chunk = chunk.copy()
        self.result = chunk.copy()

    def run(mut self) raises:
        var coded = self.chunk._dictionary_codes()
        self.result = coded.take()


def _storage_dtype_of(storage: Storage) -> DataType:
    """The physical DataType of a stored column."""
    comptime for i in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[i]
        if storage.isa[Column[Scalar[D]]]():
            return DataType.of(D)
    if storage.isa[Column[Int128]]():
        return DataType.of(DType.int128)
    if storage.isa[BoolColumn]():
        return DataType.BOOL
    if storage.isa[ListColumn]():
        return storage[ListColumn].dtype()
    if storage.isa[StructColumn]():
        return storage[StructColumn].dtype()
    return DataType.STRING


struct Series(Copyable, Deinitable, Movable, Sized, Writable):
    """A named column of one supported dtype, plus expression-backed methods."""

    var _name: String
    # Owned packed Arrow field metadata, shared by column views.
    var _field_metadata: Optional[ArcPointer[List[UInt8]]]
    var _data: Storage
    # The logical type. Temporal types are stored in Column[Int64].
    var _dtype: DataType
    # Immutable array metadata is shared too: cloning a chunked Series is O(1).
    var _chunked: Optional[ArcPointer[_SeriesChunks]]

    def __init__[
        D: DType
    ](out self, var name: String, var column: Column[Scalar[D]]):
        self._name = name^
        self._data = Storage(column^)
        self._dtype = DataType.of(D)
        self._chunked = None
        self._field_metadata = None

    def __init__(out self, var name: String, var column: BoolColumn):
        self._name = name^
        self._data = Storage(column^)
        self._dtype = DataType.BOOL
        self._chunked = None
        self._field_metadata = None

    def __init__(out self, var name: String, column: Column[Bool]) raises:
        """Pack a byte-per-value Boolean column into bits."""
        self = Self(name^, BoolColumn(column))

    def __init__(out self, var name: String, var column: StringColumn):
        self._name = name^
        self._data = Storage(column^)
        self._dtype = DataType.STRING
        self._chunked = None
        self._field_metadata = None

    def __init__(out self, var name: String, column: Column[String]):
        """Convert list-backed strings to the contiguous UTF-8 layout."""
        self = Self(name^, StringColumn(column))

    def __init__(out self, var name: String, var column: ListColumn):
        self._name = name^
        self._dtype = column.dtype()
        self._data = Storage(column^)
        self._chunked = None
        self._field_metadata = None

    def __init__(out self, var name: String, var column: StructColumn):
        self._name = name^
        self._dtype = column.dtype()
        self._data = Storage(column^)
        self._chunked = None
        self._field_metadata = None

    @staticmethod
    def _wrap[
        E: Copyable & Deinitable
    ](var name: String, var column: Column[E]) -> Self:
        """Build a series from any storable column type: straight from its
        storage, with no placeholder column made and dropped first."""
        var storage = Storage(column^)
        var dtype = _storage_dtype_of(storage)
        return Self(name^, storage^, dtype)

    def __init__(
        out self,
        var name: String,
        var storage: Storage,
        dtype: DataType,
        metadata: Optional[ArcPointer[List[UInt8]]] = None,
    ):
        self._name = name^
        self._data = storage^
        self._dtype = dtype
        self._chunked = None
        self._field_metadata = metadata

    def _direct_dictionary(self) -> Optional[DataType]:
        """The shared dictionary when all string chunks already own codes."""
        if self.dtype() != DataType.STRING:
            return None
        var dictionary = Optional[DataType]()
        for chunk in self.chunks():
            if not chunk._data.isa[StringColumn]():
                return None
            ref strings = chunk._data[StringColumn]
            if not strings._codes:
                return None
            ref held = strings._codes.value()[]
            if (
                held.rows
                or not held.dtype.has_dictionary()
                or (dictionary and dictionary.value() != held.dtype)
            ):
                return None
            dictionary = held.dtype
        return dictionary^

    def _dictionary_codes(self) raises -> Optional[Series]:
        """This String column as a categorical over the dictionary its
        source stored (`StringCodes`), sharing the codes; None unless every
        chunk carries codes into one dictionary."""
        if self.dtype() != DataType.STRING:
            return None
        if self.is_chunked():
            # Every chunk must carry codes into one dictionary. Checked
            # before any chunk's codes are gathered.
            var jobs = List[_ChunkCodesJob]()
            var dtype = Optional[DataType]()
            for chunk in self.chunks():
                if not chunk._data.isa[StringColumn]():
                    return None
                ref strings = chunk._data[StringColumn]
                if not strings._codes:
                    return None
                ref held = strings._codes.value()[]
                if dtype and not (held.dtype == dtype.value()):
                    return None
                dtype = held.dtype
                jobs.append(_ChunkCodesJob(chunk))
            if len(jobs) > 1 and worker_count(len(self)) > 1:
                run_jobs(jobs)
            else:
                for j in range(len(jobs)):
                    jobs[j].run()
            var parts = List[Series](capacity=len(jobs))
            for j in range(len(jobs)):
                parts.append(jobs[j].result.copy())
            return Series._from_chunks(parts)
        if not self._data.isa[StringColumn]():
            return None
        ref strings = self._data[StringColumn]
        if not strings._codes:
            return None
        ref codes = strings._codes.value()[]
        if codes.rows:
            # A gathered column gathers its codes here, on first use.
            var own = List[UInt32](unsafe_uninit_length=len(strings))
            strings._write_codes(Int(own.unsafe_ptr()))
            var bits = _copy_validity(
                strings._bits[], strings._offset, len(strings)
            )
            return Series(
                self.name(), Column[UInt32](values=own^, bits=bits^)
            ).with_dtype(codes.dtype)
        var column = Column[UInt32]._from_buffers(
            codes.codes, strings._bits, strings._offset, strings._length
        )
        return Series(self.name(), column^).with_dtype(codes.dtype)

    def is_chunked(self) -> Bool:
        return True if self._chunked else False

    def is_constant(self) -> Bool:
        """Whether every row holds one value, or every row is null, kept as
        that one value rather than written to every row (a scalar spread
        over a frame's rows). Its values are written out the first time a
        reader needs them in memory, once; operations that only need the
        value (slices, gathers, filters, arithmetic with it, concatenation
        with the same value) keep it a constant."""
        if self.is_chunked():
            return False
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                return self._data[Column[E]].is_constant()
        if self._data.isa[BoolColumn]():
            return self._data[BoolColumn].is_constant()
        if self._data.isa[StringColumn]():
            return self._data[StringColumn].is_constant()
        return False

    def _constant_resized(self, length: Int) -> Self:
        """This constant series' value over `length` rows, still a constant
        (only when `is_constant()`)."""
        var storage: Storage
        if self._data.isa[BoolColumn]():
            storage = Storage(self._data[BoolColumn]._resized(length))
        elif self._data.isa[StringColumn]():
            storage = Storage(self._data[StringColumn]._resized(length))
        else:
            storage = self._data.copy()
            comptime for i in range(len(FixedElements.Ts)):
                comptime E: Copyable & Deinitable = FixedElements.Ts[i]
                if self._data.isa[Column[E]]():
                    storage = Storage(self._data[Column[E]]._resized(length))
        return Self(self._name, storage^, self._dtype, self._field_metadata)

    def _same_constant(self, other: Self) -> Bool:
        """Whether two constant series of one dtype hold the same value."""
        if self._dtype != other._dtype:
            return False
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                return other._data.isa[Column[E]]() and self._data[
                    Column[E]
                ]._same_constant(other._data[Column[E]])
        if self._data.isa[BoolColumn]():
            return other._data.isa[BoolColumn]() and self._data[
                BoolColumn
            ]._same_constant(other._data[BoolColumn])
        if self._data.isa[StringColumn]():
            return other._data.isa[StringColumn]() and self._data[
                StringColumn
            ]._same_constant(other._data[StringColumn])
        return False

    def n_chunks(self) -> Int:
        """Number of physical Arrow arrays backing this series."""
        return len(self._chunked.value()[].arrays) if self.is_chunked() else 1

    def _joined_windows(self) -> Self:
        """The same rows with each run of adjacent windows of one column's
        buffers (as consecutive pieces of a column cut into morsels are)
        made one array: fewer chunks, nothing copied."""
        if not self.is_chunked():
            return self.copy()
        ref chunked = self._chunked.value()[]
        var arrays = List[Storage](capacity=len(chunked.arrays))
        var ends = List[Int](capacity=len(chunked.ends))
        for i in range(len(chunked.arrays)):
            if len(arrays) > 0:
                var joined = _storage_joined(
                    arrays[len(arrays) - 1], chunked.arrays[i]
                )
                if joined:
                    arrays[len(arrays) - 1] = joined.take()
                    ends[len(ends) - 1] = chunked.ends[i]
                    continue
            arrays.append(chunked.arrays[i].copy())
            ends.append(chunked.ends[i])
        if len(arrays) == len(chunked.arrays):
            return self.copy()
        var result = self.copy()
        result._data = arrays[0].copy()
        if len(arrays) == 1:
            result._chunked = None
        else:
            result._chunked = ArcPointer(_SeriesChunks(arrays^, ends^))
        return result^

    def chunks(self) -> List[Self]:
        """Owned column views sharing the immutable buffers of each array."""
        if not self.is_chunked():
            return [self.copy()]
        var result = List[Self](capacity=len(self._chunked.value()[].arrays))
        for storage in self._chunked.value()[].arrays:
            var part = Self(
                self._name, storage.copy(), self._dtype, self._field_metadata
            )
            result.append(part^)
        return result^

    @staticmethod
    def _from_chunks(parts: List[Self]) raises -> Self:
        """Append array references without copying values or validity bits."""
        if len(parts) == 0:
            raise Error("Chunked series requires at least one array")
        # Pieces that are all one constant (a scalar's rows, collected a
        # morsel at a time) are that constant over all their rows.
        var first = -1
        var total = 0
        for k in range(len(parts)):
            if len(parts[k]) == 0:
                continue
            if not parts[k].is_constant() or (
                first >= 0 and not parts[first]._same_constant(parts[k])
            ):
                first = -2
                break
            if first < 0:
                first = k
            total += len(parts[k])
        if first >= 0:
            for part in parts:
                parts[first]._check_metadata(part)
                if part.dtype() != parts[first].dtype():
                    raise Error(
                        "Chunked series arrays must have the same dtype"
                    )
            return parts[0]._constant_like(parts[first], total)
        var result = parts[0].copy()
        result._chunked = None
        var arrays = List[Storage]()
        var ends = List[Int]()
        var height = 0
        for part in parts:
            result._check_metadata(part)
            if part.dtype() != result.dtype():
                raise Error("Chunked series arrays must have the same dtype")
            # CSV decode jobs produce one array each. Append that array
            # directly, without allocating a
            # temporary one-element chunk list for every input part.
            if not part.is_chunked():
                if len(part) == 0:
                    continue
                if len(part) > Int.max - height:
                    raise Error("Chunked series length overflows")
                height += len(part)
                arrays.append(part._data.copy())
                ends.append(height)
                continue
            for chunk in part.chunks():
                if len(chunk) == 0:
                    continue
                if len(chunk) > Int.max - height:
                    raise Error("Chunked series length overflows")
                height += len(chunk)
                arrays.append(chunk._data.copy())
                ends.append(height)
        if len(arrays) > 0:
            result._data = arrays[0].copy()
        if len(arrays) > 1:
            result._chunked = ArcPointer(_SeriesChunks(arrays^, ends^))
        return result^

    @staticmethod
    def binary(
        var name: String, values: List[List[UInt8]], valid: List[Bool]
    ) raises -> Self:
        """A binary column: arbitrary bytes per row, never read as text."""
        var result = Self(name^, StringColumn.from_bytes(values, valid))
        result._dtype = DataType.BINARY
        return result^

    @staticmethod
    def binary(var name: String, values: List[List[UInt8]]) raises -> Self:
        return Self.binary(
            name^, values, List[Bool](length=len(values), fill=True)
        )

    def rechunk(self) raises -> Self:
        """Materialize one contiguous Arrow array, preserving name and dtype.

        The first rechunk of a chunked series is kept and shared by every
        copy of it (`_MergedCache`)."""
        if not self.is_chunked():
            return self.copy()
        ref cache = self._chunked.value()[].cache[]
        if cache.state.load() == 2:
            return Self(
                self._name,
                cache.merged.value().copy(),
                self._dtype,
                self._field_metadata,
            )
        var merged = self._merge_chunks()
        var empty = Int64(0)
        if cache.state.compare_exchange(empty, 1):
            cache.merged = merged._data.copy()
            cache.state.store(2)
        return merged^

    def _merge_chunks(self) raises -> Self:
        var parts = self.chunks()
        var merged = self._merge_storage(parts)
        # String chunks that all carry codes into one dictionary (a Parquet
        # scan, or gathers of one) merge their codes too, so the contiguous
        # column still groups by them.
        if not merged._data.isa[StringColumn]():
            return merged^
        var total = 0
        for part in parts:
            ref column = part._data[StringColumn]
            if not column._codes:
                return merged^
            if not (
                column._codes.value()[].dtype
                == parts[0]._data[StringColumn]._codes.value()[].dtype
            ):
                return merged^
            total += len(column)
        var codes = List[UInt32](unsafe_uninit_length=total)
        var at = 0
        for part in parts:
            ref column = part._data[StringColumn]
            column._write_codes(Int(codes.unsafe_ptr().unsafe_offset(at)))
            at += len(column)
        merged._data[StringColumn]._codes = ArcPointer(
            StringCodes(
                _Buffer(codes^),
                parts[0]._data[StringColumn]._codes.value()[].dtype,
            )
        )
        return merged^

    def _merge_storage(self, parts: List[Self]) raises -> Self:
        from dataframe.storage.nested_merge import concatenate_nested

        var result = parts[0].copy()
        if result.is_constant():
            # Pieces that are all one constant join as that constant.
            var same = True
            for i in range(1, len(parts)):
                same = same and (
                    parts[i].is_constant() and result._same_constant(parts[i])
                )
            if same:
                return self._constant_like(result, len(self))
        if self.dtype().is_nested():
            var merged = concatenate_nested(parts)
            merged._field_metadata = self._field_metadata
            return merged^
        # Fixed-width numbers merge on every worker (outside a running
        # schedule, `_merge_scalars`): each copies the rows of its share of
        # the output, values and validity bits. Every
        # route below makes a whole new copy of the column, of a size known
        # here, so it is checked against the memory limit first.
        if worker_count(len(self)) > 1:
            comptime for d in range(len(NUMERIC_DTYPES)):
                comptime D = NUMERIC_DTYPES[d]
                if result._data.isa[Column[Scalar[D]]]():
                    check_memory(len(self) * size_of[Scalar[D]]())
                    var merged = Self(self._name, _merge_scalars[D](parts))
                    merged._dtype = self._dtype
                    merged._field_metadata = self._field_metadata
                    return merged^
            # decimal128 storage, 16 bytes a row.
            if result._data.isa[Column[Int128]]():
                check_memory(16 * len(self))
                var merged = Self(
                    self._name, _merge_scalars[DType.int128](parts)
                )
                merged._dtype = self._dtype
                merged._field_metadata = self._field_metadata
                return merged^
        # Utf8View chunks concatenate descriptors and Arc byte blocks; any
        # view chunk makes the whole column views (an offsets chunk becomes
        # descriptors over its own bytes), the canonical layout.
        var any_views = False
        if result._data.isa[StringColumn]():
            for part in parts:
                any_views = (
                    any_views or part._data[StringColumn]._is_view_storage()
                )
        if any_views:
            check_memory(16 * len(self))
            var storages = List[StringViewStorage](capacity=len(parts))
            var offsets = List[Int](capacity=len(parts))
            var lengths = List[Int](capacity=len(parts))
            for part in parts:
                var column = part._data[StringColumn]._as_views()
                if not column._is_view_storage():
                    # Bytes past a view's offsets: the offsets route.
                    result._reserve_rows(len(self), self._text_bytes())
                    for i in range(1, len(parts)):
                        result._append_series(parts[i])
                    return result^
                storages.append(column._view_storage_unchecked())
                offsets.append(column._offset)
                lengths.append(len(column))
            var merged = StringViewStorage._concat_many(
                storages, offsets, lengths
            )
            var merged_series = Self(self._name, StringColumn(merged^))
            merged_series._dtype = self._dtype
            merged_series._field_metadata = self._field_metadata
            return merged_series^
        result._reserve_rows(len(self), self._text_bytes())
        for i in range(1, len(parts)):
            result._append_series(parts[i])
        return result^

    def _constant_like(self, part: Self, length: Int) -> Self:
        """`part`'s constant over `length` rows, under this series' name,
        dtype and metadata."""
        var result = part._constant_resized(length)
        result._name = self._name
        result._dtype = self._dtype
        result._field_metadata = self._field_metadata
        return result^

    def _chunk_at(self, row: Int) raises -> Tuple[Self, Int]:
        if row < 0 or row >= len(self):
            raise Error("Column index out of bounds")
        var lo = 0
        var hi = len(self._chunked.value()[].ends)
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if row < self._chunked.value()[].ends[mid]:
                hi = mid
            else:
                lo = mid + 1
        var part = Self(
            self._name,
            self._chunked.value()[].arrays[lo].copy(),
            self._dtype,
            self._field_metadata,
        )
        var start = 0 if lo == 0 else self._chunked.value()[].ends[lo - 1]
        return (part^, row - start)

    def _decimal_raw(self, index: Int) -> Int128:
        """The scaled integer of a contiguous decimal column's row, at any
        storage width (decimal32, decimal64 or decimal128)."""
        if self._data.isa[Column[Int64]]():
            return Int128(self._data[Column[Int64]]._get(index))
        if self._data.isa[Column[Int32]]():
            return Int128(self._data[Column[Int32]]._get(index))
        return self._data[Column[Int128]]._get(index)

    def _decimal_valid(self, index: Int) -> Bool:
        if self._data.isa[Column[Int64]]():
            return self._data[Column[Int64]]._valid(index)
        if self._data.isa[Column[Int32]]():
            return self._data[Column[Int32]]._valid(index)
        return self._data[Column[Int128]]._valid(index)

    def _decimal128(self) raises -> Self:
        """A decimal32 or decimal64 column widened to decimal128 with the
        same precision, scale and nulls; anything else as it is. Decimal
        kernels and states work at 128 bits, so a narrow column is widened
        where one reads it; the stored column keeps the width its source
        declared."""
        var dtype = self.dtype()
        if not dtype.is_decimal() or dtype.decimal_width() == 128:
            return self.copy()
        var whole = self.rechunk() if self.is_chunked() else self.copy()
        var n = len(whole)
        var values = List[Int128](unsafe_uninit_length=n)
        var out = values.unsafe_ptr()
        var bits: List[UInt8]
        if whole._data.isa[Column[Int64]]():
            ref column = whole._data[Column[Int64]]
            var source = column._ptr()
            for i in range(n):
                out[unsafe_offset=i] = Int128(source[unsafe_offset=i])
            bits = _copy_validity(column._bits[], column._offset, n)
        else:
            ref column = whole._data[Column[Int32]]
            var source = column._ptr()
            for i in range(n):
                out[unsafe_offset=i] = Int128(source[unsafe_offset=i])
            bits = _copy_validity(column._bits[], column._offset, n)
        return Self(
            whole._name, Column[Int128](values=values^, bits=bits^)
        ).with_dtype(DataType.decimal(dtype.precision(), dtype.scale()))

    def _decimal64(self) raises -> Self:
        """A decimal32 column widened to decimal64 with the same precision,
        scale and nulls; anything else as it is. The decimal64 kernels
        (typed compares, dense arithmetic) then cover it, where widening
        to 128 bits sends it down the slower per-row path."""
        var dtype = self.dtype()
        if not dtype.is_decimal() or dtype.decimal_width() != 32:
            return self.copy()
        var whole = self.rechunk() if self.is_chunked() else self.copy()
        var n = len(whole)
        var values = List[Int64](unsafe_uninit_length=n)
        var out = values.unsafe_ptr()
        ref column = whole._data[Column[Int32]]
        var source = column._ptr()
        for i in range(n):
            out[unsafe_offset=i] = Int64(source[unsafe_offset=i])
        var bits = _copy_validity(column._bits[], column._offset, n)
        return Self(
            whole._name, Column[Int64](values=values^, bits=bits^)
        ).with_dtype(DataType.decimal(dtype.precision(), dtype.scale(), 64))

    def with_dtype(self, dtype: DataType) raises -> Self:
        """The same values tagged with another logical type that shares their
        storage (temporal types and INT64, string and binary). Binary cannot
        be retagged as string: cast it, so its bytes are checked as UTF-8."""
        if dtype == DataType.NULL and self.null_count() != len(self):
            raise Error("Null dtype requires every value to be null")
        if self._dtype._is_bytes() and dtype == DataType.STRING:
            raise Error("binary cannot be tagged as string; cast it instead")
        if dtype.physical() != self._dtype.physical():
            raise Error(
                "cannot tag "
                + self._dtype.name()
                + " storage as "
                + dtype.name()
            )
        var result = self.copy()
        if dtype != self._dtype:
            result._field_metadata = None
        result._dtype = dtype
        return result^

    def name(self) -> String:
        return self._name

    def write_to(self, mut writer: Some[Writer]):
        writer.write(render_series(self, 10, 32))

    def to_string(
        self, *, max_rows: Int = 10, max_string_length: Int = 32
    ) -> String:
        """Render at most max_rows values; negative means unlimited."""
        return render_series(self, max_rows, max_string_length)

    def geometry_type(self) raises -> Self:
        """WKB type per row, including Z/M/ZM suffixes; nulls remain null."""
        return geometry_type(self)

    def crs(self) raises -> String:
        """Canonical CRS JSON (object/string), or `null` if unknown."""
        return crs(self)

    def bounding_box(self) raises -> DataFrame:
        """Per-row XY xmin/ymin/xmax/ymax; null and empty geometries yield nulls."""
        return bounding_box(self)

    def total_bounds(self) raises -> Optional[GeometryBounds]:
        """XY extent in the existing CRS; None when no row has coordinates."""
        return total_bounds(self)

    def cast(self, dtype: DataType, strict: Bool = True) raises -> Self:
        """Convert to another dtype; see Expr.cast."""
        return cast_series(self, dtype, strict, 0, List[Bool]())

    def cast(self, dtype: String, strict: Bool = True) raises -> Self:
        if not DataType.is_known(dtype):
            raise Error("Unknown cast dtype: " + dtype)
        return self.cast(DataType.parse(dtype), strict)

    def rename(self, var name: String) -> Self:
        var result = self.copy()
        result._name = name^
        return result^

    def dtype(self) -> DataType:
        return self._dtype

    def __len__(self) -> Int:
        if self.is_chunked():
            return self._chunked.value()[].ends[
                len(self._chunked.value()[].ends) - 1
            ]
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                return len(self._data[Column[E]])
        if self._data.isa[BoolColumn]():
            return len(self._data[BoolColumn])
        if self._data.isa[ListColumn]():
            return len(self._data[ListColumn])
        if self._data.isa[StructColumn]():
            return len(self._data[StructColumn])
        return len(self._data[StringColumn])

    def _shares_buffers_with(self, other: Self) -> Bool:
        """Whether both series retain the same Arrow buffers; their row
        windows and logical types may differ. Chunked series share when
        every chunk does; list and struct columns never report sharing."""
        if self.is_chunked() or other.is_chunked():
            if not (self.is_chunked() and other.is_chunked()):
                return False
            # Copies of a chunked series share one array list; otherwise
            # the arrays are compared in place, without a view per chunk.
            ref mine = self._chunked.value()
            ref theirs = other._chunked.value()
            if mine.ptr() == theirs.ptr():
                return True
            if len(mine[].arrays) != len(theirs[].arrays):
                return False
            for i in range(len(mine[].arrays)):
                if not _storage_shares_buffers(
                    mine[].arrays[i], theirs[].arrays[i]
                ):
                    return False
            return True
        return _storage_shares_buffers(self._data, other._data)

    def _same_placement_view(self, other: Self) -> Bool:
        """The same visible source, including the dictionary behind its codes."""
        if not self._same_view_as(other):
            return False
        if self.dtype() != DataType.STRING:
            return True
        if self.is_chunked():
            if self._chunked.value().ptr() == other._chunked.value().ptr():
                return True
            ref left = self._chunked.value()[].arrays
            ref right = other._chunked.value()[].arrays
            for i in range(len(left)):
                if not _same_saved_codes(left[i], right[i]):
                    return False
            return True
        return _same_saved_codes(self._data, other._data)

    def _stable_placement_values(self) -> Bool:
        """Only cache a cost sample over exclusively library-controlled data.

        A window over owned storage is immutable while the plan shares it.
        Imported Arrow, memory maps, shared lists and selection maps can
        change without going through the column's copy-on-write path.
        """
        if self.dtype().has_dictionary():
            # A public categorical dtype exposes its shared dictionary.
            return False
        for part in self.chunks():
            if part._data.isa[StringColumn]():
                ref text = part._data[StringColumn]
                if (
                    text._bytes.is_borrowed()
                    or text._offsets.is_borrowed()
                    or text._bits.is_borrowed()
                ):
                    return False
                if text._codes:
                    ref codes = text._codes.value()[]
                    if (
                        codes.rows
                        or codes.codes.is_borrowed()
                        or not codes.dtype.has_dictionary()
                    ):
                        return False
                    ref labels = codes.dtype._dictionary.value()[]
                    if (
                        labels.grows
                        or labels.bytes.is_borrowed()
                        or labels.offsets.is_borrowed()
                    ):
                        return False
                if text._view_storage:
                    ref view = text._view_storage.value()
                    if view._views.is_borrowed() or view._bits.is_borrowed():
                        return False
                    for block in view._buffers[]:
                        if block.is_borrowed():
                            return False
            elif part._data.isa[BoolColumn]():
                ref bits = part._data[BoolColumn]
                if bits._data.is_borrowed() or bits._bits.is_borrowed():
                    return False
            else:
                var numeric = False
                comptime for i in range(len(FixedElements.Ts)):
                    comptime E: Copyable & Deinitable = FixedElements.Ts[i]
                    if part._data.isa[Column[E]]():
                        ref values = part._data[Column[E]]
                        numeric = True
                        if (
                            values._data.is_borrowed()
                            or values._bits.is_borrowed()
                        ):
                            return False
                if not numeric:
                    return False
        return True

    def _same_view_as(self, other: Self) -> Bool:
        """Whether source reuse preserves the rows, logical type and metadata.

        Buffer ownership alone does not identify a slice. Compare every
        chunk's visible window; unknown storage layouts stay separate.
        """
        if self._dtype != other._dtype or len(self) != len(other):
            return False
        # Categorical schema compatibility also accepts missing dictionaries
        # and growing prefixes. A reused source must keep its own mapping.
        if self._dtype.has_dictionary() != other._dtype.has_dictionary():
            return False
        if self._dtype.has_dictionary() and (
            self._dtype.dictionary().ptr() != other._dtype.dictionary().ptr()
        ):
            return False
        if Bool(self._field_metadata) != Bool(other._field_metadata):
            return False
        if self._field_metadata and (
            self._field_metadata.value().ptr()
            != other._field_metadata.value().ptr()
            and not _equal_metadata(
                self._field_metadata.value()[], other._field_metadata.value()[]
            )
        ):
            return False
        if self.is_chunked() or other.is_chunked():
            if not (self.is_chunked() and other.is_chunked()):
                return False
            ref mine = self._chunked.value()
            ref theirs = other._chunked.value()
            if mine.ptr() == theirs.ptr():
                return True
            if len(mine[].arrays) != len(theirs[].arrays):
                return False
            for i in range(len(mine[].arrays)):
                if not _storage_same_view(mine[].arrays[i], theirs[].arrays[i]):
                    return False
            return True
        return _storage_same_view(self._data, other._data)

    def null_count(self) -> Int:
        if self.is_chunked():
            var count = 0
            for chunk in self.chunks():
                count += chunk.null_count()
            return count
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                return self._data[Column[E]].null_count()
        if self._data.isa[BoolColumn]():
            return self._data[BoolColumn].null_count()
        if self._data.isa[ListColumn]():
            return self._data[ListColumn].null_count()
        if self._data.isa[StructColumn]():
            return self._data[StructColumn].null_count()
        return self._data[StringColumn].null_count()

    def get(self, index: Int) raises -> AnyValue:
        """Return one cell as a tagged value; raises when out of bounds."""
        if self.is_chunked():
            var part = self._chunk_at(index)
            return part[0].get(part[1])
        if self._dtype.is_temporal():
            ref column = self._data[Column[Int64]]
            if column.is_null(index):
                return AnyValue.null(self._dtype)
            return AnyValue(self._dtype, True, column._get(index), 0, False, "")
        if self._dtype.is_decimal():
            if not self._decimal_valid(index):
                return AnyValue.null(self._dtype)
            return AnyValue.decimal(self._dtype, self._decimal_raw(index))
        if self._dtype.is_categorical() and self._dtype.has_dictionary():
            # A categorical cell reads as its value, a string.
            comptime for k in range(len(CODE_DTYPES)):
                comptime C = CODE_DTYPES[k]
                if self._data.isa[Column[Scalar[C]]]():
                    ref codes = self._data[Column[Scalar[C]]]
                    if codes.is_null(index):
                        return AnyValue.null(DataType.STRING)
                    var code = Int(codes._get(index))
                    return AnyValue(
                        String(self._dtype.dictionary()[].get(code))
                    )
        comptime for D in SCALAR_DTYPES:
            if self._data.isa[Column[Scalar[D]]]():
                ref column = self._data[Column[Scalar[D]]]
                if column.is_null(index):
                    return AnyValue.null(self._dtype)
                return AnyValue(column._get(index))
        if self._data.isa[BoolColumn]():
            if self._data[BoolColumn].is_null(index):
                return AnyValue.null(DataType.BOOL)
            return AnyValue(self._data[BoolColumn]._get(index))
        if self._data.isa[ListColumn]():
            ref lists = self._data[ListColumn]
            if lists.is_null(index):
                return AnyValue.null(self._dtype)
            return AnyValue.nested(self._dtype, lists.row(index))
        if self._data.isa[StructColumn]():
            ref structs = self._data[StructColumn]
            if structs.is_null(index):
                return AnyValue.null(self._dtype)
            return AnyValue.nested(
                self._dtype, Self(self._name, structs.slice(index, 1))
            )
        if self._data[StringColumn].is_null(index):
            return AnyValue.null(self._dtype)
        if self._dtype._is_bytes():
            return AnyValue.binary(self.slice(index, 1))
        return AnyValue(String(self._data[StringColumn]._get(index)))

    def _codes_as_uint32(self) raises -> Self:
        """A categorical's codes as a UInt32 column."""
        if self._data.isa[Column[UInt32]]():
            return self.copy()
        return self.with_dtype(self._dtype.code_type()).cast(DataType.UINT32)

    def equals(
        self, other: Self, *, null_equal: Bool = True, check_names: Bool = False
    ) -> Bool:
        """Structural equality: NaN equals NaN, -0.0 equals 0.0, and a
        categorical value is its label (two codes for one label are equal).

        With null_equal=False, any null in either input makes them unequal.
        """
        if self.dtype() != other.dtype() or len(self) != len(other):
            return False
        if check_names and self._name != other._name:
            return False
        if not null_equal and (self.null_count() > 0 or other.null_count() > 0):
            return False
        if self.is_chunked() or other.is_chunked():
            var a = self.chunks()
            var b = other.chunks()
            var ai = 0
            var bi = 0
            var ao = 0
            var bo = 0
            while ai < len(a) and bi < len(b):
                var n = min(len(a[ai]) - ao, len(b[bi]) - bo)
                try:
                    if (
                        not a[ai]
                        .slice(ao, n)
                        .equals(b[bi].slice(bo, n), null_equal=null_equal)
                    ):
                        return False
                except:
                    return False
                ao += n
                bo += n
                if ao == len(a[ai]):
                    ai += 1
                    ao = 0
                if bo == len(b[bi]):
                    bi += 1
                    bo = 0
            return True
        if (
            self._dtype.is_categorical()
            and self._dtype.has_dictionary()
            and other._dtype.has_dictionary()
        ):
            # A categorical value is its label: two codes that index the
            # same label are equal, as they are when grouped. An enum's
            # codes may be stored narrower than UInt32.
            var left_codes: Series
            var right_codes: Series
            try:
                left_codes = self._codes_as_uint32()
                right_codes = other._codes_as_uint32()
            except:
                return False
            ref a = left_codes._data[Column[UInt32]]
            ref b = right_codes._data[Column[UInt32]]
            var left_labels = self._dtype.dictionary()
            var right_labels = other._dtype.dictionary()
            var shared = left_labels.ptr() == right_labels.ptr()
            ref left = left_labels[]
            ref right = right_labels[]
            for i in range(len(a)):
                if a._valid(i) != b._valid(i):
                    return False
                if not a._valid(i):
                    continue
                var x = Int(a._get(i))
                var y = Int(b._get(i))
                if x == y and shared:
                    continue
                if x >= len(left) or y >= len(right):
                    return False
                if left.get(x) != right.get(y):
                    return False
            return True
        comptime for i in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[i]
            if self._data.isa[Column[Scalar[D]]]():
                ref a = self._data[Column[Scalar[D]]]
                ref b = other._data[Column[Scalar[D]]]
                for i in range(len(a)):
                    if a._valid(i) != b._valid(i):
                        return False
                    if a._valid(i):
                        var x = a._get(i)
                        var y = b._get(i)
                        if x != y and not (x != x and y != y):
                            return False
                return True
        if self._data.isa[Column[Int128]]():
            ref a = self._data[Column[Int128]]
            ref b = other._data[Column[Int128]]
            for row in range(len(a)):
                if a._valid(row) != b._valid(row):
                    return False
                if a._valid(row) and a._get(row) != b._get(row):
                    return False
            return True
        if self._data.isa[BoolColumn]():
            ref a = self._data[BoolColumn]
            ref b = other._data[BoolColumn]
            for i in range(len(a)):
                if a._valid(i) != b._valid(i):
                    return False
                if a._valid(i) and a._get(i) != b._get(i):
                    return False
            return True
        if self._data.isa[ListColumn]():
            return self._data[ListColumn].equals(other._data[ListColumn])
        if self._data.isa[StructColumn]():
            return self._data[StructColumn].equals(other._data[StructColumn])
        ref a = self._data[StringColumn]
        ref b = other._data[StringColumn]
        for i in range(len(a)):
            if a._valid(i) != b._valid(i):
                return False
            if a._valid(i) and a._get(i) != b._get(i):
                return False
        return True

    # Expression-backed operations. Each evaluates the matching expression
    # over a one-column frame, so Series and expressions share every kernel
    # and contract. Binary operations pair rows positionally.

    def _frame(self) raises -> DataFrame:
        return DataFrame([self.copy()])

    def _apply(self, expr: Expr) raises -> Self:
        return (
            self._frame()
            ._select_exprs([expr.alias(self._name)])
            .column(self._name)
        )

    def _pair(self, other: Self, op: String) raises -> Self:
        if len(self) != len(other):
            raise Error(
                "Series lengths differ: "
                + String(len(self))
                + " and "
                + String(len(other))
            )
        var frame = DataFrame([self.copy(), other.rename("__right")])
        var left = col(self._name)
        var right = col("__right")
        var e: Expr
        if op == "+":
            e = left + right
        elif op == "-":
            e = left - right
        elif op == "*":
            e = left * right
        elif op == "/":
            e = left / right
        elif op == "//":
            e = left // right
        elif op == "%":
            e = left % right
        elif op == "**":
            e = left**right
        elif op == "<":
            e = left < right
        elif op == "<=":
            e = left <= right
        elif op == ">":
            e = left > right
        elif op == ">=":
            e = left >= right
        elif op == "eq":
            e = left.eq(right)
        elif op == "ne":
            e = left.ne(right)
        elif op == "&":
            e = left & right
        elif op == "|":
            e = left | right
        elif op == "repeat_by":
            e = left.repeat_by(right)
        elif op == "<<":
            e = left << right
        elif op == ">>":
            e = left >> right
        else:
            e = left ^ right
        return frame._select_exprs([e.alias(self._name)]).column(self._name)

    def _scalar(self, expr: Expr) raises -> AnyValue:
        return self._frame()._select_exprs([expr.alias(self._name)]).item()

    def __add__(self, other: Self) raises -> Self:
        return self._pair(other, "+")

    def __add__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) + other)

    def __sub__(self, other: Self) raises -> Self:
        return self._pair(other, "-")

    def __sub__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) - other)

    def __mul__(self, other: Self) raises -> Self:
        return self._pair(other, "*")

    def __mul__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) * other)

    def __truediv__(self, other: Self) raises -> Self:
        return self._pair(other, "/")

    def __truediv__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) / other)

    def __floordiv__(self, other: Self) raises -> Self:
        return self._pair(other, "//")

    def __floordiv__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) // other)

    def __mod__(self, other: Self) raises -> Self:
        return self._pair(other, "%")

    def __mod__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) % other)

    def __pow__(self, other: Self) raises -> Self:
        return self._pair(other, "**")

    def __pow__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) ** other)

    def __neg__(self) raises -> Self:
        return self._apply(-col(self._name))

    def __lt__(self, other: Self) raises -> Self:
        return self._pair(other, "<")

    def __lt__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) < other)

    def __le__(self, other: Self) raises -> Self:
        return self._pair(other, "<=")

    def __le__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) <= other)

    def __gt__(self, other: Self) raises -> Self:
        return self._pair(other, ">")

    def __gt__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) > other)

    def __ge__(self, other: Self) raises -> Self:
        return self._pair(other, ">=")

    def __ge__(self, other: Expr) raises -> Self:
        return self._apply(col(self._name) >= other)

    def eq(self, other: Self) raises -> Self:
        return self._pair(other, "eq")

    def eq(self, other: Expr) raises -> Self:
        return self._apply(col(self._name).eq(other))

    def ne(self, other: Self) raises -> Self:
        return self._pair(other, "ne")

    def ne(self, other: Expr) raises -> Self:
        return self._apply(col(self._name).ne(other))

    def __and__(self, other: Self) raises -> Self:
        return self._pair(other, "&")

    def __or__(self, other: Self) raises -> Self:
        return self._pair(other, "|")

    def __xor__(self, other: Self) raises -> Self:
        return self._pair(other, "^")

    def __and__(self, other: Expr) raises -> Self:
        """See `Expr.__and__`: Kleene AND of Booleans, bitwise AND of
        integers; `other` is a value or an expression over this series'
        name."""
        return self._apply(col(self._name) & other)

    def __or__(self, other: Expr) raises -> Self:
        """See `Expr.__or__`."""
        return self._apply(col(self._name) | other)

    def __xor__(self, other: Expr) raises -> Self:
        """See `Expr.__xor__`."""
        return self._apply(col(self._name) ^ other)

    def __invert__(self) raises -> Self:
        return self._apply(~col(self._name))

    def __lshift__(self, other: Self) raises -> Self:
        """`shift_left(other)`, rows paired by position."""
        return self._pair(other, "<<")

    def __lshift__(self, other: Expr) raises -> Self:
        """`shift_left(other)`."""
        return self._apply(col(self._name) << other)

    def __rshift__(self, other: Self) raises -> Self:
        """`shift_right(other)`, rows paired by position."""
        return self._pair(other, ">>")

    def __rshift__(self, other: Expr) raises -> Self:
        """`shift_right(other)`."""
        return self._apply(col(self._name) >> other)

    def shift_left(self, n: Expr) raises -> Self:
        """See `Expr.shift_left`."""
        return self._apply(col(self._name).shift_left(n))

    def shift_right(self, n: Expr) raises -> Self:
        """See `Expr.shift_right`."""
        return self._apply(col(self._name).shift_right(n))

    def bitwise_count_ones(self) raises -> Self:
        """See `Expr.bitwise_count_ones`."""
        return self._apply(col(self._name).bitwise_count_ones())

    def bitwise_count_zeros(self) raises -> Self:
        """See `Expr.bitwise_count_zeros`."""
        return self._apply(col(self._name).bitwise_count_zeros())

    def bitwise_leading_zeros(self) raises -> Self:
        """See `Expr.bitwise_leading_zeros`."""
        return self._apply(col(self._name).bitwise_leading_zeros())

    def bitwise_trailing_zeros(self) raises -> Self:
        """See `Expr.bitwise_trailing_zeros`."""
        return self._apply(col(self._name).bitwise_trailing_zeros())

    def bitwise_leading_ones(self) raises -> Self:
        """See `Expr.bitwise_leading_ones`."""
        return self._apply(col(self._name).bitwise_leading_ones())

    def bitwise_trailing_ones(self) raises -> Self:
        """See `Expr.bitwise_trailing_ones`."""
        return self._apply(col(self._name).bitwise_trailing_ones())

    def bitwise_and(self) raises -> AnyValue:
        """AND of the valid values; see `Expr.bitwise_and`."""
        return self._scalar(col(self._name).bitwise_and())

    def bitwise_or(self) raises -> AnyValue:
        """OR of the valid values; see `Expr.bitwise_or`."""
        return self._scalar(col(self._name).bitwise_or())

    def bitwise_xor(self) raises -> AnyValue:
        """XOR of the valid values; see `Expr.bitwise_xor`."""
        return self._scalar(col(self._name).bitwise_xor())

    def hash(self, seed: Int = 0) raises -> Self:
        """A UInt64 hash of each value; see `Expr.hash`."""
        return self._apply(col(self._name).hash(seed))

    def __getitem__(self, index: Int) raises -> AnyValue:
        """One cell; raises when out of bounds. Negative indices count
        from the end."""
        return self.get(index + len(self) if index < 0 else index)

    def apply(self, expr: Expr) raises -> Self:
        """Evaluate any expression written against this series' name."""
        return self._apply(expr)

    def map_elements[
        In: Copyable & Deinitable, Out: Copyable & Deinitable
    ](
        self,
        function: def(In) raises thin -> Out,
        return_dtype: Optional[DataType] = None,
        *,
        skip_nulls: Bool = True,
    ) raises -> Self:
        """Call a Mojo function on each value; see `Expr.map_elements`."""
        return self._apply(
            col(self._name).map_elements(
                function, return_dtype, skip_nulls=skip_nulls
            )
        )

    def is_null(self) raises -> Self:
        return self._apply(col(self._name).is_null())

    def is_not_null(self) raises -> Self:
        return self._apply(col(self._name).is_not_null())

    def fill_null(self, value: Expr) raises -> Self:
        return self._apply(col(self._name).fill_null(value))

    def fill_null(
        self, *, strategy: String, limit: Optional[Int] = None
    ) raises -> Self:
        """Fill nulls by strategy, as DataFrame.fill_null(strategy=...):
        forward or backward (`limit` bounds each run of filled nulls), min,
        max, mean, zero or one."""
        var filled = self._frame().fill_null(strategy=strategy, limit=limit)
        return filled._columns[0].copy()

    def abs(self) raises -> Self:
        return self._apply(col(self._name).abs())

    def round(self, decimals: Int = 0) raises -> Self:
        return self._apply(col(self._name).round(decimals))

    def sum(self) raises -> AnyValue:
        return self._scalar(col(self._name).sum())

    def mean(self) raises -> AnyValue:
        return self._scalar(col(self._name).mean())

    def min(self) raises -> AnyValue:
        return self._scalar(col(self._name).min())

    def max(self) raises -> AnyValue:
        return self._scalar(col(self._name).max())

    def median(self) raises -> AnyValue:
        return self._scalar(col(self._name).median())

    def quantile(
        self, quantile: Float64, interpolation: String = "linear"
    ) raises -> AnyValue:
        return self._scalar(col(self._name).quantile(quantile, interpolation))

    def std(self, ddof: Int = 1) raises -> AnyValue:
        return self._scalar(col(self._name).std(ddof))

    def var(self, ddof: Int = 1) raises -> AnyValue:
        return self._scalar(col(self._name).var(ddof))

    def count(self) raises -> Int:
        return Int(self._scalar(col(self._name).count()).int64())

    def n_unique(self, *, ignore_nulls: Bool = False) raises -> Int:
        """Distinct values; ignore_nulls=True gives SQL COUNT(DISTINCT)."""
        return Int(
            self._scalar(
                col(self._name).n_unique(ignore_nulls=ignore_nulls)
            ).int64()
        )

    def first(self) raises -> AnyValue:
        return self._scalar(col(self._name).first())

    def last(self) raises -> AnyValue:
        return self._scalar(col(self._name).last())

    def any(self, ignore_nulls: Bool = True) raises -> AnyValue:
        return self._scalar(col(self._name).any(ignore_nulls))

    def all(self, ignore_nulls: Bool = True) raises -> AnyValue:
        return self._scalar(col(self._name).all(ignore_nulls))

    def head(self, n: Int = 10) raises -> Self:
        """The first `n` values."""
        return self._frame().head(n).column(self._name)

    def sample(
        self,
        n: Optional[Int] = None,
        *,
        fraction: Optional[Float64] = None,
        with_replacement: Bool = False,
        shuffle: Bool = False,
        seed: Optional[Int] = None,
    ) raises -> Self:
        """A random sample of values; see DataFrame.sample."""
        return (
            self._frame()
            .sample(
                n,
                fraction=fraction,
                with_replacement=with_replacement,
                shuffle=shuffle,
                seed=seed,
            )
            .column(self._name)
        )

    def tail(self, n: Int = 10) raises -> Self:
        """The last `n` values."""
        return self._frame()._tail_rows(n).column(self._name)

    def sort(
        self, descending: Bool = False, nulls_last: Bool = False
    ) raises -> Self:
        """The values in order; nulls first unless `nulls_last`."""
        return self.take(self.arg_sort(descending, nulls_last))

    def unique(self, maintain_order: Bool = False) raises -> Self:
        """Distinct values, null counted once, in first-occurrence order
        (which also satisfies maintain_order=False)."""
        return self._frame()._first_rows().column(self._name)

    def to_dummies(
        self,
        *,
        separator: String = "_",
        drop_first: Bool = False,
        drop_nulls: Bool = False,
    ) raises -> DataFrame:
        """One UInt8 indicator column per distinct value; see
        DataFrame.to_dummies."""
        return self._frame().to_dummies(
            separator=separator, drop_first=drop_first, drop_nulls=drop_nulls
        )

    def value_counts(
        self,
        *,
        sort: Bool = False,
        parallel: Bool = False,
        name: String = "",
        normalize: Bool = False,
    ) raises -> DataFrame:
        """Distinct values and their row counts (nulls included), in
        first-occurrence order, or most frequent first when sort=True.
        The UInt32 counts column is `name`, by default "count", or
        "proportion" when `normalize` gives each value's Float64 share of
        the rows. `parallel` changes nothing: the values are coded and
        counted in one pass on the calling thread, which is cheap next to
        starting threads for a single column, and the answer is the same
        either way."""
        var count_name = name
        if count_name.byte_length() == 0:
            count_name = "proportion" if normalize else "count"
        var counts = (
            self._frame()
            .group_by(self._name, maintain_order=True)
            ._counts(count_name)
        )
        if normalize:
            counts = counts.with_columns(
                [
                    (
                        col(count_name).cast(DataType.FLOAT64)
                        / Float64(len(self))
                    ).alias(count_name)
                ]
            )
        if sort:
            return counts._sorted([count_name], [True], [True], False)
        return counts^

    def alias(self, name: String) -> Self:
        """The same values under another name; `rename` is the same."""
        return self.rename(name)

    def to_frame(self) raises -> DataFrame:
        """A one-column frame holding this series."""
        return self._frame()

    @staticmethod
    def from_iterable(
        var name: String,
        var values: List[Int64],
        dtype: Optional[DataType] = None,
    ) raises -> Self:
        """A series from values, cast to `dtype` when given."""
        return Self._typed(Self(name^, Column[Int64](values^)), dtype)

    @staticmethod
    def from_iterable(
        var name: String,
        var values: List[Float64],
        dtype: Optional[DataType] = None,
    ) raises -> Self:
        """A series from values, cast to `dtype` when given."""
        return Self._typed(Self(name^, Column[Float64](values^)), dtype)

    @staticmethod
    def from_iterable(
        var name: String,
        var values: List[Bool],
        dtype: Optional[DataType] = None,
    ) raises -> Self:
        """A series from values, cast to `dtype` when given."""
        return Self._typed(Self(name^, Column[Bool](values^)), dtype)

    @staticmethod
    def from_iterable(
        var name: String,
        var values: List[String],
        dtype: Optional[DataType] = None,
    ) raises -> Self:
        """A series from values, cast to `dtype` when given."""
        return Self._typed(Self(name^, Column[String](values^)), dtype)

    @staticmethod
    def _typed(var series: Self, dtype: Optional[DataType]) raises -> Self:
        if dtype:
            return series.cast(dtype.value())
        return series^

    def len(self) -> Int:
        """The number of values, nulls included."""
        return len(self)

    def shape(self) -> Tuple[Int]:
        """The number of values, as a one-element tuple."""
        return (len(self),)

    def is_empty(self) -> Bool:
        """Whether there are no values."""
        return len(self) == 0

    def item(self, index: Optional[Int] = None) raises -> AnyValue:
        """The value at `index`, or the only value when none is given."""
        if index:
            return self[index.value()]
        if len(self) != 1:
            raise Error(
                "item() needs an index unless the series has one value; it"
                " has " + String(len(self))
            )
        return self.get(0)

    def pipe[
        R: Copyable & Deinitable
    ](self, function: def(Self) raises thin -> R) raises -> R:
        """Call `function` on this series and return its result."""
        return function(self.copy())

    def is_in(self, other: List[Int]) raises -> Self:
        """Whether each value is one of `other`."""
        return self._apply(col(self._name).is_in(_int_literals(other)))

    def is_in(self, other: List[Expr]) raises -> Self:
        """Whether each value is one of `other`."""
        return self._apply(col(self._name).is_in(other))

    def is_in(self, other: List[String]) raises -> Self:
        """Whether each value is one of `other`."""
        return self._apply(col(self._name).is_in(other))

    def is_between(
        self, lower_bound: Expr, upper_bound: Expr, closed: String = "both"
    ) raises -> Self:
        """Whether each value lies between the bounds."""
        return self._apply(
            col(self._name).is_between(lower_bound, upper_bound, closed)
        )

    def is_close(
        self,
        other: Self,
        *,
        abs_tol: Float64 = 0.0,
        rel_tol: Float64 = 1e-09,
        nans_equal: Bool = False,
    ) raises -> Self:
        """See `Expr.is_close`; rows pair by position."""
        if len(self) != len(other):
            raise Error(
                "Series lengths differ: "
                + String(len(self))
                + " and "
                + String(len(other))
            )
        var frame = DataFrame([self.copy(), other.rename("__right")])
        var e = col(self._name).is_close(
            col("__right"),
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            nans_equal=nans_equal,
        )
        return frame._select_exprs([e.alias(self._name)]).column(self._name)

    def is_close(
        self,
        other: Expr,
        *,
        abs_tol: Float64 = 0.0,
        rel_tol: Float64 = 1e-09,
        nans_equal: Bool = False,
    ) raises -> Self:
        """See `Expr.is_close`; `other` is a number or an expression over
        this series' name."""
        return self._apply(
            col(self._name).is_close(
                other, abs_tol=abs_tol, rel_tol=rel_tol, nans_equal=nans_equal
            )
        )

    def fill_nan(self, value: Expr) raises -> Self:
        """Replace NaN with `value`."""
        return self._apply(col(self._name).fill_nan(value))

    def clip(self, lower_bound: Expr, upper_bound: Expr) raises -> Self:
        """Limit values to the bounds."""
        return self._apply(col(self._name).clip(lower_bound, upper_bound))

    def clip(self, *, lower_bound: Expr) raises -> Self:
        """Raise values below `lower_bound` to it."""
        return self._apply(col(self._name).clip(lower_bound=lower_bound))

    def clip(self, *, upper_bound: Expr) raises -> Self:
        """Lower values above `upper_bound` to it."""
        return self._apply(col(self._name).clip(upper_bound=upper_bound))

    def cum_sum(self, *, reverse: Bool = False) raises -> Self:
        """Running sum; see `Expr.cum_sum`."""
        return self._apply(col(self._name).cum_sum(reverse))

    def cum_prod(self, *, reverse: Bool = False) raises -> Self:
        """Running product; see `Expr.cum_prod`."""
        return self._apply(col(self._name).cum_prod(reverse))

    def cum_min(self, *, reverse: Bool = False) raises -> Self:
        """Running minimum; see `Expr.cum_min`."""
        return self._apply(col(self._name).cum_min(reverse))

    def cum_max(self, *, reverse: Bool = False) raises -> Self:
        """Running maximum; see `Expr.cum_max`."""
        return self._apply(col(self._name).cum_max(reverse))

    def cum_count(self, *, reverse: Bool = False) raises -> Self:
        """Running count of non-null values; see `Expr.cum_count`."""
        return self._apply(col(self._name).cum_count(reverse))

    def rank(
        self, method: String = "average", *, descending: Bool = False
    ) raises -> Self:
        """Ranks of the values; see `Expr.rank`."""
        return self._apply(col(self._name).rank(method, descending))

    def arg_min(self) raises -> Int:
        """Position of the first minimum."""
        return Int(self._scalar(col(self._name).arg_min()).uint32())

    def arg_max(self) raises -> Int:
        """Position of the first maximum."""
        return Int(self._scalar(col(self._name).arg_max()).uint32())

    def arg_true(self) raises -> Self:
        """Positions of the true values, as UInt32."""
        return (
            self._frame()
            .with_row_index("__arg_true")
            .filter(col(self._name))
            .column("__arg_true")
            .cast("uint32")
            .rename(self._name)
        )

    def gather_every(self, n: Int, offset: Int = 0) raises -> Self:
        """Every nth value, starting at `offset`."""
        return self._frame().gather_every(n, offset).column(self._name)

    def filter(self, predicate: Self) raises -> Self:
        """The values where the Boolean series `predicate` is true."""
        return (
            DataFrame([self.copy(), predicate.rename("__predicate")])
            .filter(col("__predicate"), keep=[self._name])
            .column(self._name)
        )

    def filter(self, predicate: Expr) raises -> Self:
        """The values where `predicate`, written against this series' name,
        is true."""
        return self._frame().filter(predicate).column(self._name)

    def search_sorted(
        self, element: Self, side: String = "any", *, descending: Bool = False
    ) raises -> Self:
        """The UInt32 position at which each value of `element` would be
        inserted to keep this sorted series in order, one per value; see
        `Expr.search_sorted`."""
        if side != "any" and side != "left" and side != "right":
            raise Error("search_sorted side must be 'any', 'left' or 'right'")
        var code = SIDE_RIGHT if side == "right" else (
            SIDE_LEFT if side == "left" else SIDE_ANY
        )
        return search_sorted_values(self, element, code, descending).rename(
            self._name
        )

    def search_sorted(
        self, element: Expr, side: String = "any", *, descending: Bool = False
    ) raises -> Self:
        """`search_sorted` of a value (one row) or an expression over this
        series' name."""
        return self._apply(
            col(self._name).search_sorted(element, side, descending=descending)
        )

    def rle(self) raises -> Self:
        """Run-length encoding; see `Expr.rle`."""
        return self._apply(col(self._name).rle())

    def rle_id(self) raises -> Self:
        """A run number per row; see `Expr.rle_id`."""
        return self._apply(col(self._name).rle_id())

    def peak_max(self) raises -> Self:
        """Whether each value is a local maximum; see `Expr.peak_max`."""
        return self._apply(col(self._name).peak_max())

    def peak_min(self) raises -> Self:
        """Whether each value is a local minimum; see `Expr.peak_min`."""
        return self._apply(col(self._name).peak_min())

    def repeat_by(self, by: Self) raises -> Self:
        """Each value repeated as a list, counts paired by position; see
        `Expr.repeat_by`."""
        return self._pair(by, "repeat_by")

    def repeat_by(self, by: Expr) raises -> Self:
        """Each value repeated `by` times as a list; see `Expr.repeat_by`."""
        return self._apply(col(self._name).repeat_by(by))

    def extend_constant(self, value: Expr, n: Int) raises -> Self:
        """The values followed by `n` copies of `value`; see
        `Expr.extend_constant`."""
        return self._apply(col(self._name).extend_constant(value, n))

    def extend_constant(self, value: String, n: Int) raises -> Self:
        """`extend_constant` with a string value."""
        return self._apply(col(self._name).extend_constant(value, n))

    def shuffle(self, seed: Optional[Int] = None) raises -> Self:
        """The values in random order; see `Expr.shuffle`."""
        return self._apply(col(self._name).shuffle(seed))

    def is_sorted(self, *, descending: Bool = False) raises -> Bool:
        """Whether the values are in order; nulls count as smallest."""
        var order = self.arg_sort(descending, descending)
        for i in range(len(order)):
            if order[i] != i:
                return False
        return True

    def zip_with(self, mask: Self, other: Self) raises -> Self:
        """Values of this series where `mask` is true, of `other` elsewhere."""
        var frame = DataFrame(
            [
                self.copy(),
                mask.rename("__mask"),
                other.rename("__other"),
            ]
        )
        return frame._select_exprs(
            [
                when(col("__mask"))
                .then(col(self._name))
                .otherwise(col("__other"))
                .alias(self._name)
            ]
        ).column(self._name)

    def scatter(self, indices: List[Int], values: Self) raises -> Self:
        """A copy with `values` written at `indices`; a negative index counts
        from the end and the last write to a position wins."""
        if len(indices) != len(values):
            raise Error("scatter needs as many values as indices")
        var rows = len(self)
        var take = List[Int](capacity=rows)
        for i in range(rows):
            take.append(i)
        for j in range(len(indices)):
            var at = indices[j] + rows if indices[j] < 0 else indices[j]
            if at < 0 or at >= rows:
                raise Error(
                    "scatter index out of bounds: " + String(indices[j])
                )
            take[at] = rows + j
        return self.append(values.cast(self.dtype())).take(take)

    def skew(self, bias: Bool = True) raises -> AnyValue:
        """Skewness; see `Expr.skew`."""
        return self._scalar(col(self._name).skew(bias))

    def kurtosis(
        self, fisher: Bool = True, bias: Bool = True
    ) raises -> AnyValue:
        """Kurtosis; see `Expr.kurtosis`."""
        return self._scalar(col(self._name).kurtosis(fisher, bias))

    def any_value(self, *, ignore_nulls: Bool = False) raises -> AnyValue:
        """One value of the series: the first, or the first non-null."""
        return self._scalar(col(self._name).first(ignore_nulls=ignore_nulls))

    def rolling_sum(
        self,
        window_size: Int,
        *,
        min_samples: Optional[Int] = None,
        center: Bool = False,
    ) raises -> Self:
        """Moving sum; see `Expr.rolling_sum`."""
        return self._apply(
            col(self._name).rolling_sum(
                window_size, min_samples.or_else(-1), center=center
            )
        )

    def rolling_mean(
        self,
        window_size: Int,
        *,
        min_samples: Optional[Int] = None,
        center: Bool = False,
    ) raises -> Self:
        """Moving mean; see `Expr.rolling_mean`."""
        return self._apply(
            col(self._name).rolling_mean(
                window_size, min_samples.or_else(-1), center=center
            )
        )

    def rolling_var(
        self,
        window_size: Int,
        *,
        min_samples: Optional[Int] = None,
        ddof: Int = 1,
        center: Bool = False,
    ) raises -> Self:
        """Moving variance; see `Expr.rolling_var`."""
        return self._apply(
            col(self._name).rolling_var(
                window_size, min_samples.or_else(-1), ddof, center=center
            )
        )

    def rolling_std(
        self,
        window_size: Int,
        *,
        min_samples: Optional[Int] = None,
        ddof: Int = 1,
        center: Bool = False,
    ) raises -> Self:
        """Moving standard deviation; see `Expr.rolling_std`."""
        return self._apply(
            col(self._name).rolling_std(
                window_size, min_samples.or_else(-1), ddof, center=center
            )
        )

    def ewm_mean(
        self,
        *,
        com: Optional[Float64] = None,
        span: Optional[Float64] = None,
        half_life: Optional[Float64] = None,
        alpha: Optional[Float64] = None,
        adjust: Bool = True,
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """Exponentially weighted mean; see `Expr.ewm_mean`."""
        return self._apply(
            col(self._name).ewm_mean(
                com=com.or_else(Float64(FloatLiteral.nan)),
                span=span.or_else(Float64(FloatLiteral.nan)),
                half_life=half_life.or_else(Float64(FloatLiteral.nan)),
                alpha=alpha.or_else(Float64(FloatLiteral.nan)),
                adjust=adjust,
                min_samples=min_samples,
                ignore_nulls=ignore_nulls,
            )
        )

    def str(self) -> SeriesStr:
        """Text operations: `series.str().to_uppercase()`."""
        return SeriesStr(self.copy())

    def dt(self) -> SeriesDt:
        """Temporal operations: `series.dt().year()`."""
        return SeriesDt(self.copy())

    def list(self) -> SeriesList:
        """List operations: `series.list().len()`."""
        return SeriesList(self.copy())

    def cat(self) -> SeriesCat:
        """Categorical operations."""
        return SeriesCat(self.copy())

    def struct(self) -> SeriesStruct:
        """Struct operations: `series.struct().field("a")`."""
        return SeriesStruct(self.copy())

    def sqrt(self) raises -> Self:
        """See `Expr.sqrt`."""
        return self._apply(col(self._name).sqrt())

    def exp(self) raises -> Self:
        """See `Expr.exp`."""
        return self._apply(col(self._name).exp())

    def log(self) raises -> Self:
        """See `Expr.log`."""
        return self._apply(col(self._name).log())

    def log(self, base: Float64) raises -> Self:
        """See `Expr.log`."""
        return self._apply(col(self._name).log(base))

    def sin(self) raises -> Self:
        """See `Expr.sin`."""
        return self._apply(col(self._name).sin())

    def cos(self) raises -> Self:
        """See `Expr.cos`."""
        return self._apply(col(self._name).cos())

    def floor(self) raises -> Self:
        """See `Expr.floor`."""
        return self._apply(col(self._name).floor())

    def ceil(self) raises -> Self:
        """See `Expr.ceil`."""
        return self._apply(col(self._name).ceil())

    def is_nan(self) raises -> Self:
        """See `Expr.is_nan`."""
        return self._apply(col(self._name).is_nan())

    def is_finite(self) raises -> Self:
        """See `Expr.is_finite`."""
        return self._apply(col(self._name).is_finite())

    def replace_strict(
        self,
        old: List[Expr],
        new: List[Expr],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(old, new, default, return_dtype)
        )

    def replace_strict(
        self,
        old: List[String],
        new: List[String],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(old, new, default, return_dtype)
        )

    def replace_strict(
        self,
        old: List[String],
        new: List[String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(
                old, new, default=default, return_dtype=return_dtype
            )
        )

    def replace_strict(
        self,
        old: List[String],
        new: List[Expr],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(old, new, default, return_dtype)
        )

    def replace_strict(
        self,
        old: List[Expr],
        new: List[String],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(old, new, default, return_dtype)
        )

    def replace_strict(
        self,
        old: List[Expr],
        new: List[String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(
                old, new, default=default, return_dtype=return_dtype
            )
        )

    def replace_strict(
        self,
        old: Expr,
        new: Expr,
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(old, new, default, return_dtype)
        )

    def replace_strict(
        self,
        mapping: Dict[String, String],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(mapping, default, return_dtype)
        )

    def replace_strict(
        self,
        mapping: Dict[String, String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(
                mapping, default=default, return_dtype=return_dtype
            )
        )

    def replace_strict(
        self,
        mapping: Dict[String, Int],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(mapping, default, return_dtype)
        )

    def replace_strict(
        self,
        mapping: Dict[Int, String],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(mapping, default, return_dtype)
        )

    def replace_strict(
        self,
        mapping: Dict[Int, String],
        *,
        default: String,
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(
                mapping, default=default, return_dtype=return_dtype
            )
        )

    def replace_strict(
        self,
        mapping: Dict[Int, Int],
        default: Expr = _no_default(),
        return_dtype: Optional[DataType] = None,
    ) raises -> Self:
        """See `Expr.replace_strict`."""
        return self._apply(
            col(self._name).replace_strict(mapping, default, return_dtype)
        )

    def drop_nulls(self) raises -> Self:
        """See `Expr.drop_nulls`."""
        return self._apply(col(self._name).drop_nulls())

    def is_duplicated(self) raises -> Self:
        """See `Expr.is_duplicated`."""
        return self._apply(col(self._name).is_duplicated())

    def is_unique(self) raises -> Self:
        """See `Expr.is_unique`."""
        return self._apply(col(self._name).is_unique())

    def is_first_distinct(self) raises -> Self:
        """See `Expr.is_first_distinct`."""
        return self._apply(col(self._name).is_first_distinct())

    def is_last_distinct(self) raises -> Self:
        """See `Expr.is_last_distinct`."""
        return self._apply(col(self._name).is_last_distinct())

    def shift(self, n: Int = 1, *, ignore_nulls: Bool = False) raises -> Self:
        """See `Expr.shift`."""
        return self._apply(col(self._name).shift(n, ignore_nulls=ignore_nulls))

    def shift(
        self,
        n: Int,
        fill_value: Expr,
        *,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.shift`."""
        return self._apply(
            col(self._name).shift(n, fill_value, ignore_nulls=ignore_nulls)
        )

    def shift(
        self,
        fill_value: Expr,
        *,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.shift`."""
        return self._apply(
            col(self._name).shift(fill_value, ignore_nulls=ignore_nulls)
        )

    def shift(
        self,
        n: Int,
        fill_value: String,
        *,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.shift`."""
        return self._apply(
            col(self._name).shift(n, fill_value, ignore_nulls=ignore_nulls)
        )

    def shift(
        self,
        fill_value: String,
        *,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.shift`."""
        return self._apply(
            col(self._name).shift(fill_value, ignore_nulls=ignore_nulls)
        )

    def diff(self, n: Int = 1) raises -> Self:
        """See `Expr.diff`."""
        return self._apply(col(self._name).diff(n))

    def mode(self, *, keep: String = "all") raises -> Self:
        """See `Expr.mode`. keep="any" gives a series of one mode."""
        return self._apply(col(self._name).mode(keep=keep))

    def has_nulls(self) raises -> Bool:
        """Whether any value is null."""
        return self.null_count() > 0

    def approx_n_unique(self) raises -> Int:
        """Distinct values, estimated; see `Expr.approx_n_unique`."""
        return Int(self._scalar(col(self._name).approx_n_unique()).uint32())

    def approx_quantile(self, quantile: Float64) raises -> AnyValue:
        """A quantile from a mergeable sketch; see `Expr.approx_quantile`
        for its error bound."""
        return self._scalar(col(self._name).approx_quantile(quantile))

    def nan_max(self) raises -> AnyValue:
        """Largest value, or NaN if any value is NaN; see `Expr.nan_max`."""
        return self._scalar(col(self._name).nan_max())

    def nan_min(self) raises -> AnyValue:
        """Smallest value, or NaN if any value is NaN; see `Expr.nan_min`."""
        return self._scalar(col(self._name).nan_min())

    def entropy(
        self, base: Float64 = 2.718281828459045, normalize: Bool = True
    ) raises -> AnyValue:
        """Entropy of the values read as a distribution; see
        `Expr.entropy`."""
        return self._scalar(col(self._name).entropy(base, normalize))

    def product(self) raises -> AnyValue:
        """The product of the values."""
        return self._scalar(col(self._name).product())

    def arr(self) -> SeriesArr:
        """Fixed-size array operations: `series.arr().sum()`."""
        return SeriesArr(self.copy())

    def bin(self) -> SeriesBin:
        """Binary operations: `series.bin().size()`."""
        return SeriesBin(self.copy())

    def __radd__(self, other: Int) raises -> Self:
        return self._apply(lit(other) + col(self._name))

    def __rsub__(self, other: Int) raises -> Self:
        return self._apply(lit(other) - col(self._name))

    def __rmul__(self, other: Int) raises -> Self:
        return self._apply(lit(other) * col(self._name))

    def __rtruediv__(self, other: Int) raises -> Self:
        return self._apply(lit(other) / col(self._name))

    def __rfloordiv__(self, other: Int) raises -> Self:
        return self._apply(lit(other) // col(self._name))

    def __radd__(self, other: Float64) raises -> Self:
        return self._apply(lit(other) + col(self._name))

    def __rsub__(self, other: Float64) raises -> Self:
        return self._apply(lit(other) - col(self._name))

    def __rmul__(self, other: Float64) raises -> Self:
        return self._apply(lit(other) * col(self._name))

    def __rtruediv__(self, other: Float64) raises -> Self:
        return self._apply(lit(other) / col(self._name))

    def __rfloordiv__(self, other: Float64) raises -> Self:
        return self._apply(lit(other) // col(self._name))

    def eq(self, other: String) raises -> Self:
        return self._apply(col(self._name).eq(other))

    def ne(self, other: String) raises -> Self:
        return self._apply(col(self._name).ne(other))

    def fill_null(self, value: String) raises -> Self:
        return self._apply(col(self._name).fill_null(value))

    def pow(self, exponent: Expr) raises -> Self:
        """See `Expr.pow`."""
        return self._apply(col(self._name).pow(exponent))

    def eq_missing(self, other: String) raises -> Self:
        """See `Expr.eq_missing`."""
        return self._apply(col(self._name).eq_missing(other))

    def ne_missing(self, other: String) raises -> Self:
        """See `Expr.ne_missing`."""
        return self._apply(col(self._name).ne_missing(other))

    def eq_missing(self, other: Expr) raises -> Self:
        """See `Expr.eq_missing`."""
        return self._apply(col(self._name).eq_missing(other))

    def ne_missing(self, other: Expr) raises -> Self:
        """See `Expr.ne_missing`."""
        return self._apply(col(self._name).ne_missing(other))

    def log10(self) raises -> Self:
        """See `Expr.log10`."""
        return self._apply(col(self._name).log10())

    def log1p(self) raises -> Self:
        """See `Expr.log1p`."""
        return self._apply(col(self._name).log1p())

    def sign(self) raises -> Self:
        """See `Expr.sign`."""
        return self._apply(col(self._name).sign())

    def cbrt(self) raises -> Self:
        """See `Expr.cbrt`."""
        return self._apply(col(self._name).cbrt())

    def truncate(self) raises -> Self:
        """See `Expr.truncate`."""
        return self._apply(col(self._name).truncate())

    def tan(self) raises -> Self:
        """See `Expr.tan`."""
        return self._apply(col(self._name).tan())

    def cot(self) raises -> Self:
        """See `Expr.cot`."""
        return self._apply(col(self._name).cot())

    def arcsin(self) raises -> Self:
        """See `Expr.arcsin`."""
        return self._apply(col(self._name).arcsin())

    def arccos(self) raises -> Self:
        """See `Expr.arccos`."""
        return self._apply(col(self._name).arccos())

    def arctan(self) raises -> Self:
        """See `Expr.arctan`."""
        return self._apply(col(self._name).arctan())

    def sinh(self) raises -> Self:
        """See `Expr.sinh`."""
        return self._apply(col(self._name).sinh())

    def cosh(self) raises -> Self:
        """See `Expr.cosh`."""
        return self._apply(col(self._name).cosh())

    def tanh(self) raises -> Self:
        """See `Expr.tanh`."""
        return self._apply(col(self._name).tanh())

    def arcsinh(self) raises -> Self:
        """See `Expr.arcsinh`."""
        return self._apply(col(self._name).arcsinh())

    def arccosh(self) raises -> Self:
        """See `Expr.arccosh`."""
        return self._apply(col(self._name).arccosh())

    def arctanh(self) raises -> Self:
        """See `Expr.arctanh`."""
        return self._apply(col(self._name).arctanh())

    def degrees(self) raises -> Self:
        """See `Expr.degrees`."""
        return self._apply(col(self._name).degrees())

    def radians(self) raises -> Self:
        """See `Expr.radians`."""
        return self._apply(col(self._name).radians())

    def clip_min(self, lower: Expr) raises -> Self:
        """See `Expr.clip_min`."""
        return self._apply(col(self._name).clip_min(lower))

    def clip_max(self, upper: Expr) raises -> Self:
        """See `Expr.clip_max`."""
        return self._apply(col(self._name).clip_max(upper))

    def is_not_nan(self) raises -> Self:
        """See `Expr.is_not_nan`."""
        return self._apply(col(self._name).is_not_nan())

    def is_infinite(self) raises -> Self:
        """See `Expr.is_infinite`."""
        return self._apply(col(self._name).is_infinite())

    def replace(self, old: List[Expr], new: List[Expr]) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(old, new))

    def replace(self, old: List[String], new: List[String]) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(old, new))

    def replace(self, old: Expr, new: Expr) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(old, new))

    def replace(self, old: String, new: String) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(old, new))

    def replace(self, old: List[Expr], new: Expr) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(old, new))

    def replace(self, old: List[String], new: String) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(old, new))

    def replace(self, mapping: Dict[String, String]) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(mapping))

    def replace(self, mapping: Dict[Int, Int]) raises -> Self:
        """See `Expr.replace`."""
        return self._apply(col(self._name).replace(mapping))

    def gather(self, indices: List[Int]) raises -> Self:
        """See `Expr.gather`."""
        return self._apply(col(self._name).gather(indices))

    def gather(self, indices: Expr) raises -> Self:
        """See `Expr.gather`."""
        return self._apply(col(self._name).gather(indices))

    def explode(
        self,
        *,
        empty_as_null: Bool = False,
        keep_nulls: Bool = True,
    ) raises -> Self:
        """See `Expr.explode`."""
        return self._apply(
            col(self._name).explode(
                empty_as_null=empty_as_null, keep_nulls=keep_nulls
            )
        )

    def unique_counts(self) raises -> Self:
        """See `Expr.unique_counts`."""
        return self._apply(col(self._name).unique_counts())

    def top_k(self, k: Int = 5) raises -> Self:
        """See `Expr.top_k`."""
        return self._apply(col(self._name).top_k(k))

    def bottom_k(self, k: Int = 5) raises -> Self:
        """See `Expr.bottom_k`."""
        return self._apply(col(self._name).bottom_k(k))

    def drop_nans(self) raises -> Self:
        """See `Expr.drop_nans`."""
        return self._apply(col(self._name).drop_nans())

    def pct_change(self, n: Int = 1) raises -> Self:
        """See `Expr.pct_change`."""
        return self._apply(col(self._name).pct_change(n))

    def rolling_min(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) raises -> Self:
        """See `Expr.rolling_min`."""
        return self._apply(
            col(self._name).rolling_min(
                window_size, min_samples, center=center, weights=weights
            )
        )

    def rolling_max(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) raises -> Self:
        """See `Expr.rolling_max`."""
        return self._apply(
            col(self._name).rolling_max(
                window_size, min_samples, center=center, weights=weights
            )
        )

    def rolling_map(
        self,
        function: RollingFunction,
        window_size: Int,
        weights: List[Float64] = List[Float64](),
        *,
        min_samples: Int = -1,
        center: Bool = False,
    ) raises -> Self:
        """See `Expr.rolling_map`."""
        return self._apply(
            col(self._name).rolling_map(
                function,
                window_size,
                weights,
                min_samples=min_samples,
                center=center,
            )
        )

    def rolling_median(
        self,
        window_size: Int,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) raises -> Self:
        """See `Expr.rolling_median`."""
        return self._apply(
            col(self._name).rolling_median(
                window_size, min_samples, center=center, weights=weights
            )
        )

    def rolling_quantile(
        self,
        quantile: Float64,
        interpolation: String = "nearest",
        window_size: Int = 2,
        min_samples: Int = -1,
        *,
        center: Bool = False,
        weights: List[Float64] = List[Float64](),
    ) raises -> Self:
        """See `Expr.rolling_quantile`."""
        return self._apply(
            col(self._name).rolling_quantile(
                quantile,
                interpolation,
                window_size,
                min_samples,
                center=center,
                weights=weights,
            )
        )

    def rolling_skew(
        self,
        window_size: Int,
        *,
        bias: Bool = True,
        min_samples: Int = -1,
        center: Bool = False,
    ) raises -> Self:
        """See `Expr.rolling_skew`."""
        return self._apply(
            col(self._name).rolling_skew(
                window_size, bias=bias, min_samples=min_samples, center=center
            )
        )

    def rolling_kurtosis(
        self,
        window_size: Int,
        *,
        fisher: Bool = True,
        bias: Bool = True,
        min_samples: Int = -1,
        center: Bool = False,
    ) raises -> Self:
        """See `Expr.rolling_kurtosis`."""
        return self._apply(
            col(self._name).rolling_kurtosis(
                window_size,
                fisher=fisher,
                bias=bias,
                min_samples=min_samples,
                center=center,
            )
        )

    def rolling_rank(
        self,
        window_size: Int,
        method: String = "average",
        *,
        seed: Optional[Int] = None,
        min_samples: Int = -1,
        center: Bool = False,
    ) raises -> Self:
        """See `Expr.rolling_rank`."""
        return self._apply(
            col(self._name).rolling_rank(
                window_size,
                method,
                seed=seed,
                min_samples=min_samples,
                center=center,
            )
        )

    def ewm_var(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        adjust: Bool = True,
        bias: Bool = False,
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.ewm_var`."""
        return self._apply(
            col(self._name).ewm_var(
                com=com,
                span=span,
                half_life=half_life,
                alpha=alpha,
                adjust=adjust,
                bias=bias,
                min_samples=min_samples,
                ignore_nulls=ignore_nulls,
            )
        )

    def ewm_std(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        adjust: Bool = True,
        bias: Bool = False,
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.ewm_std`."""
        return self._apply(
            col(self._name).ewm_std(
                com=com,
                span=span,
                half_life=half_life,
                alpha=alpha,
                adjust=adjust,
                bias=bias,
                min_samples=min_samples,
                ignore_nulls=ignore_nulls,
            )
        )

    def ewm_sum(
        self,
        *,
        com: Float64 = Float64(FloatLiteral.nan),
        span: Float64 = Float64(FloatLiteral.nan),
        half_life: Float64 = Float64(FloatLiteral.nan),
        alpha: Float64 = Float64(FloatLiteral.nan),
        min_samples: Int = 1,
        ignore_nulls: Bool = False,
    ) raises -> Self:
        """See `Expr.ewm_sum`."""
        return self._apply(
            col(self._name).ewm_sum(
                com=com,
                span=span,
                half_life=half_life,
                alpha=alpha,
                min_samples=min_samples,
                ignore_nulls=ignore_nulls,
            )
        )

    def forward_fill(self, limit: Int = -1) raises -> Self:
        """See `Expr.forward_fill`."""
        return self._apply(col(self._name).forward_fill(limit))

    def backward_fill(self, limit: Int = -1) raises -> Self:
        """See `Expr.backward_fill`."""
        return self._apply(col(self._name).backward_fill(limit))

    def interpolate(self, method: String = "linear") raises -> Self:
        """See `Expr.interpolate`."""
        return self._apply(col(self._name).interpolate(method))

    def cut(
        self,
        breaks: List[Float64],
        labels: List[String] = List[String](),
        left_closed: Bool = False,
        include_breaks: Bool = False,
    ) raises -> Self:
        """See `Expr.cut`."""
        return self._apply(
            col(self._name).cut(breaks, labels, left_closed, include_breaks)
        )

    def bin_intervals(
        self,
        intervals: List[Float64],
        *,
        labels: List[String],
        right_closed: Bool = False,
    ) raises -> Self:
        """See `Expr.bin_intervals`."""
        return self._apply(
            col(self._name).bin_intervals(
                intervals, labels=labels, right_closed=right_closed
            )
        )

    def bin_intervals(
        self,
        intervals: List[Float64],
        *,
        labels: Bool,
        right_closed: Bool = False,
    ) raises -> Self:
        """See `Expr.bin_intervals`: UInt32 bin numbers with
        `labels=False`."""
        return self._apply(
            col(self._name).bin_intervals(
                intervals, labels=labels, right_closed=right_closed
            )
        )

    def hist(
        self, bins: List[Float64], *, include_breakpoint: Bool = True
    ) raises -> DataFrame:
        """Counts per bin as a frame, empty bins included: a `breakpoint`
        column (each bin's upper edge) and a UInt32 `count` column, or
        `count` alone without `include_breakpoint`. Bins as in
        `Expr.hist`."""
        return Self._hist_frame(
            self._apply(
                col(self._name).hist(
                    bins, include_breakpoint=include_breakpoint
                )
            ),
            include_breakpoint,
        )

    def hist(
        self, *, bin_count: Int = 10, include_breakpoint: Bool = True
    ) raises -> DataFrame:
        """`hist` over `bin_count` equal-width bins; see `Expr.hist`."""
        return Self._hist_frame(
            self._apply(
                col(self._name).hist(
                    bin_count=bin_count, include_breakpoint=include_breakpoint
                )
            ),
            include_breakpoint,
        )

    @staticmethod
    def _hist_frame(
        counted: Series, include_breakpoint: Bool
    ) raises -> DataFrame:
        if not include_breakpoint:
            return DataFrame([counted.rename("count")])
        var fields = counted.struct_column()
        return DataFrame([fields.field(0), fields.field(1)])

    def qcut(
        self,
        quantiles: List[Float64],
        labels: List[String] = List[String](),
        left_closed: Bool = False,
        include_breaks: Bool = False,
        allow_duplicates: Bool = False,
    ) raises -> Self:
        """See `Expr.qcut`."""
        return self._apply(
            col(self._name).qcut(
                quantiles, labels, left_closed, include_breaks, allow_duplicates
            )
        )

    def implode(self) raises -> Self:
        """See `Expr.implode`."""
        return self._apply(col(self._name).implode())

    @staticmethod
    def from_arrow(
        name: String,
        mut array: ArrowArray,
        mut schema: ArrowSchema,
        *,
        copy: Bool = True,
    ) raises -> Self:
        """An exported Arrow array as a series named `name`; see
        `import_arrow_series`. Both structs are released, even on errors."""
        from .io.arrow import import_arrow_series

        return import_arrow_series(array, schema, copy=copy).rename(name)

    def to_arrow(self, mut array: ArrowArray, mut schema: ArrowSchema) raises:
        """Export as an Arrow C Data Interface array; see
        `export_arrow_series`. The consumer owns both structs afterwards and
        must call each `release` once."""
        from .io.arrow import export_arrow_series

        export_arrow_series(self, array, schema)

    def to_list(self) raises -> List[AnyValue]:
        var values = List[AnyValue](capacity=len(self))
        for i in range(len(self)):
            values.append(self.get(i))
        return values^

    def int64(self) raises -> Column[Int64]:
        """Return an owned typed copy, raising on a dtype mismatch."""
        if self.is_chunked():
            return self.rechunk().int64()
        if not self._data.isa[Column[Int64]]():
            raise Error("Expected int64 column")
        return self._data[Column[Int64]].copy()

    def float64(self) raises -> Column[Float64]:
        """Return an owned typed copy, raising on a dtype mismatch."""
        if self.is_chunked():
            return self.rechunk().float64()
        if not self._data.isa[Column[Float64]]():
            raise Error("Expected float64 column")
        return self._data[Column[Float64]].copy()

    def _residence(self) -> String:
        """`backend:ordinal` of the device holding this series' values, or
        empty when they are on the host (or the series is chunked)."""
        if self.is_chunked():
            return String()
        comptime for i in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[i]
            if self._data.isa[Column[Scalar[D]]]():
                var held = self._data[Column[Scalar[D]]]._data.residence()
                if not held:
                    return String()
                return (
                    held.value()[].backend + ":" + String(held.value()[].device)
                )
        return String()

    def _copy_to_host(self) raises:
        """Copy any of this series' buffers that live in an accelerator's
        memory to the host now (`_Buffer.copy_to_host`), so later reads
        need no copy and a failed copy raises here. Backends produce device
        buffers for numeric and Bool columns."""
        if self.is_chunked():
            for part in self.chunks():
                part._copy_to_host()
            return
        comptime for i in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[i]
            if self._data.isa[Column[Scalar[D]]]():
                ref column = self._data[Column[Scalar[D]]]
                column._data.copy_to_host()
                column._bits.copy_to_host()
                return
        if self._data.isa[Column[Int128]]():
            ref column = self._data[Column[Int128]]
            column._data.copy_to_host()
            column._bits.copy_to_host()
        elif self._data.isa[BoolColumn]():
            ref column = self._data[BoolColumn]
            column._data.copy_to_host()
            column._bits.copy_to_host()

    def numeric[D: DType](self) raises -> Column[Scalar[D]]:
        """The (shared, immutable) column as Scalar[D], raising on a dtype
        mismatch. Temporal columns read as their Int64 storage."""
        if self.is_chunked():
            return self.rechunk().numeric[D]()
        if not self._data.isa[Column[Scalar[D]]]():
            raise Error("Expected " + String(D) + " column")
        return self._data[Column[Scalar[D]]].copy()

    def int8(self) raises -> Column[Int8]:
        return self.numeric[DType.int8]()

    def int16(self) raises -> Column[Int16]:
        return self.numeric[DType.int16]()

    def int32(self) raises -> Column[Int32]:
        return self.numeric[DType.int32]()

    def uint8(self) raises -> Column[UInt8]:
        return self.numeric[DType.uint8]()

    def uint16(self) raises -> Column[UInt16]:
        return self.numeric[DType.uint16]()

    def uint32(self) raises -> Column[UInt32]:
        return self.numeric[DType.uint32]()

    def uint64(self) raises -> Column[UInt64]:
        return self.numeric[DType.uint64]()

    def float32(self) raises -> Column[Float32]:
        return self.numeric[DType.float32]()

    def float16(self) raises -> Column[Float16]:
        return self.numeric[DType.float16]()

    def int128(self) raises -> Column[Int128]:
        return self.numeric[DType.int128]()

    def uint128(self) raises -> Column[UInt128]:
        return self.numeric[DType.uint128]()

    def bool(self) raises -> BoolColumn:
        """Return an owned typed copy, raising on a dtype mismatch."""
        if self.is_chunked():
            return self.rechunk().bool()
        if not self._data.isa[BoolColumn]():
            raise Error("Expected bool column")
        return self._data[BoolColumn].copy()

    def string(self) raises -> StringColumn:
        """Return the (shared, immutable) column, raising on a dtype mismatch."""
        if self.is_chunked():
            return self.rechunk().string()
        if not self._data.isa[StringColumn]():
            raise Error("Expected string column")
        return self._data[StringColumn].copy()

    def list_column(self) raises -> ListColumn:
        """The (shared, immutable) list column, raising on a dtype mismatch."""
        if self.is_chunked():
            return self.rechunk().list_column()
        if not self._data.isa[ListColumn]():
            raise Error("Expected list column, found " + self._dtype.name())
        return self._data[ListColumn].copy()

    def struct_column(self) raises -> StructColumn:
        """The (shared, immutable) struct column, raising on a mismatch."""
        if self.is_chunked():
            return self.rechunk().struct_column()
        if not self._data.isa[StructColumn]():
            raise Error("Expected struct column, found " + self._dtype.name())
        return self._data[StructColumn].copy()

    def take(self, indices: List[Int]) raises -> Self:
        if self.is_constant():
            for index in indices:
                if index < 0 or index >= len(self):
                    raise Error("Column index out of bounds")
            return self._constant_resized(len(indices))
        if self.is_chunked():
            if len(indices) * 8 < len(self):
                return self._take_from_chunks(indices)
            return self.rechunk().take(indices)
        var result = self._take_storage(indices)
        result._dtype = self._dtype
        result._field_metadata = self._field_metadata
        return result^

    def _take_from_chunks(self, indices: List[Int]) raises -> Self:
        """A few rows of a chunked column without rechunking it: each chunk
        gathers its own rows, then one small take restores the order."""
        ref chunks = self._chunked.value()[]
        var count = len(chunks.ends)
        var local = List[List[Int]](length=count, fill=List[Int]())
        var home = List[Int](capacity=len(indices))
        var slot = List[Int](capacity=len(indices))
        for index in indices:
            if index < 0 or index >= len(self):
                raise Error("Column index out of bounds")
            var lo = 0
            var hi = count
            while lo < hi:
                var mid = (lo + hi) // 2
                if index < chunks.ends[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            var start = 0 if lo == 0 else chunks.ends[lo - 1]
            home.append(lo)
            slot.append(len(local[lo]))
            local[lo].append(index - start)
        var parts = List[Self]()
        var offsets = List[Int](length=count, fill=0)
        var total = 0
        for c in range(count):
            offsets[c] = total
            if len(local[c]) == 0:
                continue
            var part = Self(
                self._name,
                chunks.arrays[c].copy(),
                self._dtype,
                self._field_metadata,
            )
            parts.append(part.take(local[c]))
            total += len(local[c])
        if len(parts) == 0:
            return self.slice(0, 0).rechunk()
        var gathered = (
            parts[0].copy() if len(parts)
            == 1 else Self._from_chunks(parts).rechunk()
        )
        var order = List[Int](capacity=len(indices))
        for k in range(len(indices)):
            order.append(offsets[home[k]] + slot[k])
        return gathered.take(order)

    def _take_range(
        self,
        indices: List[Int],
        first: Int,
        last: Int,
        base: Int,
        shared: Optional[ArcPointer[List[Int]]] = None,
    ) raises -> Optional[Self]:
        """Rows indices[first:last] minus `base`, through the bulk gathers
        (#328), or None for storage without one. A physical chunk of a
        larger column uses it to read its share of shared filter indices
        without copying them."""
        if self.is_constant():
            return self._constant_resized(last - first)
        comptime for i in range(len(SCALAR_DTYPES)):
            comptime D = SCALAR_DTYPES[i]
            if self._data.isa[Column[Scalar[D]]]():
                var result = Self._wrap(
                    self._name,
                    gather_scalars[D](
                        self._data[Column[Scalar[D]]],
                        indices,
                        False,
                        first,
                        last,
                        base,
                    ),
                )
                result._dtype = self._dtype
                result._field_metadata = self._field_metadata
                return result^
        if self._data.isa[StringColumn]():
            ref strings = self._data[StringColumn]
            if not strings._is_view_storage():
                var result = Self(
                    self._name,
                    strings._gather_views(
                        indices, first, last, False, base, shared
                    ),
                )
                result._dtype = self._dtype
                result._field_metadata = self._field_metadata
                return result^
        return None

    def _take_storage(self, indices: List[Int]) raises -> Self:
        comptime for i in range(len(SCALAR_DTYPES)):
            comptime D = SCALAR_DTYPES[i]
            if self._data.isa[Column[Scalar[D]]]():
                return Self._wrap(
                    self._name,
                    gather_scalars[D](
                        self._data[Column[Scalar[D]]], indices, False
                    ),
                )
        if self._data.isa[BoolColumn]():
            return Self(self._name, self._data[BoolColumn].take(indices))
        if self._data.isa[ListColumn]():
            return self._same_lists(self._data[ListColumn].take(indices))
        if self._data.isa[StructColumn]():
            return Self(self._name, self._data[StructColumn].take(indices))
        return Self(self._name, self._data[StringColumn].take(indices))

    def take_or_null(self, indices: List[Int]) raises -> Self:
        if self.is_chunked():
            return self.rechunk().take_or_null(indices)
        var result = self._take_or_null_storage(indices)
        result._dtype = self._dtype
        result._field_metadata = self._field_metadata
        return result^

    def _take_or_null_storage(self, indices: List[Int]) raises -> Self:
        comptime for i in range(len(SCALAR_DTYPES)):
            comptime D = SCALAR_DTYPES[i]
            if self._data.isa[Column[Scalar[D]]]():
                return Self._wrap(
                    self._name,
                    gather_scalars[D](
                        self._data[Column[Scalar[D]]], indices, True
                    ),
                )
        if self._data.isa[BoolColumn]():
            return Self(
                self._name,
                self._data[BoolColumn].take_or_null(indices, False),
            )
        if self._data.isa[ListColumn]():
            return self._same_lists(
                self._data[ListColumn].take_or_null(indices)
            )
        if self._data.isa[StructColumn]():
            return Self(
                self._name, self._data[StructColumn].take_or_null(indices)
            )
        return Self(
            self._name,
            self._data[StringColumn].take_or_null(indices, String("")),
        )

    def arg_sort(
        self, descending: Bool = False, nulls_last: Bool = True
    ) raises -> List[Int]:
        """Stable sort order (`dataframe.sorting`, keeping input order
        among equal values)."""
        from dataframe.sorting.sort import sort_rows

        return sort_rows(
            [self.copy()], [descending], [nulls_last], maintain_order=True
        )

    def _sort_ranks(
        self, descending: Bool, nulls_last: Bool
    ) raises -> List[Int]:
        """Dense per-row ranks encoding direction, NaN, and null placement.

        NaN is the largest value. Ascending, numbers rank 0..d-1 and NaN
        ranks d; descending, NaN ranks 0 and
        numbers rank d..1. Null ranks -1 or d + 1 in either direction.
        """
        if self.is_chunked():
            return self.rechunk()._sort_ranks(descending, nulls_last)
        if self._dtype.is_nested():
            raise Error("cannot sort by a " + self._dtype.name() + " column")
        var n = len(self)
        var ranks = List[Int](length=n, fill=0)
        var valid = List[Bool](length=n, fill=False)
        var nan = List[Bool](length=n, fill=False)
        var distinct: Int
        distinct = -1
        comptime for k in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[k]
            if self._data.isa[Column[Scalar[D]]]():
                ref column = self._data[Column[Scalar[D]]]
                var usable = List[Bool](length=n, fill=False)
                for i in range(n):
                    valid[i] = column._valid(i)
                    var x = column._get(i)
                    nan[i] = valid[i] and x != x
                    usable[i] = valid[i] and not nan[i]
                distinct = _dense_ranks(column.to_list(), usable, ranks)
        if self._data.isa[Column[Int128]]():
            ref column = self._data[Column[Int128]]
            for i in range(n):
                valid[i] = column._valid(i)
            distinct = _dense_ranks(column.to_list(), valid, ranks)
        if distinct >= 0:
            pass
        elif self._data.isa[BoolColumn]():
            ref column = self._data[BoolColumn]
            for i in range(n):
                valid[i] = column._valid(i)
                ranks[i] = Int(column._get(i))
            distinct = 2
        else:
            ref column = self._data[StringColumn]
            for i in range(n):
                valid[i] = column._valid(i)
            distinct = _dense_string_ranks(column, valid, ranks)
        var null_rank = distinct + 1 if nulls_last else -1
        var nan_rank = 0 if descending else distinct
        for i in range(n):
            if not valid[i]:
                ranks[i] = null_rank
            elif nan[i]:
                ranks[i] = nan_rank
            elif descending:
                ranks[i] = distinct - ranks[i]
        return ranks^

    def slice(self, offset: Int, length: Int) raises -> Self:
        if self.is_chunked():
            if (
                offset < 0
                or length < 0
                or offset > len(self)
                or length > len(self) - offset
            ):
                raise Error("Invalid column slice")
            ref chunks = self._chunked.value()[]
            if length == 0:
                var empty = Self(
                    self._name,
                    chunks.arrays[0].copy(),
                    self._dtype,
                    self._field_metadata,
                )
                return empty.slice(0, 0)
            # Expression batches are usually within one chunk. Locate the
            # first overlapping array from cumulative ends instead of making
            # a List of every chunk for each batch.
            var lo = 0
            var hi = len(chunks.ends)
            while lo < hi:
                var mid = lo + (hi - lo) // 2
                if offset < chunks.ends[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            var start = 0 if lo == 0 else chunks.ends[lo - 1]
            var stop = chunks.ends[lo]
            var end = offset + length
            var first = Self(
                self._name,
                chunks.arrays[lo].copy(),
                self._dtype,
                self._field_metadata,
            )
            if end <= stop:
                return first.slice(offset - start, length)
            var parts = List[Self]()
            parts.append(first.slice(offset - start, stop - offset))
            lo += 1
            while lo < len(chunks.ends) and stop < end:
                start = stop
                stop = chunks.ends[lo]
                var part = Self(
                    self._name,
                    chunks.arrays[lo].copy(),
                    self._dtype,
                    self._field_metadata,
                )
                parts.append(part.slice(0, min(end, stop) - start))
                lo += 1
            return Self._from_chunks(parts)
        if (
            offset < 0
            or length < 0
            or offset > len(self)
            or length > len(self) - offset
        ):
            raise Error("Invalid column slice")
        if length != len(self) and self.is_constant():
            # The value over fewer rows: a reader of the window writes out
            # only its own rows.
            return self._constant_resized(length)
        # A fixed-width or Boolean window: one copy of the series, its
        # window moved in place (no new series, type or metadata built).
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                var window = self.copy()
                ref column = window._data[Column[E]]
                column._offset += offset
                column._length = length
                return window^
        if self._data.isa[BoolColumn]():
            var window = self.copy()
            ref bools = window._data[BoolColumn]
            bools._offset += offset
            bools._length = length
            return window^
        var result = self._slice_storage(offset, length)
        result._dtype = self._dtype
        result._field_metadata = self._field_metadata
        return result^

    def _slice_validated(self, offset: Int, length: Int) -> Self:
        """Slice a range already checked against this series' length.

        Iterators have StopIteration as their only error type. Their
        ranges are valid by construction, and immutable chunks already
        share dtype and metadata, so no fallible validation is needed.
        """
        assert offset >= 0 and length >= 0 and offset <= len(self) - length
        if length != len(self) and self.is_constant():
            return self._constant_resized(length)
        if self.is_chunked():
            ref source = self._chunked.value()[]
            if length == 0:
                var first = Self(
                    self._name,
                    source.arrays[0].copy(),
                    self._dtype,
                    self._field_metadata,
                )
                return first._slice_validated(0, 0)
            var lo = 0
            var hi = len(source.ends)
            while lo < hi:
                var mid = lo + (hi - lo) // 2
                if offset < source.ends[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            var arrays = List[Storage]()
            var ends = List[Int]()
            var total = 0
            var end = offset + length
            while lo < len(source.arrays):
                var start = 0 if lo == 0 else source.ends[lo - 1]
                if start >= end:
                    break
                var first = max(offset, start)
                var last = min(end, source.ends[lo])
                var part = Self(
                    self._name,
                    source.arrays[lo].copy(),
                    self._dtype,
                    self._field_metadata,
                )
                var window = part._slice_validated(first - start, last - first)
                arrays.append(window._data.copy())
                total += last - first
                ends.append(total)
                lo += 1
            var result = self.copy()
            result._data = arrays[0].copy()
            result._chunked = None
            if len(arrays) > 1:
                result._chunked = ArcPointer(_SeriesChunks(arrays^, ends^))
            return result^
        var result = self.copy()
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if result._data.isa[Column[E]]():
                ref column = result._data[Column[E]]
                column._offset += offset
                column._length = length
                return result^
        if result._data.isa[BoolColumn]():
            ref column = result._data[BoolColumn]
            column._offset += offset
            column._length = length
            return result^
        if result._data.isa[StringColumn]():
            ref column = result._data[StringColumn]
            column._offset += offset
            column._length = length
            return result^
        if result._data.isa[ListColumn]():
            ref column = result._data[ListColumn]
            column._offset += offset
            column._length = length
            return result^
        if result._data.isa[StructColumn]():
            ref column = result._data[StructColumn]
            column._offset += offset
            column._length = length
            return result^
        return result^

    def _slice_storage(self, offset: Int, length: Int) raises -> Self:
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                return Self._wrap(
                    self._name, self._data[Column[E]].slice(offset, length)
                )
        if self._data.isa[BoolColumn]():
            return Self(
                self._name, self._data[BoolColumn].slice(offset, length)
            )
        if self._data.isa[ListColumn]():
            return self._same_lists(
                self._data[ListColumn].slice(offset, length)
            )
        if self._data.isa[StructColumn]():
            return Self(
                self._name, self._data[StructColumn].slice(offset, length)
            )
        return Self(self._name, self._data[StringColumn].slice(offset, length))

    def _same_lists(self, var column: ListColumn) -> Self:
        """Rows of this list or array column, as a column of the same
        name and logical type (an array keeps its width)."""
        var result = Self(self._name, column^)
        result._dtype = self._dtype
        return result^

    def _broadcast(self, length: Int) raises -> Self:
        if self.is_chunked():
            return self.rechunk()._broadcast(length)
        var result = self._broadcast_storage(length)
        result._dtype = self._dtype
        result._field_metadata = self._field_metadata
        return result^

    def _broadcast_storage(self, length: Int) raises -> Self:
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                return Self._wrap(
                    self._name, self._data[Column[E]]._broadcast(length)
                )
        if self._data.isa[BoolColumn]():
            return Self(self._name, self._data[BoolColumn]._broadcast(length))
        if self._data.isa[ListColumn]():
            return self._same_lists(self._data[ListColumn]._broadcast(length))
        if self._data.isa[StructColumn]():
            return Self(self._name, self._data[StructColumn]._broadcast(length))
        return Self(self._name, self._data[StringColumn]._broadcast(length))

    @staticmethod
    def full_null(var name: String, dtype: String, length: Int) raises -> Self:
        return Self.full_null(name^, DataType.parse(dtype), length)

    @staticmethod
    def full_null(
        var name: String, dtype: DataType, length: Int
    ) raises -> Self:
        """A column of `length` nulls with the requested dtype."""
        if dtype == DataType.NULL:
            return Self(name^, Column[Int8]._nulls(length, 0)).with_dtype(dtype)
        if dtype.is_categorical():
            var target = dtype.copy()
            if not target.has_dictionary():
                target = DataType.categorical(CategoricalDictionary())
            comptime for k in range(len(CODE_DTYPES)):
                comptime C = CODE_DTYPES[k]
                if target.code_type() == DataType.of(C):
                    return Self(
                        name^, Column[Scalar[C]]._nulls(length, 0)
                    ).with_dtype(target)
        if dtype.is_temporal():
            return Self(name^, Column[Int64]._nulls(length, 0)).with_dtype(
                dtype
            )
        if dtype.is_decimal():
            var width = dtype.decimal_width()
            if width == 64:
                return Self(name^, Column[Int64]._nulls(length, 0)).with_dtype(
                    dtype
                )
            if width == 32:
                return Self(name^, Column[Int32]._nulls(length, 0)).with_dtype(
                    dtype
                )
            return Self(name^, Column[Int128]._nulls(length, 0)).with_dtype(
                dtype
            )
        comptime for D in SCALAR_DTYPES:
            if dtype == DataType.of(D):
                return Self(name^, Column[Scalar[D]]._nulls(length, 0))
        if dtype == DataType.BOOL:
            return Self(name^, BoolColumn._nulls(length, False))
        if dtype.is_list():
            return Self(name^, ListColumn._nulls(length, dtype.inner()))
        if dtype.is_array():
            return Self(
                name^, ListColumn._nulls(length, dtype.inner())
            ).with_dtype(dtype)
        if dtype.is_struct():
            return Self(name^, StructColumn._nulls(length, dtype))
        var strings = Self(name^, StringColumn._nulls(length))
        if dtype._is_bytes():
            strings._dtype = dtype
        return strings^

    def append(self, other: Self) raises -> Self:
        """Return a new series with other's rows after this one's."""
        if self.dtype() != other.dtype():
            raise Error(
                "Cannot append "
                + other.dtype().name()
                + " to "
                + self.dtype().name()
                + " series '"
                + self._name
                + "'"
            )
        return Self._from_chunks([self.copy(), other.copy()])

    def reverse(self) raises -> Self:
        var indices = List[Int](capacity=len(self))
        for i in range(len(self)):
            indices.append(len(self) - 1 - i)
        return self.take(indices)

    def _retained_buffers(self, mut usage: RetainedBuffers):
        """Visit complete retained allocations, including slices and caches."""
        _dtype_retained_buffers(self._dtype, usage)
        if self._field_metadata:
            usage.list(self._field_metadata.value()[])
        if self._chunked:
            ref chunks = self._chunked.value()[]
            if usage.visit(Int(Pointer(to=chunks))):
                usage.list(chunks.arrays)
                usage.list(chunks.ends)
                for array in chunks.arrays:
                    _storage_retained_buffers(array, usage)
                # Acquire the published cache exactly as the readers do.
                if chunks.cache[].state.load() == 2:
                    _storage_retained_buffers(
                        chunks.cache[].merged.value(), usage
                    )
                var translation = chunks.cache[].translation()
                if translation:
                    ref saved = translation.value()[]
                    usage.list(saved.mapping[].ends)
                    usage.list(saved.mapping[].descriptors)
                    usage.list(saved.mapping[].values)
                    usage.list(saved.sources)
                    _dtype_retained_buffers(saved.dtype, usage)
                    for snapshot in saved.sources:
                        usage.buffer(snapshot.bytes)
                        usage.buffer(snapshot.offsets)
        _storage_retained_buffers(self._data, usage)

    def _text_bytes(self) -> Int:
        """Bytes of text this column holds, or 0 when it holds none."""
        if self.is_chunked():
            var total = 0
            for chunk in self.chunks():
                total += chunk._text_bytes()
            return total
        if self._data.isa[StringColumn]():
            return self._data[StringColumn]._value_bytes()
        return 0

    def _reserve_rows(mut self, rows: Int, text_bytes: Int) raises:
        """Size this column for a known final height before appending."""
        if self.is_chunked():
            self = self.rechunk()
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                self._data[Column[E]]._reserve_rows(rows, text_bytes)
        if self._data.isa[BoolColumn]():
            self._data[BoolColumn]._reserve_rows(rows, text_bytes)
        if self._data.isa[StringColumn]():
            self._data[StringColumn]._reserve_rows(rows, text_bytes)

    def _check_metadata(self, other: Self) raises:
        """Concatenation requires identical packed Arrow field metadata."""
        var a = self._field_metadata
        var b = other._field_metadata
        # Geometry already encodes its known extension contract in the dtype.
        # Compare application metadata separately so native and imported columns
        # with the same logical geometry type can be concatenated.
        if self.dtype().is_geometry() and self.dtype() == other.dtype():
            a = _without_extensions(a)
            b = _without_extensions(b)
        if Bool(a) != Bool(b):
            raise Error("Conflicting Arrow field metadata: " + self._name)
        if a:
            ref left = a.value()[]
            ref right = b.value()[]
            if not _equal_metadata(left, right):
                raise Error("Conflicting Arrow field metadata: " + self._name)

    def _append_series(mut self, other: Self) raises:
        self._check_metadata(other)
        if self.is_chunked():
            self = self.rechunk()
        if other.is_chunked():
            for chunk in other.chunks():
                self._append_series(chunk)
            return
        if self._dtype.physical() != other._dtype.physical():
            raise Error("Cannot append different dtypes")
        comptime for i in range(len(FixedElements.Ts)):
            comptime E: Copyable & Deinitable = FixedElements.Ts[i]
            if self._data.isa[Column[E]]():
                self._data[Column[E]]._append_column(other._data[Column[E]])
        if self._data.isa[BoolColumn]():
            self._data[BoolColumn]._append_column(other._data[BoolColumn])
        if self._data.isa[StringColumn]():
            self._data[StringColumn]._append_column(other._data[StringColumn])
        if self._data.isa[ListColumn]():
            self._data = Storage(
                self._data[ListColumn]._append_column(other._data[ListColumn])
            )
        if self._data.isa[StructColumn]():
            self._data = Storage(
                self._data[StructColumn]._append_column(
                    other._data[StructColumn]
                )
            )


@fieldwise_init
struct _RankPair[T: Copyable & Deinitable & Comparable](
    Copyable, Deinitable, Movable
):
    """One usable value and the row it came from, so sorting the values also
    records where each rank belongs."""

    var value: Self.T
    var row: Int


def _dense_ranks[
    T: Copyable & Deinitable & Comparable
](values: List[T], usable: List[Bool], mut ranks: List[Int]) -> Int:
    """Rank usable values densely by sorted order; returns the rank count.

    Sorting (value, row) pairs and then walking them in order assigns every
    rank in one pass. Sorting the values alone loses the rows, which is why
    this used to reduce them to the distinct values and binary-search each
    row back in -- and that search, not the sort, was the dominant cost of a
    sort: 114 ms of the 182 ms spent ranking two key columns of 1M rows.
    `_dense_string_ranks` already ranked by walking a sorted order; this
    brings the numeric path in line, carrying the value alongside the row so
    that comparisons stay contiguous instead of chasing an index.
    """
    var pairs = List[_RankPair[T]](capacity=len(values))
    for i in range(len(values)):
        if usable[i]:
            pairs.append(_RankPair[T](values[i].copy(), i))
    if len(pairs) == 0:
        return 0

    def by_value(a: _RankPair[T], b: _RankPair[T]) -> Bool:
        return a.value < b.value

    sort(pairs, by_value)
    var distinct = 0
    for k in range(len(pairs)):
        if k > 0 and not (pairs[k].value == pairs[k - 1].value):
            distinct += 1
        ranks[pairs[k].row] = distinct
    return distinct + 1


def _dense_string_ranks(
    column: StringColumn, usable: List[Bool], mut ranks: List[Int]
) -> Int:
    """Dense ranks over borrowed UTF-8 slices (byte order = code point order)."""
    var order = List[Int]()
    for i in range(len(column)):
        if usable[i]:
            order.append(i)

    def less(a: Int, b: Int) {imm column} -> Bool:
        return column._get(a) < column._get(b)

    sort(order, less)
    var distinct = 0
    for k in range(len(order)):
        if k > 0 and column._get(order[k]) != column._get(order[k - 1]):
            distinct += 1
        ranks[order[k]] = distinct
    return distinct + 1 if len(order) > 0 else 0


def _rank_less(ranks: List[List[Int]], a: Int, b: Int) -> Bool:
    """Lexicographic rank order with the row index as the final tie-break."""
    if len(ranks) == 1:
        # Sorting by one key is the common case, and a merge calls this once
        # per output row; going through the outer list costs more than the
        # comparison itself.
        ref key = ranks[0]
        if key[a] != key[b]:
            return key[a] < key[b]
        return a < b
    for key in ranks:
        if key[a] != key[b]:
            return key[a] < key[b]
    return a < b


@fieldwise_init
struct _RankOrder(KeyOrder):
    var ranks: List[List[Int]]

    def less(self, a: Int, b: Int) -> Bool:
        return _rank_less(self.ranks, a, b)


def _radix_sort_bucket(
    ranks: List[List[Int]], var rows: List[Int]
) -> List[Int]:
    """Stable LSD radix order within one first-key bucket."""
    var count = len(rows)
    if count < 2:
        return rows^
    var scratch = List[Int](length=count, fill=0)
    var offsets = List[Int](length=256, fill=0)
    # Keep the current key next to each row during every pass. Looking up
    # ranks[word][row] for every histogram/scatter has random access across
    # the full input, even though each bucket fits in a much smaller buffer.
    for word in range(len(ranks) - 1, 0, -1):
        ref source_keys = ranks[word]
        var keys = List[UInt64](capacity=count)
        for row in rows:
            keys.append(UInt64(source_keys[row]) ^ UInt64(0x8000000000000000))
        var scratch_keys = List[UInt64](length=count, fill=0)
        var first = keys[0]
        var changed = UInt64(0)
        for key in keys:
            changed |= first ^ key
        for byte in range(8):
            var shift = UInt64(8 * byte)
            if ((changed >> shift) & UInt64(255)) == 0:
                continue
            for i in range(256):
                offsets[i] = 0
            for key in keys:
                offsets[Int((key >> shift) & UInt64(255))] += 1
            var next = 0
            for i in range(256):
                var size = offsets[i]
                offsets[i] = next
                next += size
            for i in range(count):
                var key = keys[i]
                var digit = Int((key >> shift) & UInt64(255))
                var dest = offsets[digit]
                scratch[dest] = rows[i]
                scratch_keys[dest] = key
                offsets[digit] = dest + 1
            var old_rows = rows^
            rows = scratch^
            scratch = old_rows^
            var old_keys = keys^
            keys = scratch_keys^
            scratch_keys = old_keys^
    return rows^


struct _KeyBucketSortJob(Job):
    """Sort rows that share one first-key rank by the remaining ranks."""

    var ranks: ArcPointer[List[List[Int]]]
    var rows: List[Int]

    def __init__(
        out self,
        ranks: ArcPointer[List[List[Int]]],
        var rows: List[Int],
    ):
        self.ranks = ranks.copy()
        self.rows = rows^

    def run(mut self) raises:
        var shared = self.ranks.copy()
        ref ranks = shared[]
        self.rows = _radix_sort_bucket(ranks, self.rows^)


# Threadripper 3970X, 32 workers, Mojo 1.2. At 100k rows, 64/65/128/256 values all win;
# at 65k, 512 is marginal and 1024 loses. Bound the histogram to 2 KiB
# and amortize each bucket's allocation/job over at least 128 rows (8,192 rows / 64 values still win on M1).
comptime _BUCKET_MAX_VALUES = 256
comptime _BUCKET_MIN_ROWS = 128
# Four wide rank words win at 150-200k, are marginal at 250k, and lose
# at 500k with 16 buckets. Bound the remaining-rank input to 5 MiB for
# more than two remaining words; narrower values can win beyond this,
# but detecting their effective width would add another full scan.
comptime _BUCKET_WIDE_RANK_BYTES = 5 * 1024 * 1024
# Maximum remaining-rank work in one bucket, in average worker shares.
# A 25% hot bucket with 4 words loses at 32 workers but wins at 8 on M1.
comptime _BUCKET_MAX_WORKER_SHARES = 16


def _low_card_first_sort(
    ranks: List[List[Int]], workers: Int = 0
) raises -> List[Int]:
    """Sort independent first-key buckets without global merge rounds."""
    var n = len(ranks[0])
    ref first = ranks[0]
    var low = first[0]
    var high = low
    for value in first:
        low = min(low, value)
        high = max(high, value)
    var span = UInt64(high) - UInt64(low)
    if span >= UInt64(_BUCKET_MAX_VALUES):
        return List[Int]()
    var counts = List[Int](length=Int(span) + 1, fill=0)
    for value in first:
        counts[Int(UInt64(value) - UInt64(low))] += 1
    var occupied = 0
    var largest = 0
    for count in counts:
        occupied += Int(count > 0)
        largest = max(largest, count)
    # One bucket is serial. Four-wide-word sorts with a 25% hot bucket
    # lose already at 100k (6.3 vs 5.5 ms); the two-word case wins there.
    # Scale the allowance with rank work AND available parallelism. The
    # M1's 8-worker merge alternative is slower than buckets at this skew.
    var parallelism = configured_workers() if workers <= 0 else workers
    var balance = max(
        4,
        (
            configured_workers() * (len(ranks) - 1)
            + _BUCKET_MAX_WORKER_SHARES
            - 1
        )
        // _BUCKET_MAX_WORKER_SHARES,
    )
    if (
        occupied < 4
        or occupied > n // _BUCKET_MIN_ROWS
        or largest > n // balance
    ):
        return List[Int]()
    var buckets = List[List[Int]]()
    for count in counts:
        buckets.append(List[Int](capacity=count))
    for row in range(n):
        buckets[Int(UInt64(first[row]) - UInt64(low))].append(row)
    var shared = ArcPointer(ranks.copy())
    var jobs = List[_KeyBucketSortJob]()
    while len(buckets) > 0:
        var rows = buckets.pop(0)
        if len(rows) > 0:
            jobs.append(_KeyBucketSortJob(shared, rows^))
    var pool = Pool(min(parallelism, len(jobs)))
    pool.run(jobs)
    pool.release()
    var order = List[Int](capacity=n)
    for i in range(len(jobs)):
        order.extend(Span(jobs[i].rows))
    return order^


def sort_indices(ranks: List[List[Int]]) raises -> List[Int]:
    """Stable bottom-up mergesort of row indices by lexicographic ranks.

    Large inputs sort one contiguous row range per worker and then merge the
    runs in rounds. Ranges are formed in row order and every merge prefers
    the earlier run on ties, so the result is the same stable order the
    serial sort produces, for any worker count.
    """
    if len(ranks) == 0:
        raise Error("Sorting requires at least one key")
    var n = len(ranks[0])
    var workers = configured_workers()
    if (
        n >= 8192
        and len(ranks) > 1
        and workers > 1
        and (
            len(ranks) <= 3
            or n <= _BUCKET_WIDE_RANK_BYTES // 8 // (len(ranks) - 1)
        )
    ):
        var bucket_order = _low_card_first_sort(ranks, workers)
        if len(bucket_order) == n:
            trace_path("sort.bucket")
            return bucket_order^
    return comparison_arg_sort(_RankOrder(ranks.copy()), n)


struct _MergeScalarsJob[D: DType](Job):
    """Copy output rows [lo, hi) of a merge of chunks from the chunks that
    hold them: values, and validity bits when `bits` is an address (rows
    start at multiples of eight, so no two jobs write one bitmap byte)."""

    var parts: List[Column[Scalar[Self.D]]]
    var starts: List[Int]
    var values: Int
    var bits: Int
    var lo: Int
    var hi: Int

    def __init__(
        out self,
        parts: List[Column[Scalar[Self.D]]],
        starts: List[Int],
        values: Int,
        bits: Int,
        lo: Int,
        hi: Int,
    ):
        self.parts = parts.copy()
        self.starts = starts.copy()
        self.values = values
        self.bits = bits
        self.lo = lo
        self.hi = hi

    def run(mut self) raises:
        var out = Pointer[Scalar[Self.D], MutAnyOrigin](
            unsafe_from_address=self.values
        )
        var bytes = optional_pointer[UInt8](self.bits)
        for p in range(len(self.parts)):
            ref part = self.parts[p]
            var first = self.starts[p]
            var a = max(self.lo, first)
            var b = min(self.hi, first + len(part))
            if a >= b:
                continue
            unsafe_memcpy(
                dest=out.unsafe_offset(a),
                src=part._ptr().unsafe_offset(a - first),
                count=b - a,
            )
            if self.bits == 0:
                continue
            var all_valid = len(part._bits[]) == 0
            for r in range(a, b):
                if all_valid or part._valid(r - first):
                    bytes.unsafe_value().unsafe_offset(r >> 3)[] |= UInt8(
                        1
                    ) << UInt8(r & 7)


struct ChunkMerge(Movable):
    """A chunked fixed-width numeric column made one chunk, by row ranges
    that may each be a task of its own: `of` sets the output up, and
    `copy_rows` fills a range of its rows from the chunks that hold them
    (values, and validity bits when some chunk has a null), and `result`
    hands the merged column out once every range is copied. Ranges start
    at multiples of 64 rows, so no two write one bitmap byte.

    The merge is kept on the chunked column as `Series.rechunk` keeps its
    own (`_MergedCache`): a table's chunks never change, so a later
    gather or build over the same column reads the kept array instead of
    copying every row again, and `of` declines a column that already has
    one."""

    var merged: Series
    var parts: List[Series]
    var starts: List[Int]
    var values: Int
    var bits: Int
    var cache: ArcPointer[_MergedCache]

    def __init__(
        out self,
        var merged: Series,
        var parts: List[Series],
        var starts: List[Int],
        values: Int,
        bits: Int,
        cache: ArcPointer[_MergedCache],
    ):
        self.merged = merged^
        self.parts = parts^
        self.starts = starts^
        self.values = values
        self.bits = bits
        self.cache = cache

    @staticmethod
    def of(column: Series) raises -> Optional[ChunkMerge]:
        """The merge of `column`'s chunks with its rows not yet copied;
        None for an unchunked column, a constant chunk, or a type other
        than fixed-width numbers, and for a column whose merge is already
        kept (`Series.rechunk` takes those, the kept one without a copy)."""
        if not column.is_chunked():
            return None
        var cache = column._chunked.value()[].cache
        if cache[].state.load() == 2:
            return None
        var parts = column.chunks()
        for part in parts:
            if part.is_constant():
                return None
        comptime for d in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[d]
            if parts[0]._data.isa[Column[Scalar[D]]]():
                return Self._of[D](column, parts, cache)
        # decimal128 storage, 16 bytes a row.
        if parts[0]._data.isa[Column[Int128]]():
            return Self._of[DType.int128](column, parts, cache)
        return None

    @staticmethod
    def _of[
        D: DType
    ](
        column: Series, parts: List[Series], cache: ArcPointer[_MergedCache]
    ) raises -> Optional[ChunkMerge]:
        """`of` for chunks whose first holds `D` numbers."""
        var starts = List[Int](capacity=len(parts))
        var total = 0
        var nulls = False
        for part in parts:
            if not part._data.isa[Column[Scalar[D]]]():
                return None
            ref chunk = part._data[Column[Scalar[D]]]
            starts.append(total)
            total += len(chunk)
            nulls = nulls or chunk.null_count() > 0
        # A new copy of the whole column: checked against the
        # memory limit before it is allocated.
        check_memory(total * size_of[Scalar[D]]())
        var values = List[Scalar[D]](unsafe_uninit_length=total)
        var bits = List[UInt8]()
        if nulls:
            bits = List[UInt8](length=(total + 7) // 8, fill=0)
        var merged = Series(
            column._name, Column[Scalar[D]](values=values^, bits=bits^)
        )
        merged._dtype = column._dtype
        merged._field_metadata = column._field_metadata
        # Rows are written through these addresses, into the
        # merged column's own buffers.
        ref out = merged._data[Column[Scalar[D]]]
        var value_address = Int(out._ptr())
        var bit_address = Int(out.unsafe_validity()) if nulls else 0
        return ChunkMerge(
            merged^,
            parts.copy(),
            starts^,
            value_address,
            bit_address,
            cache,
        )

    def result(self) -> Series:
        """The merged column, once every range is copied; kept on the
        chunked column for later merges of it unless another caller kept
        one first."""
        ref kept = self.cache[]
        var empty = Int64(0)
        if kept.state.compare_exchange(empty, 1):
            kept.merged = self.merged._data.copy()
            kept.state.store(2)
        return self.merged.copy()

    def copy_rows(self, lo: Int, hi: Int) raises:
        """Output rows [lo, hi), `lo` a multiple of 64."""
        comptime for d in range(len(NUMERIC_DTYPES)):
            comptime D = NUMERIC_DTYPES[d]
            if self.parts[0]._data.isa[Column[Scalar[D]]]():
                self._copy_rows[D](lo, hi)
                return
        if self.parts[0]._data.isa[Column[Int128]]():
            self._copy_rows[DType.int128](lo, hi)

    def _copy_rows[D: DType](self, lo: Int, hi: Int) raises:
        var columns = List[Column[Scalar[D]]](capacity=len(self.parts))
        for part in self.parts:
            columns.append(part._data[Column[Scalar[D]]].copy())
        var job = _MergeScalarsJob[D](
            columns, self.starts, self.values, self.bits, lo, hi
        )
        job.run()


def rechunk_here(series: Series) raises -> Series:
    """`series` in one chunk (`Series.rechunk`), copied on the calling
    thread, for a task of a schedule whose copy is its own work: a task
    that is its round's only one would otherwise copy a numeric column as
    parallel jobs that no schedule sees. In a task with other tasks beside
    it, the other tasks keep the other threads busy, and the copy runs on
    its thread either way."""
    if not series.is_chunked():
        return series.copy()
    var was = in_shared_task()
    set_shared_task(True)
    var merged: Series
    try:
        merged = series.rechunk()
    except e:
        set_shared_task(was)
        raise e^
    set_shared_task(was)
    return merged^


struct ChunkMergeRound(Movable):
    """Chunked columns made one chunk each by one round of tasks of the
    schedule that runs a sink, for a sink that reads its columns whole.

    `Series.rechunk` called in a sink's serial step, or in a task that is
    its round's only one, copies a numeric column as parallel jobs of its
    own: work the schedule does not see, taking threads the schedule's
    other tasks could have run on. Here the copy is the round's work
    instead: a fixed-width numeric column splits into ranges of its rows
    (`ChunkMerge`), so every task copies about the same number of rows,
    and any other chunked column is one piece, copied by one task on its
    own thread. A column with one chunk is kept as it is.

    `add` a sink's columns, run `tasks()` tasks (none when no column is
    chunked) calling `run_task` in each, then `take` each column back."""

    var columns: List[Series]
    var merges: List[Optional[ChunkMerge]]
    # By piece: its column, first row and end row (-1 for the whole column).
    var pieces: List[Tuple[Int, Int, Int]]
    var width: Int

    def __init__(out self):
        self.columns = List[Series]()
        self.merges = List[Optional[ChunkMerge]]()
        self.pieces = List[Tuple[Int, Int, Int]]()
        self.width = 0

    def add(mut self, column: Series) raises -> Int:
        """Add `column` to the round; its place for `take`."""
        var k = len(self.columns)
        self.columns.append(column.copy())
        var merge = Optional[ChunkMerge](None)
        if column.is_chunked():
            merge = ChunkMerge.of(column)
            if merge:
                # Its rows split over the workers, as a column copied on
                # its own would split them.
                var n = len(column)
                var bounds = partitions(n, worker_count(n), 64)
                for w in range(len(bounds) - 1):
                    if bounds[w] < bounds[w + 1]:
                        self.pieces.append((k, bounds[w], bounds[w + 1]))
            else:
                self.pieces.append((k, 0, -1))
        self.merges.append(merge^)
        return k

    def tasks(mut self) -> Int:
        """The round's task count, once every column is added; 0 when no
        column needs a copy."""
        self.width = round_width(len(self.pieces))
        return self.width

    def run_task(mut self, task: Int) raises:
        """Task `task` of the round: pieces task, task + width, ..."""
        for p in range(task, len(self.pieces), self.width):
            var piece = self.pieces[p]
            var k = piece[0]
            if self.merges[k]:
                self.merges[k].value().copy_rows(piece[1], piece[2])
                continue
            # A column copied whole is this task's own work.
            self.columns[k] = rechunk_here(self.columns[k])

    def take(mut self, k: Int) -> Series:
        """Column `k` in one chunk, once every task of the round ran (an
        unchunked column as it was added)."""
        if self.merges[k]:
            return self.merges[k].value().result()
        return self.columns[k].copy()


def _merge_scalars[D: DType](parts: List[Series]) raises -> Column[Scalar[D]]:
    """The chunks `parts` of a numeric column as one column, copied on
    every worker, or on the calling thread while a schedule runs."""
    var columns = List[Column[Scalar[D]]](capacity=len(parts))
    var starts = List[Int](capacity=len(parts))
    var total = 0
    var nulls = False
    for part in parts:
        ref column = part._data[Column[Scalar[D]]]
        starts.append(total)
        total += len(column)
        nulls = nulls or column.null_count() > 0
        columns.append(column.copy())
    var values = List[Scalar[D]](unsafe_uninit_length=total)
    var bits = List[UInt8]()
    if nulls:
        bits = List[UInt8](length=(total + 7) // 8, fill=0)
    # Inside a running schedule this thread is one of its tasks (or the
    # step between two rounds), and the schedule's other threads have its
    # queued tasks to run: copying here costs one pass over the column's
    # bytes, where jobs would be work the schedule cannot see or balance.
    # A sink that copies whole columns gives the copy a round of its own
    # (`ChunkMergeRound`).
    var lanes = 1 if schedule_running() else worker_count(total)
    var bounds = partitions(total, lanes, 64)
    var jobs = List[_MergeScalarsJob[D]](capacity=lanes)
    for w in range(lanes):
        jobs.append(
            _MergeScalarsJob[D](
                columns,
                starts,
                Int(values.unsafe_ptr()),
                Int(bits.unsafe_ptr()) if nulls else 0,
                bounds[w],
                bounds[w + 1],
            )
        )
    run_jobs(jobs)
    return Column[Scalar[D]](values=values^, bits=bits^)


def _dtype_retained_buffers(dtype: DataType, mut usage: RetainedBuffers):
    if dtype._dictionary:
        ref dictionary = dtype._dictionary.value()[]
        if usage.visit(Int(Pointer(to=dictionary))):
            usage.buffer(dictionary.bytes)
            usage.buffer(dictionary.offsets)
            usage.list(dictionary.canonical)
    if dtype._nested:
        ref text = dtype._nested.value()[].text
        usage.add(Int(text.unsafe_ptr()), text.byte_length())


def _storage_retained_buffers(storage: Storage, mut usage: RetainedBuffers):
    comptime for i in range(len(FixedElements.Ts)):
        comptime T: Copyable & Deinitable = FixedElements.Ts[i]
        if storage.isa[Column[T]]():
            ref column = storage[Column[T]]
            usage.buffer(column._data)
            usage.buffer(column._bits)
            return
    if storage.isa[BoolColumn]():
        ref column = storage[BoolColumn]
        usage.buffer(column._data)
        usage.buffer(column._bits)
    elif storage.isa[StringColumn]():
        ref column = storage[StringColumn]
        usage.buffer(column._bytes)
        usage.buffer(column._offsets)
        usage.buffer(column._bits)
        if column._view_storage:
            ref views = column._view_storage.value()
            usage.buffer(views._views)
            usage.buffer(views._bits)
            if usage.visit(Int(views._buffers.ptr())):
                usage.list(views._buffers[])
                for buffer in views._buffers[]:
                    usage.buffer(buffer)
        if column._codes:
            ref codes = column._codes.value()[]
            usage.buffer(codes.codes)
            _dtype_retained_buffers(codes.dtype, usage)
            if codes.rows:
                usage.list(codes.rows.value()[])
    elif storage.isa[ListColumn]():
        ref column = storage[ListColumn]
        usage.buffer(column._offsets)
        usage.buffer(column._bits)
        if usage.visit(Int(column._child.ptr())):
            column.child()._retained_buffers(usage)
    elif storage.isa[StructColumn]():
        ref column = storage[StructColumn]
        usage.buffer(column._bits)
        if usage.visit(Int(column._fields.ptr())):
            ref fields = _fields_at(column._fields)
            usage.list(fields)
            for field in fields:
                field._retained_buffers(usage)
