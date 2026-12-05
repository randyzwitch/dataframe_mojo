"""Dictionary-encoded strings: the Categorical type (#106).

A categorical column stores one UInt32 code per row (an enum a narrower one
when its categories allow: `DataType.code_type`), in an ordinary numeric
column, and its DataType carries the dictionary of distinct values
the codes index, as temporal types ride on Int64 storage. This is Arrow's
dictionary layout (`dictionary<uint32, large_utf8>`), so it exports and
imports without conversion. Operations that only need equality (grouping,
joins, unique, value counts) work on the codes as integers; sorting orders
by the values through a rank per code; anything reading the text decodes
it here. A row-wise expression over a categorical alone runs once per
dictionary value, and `gather` spreads its results over the rows by code.

Two categoricals index the same values only if their dictionaries match.
Joining or concatenating columns with different dictionaries first moves
them onto the union of both (`unify`), in which the first dictionary's codes
are unchanged.
"""
from dataframe.storage.allocation import huge_capacity
from dataframe.storage.buffer import _Buffer
from std.collections import Dict, Optional
from std.memory import ArcPointer

from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from .dtype import CODE_DTYPES, CategoricalDictionary, DataType, NUMERIC_DTYPES
from dataframe.kernels.gather import take_parallel
from dataframe.kernels.hashing import encode_string_rows_parallel
from .parallel import Job, run_jobs, worker_count
from .series import Series
from dataframe.storage.string import StringColumn
from dataframe.storage.string_view import (
    STRING_VIEW_INLINE_BYTES,
    StringView,
    StringViewStorage,
    _external_view,
    _inline_view,
)
from dataframe.storage.column import _copy_validity


def encode(values: Series) raises -> Series:
    """A String column as a categorical: the distinct values in the order
    they first appear, nulls kept as nulls."""
    if not values.dtype().physical() == DataType.STRING:
        raise Error(
            "only a string column can be encoded as categorical, not "
            + values.dtype().name()
        )
    var strings = values.rechunk() if values.is_chunked() else values.copy()
    var n = len(strings)
    var keys = encode_string_rows_parallel(strings, False, worker_count(n))
    ref column = strings._data[StringColumn]
    var dictionary = CategoricalDictionary()
    for row in keys.representatives:
        dictionary.append(column._get(row))
    var codes = List[UInt32](length=n, fill=0)
    var valid = List[Bool](length=n, fill=False)
    for i in range(n):
        var id = keys.ids[i]
        if id >= 0:
            codes[i] = UInt32(id)
            valid[i] = True
    return Series(values.name(), Column[UInt32](codes^, valid)).with_dtype(
        DataType.categorical(dictionary^, distinct=True)
    )


def wide_codes(values: Series) raises -> Series:
    """A categorical's codes as one plain UInt32 column: the stored buffers,
    or a copy when an enum stores narrower ones."""
    var flat = values.rechunk() if values.is_chunked() else values.copy()
    return _codes_as[DType.uint32](flat, DataType.UINT32)


def typed_codes(codes: Series, dtype: DataType) raises -> Series:
    """A plain UInt32 column of codes as a column of the categorical
    `dtype`, stored at its code type."""
    comptime for k in range(len(CODE_DTYPES)):
        comptime C = CODE_DTYPES[k]
        if dtype.code_type() == DataType.of(C):
            return _codes_as[C](codes, dtype)
    raise Error("not a categorical type: " + dtype.name())


def _codes_as[C: DType](codes: Series, dtype: DataType) raises -> Series:
    """One chunk of codes stored as `C`, typed `dtype`."""
    if codes._data.isa[Column[Scalar[C]]]():
        return codes.with_dtype(dtype)
    comptime for k in range(len(CODE_DTYPES)):
        comptime D = CODE_DTYPES[k]
        if codes._data.isa[Column[Scalar[D]]]():
            ref column = codes._data[Column[Scalar[D]]]
            var n = len(column)
            var data = column._ptr()
            var values = List[Scalar[C]](unsafe_uninit_length=n)
            for i in range(n):
                values[i] = data[unsafe_offset=i].cast[C]()
            var bits = (
                _copy_validity(
                    column._bits[], column._offset, n
                ) if column.null_count()
                > 0 else List[UInt8]()
            )
            return Series(
                codes.name(), Column[Scalar[C]](values=values^, bits=bits^)
            ).with_dtype(dtype)
    raise Error("not categorical codes: " + codes.dtype().name())


def decode(values: Series) raises -> Series:
    """A categorical column's values as a String column of Arrow string
    views into one copy of the dictionary's bytes: each row's 16-byte view
    is its code's, so no string is copied per row. A dictionary past what
    a view can address is decoded by copying instead."""
    if not values.dtype().is_categorical():
        return values.copy()
    var codes = values.rechunk() if values.is_chunked() else values.copy()
    comptime for k in range(len(CODE_DTYPES)):
        comptime C = CODE_DTYPES[k]
        if codes._data.isa[Column[Scalar[C]]]():
            return _decode(
                values.name(),
                codes._data[Column[Scalar[C]]],
                values.dtype().dictionary(),
            )
    raise Error("not categorical codes: " + values.dtype().name())


def _decode[
    C: DType
](
    name: String,
    column: Column[Scalar[C]],
    dictionary: ArcPointer[CategoricalDictionary],
) raises -> Series:
    if len(dictionary[].bytes) >= Int(UInt32.max):
        return _decode_copying(name, column, dictionary)
    var buffer = dictionary[].bytes.copy()
    var entries = len(dictionary[])
    var table = List[StringView](capacity=entries)
    for code in range(entries):
        var start = Int(dictionary[].offsets[code])
        var end = Int(dictionary[].offsets[code + 1])
        var text = Span[UInt8, ImmutAnyOrigin](
            unsafe_ptr=buffer[]
            .unsafe_ptr()
            .unsafe_offset(start)
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmutAnyOrigin](),
            length=end - start,
        )
        if end - start <= STRING_VIEW_INLINE_BYTES:
            table.append(_inline_view(text))
        else:
            table.append(_external_view(text, 0, UInt32(start)))
    var n = len(column)
    var views = huge_capacity[StringView](n)
    var data = column._ptr()
    var nulls = column.null_count() > 0
    for i in range(n):
        if nulls and not column._valid(i):
            views.append(StringView(0, 0, 0, 0))
            continue
        ref view = table[Int(data[unsafe_offset=i])]
        views.append(view.copy())
    var size = len(buffer[])
    var storage = StringViewStorage(
        views^,
        [buffer^],
        (
            _copy_validity(
                column._bits[], column._offset, n
            ) if nulls else List[UInt8]()
        ),
        n,
        size,
    )
    return Series(name, StringColumn(storage^))


def decode_contiguous(values: Series) raises -> Series:
    """A categorical column's values as a String column: views into its
    dictionary's bytes (`decode`), the one in-memory string layout, which
    every string kernel reads through pointers taken once."""
    return decode(values)


def _decode_copying[
    C: DType
](
    name: String,
    column: Column[Scalar[C]],
    dictionary: ArcPointer[CategoricalDictionary],
) raises -> Series:
    var n = len(column)
    var data = column._ptr()
    var nulls = column.null_count() > 0
    var size = 0
    for i in range(n):
        if not nulls or column._valid(i):
            var code = Int(data[unsafe_offset=i])
            size += Int(
                dictionary[].offsets[code + 1] - dictionary[].offsets[code]
            )
    var bytes = List[UInt8](capacity=size)
    var offsets = List[Int64](capacity=n + 1)
    offsets.append(0)
    var source = dictionary[].bytes.unsafe_ptr()
    for i in range(n):
        if not nulls or column._valid(i):
            var code = Int(data[unsafe_offset=i])
            var start = Int(dictionary[].offsets[code])
            var end = Int(dictionary[].offsets[code + 1])
            bytes.extend(
                Span(unsafe_ptr=source.unsafe_offset(start), length=end - start)
            )
        offsets.append(Int64(len(bytes)))
    return Series(
        name,
        StringColumn(
            bytes=bytes^,
            offsets=offsets^,
            bits=(
                _copy_validity(
                    column._bits[], column._offset, n
                ) if nulls else List[UInt8]()
            ),
            length=n,
        ),
    )


def union_of(
    first: CategoricalDictionary, second: CategoricalDictionary
) -> CategoricalDictionary:
    """`first`'s values, then those of `second` it lacks, in order."""
    var merged = CategoricalDictionary(first.bytes.copy(), first.offsets.copy())
    var seen = Dict[String, Int]()
    for code in range(len(first)):
        seen[String(first.get(code))] = code
    for code in range(len(second)):
        var value = String(second.get(code))
        if value not in seen:
            seen[value] = len(merged)
            merged.append(value)
    return merged^


def recode(
    values: Series,
    target: DataType,
    strict: Bool = True,
    mask: List[Bool] = List[Bool](),
) raises -> Series:
    """Recode active, non-null values onto `target`'s dictionary.

    Missing observed labels raise in strict mode and become null otherwise.
    Unused source labels and masked-out rows need not occur in the target.
    """
    var dictionary = target.dictionary()
    var lookup = Dict[String, Int]()
    for code in range(len(dictionary[])):
        lookup[String(dictionary[].get(code))] = code
    var n = len(values)
    var codes = List[UInt32](length=n, fill=0)
    var valid = List[Bool](length=n, fill=False)
    # One lookup per value of the source dictionary, not per row, when the
    # source is categorical.
    if values.dtype().is_categorical():
        var source = values.dtype().dictionary()
        var mapping = List[Int](capacity=len(source[]))
        for code in range(len(source[])):
            mapping.append(lookup.get(String(source[].get(code)), -1))
        var original = wide_codes(values)
        ref from_codes = original._data[Column[UInt32]]
        for i in range(n):
            if from_codes._valid(i) and (len(mask) != n or mask[i]):
                var mapped = mapping[Int(from_codes._get(i))]
                if mapped < 0:
                    if strict:
                        raise _absent(target)
                    continue
                codes[i] = UInt32(mapped)
                valid[i] = True
    else:
        var flat = values.rechunk() if values.is_chunked() else values.copy()
        ref column = flat._data[StringColumn]
        for i in range(n):
            if column._valid(i) and (len(mask) != n or mask[i]):
                var mapped = lookup.get(String(column._get(i)), -1)
                if mapped < 0:
                    if strict:
                        raise _absent(target)
                    continue
                codes[i] = UInt32(mapped)
                valid[i] = True
    var result = typed_codes(
        Series(values.name(), Column[UInt32](codes^, valid)), target
    )
    if values.dtype().is_categorical():
        result._field_metadata = values._field_metadata
    return result^


def _absent(target: DataType) -> Error:
    if target.is_enum():
        return Error("value is not one of the categories of " + target.name())
    return Error("categorical value is absent from target dictionary")


def _values_of(column: Series) raises -> CategoricalDictionary:
    """A copy of a categorical's dictionary, or a String column's distinct
    values in first-occurrence order."""
    if column.dtype().is_categorical():
        return column.dtype().dictionary()[].copy_values()
    return encode(column).dtype().dictionary()[].copy_values()


def share_codes(first: DataType, second: DataType) -> Bool:
    """Whether two categorical types' codes are known to mean the same
    values, so that comparing codes compares values: one dictionary, the
    dictionaries of one file scan, or two finished dictionaries holding the
    same values in the same order. A dictionary a scan still adds values
    to holds only a prefix of its values, so equal prefixes of two scans
    prove nothing: the next value each adds may differ. A type without a
    dictionary knows nothing of its codes either."""
    if not first.is_categorical() or not second.is_categorical():
        return False
    if not first.has_dictionary() or not second.has_dictionary():
        return False
    var mine = first.dictionary()
    var theirs = second.dictionary()
    if mine.ptr() == theirs.ptr():
        return True
    if mine[].fixed != theirs[].fixed:
        # An enum's codes may be stored narrower than a categorical's.
        return False
    ref a = mine[].scan
    ref b = theirs[].scan
    if a and b and a.value().ptr() == b.value().ptr():
        return True
    if mine[].grows or theirs[].grows:
        return False
    return mine[].same_values(theirs[])


def unify(mut first: Series, mut second: Series) raises:
    """Put two key columns, at least one categorical, on one dictionary so
    their codes compare: the union of both, with `first`'s codes unchanged.
    A String side is encoded into it."""
    if (
        first.dtype().is_categorical()
        and second.dtype().is_categorical()
        and first.dtype() == second.dtype()
    ):
        return
    if first.dtype().is_enum() or second.dtype().is_enum():
        # An enum's categories are fixed: the other side moves onto them,
        # and a value outside them is an error.
        if first.dtype().is_enum() and second.dtype().is_enum():
            raise Error(
                "cannot combine enums with different categories: "
                + first.dtype().name()
                + " and "
                + second.dtype().name()
            )
        if first.dtype().is_enum():
            second = recode(second, first.dtype())
        else:
            first = recode(first, second.dtype())
        return
    var target = DataType.categorical(
        union_of(_values_of(first), _values_of(second))
    )
    if first.dtype().is_categorical():
        first = first.with_dtype(target)
    else:
        first = recode(first, target)
    second = recode(second, target)


def sort_ranks(values: Series) raises -> Series:
    """Codes replaced by each value's rank in sorted order, as a plain
    UInt32 column: sorting by it sorts by the values."""
    return codes_to_ranks(values, dictionary_ranks(values.dtype()))


def dictionary_ranks(dtype: DataType) raises -> List[UInt32]:
    """Each code's rank among the dictionary's values in sorted order. An
    enum's values sort in the order its categories were declared, which is
    its codes' order."""
    var dictionary = dtype.dictionary()
    var count = len(dictionary[])
    if dictionary[].fixed:
        var identity = List[UInt32](capacity=count)
        for code in range(count):
            identity.append(UInt32(code))
        return identity^
    var order = List[Int](capacity=count)
    for code in range(count):
        order.append(code)

    def less(a: Int, b: Int) {imm dictionary} -> Bool:
        return dictionary[].get(a) < dictionary[].get(b)

    sort(order, less)
    var rank = List[UInt32](length=count, fill=0)
    for position in range(count):
        rank[order[position]] = UInt32(position)
    return rank^


def codes_to_ranks(values: Series, rank: List[UInt32]) raises -> Series:
    """A categorical column's codes mapped through `rank`
    (`dictionary_ranks` of its dtype), as a plain UInt32 column."""
    var flat = wide_codes(values)
    ref column = flat._data[Column[UInt32]]
    var n = len(column)
    var ranks = List[UInt32](length=n, fill=0)
    var valid = List[Bool](length=n, fill=True)
    for i in range(n):
        if column._valid(i):
            ranks[i] = rank[Int(column._get(i))]
        else:
            valid[i] = False
    return Series(values.name(), Column[UInt32](ranks^, valid))


struct _GatherJob[D: DType, packed: Bool](Job):
    """Rows [first, last) of a gather by code: each row takes its code's
    entry of a small per-value table, or entry `null_index` when its code
    is null. `first` is a multiple of 8, so every job writes whole bytes of
    the validity bitmap, and of the values bitmap when `packed` (Booleans,
    whose table holds 0 or 1)."""

    var codes: Series
    var nulls: Bool
    var table: List[Scalar[Self.D]]
    var table_valid: List[UInt8]
    var null_index: Int
    var values: Int
    var bits: Int
    var first: Int
    var last: Int

    def __init__(
        out self,
        codes: Series,
        nulls: Bool,
        table: List[Scalar[Self.D]],
        table_valid: List[UInt8],
        values: Int,
        bits: Int,
        first: Int,
        last: Int,
    ):
        self.codes = codes.copy()
        self.nulls = nulls
        self.table = table.copy()
        self.table_valid = table_valid.copy()
        self.null_index = len(table) - 1
        self.values = values
        self.bits = bits
        self.first = first
        self.last = last

    def run(mut self) raises:
        comptime for k in range(len(CODE_DTYPES)):
            comptime C = CODE_DTYPES[k]
            if self.codes._data.isa[Column[Scalar[C]]]():
                self._gather(self.codes._data[Column[Scalar[C]]])
                return

    def _gather[C: DType](self, column: Column[Scalar[C]]):
        var codes = column.unsafe_values()
        var table = self.table.unsafe_ptr()
        var table_valid = self.table_valid.unsafe_ptr()
        var bits = Pointer[List[UInt8], MutAnyOrigin](
            unsafe_from_address=self.bits
        )[].unsafe_ptr()
        var row = self.first
        while row < self.last:
            var end = min(row + 8, self.last)
            var valid: UInt8 = 0
            var packed_values: UInt8 = 0
            for i in range(row, end):
                var index = Int(codes.unsafe_offset(i)[])
                if self.nulls and not column._valid(i):
                    index = self.null_index
                var shift = UInt8(i - row)
                valid |= table_valid.unsafe_offset(index)[] << shift
                comptime if Self.packed:
                    packed_values |= (
                        rebind[UInt8](table.unsafe_offset(index)[]) << shift
                    )
                else:
                    Pointer[List[Scalar[Self.D]], MutAnyOrigin](
                        unsafe_from_address=self.values
                    )[].unsafe_ptr().unsafe_offset(i)[] = table.unsafe_offset(
                        index
                    )[]
            bits.unsafe_offset(row // 8)[] = valid
            comptime if Self.packed:
                Pointer[List[UInt8], MutAnyOrigin](
                    unsafe_from_address=self.values
                )[].unsafe_ptr().unsafe_offset(row // 8)[] = packed_values
            row = end


def _gather[
    D: DType, packed: Bool
](
    codes: Series,
    table: List[Scalar[D]],
    table_valid: List[UInt8],
    mut values: List[Scalar[D]],
    mut bits: List[UInt8],
) raises:
    var n = len(codes)
    var nulls = codes.null_count() > 0
    var workers = worker_count(n)
    var jobs = List[_GatherJob[D, packed]](capacity=workers)
    for w in range(workers):
        var first = (n * w // workers) // 8 * 8
        var last = n if w == workers - 1 else (n * (w + 1) // workers) // 8 * 8
        jobs.append(
            _GatherJob[D, packed](
                codes,
                nulls,
                table,
                table_valid,
                Int(Pointer(to=values)),
                Int(Pointer(to=bits)),
                first,
                last,
            )
        )
    run_jobs(jobs)


def gather(per_value: Series, codes: Series) raises -> Series:
    """Each row of a categorical `codes` column given its value's entry of
    `per_value`, which holds one row per dictionary value and then one for
    null: an expression evaluated on the dictionary, spread over the rows.
    """
    var flat_codes = codes.rechunk() if codes.is_chunked() else codes.copy()
    var table = (
        per_value.rechunk() if per_value.is_chunked() else per_value.copy()
    )
    var n = len(flat_codes)
    var entries = len(table)
    var table_valid = List[UInt8](capacity=entries)
    var all_valid = True
    for i in range(entries):
        var ok = not table.get(i).is_null()
        table_valid.append(UInt8(1) if ok else UInt8(0))
        all_valid = all_valid and ok
    var bits = List[UInt8](length=(n + 7) // 8, fill=0)
    if table._data.isa[BoolColumn]():
        ref source = table._data[BoolColumn]
        var lookup = List[UInt8](capacity=entries)
        for i in range(entries):
            lookup.append(UInt8(1) if source._get(i) else UInt8(0))
        var values = List[UInt8](length=(n + 7) // 8, fill=0)
        _gather[DType.uint8, True](
            flat_codes, lookup, table_valid, values, bits
        )
        if all_valid:
            bits = List[UInt8]()
        var result = Series(
            per_value.name(), BoolColumn(values=values^, bits=bits^, length=n)
        )
        result._dtype = per_value._dtype
        return result^
    comptime for d in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[d]
        if table._data.isa[Column[Scalar[D]]]():
            ref source = table._data[Column[Scalar[D]]]
            var lookup = List[Scalar[D]](capacity=entries)
            for i in range(entries):
                lookup.append(source._get(i))
            var values = List[Scalar[D]](unsafe_uninit_length=n)
            _gather[D, False](flat_codes, lookup, table_valid, values, bits)
            if all_valid:
                bits = List[UInt8]()
            var result = Series(
                per_value.name(), Column[Scalar[D]](values=values^, bits=bits^)
            )
            result._dtype = per_value._dtype
            return result^
    # Strings and other values: a row gather.
    var rows = List[Int](length=n, fill=entries - 1)
    var wide = wide_codes(flat_codes)
    ref column = wide._data[Column[UInt32]]
    for i in range(n):
        if column._valid(i):
            rows[i] = Int(column._get(i))
    var gathered = take_parallel([table^], rows^, worker_count(n))
    return gathered.pop()


struct _AppendOnlyLabels(Movable, Sized):
    """Labels in code order that are only ever appended to: their bytes
    and offsets live in lists that grow only within their capacity, so no
    value already written moves or changes. A dictionary of the first n
    labels (`prefix`) is a view of these lists at length n: taking one
    copies nothing, and later appends write only past the end of every
    view taken before, so a view stays valid while values are added.

    A full list moves to one twice as large. The views taken before keep
    the old list alive, but each list left behind was full and at most
    half the size of the next one left behind, so together they hold
    fewer than twice the entries of the last one, which the newest list
    exceeds: all the lists hold under three times the entries the labels
    need, however many views exist."""

    var bytes: ArcPointer[List[UInt8]]
    var offsets: ArcPointer[List[Int64]]

    def __init__(out self):
        self.bytes = ArcPointer(List[UInt8]())
        var offsets = List[Int64](capacity=16)
        offsets.append(0)
        self.offsets = ArcPointer(offsets^)

    def __len__(self) -> Int:
        return len(self.offsets[]) - 1

    def append(mut self, value: String):
        var data = value.as_bytes()
        _make_room(self.bytes, len(data))
        _make_room(self.offsets, 1)
        self.bytes[].extend(data)
        self.offsets[].append(Int64(len(self.bytes[])))

    def prefix(self, token: ArcPointer[Int]) -> CategoricalDictionary:
        """The labels so far, sharing these lists, marked as the scan's
        and still growing."""
        var prefix = CategoricalDictionary(
            _Buffer(self.bytes), _Buffer(self.offsets)
        )
        prefix.scan = token
        prefix.grows = True
        return prefix^


def _make_room[
    T: Copyable & Deinitable
](mut values: ArcPointer[List[T]], extra: Int):
    """Room for `extra` more values without moving the ones there: when
    the list is full, its values move to a new list at least twice as
    large, and the old one stays as it is for anything still viewing it.
    """
    var length = len(values[])
    if length + extra <= values[].capacity():
        return
    var grown = List[T](
        capacity=max(length + extra, 2 * values[].capacity(), 64)
    )
    grown.extend(Span(values[]))
    values = ArcPointer(grown^)


struct ScanDictionary(Movable):
    """One categorical column's dictionary over a whole file scan. Each batch
    of a file may carry its own dictionary, so the same code can mean
    different values in two batches. Rows from many batches meet in one
    hash table, one sorted heap or one output column, where a code must
    mean one value: every batch's codes are moved onto this dictionary as
    the batch is read, which only grows, so a code keeps its value for the
    whole scan.

    Batches read on many threads add values under the scan's lock
    (`ScanSource`). A batch's column is typed by a view of the values seen
    so far (`snapshots`), made only when values were added: the values
    are appended to and never moved (`_AppendOnlyLabels`), so a view is
    just a length into them, no later addition changes it, and taking one
    copies nothing. The scan's schema is typed by `schema`. They share
    one `token`, so their types compare equal: codes from any batch may be
    held together. Once no batch is read any longer, `settle` gives each of
    them every value, so a column typed by any of them reads its codes.
    """

    var values: _AppendOnlyLabels
    var lookup: Dict[String, UInt32]
    var token: ArcPointer[Int]
    var schema: ArcPointer[CategoricalDictionary]
    var snapshots: List[ArcPointer[CategoricalDictionary]]
    # The batch dictionary mapped last and its codes' new codes: batches
    # cut from one record batch share its dictionary.
    var last: Optional[ArcPointer[CategoricalDictionary]]
    var last_codes: List[UInt32]

    def __init__(out self):
        self.values = _AppendOnlyLabels()
        self.lookup = Dict[String, UInt32]()
        self.token = ArcPointer(0)
        self.schema = ArcPointer(self.values.prefix(self.token))
        self.snapshots = List[ArcPointer[CategoricalDictionary]]()
        self.last = None
        self.last_codes = List[UInt32]()

    def schema_type(self) -> DataType:
        return DataType.categorical(self.schema)

    def add(
        mut self, dictionary: ArcPointer[CategoricalDictionary]
    ) raises -> Tuple[List[UInt32], DataType]:
        """Each of `dictionary`'s codes as a code of this dictionary, adding
        the values it lacks, and the type of a column of such codes. Called
        under the scan's lock."""
        if not self.last or self.last.value().ptr() != dictionary.ptr():
            var codes = List[UInt32](capacity=len(dictionary[]))
            for code in range(len(dictionary[])):
                var value = String(dictionary[].get(code))
                var found = self.lookup.get(value)
                if found:
                    codes.append(found.value())
                    continue
                if len(self.values) >= Int(UInt32.max):
                    raise Error("categorical dictionary exceeds UInt32 codes")
                var added = UInt32(len(self.values))
                self.values.append(value)
                self.lookup[value^] = added
                codes.append(added)
            self.last = dictionary
            self.last_codes = codes^
        var count = len(self.snapshots)
        if count == 0 or len(self.snapshots[count - 1][]) != len(self.values):
            self.snapshots.append(ArcPointer(self.values.prefix(self.token)))
        return (
            self.last_codes.copy(),
            DataType.categorical(self.snapshots[len(self.snapshots) - 1]),
        )

    def settle(mut self):
        """Every value into the schema's dictionary and each batch's, once
        no batch is read or running any longer. They share one view of all
        the values, so the lists that earlier views kept alive go."""
        var final = self.values.prefix(self.token)
        self.schema[] = final.copy_values()
        self.schema[].scan = self.token
        for k in range(len(self.snapshots)):
            self.snapshots[k][] = final.copy_values()
            self.snapshots[k][].scan = self.token


def recode_codes(
    values: Series, codes: List[UInt32], dtype: DataType
) raises -> Series:
    """A categorical column with each code `c` replaced by `codes[c]`,
    typed `dtype`; the codes as they are when `codes` maps each to itself.
    """
    var same = True
    for c in range(len(codes)):
        if codes[c] != UInt32(c):
            same = False
            break
    if same:
        # Retyped onto another dictionary of the same field: the field's
        # metadata stays, as it does when codes change below.
        var retyped = values.with_dtype(dtype)
        retyped._field_metadata = values._field_metadata
        return retyped^
    var flat = values.rechunk() if values.is_chunked() else values.copy()
    ref column = flat._data[Column[UInt32]]
    var n = len(column)
    var data = column._ptr()
    var mapped = List[UInt32](unsafe_uninit_length=n)
    var count = len(codes)
    for i in range(n):
        # A null row's code is any value: it maps to 0.
        var code = Int(data[unsafe_offset=i])
        mapped[i] = codes[code] if code < count else 0
    var nulls = column.null_count() > 0
    var bits = _copy_validity(
        column._bits[], column._offset, n
    ) if nulls else List[UInt8]()
    var result = Series(
        values.name(), Column[UInt32](values=mapped^, bits=bits^)
    ).with_dtype(dtype)
    result._field_metadata = values._field_metadata
    return result^
