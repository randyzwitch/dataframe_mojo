"""A 64-bit hash of each value, for bucketing, sampling and change checks.

Equal values hash equal: every NaN is one value and -0.0 equals 0.0, a
string or binary value hashes its bytes, and a list or struct hashes its
encoded key bytes, so a struct of several columns hashes them together. A
null hashes to a fixed value of its own. The seed is mixed into every
hash, so different seeds give unrelated hashes. Hashes are stable within
one release of the library only.
"""
from dataframe.dtype import DataType, NUMERIC_DTYPES
from dataframe.kernels.distinct_statistics import _hash_bytes, _hash_value, _mix
from dataframe.kernels.nested_keys import _Readers
from dataframe.series import Series
from dataframe.storage.boolean import BoolColumn
from dataframe.storage.column import Column
from dataframe.storage.string import StringColumn

comptime _NULL_HASH = UInt64(0xA2B8452D38EAF631)
comptime _SEED_SALT = UInt64(0x9E3779B97F4A7C15)


@always_inline
def _seeded(hash: UInt64, seed: UInt64) -> UInt64:
    return _mix(hash ^ seed)


def hash_values(input: Series, seed: UInt64) raises -> Series:
    """Each row's hash as UInt64; never null."""
    var key = _mix(seed + _SEED_SALT)
    var out = List[UInt64](capacity=len(input))
    # A row's hash depends on that row alone, so each chunk is hashed where
    # it lies: joining the chunks first would copy the whole input to
    # produce eight bytes a row.
    for part in input.chunks():
        _hash_chunk(part, key, out)
    return Series("", Column[UInt64](out^))


def _hash_chunk(series: Series, key: UInt64, mut out: List[UInt64]) raises:
    """The hash of each row of a contiguous column, appended to `out`."""
    var dtype = series.dtype()
    if dtype.is_categorical():
        _hash_chunk(series.cast(DataType.STRING), key, out)
        return
    if dtype.is_nested():
        _hash_nested(series, key, out)
        return
    var n = len(series)
    var null_hash = _seeded(_NULL_HASH, key)
    comptime for k in range(len(NUMERIC_DTYPES)):
        comptime D = NUMERIC_DTYPES[k]
        if series._data.isa[Column[Scalar[D]]]():
            ref column = series._data[Column[Scalar[D]]]
            for row in range(n):
                out.append(
                    _seeded(
                        _hash_value[D](column._get(row)), key
                    ) if column._valid(row) else null_hash
                )
            return
    if series._data.isa[StringColumn]():
        ref column = series._data[StringColumn]
        for row in range(n):
            out.append(
                _seeded(
                    _hash_bytes(column._row_bytes(row)), key
                ) if column._valid(row) else null_hash
            )
        return
    if series._data.isa[BoolColumn]():
        ref column = series._data[BoolColumn]
        for row in range(n):
            out.append(
                _seeded(
                    _mix(UInt64(Int(column._get(row))) + 1), key
                ) if column._valid(row) else null_hash
            )
        return
    if series.null_count() == n:
        # A column of the Null type: every row is null.
        for _ in range(n):
            out.append(null_hash)
        return
    raise Error("hash does not support " + dtype.name())


def _hash_nested(series: Series, key: UInt64, mut out: List[UInt64]) raises:
    """A list or struct row hashes its key bytes (`encode_nested_keys`), as
    a string hashes its bytes. One row's bytes are written, hashed and
    overwritten by the next row's, so the scratch is as large as the
    longest row rather than as every row's bytes together with an offset
    and a validity entry for each."""
    var readers = _Readers(series)
    var null_hash = _seeded(_NULL_HASH, key)
    var row_bytes = List[UInt8]()
    for row in range(len(series)):
        if not readers.valid(0, row):
            out.append(null_hash)
            continue
        row_bytes.clear()
        readers.value(0, row, row_bytes)
        out.append(_seeded(_hash_bytes(Span(row_bytes)), key))
    # The columns were read through their addresses: they live to here.
    _ = readers^
