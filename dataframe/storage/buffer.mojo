"""Shared owned or read-only foreign buffers, with explicit writable access."""
from std.atomic import Atomic
from std.collections import Optional
from std.ffi import _get_global, external_call
from std.sys import size_of
from std.memory import ArcPointer, Pointer, Layout, Allocation, alloc, dealloc
from dataframe.storage.allocation import release_huge
from dataframe.storage.facts import _BufferFacts
from dataframe.storage.memory_limit import charge, uncharge
from dataframe.storage.statistics import BaseStatistics
from dataframe.storage.residence import (
    _DeviceResidence,
    _host_address_or_abort,
)

comptime _ReleaseForeign = def(Int) thin abi("C") -> None


struct _ForeignOwner(Movable):
    """An opaque producer owner released once after the last buffer view."""

    var context: Int
    var release: Int

    def __init__(out self, context: Int, release: Int):
        self.context = context
        self.release = release

    def __deinit__(deinit self):
        if self.release != 0:
            var callback = self.release
            Pointer(to=callback).unsafe_bitcast[_ReleaseForeign]()[](
                self.context
            )


struct _RowSelection(Movable):
    """Rows read through a shared row list: row i is element
    `rows[first + i] + shift` of the buffer that carries it (see
    `_Buffer.selecting`)."""

    var rows: ArcPointer[List[Int]]
    var first: Int
    var shift: Int

    def __init__(out self, rows: ArcPointer[List[Int]], first: Int, shift: Int):
        self.rows = rows.copy()
        self.first = first
        self.shift = shift


comptime _UNFILLED = 0
comptime _FILLING = 1
comptime _FILLED = 2


struct _Repeat[T: Copyable & Deinitable](Movable):
    """One value that stands for every element of a buffer: the storage of
    a constant column (a scalar spread over every row).

    A reader that knows the buffer repeats reads `value` and nothing else,
    so a constant costs one element however many rows it covers. Any other
    reader goes through `_BufferData.unsafe_ptr`, which writes the value
    out to the buffer's full length the first time it is asked, however
    many threads ask at once, and hands every later reader that one copy.
    """

    var value: Self.T
    var _state: Atomic[Int64]
    var _filled: List[Self.T]
    # `_filled`'s storage address, published before `_state` turns
    # filled: readers on other threads take the address from this atomic
    # and never load `_filled` itself, which only the filling thread
    # writes (a plain load of it could be reordered before the state load
    # that says it is ready).
    var _address: Atomic[Int64]

    def __init__(out self, var value: Self.T):
        self.value = value^
        self._state = Atomic[Int64](_UNFILLED)
        self._filled = List[Self.T]()
        self._address = Atomic[Int64](0)

    def is_filled(self) -> Bool:
        return self._state.load() == _FILLED

    def filled(self, length: Int) -> Int:
        """The address of `length` copies of the value, written once."""
        # Field pointers give interior mutability, as `_DeviceResidence`
        # does: the repeat is shared by every buffer that refers to it.
        var cell = Pointer(to=self._state).unsafe_mut_cast[True]()
        var address = Pointer(to=self._address).unsafe_mut_cast[True]()
        var out = Pointer(to=self._filled).unsafe_mut_cast[True]()
        while True:
            var state = cell[].load()
            if state == _FILLED:
                return Int(address[].load())
            var expected = Int64(_UNFILLED)
            if cell[].compare_exchange(expected, Int64(_FILLING)):
                out[] = List[Self.T](length=length, fill=self.value.copy())
                var filled = Int(out[].unsafe_ptr())
                address[].store(Int64(filled))
                cell[].store(_FILLED)
                return filled
            _ = external_call["sched_yield", Int32]()


struct _StatsRecord(Movable):
    """A buffer's segment statistics: one `BaseStatistics` per `STATISTICS_VECTOR_SIZE` rows of the
    buffer from its first element, and one per `ROW_GROUP_VECTORS` vectors.
    They describe the values of buffer rows [first, end) (a borrowed Arrow
    buffer's declared window) with the validity bitmap they were taken with
    (`validity`, 0 for none, kept alive by `pin`): a column that pairs the
    buffer with another bitmap, or reads rows outside them, does not read
    them."""

    var validity: Int
    var pin: Optional[_Buffer[UInt8]]
    var first: Int
    var end: Int
    var vectors: List[BaseStatistics]
    var groups: List[BaseStatistics]

    def __init__(
        out self,
        validity: Int,
        var pin: Optional[_Buffer[UInt8]],
        first: Int,
        end: Int,
        var vectors: List[BaseStatistics],
        var groups: List[BaseStatistics],
    ):
        self.validity = validity
        self.pin = pin^
        self.first = first
        self.end = end
        self.vectors = vectors^
        self.groups = groups^


struct _BufferData[T: Copyable & Deinitable](Movable, Sized):
    var values: List[Self.T]
    var address: Int
    var length: Int
    var owner: Optional[ArcPointer[_ForeignOwner]]
    # Set when the data lives in an accelerator's memory; `address` is then
    # 0 and host reads go through the residence's one-time copy.
    var residence: Optional[ArcPointer[_DeviceResidence]]
    # Set on a buffer that another storage reads through a row list
    # (`_Buffer.selecting`): kept here, behind the buffer's one pointer, rather
    # than in the string storage itself, because columns are copied often and
    # every extra field widens every copy.
    var selection: Optional[ArcPointer[_RowSelection]]
    # Set on a buffer whose every element is one value (`_Repeat`); `address`
    # is then 0 and host reads go through the repeat's one-time fill.
    var repeat: Optional[ArcPointer[_Repeat[Self.T]]]
    # The address of a heap `ArcPointer[_StatsRecord]`, 0 until statistics
    # are published (once; `publish_statistics`).
    var _stats: Atomic[Int64]
    # Facts found about the values (`_BufferFacts`). They describe the
    # buffer, not a column, so they live in its block: every column and
    # window onto it shares one answer, and a new buffer allocates nothing
    # more for them. A very wide frame of short columns would otherwise pay
    # a second allocation per column.
    var facts: _BufferFacts
    # Bytes of `values` counted toward the memory limit (`charge`), given
    # back when the buffer is freed or its values are taken.
    var charged: Int

    def __init__(out self, var values: List[Self.T]):
        self.charged = values.capacity() * size_of[Self.T]()
        charge(self.charged)
        self.values = values^
        self.address = 0
        self.length = 0
        self.owner = None
        self.residence = None
        self.selection = None
        self.repeat = None
        self._stats = Atomic[Int64](0)
        self.facts = _BufferFacts()

    def __init__(
        out self, address: Int, length: Int, owner: ArcPointer[_ForeignOwner]
    ):
        self.values = List[Self.T]()
        self.address = address
        self.length = length
        self.owner = owner
        self.residence = None
        self.selection = None
        self.repeat = None
        self._stats = Atomic[Int64](0)
        self.facts = _BufferFacts()
        self.charged = 0

    def __init__(
        out self, length: Int, residence: ArcPointer[_DeviceResidence]
    ):
        # Device buffers take the foreign branch of every read, so buffers
        # that own a host list pay nothing for them.
        self.values = List[Self.T]()
        self.address = 0
        self.length = length
        self.owner = ArcPointer(_ForeignOwner(0, 0))
        self.residence = residence
        self.selection = None
        self.repeat = None
        self._stats = Atomic[Int64](0)
        self.facts = _BufferFacts()
        self.charged = 0

    def __deinit__(deinit self):
        uncharge(self.charged)
        _drop_statistics(Int(self._stats.load()))
        # A large column's storage is kept for the next large table or
        # column (`release_huge`) rather than returned to the kernel.
        release_huge(self.values^)

    def statistics(self) -> Optional[ArcPointer[_StatsRecord]]:
        """The published statistics, if any."""
        var address = Int(self._stats.load())
        if address == 0:
            return None
        return Pointer[ArcPointer[_StatsRecord], MutAnyOrigin](
            unsafe_from_address=address
        )[].copy()

    def publish_statistics(self, var record: _StatsRecord):
        """Publish statistics once; a later publisher drops its own. The
        buffer is immutable while shared, so the values cannot change
        under them (`writable` drops them before an in-place change). An
        empty buffer keeps none: it may be the shared empty block, which
        is never written."""
        if len(self) == 0:
            return
        var pointer = alloc(
            Layout[ArcPointer[_StatsRecord]](length=1)
        ).unsafe_leak()
        pointer.unsafe_write(ArcPointer(record^))
        var cell = Pointer(to=self._stats).unsafe_mut_cast[True]()
        var expected = Int64(0)
        if not cell[].compare_exchange(expected, Int64(Int(pointer))):
            _drop_statistics(Int(pointer))

    def _forget_facts(self):
        """Only while this buffer has one owner (`_Buffer.writable`): the
        statistics and facts found about the values."""
        var cell = Pointer(to=self._stats).unsafe_mut_cast[True]()
        _drop_statistics(Int(cell[].load()))
        cell[].store(0)
        self.facts._forget()

    def __len__(self) -> Int:
        return self.length if self.owner else len(self.values)

    def unsafe_ptr(self) -> Pointer[Self.T, MutAnyOrigin]:
        """A read-only pointer; the buffer/producer must remain alive."""
        if self.owner:
            if self.address == 0:
                if self.residence:
                    return Pointer[Self.T, MutAnyOrigin](
                        unsafe_from_address=_host_address_or_abort(
                            self.residence.value()[]
                        )
                    )
                if self.repeat:
                    return Pointer[Self.T, MutAnyOrigin](
                        unsafe_from_address=self.repeat.value()[].filled(
                            self.length
                        )
                    )
            return Pointer[Self.T, MutAnyOrigin](
                unsafe_from_address=self.address
            )
        return Pointer[Self.T, MutAnyOrigin](
            unsafe_from_address=Int(self.values.unsafe_ptr())
        )

    def __getitem__(self, index: Int) -> ref[ImmutAnyOrigin] Self.T:
        return Pointer[Self.T, ImmutAnyOrigin](
            unsafe_from_address=Int(self.unsafe_ptr())
        )[unsafe_offset=index]

    def span(self) -> Span[Self.T, ImmutAnyOrigin]:
        return Span[Self.T, ImmutAnyOrigin](
            unsafe_ptr=Pointer[Self.T, ImmutAnyOrigin](
                unsafe_from_address=Int(self.unsafe_ptr())
            ),
            length=len(self),
        )

    def copy(self) -> List[Self.T]:
        """An owned payload copy, not another view of foreign memory."""
        var result = List[Self.T](capacity=len(self))
        result.extend(self.span())
        return result^


# The holder count of the one process-wide empty buffer (`_empty_block`):
# never counted up or down, and never 1, so `writable` always replaces it.
comptime _STATIC = Int64.max


struct _BufferBlock[T: Copyable & Deinitable](Movable):
    """A buffer's state with its holder count: the one allocation behind
    every `_Buffer` that holds data."""

    var count: Atomic[Int64]
    var data: _BufferData[Self.T]

    def __init__(out self, count: Int64, var data: _BufferData[Self.T]):
        self.count = Atomic[Int64](count)
        self.data = data^


def _new_block[T: Copyable & Deinitable](var data: _BufferData[T]) -> Int:
    var pointer = alloc(Layout[_BufferBlock[T]](length=1)).unsafe_leak()
    pointer.unsafe_write(_BufferBlock[T](1, data^))
    return Int(pointer)


def _free_block[T: Copyable & Deinitable](address: Int):
    var pointer = Pointer[_BufferBlock[T], MutUntrackedOrigin](
        unsafe_from_address=address
    )
    var held = pointer.unsafe_take_pointee()
    dealloc(
        Allocation[_BufferBlock[T]](
            unsafe_owned_ptr=pointer,
            layout=Layout[_BufferBlock[T]](length=1),
        )
    )
    _ = held^


def _empty_init() -> Optional[Pointer[NoneType, MutUntrackedOrigin]]:
    var pointer = alloc(Layout[_BufferBlock[UInt8]](length=1)).unsafe_leak()
    pointer.unsafe_write(
        _BufferBlock[UInt8](_STATIC, _BufferData[UInt8](List[UInt8]()))
    )
    return pointer.unsafe_bitcast[NoneType]()


def _empty_keep(address: Optional[Pointer[NoneType, MutUntrackedOrigin]]):
    # Never freed: buffers anywhere in the process may still point at it.
    pass


def _empty_block[T: Copyable & Deinitable]() -> Int:
    """The address of the process-wide empty buffer.

    Most columns have no nulls, and an empty validity bitmap stands for
    that; giving each one its own counted block cost an allocation and
    about 100 bytes per column, which dominates a very wide frame of short
    columns. Every empty buffer instead points at this one block, which is
    never counted or freed and never written: its holder count stays
    `_STATIC`, so `writable` gives a holder a private block first.

    One block serves every element type. An empty `_BufferData` holds no
    elements, and none of its fields' layout depends on the element type
    (the list is a pointer and two counts, the options hold pointers), so
    its bytes read the same as any `_BufferData[T]`."""
    comptime assert (
        size_of[_BufferBlock[T]]() == size_of[_BufferBlock[UInt8]]()
    ), "an empty buffer's layout must not depend on its element type"
    var address = _get_global[
        "DATAFRAME_EMPTY_BUFFER", _empty_init, _empty_keep
    ]()
    return Int(address.value())


struct _Buffer[T: Copyable & Deinitable](Copyable, Sized):
    """Shared immutable storage; writable() detaches shared/foreign buffers.

    Holders share one `_BufferBlock` through its holder count, as an
    `ArcPointer` would, except that every empty buffer made from a list
    shares one uncounted block (`_empty_block`): a column without nulls
    allocates nothing for its validity."""

    # The address of this buffer's `_BufferBlock[T]`.
    var _address: Int

    def __init__(out self, var values: List[Self.T]):
        if len(values) == 0:
            # Spare capacity is dropped with the list: a holder that
            # writes gets a private block (`writable`).
            self._address = _empty_block[Self.T]()
            return
        self._address = _new_block(_BufferData(values^))

    def __init__(out self, *, copy: Self):
        self._address = copy._address
        ref count = copy._block().count
        if count.load() != _STATIC:
            _ = count.fetch_add(1)

    def __deinit__(deinit self):
        ref count = self._block().count
        if count.load() == _STATIC:
            return
        if count.fetch_sub(1) == 1:
            _free_block[Self.T](self._address)

    def _block(self) -> ref[MutAnyOrigin] _BufferBlock[Self.T]:
        return Pointer[_BufferBlock[Self.T], MutAnyOrigin](
            unsafe_from_address=self._address
        )[]

    def __init__(out self, values: ArcPointer[List[Self.T]]):
        var pointer = alloc(
            Layout[ArcPointer[List[Self.T]]](length=1)
        ).unsafe_leak()
        pointer.unsafe_write(values.copy())
        var callback: _ReleaseForeign = _release_shared_list[Self.T]
        var owner = ArcPointer(
            _ForeignOwner(
                Int(pointer),
                Pointer(to=callback).unsafe_bitcast[Int]()[],
            )
        )
        self._address = _new_block(
            _BufferData[Self.T](
                Int(values[].unsafe_ptr()),
                len(values[]),
                owner,
            )
        )

    def __init__(out self, var state: _BufferData[Self.T]):
        self._address = _new_block(state^)

    @staticmethod
    def borrowed(
        address: Int, length: Int, owner: ArcPointer[_ForeignOwner]
    ) -> Self:
        return Self(_BufferData[Self.T](address, length, owner))

    @staticmethod
    def on_device(
        length: Int, residence: ArcPointer[_DeviceResidence]
    ) raises -> Self:
        """`length` elements in an accelerator's memory. The element type
        must be plain bytes (numbers, validity words): the host copy is a
        byte copy."""
        if residence[].bytes != length * size_of[Self.T]():
            raise Error("device buffer size does not match its length")
        return Self(_BufferData[Self.T](length, residence))

    @staticmethod
    def repeating(var value: Self.T, length: Int) -> Self:
        """`length` elements that are all `value`, held as that one value
        (`_Repeat`) until a reader needs them in memory."""
        var data = _BufferData[Self.T](
            0, length, ArcPointer(_ForeignOwner(0, 0))
        )
        data.repeat = ArcPointer(_Repeat[Self.T](value^))
        return Self(data^)

    def repeats(self) -> Bool:
        """Whether every element is one value (`repeating`)."""
        return Bool(self[].repeat)

    def repeated(self) -> ref[ImmutAnyOrigin] Self.T:
        """The value every element holds; only when `repeats()`."""
        return Pointer[Self.T, ImmutAnyOrigin](
            unsafe_from_address=Int(Pointer(to=self[].repeat.value()[].value))
        )[]

    def residence(self) -> Optional[ArcPointer[_DeviceResidence]]:
        """The device copy, for a backend that can read it in place."""
        return self[].residence.copy()

    def on_host(self) -> Bool:
        """Whether host reads need no copy."""
        var residence = self[].residence.copy()
        return not residence or residence.value()[].on_host()

    def copy_to_host(self) raises:
        """Copy device data to the host now, raising on failure. Call before
        handing the buffer to code that reads it without raising."""
        var residence = self[].residence.copy()
        if residence:
            _ = residence.value()[].host_address()

    def __getitem__(self) -> ref[ImmutAnyOrigin] _BufferData[Self.T]:
        return Pointer[_BufferBlock[Self.T], ImmutAnyOrigin](
            unsafe_from_address=self._address
        )[].data

    def __len__(self) -> Int:
        return len(self[])

    def __getitem__(self, index: Int) -> ref[ImmutAnyOrigin] Self.T:
        return self[][index]

    def unsafe_ptr(self) -> Pointer[Self.T, MutAnyOrigin]:
        return self[].unsafe_ptr()

    def _window(self, offset: Int, length: Int) raises -> Self:
        if offset < 0 or length < 0 or offset > len(self) - length:
            raise Error("Invalid buffer window")
        if offset == 0 and length == len(self):
            return self.copy()
        var pointer = alloc(Layout[Self](length=1)).unsafe_leak()
        pointer.unsafe_write(self.copy())
        var callback: _ReleaseForeign = _release_shared_buffer[Self.T]
        var owner = ArcPointer(
            _ForeignOwner(
                Int(pointer), Pointer(to=callback).unsafe_bitcast[Int]()[]
            )
        )
        return Self.borrowed(
            Int(self.unsafe_ptr().unsafe_offset(offset)), length, owner
        )

    def _shared_owner(self) -> ArcPointer[_ForeignOwner]:
        """An owner that keeps this buffer's data alive."""
        # Materialized repeated or device values live in the buffer state.
        # Their producer owner alone does not own that host address.
        if self[].owner and self[].address != 0:
            return self[].owner.value().copy()
        var pointer = alloc(Layout[Self](length=1)).unsafe_leak()
        pointer.unsafe_write(self.copy())
        var callback: _ReleaseForeign = _release_shared_buffer[Self.T]
        return ArcPointer(
            _ForeignOwner(
                Int(pointer), Pointer(to=callback).unsafe_bitcast[Int]()[]
            )
        )

    @staticmethod
    def selecting(
        source: Self, rows: ArcPointer[List[Int]], first: Int, shift: Int
    ) -> Self:
        """`source`'s elements, shared (not copied), carrying a row list a
        reader maps its rows through (`_RowSelection`). `source` must not
        select."""
        var data = _BufferData[Self.T](
            Int(source.unsafe_ptr()), len(source), source._shared_owner()
        )
        data.residence = source[].residence.copy()
        data.selection = ArcPointer(_RowSelection(rows, first, shift))
        return Self(data^)

    def unselected(self) -> Self:
        """This buffer's elements without its row list."""
        if not self[].selection:
            return self.copy()
        var data = _BufferData[Self.T](
            self[].address,
            self[].length,
            self[].owner.value(),
        )
        data.residence = self[].residence.copy()
        return Self(data^)

    def is_borrowed(self) -> Bool:
        return Bool(self[].owner)

    def count(self) -> Int:
        """The number of holders; `Int64.max` for the shared empty buffer."""
        return Int(self._block().count.load())

    def unshared(self) -> Bool:
        """Whether `writable` changes no other holder's values: one holder,
        or the shared empty buffer, which `writable` swaps for a private
        one."""
        var count = self._block().count.load()
        return count == 1 or count == _STATIC

    def ptr(self) -> Pointer[_BufferData[Self.T], ImmutAnyOrigin]:
        return Pointer(to=self[])

    def take_values(mut self) -> List[Self.T]:
        """The values themselves, leaving this buffer empty; only for a
        buffer that owns its values and has no other holder. They no
        longer count toward the memory limit: the caller keeps or frees
        them."""
        debug_assert(self.count() == 1)
        ref data = self._block().data
        uncharge(data.charged)
        data.charged = 0
        var values = List[Self.T]()
        swap(values, data.values)
        return values^

    def writable(mut self) -> ref[MutAnyOrigin] List[Self.T]:
        if self.count() != 1 or self.is_borrowed():
            # A private block, never the shared empty one, even when empty.
            self = Self(_BufferData(self[].copy()))
        else:
            # The values change in place: what was found about them goes.
            self[]._forget_facts()
        return self._block().data.values


def _release_shared_list[T: Copyable & Deinitable](context: Int) abi("C"):
    var pointer = Pointer[ArcPointer[List[T]], MutUntrackedOrigin](
        unsafe_from_address=context
    )
    var held = pointer.unsafe_take_pointee()
    dealloc(
        Allocation[ArcPointer[List[T]]](
            unsafe_owned_ptr=pointer,
            layout=Layout[ArcPointer[List[T]]](length=1),
        )
    )
    _ = held^


def _release_shared_buffer[T: Copyable & Deinitable](context: Int) abi("C"):
    var pointer = Pointer[_Buffer[T], MutUntrackedOrigin](
        unsafe_from_address=context
    )
    var held = pointer.unsafe_take_pointee()
    dealloc(
        Allocation[_Buffer[T]](
            unsafe_owned_ptr=pointer,
            layout=Layout[_Buffer[T]](length=1),
        )
    )
    _ = held^


def _drop_statistics(address: Int):
    if address == 0:
        return
    var pointer = Pointer[ArcPointer[_StatsRecord], MutUntrackedOrigin](
        unsafe_from_address=address
    )
    var held = pointer.unsafe_take_pointee()
    dealloc(
        Allocation[ArcPointer[_StatsRecord]](
            unsafe_owned_ptr=pointer,
            layout=Layout[ArcPointer[_StatsRecord]](length=1),
        )
    )
    _ = held^
