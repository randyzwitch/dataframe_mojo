"""Direct-address SUM for one or two bounded dictionaries, including null keys."""
from max.gpu import global_idx
from std.atomic import Atomic
from std.memory import Pointer, bitcast
from .filter_sum import _valid
from .float_predicate import _ordered
from .group_hash import atomic_add_signed96, _key_hash
from .multi_reduce import Bytes, read_integer

# Complement of the first row, non-null count, and an exact signed 96-bit sum.
comptime PAIR_WORDS = 5


@always_inline
def _claim_dictionary_codes(
    codes: UInt32,
    table: Pointer[UInt32, MutUntrackedOrigin],
    capacity: UInt32,
    control: Pointer[UInt32, MutUntrackedOrigin],
) -> UInt32:
    # The all-null tuple has its own slot. Every other packed key is nonzero,
    # so one 32-bit CAS publishes the entire tuple on Apple GPUs.
    if codes == 0:
        return 0
    var index = _key_hash(Int64(codes)) & (capacity - 1)
    var probes = 0
    while probes < Int(capacity):
        if Atomic[UInt32].load(control.unsafe_offset(3)):
            return UInt32.max
        var address = table.unsafe_offset(Int(index))
        var found = Atomic[UInt32].load(address)
        if found == codes:
            return index + 1
        if found == 0:
            if Atomic[UInt32].compare_exchange[weak=True](
                address, found, codes
            ):
                if (
                    Atomic[UInt32].fetch_add(
                        control.unsafe_offset(2), UInt32(1)
                    )
                    >= 65536
                ):
                    _ = Atomic[UInt32].max(control.unsafe_offset(3), UInt32(1))
                    return UInt32.max
                return index + 1
            if found == 0:
                continue
            if found == codes:
                return index + 1
        probes += 1
        index = (index + 1) & (capacity - 1)
    _ = Atomic[UInt32].max(control.unsafe_offset(3), UInt32(1))
    return UInt32.max


# Each lane scans a stripe. Adjacent lanes still read neighboring rows, while
# repetitions inside a stripe can share a count, first-row ticket and sum.
comptime DICTIONARY_STRIPE = 4
comptime SIMD_WIDTH = 32


@always_inline
def _publish_sum(
    slot: Pointer[UInt32, MutUntrackedOrigin],
    first: UInt32,
    count: UInt32,
    total: Int64,
):
    var ticket = ~first
    if ticket > Atomic[UInt32].load(slot):
        _ = Atomic[UInt32].max(slot, ticket)
    if count:
        _ = Atomic[UInt32].fetch_add(slot.unsafe_offset(1), count)
        atomic_add_signed96(slot.unsafe_offset(2), total)


@always_inline
def _single_sum_stripe(
    lane: Int,
    left: Bytes,
    values: Bytes,
    left_bits: Bytes,
    value_bits: Bytes,
    left_offset: UInt32,
    value_offset: UInt32,
    flags: UInt32,
    labels: UInt32,
    value_tag: UInt32,
    base: UInt32,
    length: UInt32,
    slots: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
):
    var first = (lane // SIMD_WIDTH) * (
        SIMD_WIDTH * DICTIONARY_STRIPE
    ) + lane % SIMD_WIDTH
    if first >= Int(length):
        return
    var control = state.unsafe_offset(Int(slots) * PAIR_WORDS)
    if first == 0:
        _ = Atomic[UInt32].fetch_add(control, UInt32(1))
    var pivot = UInt32.max
    var pivot_first = UInt32(0)
    var count = UInt32(0)
    var total = Int64(0)
    for step in range(DICTIONARY_STRIPE):
        var row = first + step * SIMD_WIDTH
        if row >= Int(length):
            break
        var code = labels
        if not (flags & 1) or _valid(left_bits, left_offset, row):
            code = left.unsafe_bitcast[UInt32]()[unsafe_offset=row]
            if code >= labels:
                _ = Atomic[UInt32].max(control.unsafe_offset(1), UInt32(1))
                continue
        if pivot == UInt32.max:
            pivot = code
            pivot_first = base + UInt32(row)
        var valid = not (flags & 4) or _valid(value_bits, value_offset, row)
        var value = read_integer(values, value_tag, row) if valid else Int64(0)
        var slot = state.unsafe_offset(Int(code) * PAIR_WORDS)
        if code != pivot:
            _publish_sum(slot, base + UInt32(row), UInt32(valid), value)
        elif valid:
            count += 1
            var updated = bitcast[DType.int64](
                bitcast[DType.uint64](total) + bitcast[DType.uint64](value)
            )
            # An Int64 stripe can exceed 64 bits before cancellation. Flush the
            # prior subtotal into the exact 96-bit accumulator on signed overflow.
            if (
                value_tag != 0
                and (total < 0) == (value < 0)
                and (updated < 0) != (total < 0)
            ):
                atomic_add_signed96(slot.unsafe_offset(2), total)
                total = value
            else:
                total = updated
    if pivot != UInt32.max:
        _publish_sum(
            state.unsafe_offset(Int(pivot) * PAIR_WORDS),
            pivot_first,
            count,
            total,
        )


@always_inline
def dictionary_span_lanes[striped: Bool](rows: Int) -> Int:
    """Threads needed for this span, including its incomplete last tile."""
    comptime if striped:
        comptime tile = SIMD_WIDTH * DICTIONARY_STRIPE
        return (rows // tile) * SIMD_WIDTH + min(rows % tile, SIMD_WIDTH)
    else:
        return rows


@always_inline
def _mapped_code(
    code: UInt32, domain: UInt64, lookup: Pointer[UInt32, MutUntrackedOrigin]
) -> UInt32:
    if code >= UInt32(domain >> 32):
        return UInt32.max
    var start = UInt32(domain)
    return lookup[unsafe_offset=Int(start - 1) + Int(code)] if start else code


@always_inline
def _dictionary_slot[
    single_key: Bool, translated: Bool = False
](
    left: Bytes,
    right: Bytes,
    left_bits: Bytes,
    right_bits: Bytes,
    left_offset: UInt32,
    right_offset: UInt32,
    flags: UInt32,
    left_labels: UInt32,
    right_labels: UInt32,
    i: Int,
    slots: UInt32,
    table: Pointer[UInt32, MutUntrackedOrigin],
    control: Pointer[UInt32, MutUntrackedOrigin],
    sparse: Bool,
    left_domain: UInt64 = 0,
    right_domain: UInt64 = 0,
) -> UInt32:
    var a = left_labels
    if not (flags & 1) or _valid(left_bits, left_offset, i):
        a = left.unsafe_bitcast[UInt32]()[unsafe_offset=i]
        comptime if translated:
            a = _mapped_code(
                a, left_domain, control.unsafe_offset(4 if sparse else 2)
            )
        if a >= left_labels:
            _ = Atomic[UInt32].max(control.unsafe_offset(1), UInt32(1))
            return UInt32.max
    var b = right_labels
    comptime if not single_key:
        if not (flags & 2) or _valid(right_bits, right_offset, i):
            b = right.unsafe_bitcast[UInt32]()[unsafe_offset=i]
            comptime if translated:
                b = _mapped_code(
                    b, right_domain, control.unsafe_offset(4 if sparse else 2)
                )
            if b >= right_labels:
                _ = Atomic[UInt32].max(control.unsafe_offset(1), UInt32(1))
                return UInt32.max
    var index: UInt32
    if sparse:
        var ca = a + 1 if a < left_labels else UInt32(0)
        var cb = b + 1 if b < right_labels else UInt32(0)
        index = _claim_dictionary_codes(
            (ca << 16) | cb, table, slots - 1, control
        )
    else:
        index = a * (right_labels + 1) + b
    return index


@always_inline
def _dictionary_sum_row[
    single_key: Bool = False, sparse: Bool = False, striped: Bool = False
](
    i: Int,
    left: Bytes,
    right: Bytes,
    values: Bytes,
    left_bits: Bytes,
    right_bits: Bytes,
    value_bits: Bytes,
    left_offset: UInt32,
    right_offset: UInt32,
    value_offset: UInt32,
    flags: UInt32,
    left_labels: UInt32,
    right_labels: UInt32,
    value_tag: UInt32,
    base: UInt32,
    length: UInt32,
    slots: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
):
    comptime if striped:
        if Int(length) > SIMD_WIDTH:
            _single_sum_stripe(
                i,
                left,
                values,
                left_bits,
                value_bits,
                left_offset,
                value_offset,
                flags,
                left_labels,
                value_tag,
                base,
                length,
                slots,
                state,
            )
            return
    if i >= Int(length):
        return
    var table = state.unsafe_offset(Int(slots) * PAIR_WORDS)
    var control = table.unsafe_offset(Int(slots - 1)) if sparse else table
    if i == 0:
        _ = Atomic[UInt32].fetch_add(control, UInt32(1))
    var index = _dictionary_slot[single_key](
        left,
        right,
        left_bits,
        right_bits,
        left_offset,
        right_offset,
        flags,
        left_labels,
        right_labels,
        i,
        slots,
        table,
        control,
        sparse,
    )
    if index == UInt32.max:
        return
    var slot = state.unsafe_offset(Int(index) * PAIR_WORDS)
    var ticket = ~(base + UInt32(i))
    if ticket > Atomic[UInt32].load(slot):
        _ = Atomic[UInt32].max(slot, ticket)
    if not (flags & 4) or _valid(value_bits, value_offset, i):
        _ = Atomic[UInt32].fetch_add(slot.unsafe_offset(1), UInt32(1))
        atomic_add_signed96(
            slot.unsafe_offset(2), read_integer(values, value_tag, i)
        )


def dictionary_pair_sum[
    single_key: Bool = False, sparse: Bool = False, striped: Bool = False
](
    left: Bytes,
    right: Bytes,
    values: Bytes,
    left_bits: Bytes,
    right_bits: Bytes,
    value_bits: Bytes,
    left_offset: UInt32,
    right_offset: UInt32,
    value_offset: UInt32,
    flags: UInt32,
    left_labels: UInt32,
    right_labels: UInt32,
    value_tag: UInt32,
    base: UInt32,
    length: UInt32,
    slots: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
):
    _dictionary_sum_row[single_key, sparse, striped](
        global_idx.x,
        left,
        right,
        values,
        left_bits,
        right_bits,
        value_bits,
        left_offset,
        right_offset,
        value_offset,
        flags,
        left_labels,
        right_labels,
        value_tag,
        base,
        length,
        slots,
        state,
    )


def dictionary_pair_sum_two_spans[
    single_key: Bool, sparse: Bool, striped: Bool = False
](
    left0: Bytes,
    right0: Bytes,
    values0: Bytes,
    lbits0: Bytes,
    rbits0: Bytes,
    vbits0: Bytes,
    left1: Bytes,
    right1: Bytes,
    values1: Bytes,
    lbits1: Bytes,
    rbits1: Bytes,
    vbits1: Bytes,
    left_offsets: UInt64,
    right_offsets: UInt64,
    value_offsets: UInt64,
    flags: UInt32,
    left_labels: UInt32,
    right_labels: UInt32,
    value_tag: UInt32,
    base: UInt32,
    first_rows: UInt32,
    second_rows: UInt32,
    slots: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
):
    # Each lane reads its owner's original buffers. The two spans share the
    # same atomic result slots; first-row tickets retain their global offsets.
    var i = global_idx.x
    var first_lanes = dictionary_span_lanes[striped](Int(first_rows))
    if i < first_lanes:
        _dictionary_sum_row[single_key, sparse, striped](
            i,
            left0,
            right0,
            values0,
            lbits0,
            rbits0,
            vbits0,
            UInt32(left_offsets),
            UInt32(right_offsets),
            UInt32(value_offsets),
            flags & 7,
            left_labels,
            right_labels,
            value_tag,
            base,
            first_rows,
            slots,
            state,
        )
    else:
        _dictionary_sum_row[single_key, sparse, striped](
            i - first_lanes,
            left1,
            right1,
            values1,
            lbits1,
            rbits1,
            vbits1,
            UInt32(left_offsets >> 32),
            UInt32(right_offsets >> 32),
            UInt32(value_offsets >> 32),
            flags >> 3,
            left_labels,
            right_labels,
            value_tag,
            base + first_rows,
            second_rows,
            slots,
            state,
        )


# Single-span flags and paired-span metadata share the same key and row bits.
comptime FUSED_LOW_WORDS = UInt32(8)
comptime FUSED_SPARSE_TABLE = UInt32(16)


@always_inline
def _update_extremum(
    field: Pointer[UInt32, MutUntrackedOrigin],
    high: UInt32,
    low: UInt32,
    resolve_low: Bool,
):
    if resolve_low:
        # Every span has finished publishing high words before this dispatch.
        # Only rows sharing the winning high word can supply its low word.
        if field[] == high:
            _ = Atomic[UInt32].max(field.unsafe_offset(1), low)
    else:
        _ = Atomic[UInt32].max(field, high)


@always_inline
def _update_dictionary_field(
    row: Int,
    base: UInt32,
    value: Bytes,
    bits: Bytes,
    descriptor: UInt64,
    slot: Pointer[UInt32, MutUntrackedOrigin],
    resolve_low: Bool,
):
    # Offset zero is the first-row ticket and never names a value field.
    var offset = Int((descriptor >> 8) & 255)
    var wide = (descriptor & 3) == 1
    var extrema = descriptor & (32 | 64)
    if not offset or (resolve_low and (not wide or not extrema)):
        return
    if descriptor & 4 and not _valid(bits, UInt32(descriptor >> 32), row):
        return
    var field = slot.unsafe_offset(offset)
    var count = Bool(descriptor & 16)
    var needs_sum = Bool(descriptor & 8)
    if not resolve_low:
        if count:
            _ = Atomic[UInt32].fetch_add(field, UInt32(1))
        if needs_sum:
            atomic_add_signed96(
                field.unsafe_offset(Int(count)),
                read_integer(value, UInt32(descriptor & 3), row),
            )
    if extrema:
        # Flipping the sign bit gives unsigned order. Complement both words
        # for MIN so all output cells can start at zero and use atomic max.
        var words = value.unsafe_bitcast[UInt32]()
        var raw = words[unsafe_offset=2 * row + 1 if wide else row]
        var high = raw ^ UInt32(0x80000000)
        var low = words[unsafe_offset=2 * row] if resolve_low else UInt32(0)
        var pos = Int(count) + 3 * Int(needs_sum)
        if (descriptor & 3) == 2:
            var magnitude = raw & UInt32(0x7FFF_FFFF)
            if magnitude > 0x7F80_0000:
                # NaNs count toward COUNT, but lose to every numeric value.
                return
            if magnitude == 0:
                # Physical input rows are below Int32.max. The complemented
                # absolute row leaves a bit for the sign; max takes the first.
                var ticket = (~(base + UInt32(row)) << 1) | (raw >> 31)
                _ = Atomic[UInt32].max(field.unsafe_offset(pos), ticket)
            pos += 1
            high = _ordered(raw)
        if descriptor & 32:
            _update_extremum(field.unsafe_offset(pos), ~high, ~low, resolve_low)
            pos += 1 + Int(wide)
        if descriptor & 64:
            _update_extremum(field.unsafe_offset(pos), high, low, resolve_low)


@always_inline
def _fused_row[
    single_key: Bool, translated: Bool = False
](
    i: Int,
    left: Bytes,
    right: Bytes,
    left_bits: Bytes,
    right_bits: Bytes,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    d0: UInt64,
    d1: UInt64,
    d2: UInt64,
    d3: UInt64,
    left_offset: UInt32,
    right_offset: UInt32,
    flags: UInt32,
    left_labels: UInt32,
    right_labels: UInt32,
    base: UInt32,
    length: UInt32,
    slots: UInt32,
    stride: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
    sparse: Bool,
    left_domain: UInt64 = 0,
    right_domain: UInt64 = 0,
    keep: Bool = True,
):
    if i >= Int(length):
        return
    var table = state.unsafe_offset(Int(slots) * Int(stride))
    var control = table.unsafe_offset(Int(slots - 1)) if sparse else table
    if i == 0:
        _ = Atomic[UInt32].fetch_add(control, UInt32(1))
    if not keep:
        return
    var index = _dictionary_slot[single_key, translated](
        left,
        right,
        left_bits,
        right_bits,
        left_offset,
        right_offset,
        flags,
        left_labels,
        right_labels,
        i,
        slots,
        table,
        control,
        sparse,
        left_domain,
        right_domain,
    )
    if index == UInt32.max:
        return
    var slot = state.unsafe_offset(Int(index) * Int(stride))
    var resolve_low = Bool(flags & FUSED_LOW_WORDS)
    if not resolve_low:
        var ticket = ~(base + UInt32(i))
        if ticket > Atomic[UInt32].load(slot):
            _ = Atomic[UInt32].max(slot, ticket)
        if flags & 4:
            _ = Atomic[UInt32].fetch_add(slot.unsafe_offset(1), UInt32(1))
    _update_dictionary_field(i, base, v0, b0, d0, slot, resolve_low)
    _update_dictionary_field(i, base, v1, b1, d1, slot, resolve_low)
    _update_dictionary_field(i, base, v2, b2, d2, slot, resolve_low)
    _update_dictionary_field(i, base, v3, b3, d3, slot, resolve_low)


def dictionary_fused[
    single_key: Bool, sparse: Bool, translated: Bool = False
](
    left: Bytes,
    right: Bytes,
    left_bits: Bytes,
    right_bits: Bytes,
    v0: Bytes,
    v1: Bytes,
    v2: Bytes,
    v3: Bytes,
    b0: Bytes,
    b1: Bytes,
    b2: Bytes,
    b3: Bytes,
    d0: UInt64,
    d1: UInt64,
    d2: UInt64,
    d3: UInt64,
    left_offset: UInt32,
    right_offset: UInt32,
    flags: UInt32,
    left_labels: UInt32,
    right_labels: UInt32,
    base: UInt32,
    length: UInt32,
    slots: UInt32,
    stride: UInt32,
    state: Pointer[UInt32, MutUntrackedOrigin],
    left_domain: UInt64 = 0,
    right_domain: UInt64 = 0,
):
    _fused_row[single_key, translated](
        global_idx.x,
        left,
        right,
        left_bits,
        right_bits,
        v0,
        v1,
        v2,
        v3,
        b0,
        b1,
        b2,
        b3,
        d0,
        d1,
        d2,
        d3,
        left_offset,
        right_offset,
        flags,
        left_labels,
        right_labels,
        base,
        length,
        slots,
        stride,
        state,
        sparse,
        left_domain,
        right_domain,
    )


# The key bitmap offsets, flags and row count precede four two-word field
# descriptors. The region is read-only for the duration of the dispatch.
comptime FUSED_SPAN_WORDS = 12
comptime FUSED_PAIR_HEADER = 5
# Translated spans append two 64-bit local code domain descriptors.
comptime FUSED_MAPPED_SPAN_WORDS = FUSED_SPAN_WORDS + 4


@always_inline
def _span_descriptor(
    descriptor: Pointer[UInt32, UntrackedOrigin[mut=False]], index: Int
) -> UInt64:
    var offset = 4 + 2 * index
    return UInt64(descriptor[unsafe_offset=offset]) | (
        UInt64(descriptor[unsafe_offset=offset + 1]) << 32
    )


def dictionary_fused_two_spans[
    single_key: Bool, sparse: Bool, translated: Bool = False
](
    left_a: Bytes,
    right_a: Bytes,
    left_bits_a: Bytes,
    right_bits_a: Bytes,
    v0_a: Bytes,
    v1_a: Bytes,
    v2_a: Bytes,
    v3_a: Bytes,
    b0_a: Bytes,
    b1_a: Bytes,
    b2_a: Bytes,
    b3_a: Bytes,
    left_b: Bytes,
    right_b: Bytes,
    left_bits_b: Bytes,
    right_bits_b: Bytes,
    v0_b: Bytes,
    v1_b: Bytes,
    v2_b: Bytes,
    v3_b: Bytes,
    b0_b: Bytes,
    b1_b: Bytes,
    b2_b: Bytes,
    b3_b: Bytes,
    phase_flags: UInt32,
    metadata: Pointer[UInt32, UntrackedOrigin[mut=False]],
    state: Pointer[UInt32, MutUntrackedOrigin],
):
    var i = global_idx.x
    var left_labels = metadata[unsafe_offset=0]
    var right_labels = metadata[unsafe_offset=1]
    var base = metadata[unsafe_offset=2]
    var slots = metadata[unsafe_offset=3]
    var stride = metadata[unsafe_offset=4]
    # Translated two-key scans share one compiled pipeline across table layouts.
    # The dispatch sets the address calculation for every thread in the grid.
    var sparse_table = sparse or (
        translated and not single_key and Bool(phase_flags & FUSED_SPARSE_TABLE)
    )
    var descriptors = metadata.unsafe_offset(FUSED_PAIR_HEADER)
    comptime span_words = FUSED_MAPPED_SPAN_WORDS if translated else FUSED_SPAN_WORDS
    var second = descriptors.unsafe_offset(span_words)
    var first_rows = descriptors[unsafe_offset=3]
    # Read domains from the same span as the row's key buffers. Selecting
    # a descriptor pointer before this branch produces invalid domains on M1.
    if i < Int(first_rows):
        _fused_row[single_key, translated](
            i,
            left_a,
            right_a,
            left_bits_a,
            right_bits_a,
            v0_a,
            v1_a,
            v2_a,
            v3_a,
            b0_a,
            b1_a,
            b2_a,
            b3_a,
            _span_descriptor(descriptors, 0),
            _span_descriptor(descriptors, 1),
            _span_descriptor(descriptors, 2),
            _span_descriptor(descriptors, 3),
            descriptors[unsafe_offset=0],
            descriptors[unsafe_offset=1],
            descriptors[unsafe_offset=2] | phase_flags,
            left_labels,
            right_labels,
            base,
            descriptors[unsafe_offset=3],
            slots,
            stride,
            state,
            sparse_table,
            _span_descriptor(descriptors, 4) if translated else UInt64(0),
            _span_descriptor(descriptors, 5) if translated
            and not single_key else UInt64(0),
        )
    else:
        _fused_row[single_key, translated](
            i - Int(first_rows),
            left_b,
            right_b,
            left_bits_b,
            right_bits_b,
            v0_b,
            v1_b,
            v2_b,
            v3_b,
            b0_b,
            b1_b,
            b2_b,
            b3_b,
            _span_descriptor(second, 0),
            _span_descriptor(second, 1),
            _span_descriptor(second, 2),
            _span_descriptor(second, 3),
            second[unsafe_offset=0],
            second[unsafe_offset=1],
            second[unsafe_offset=2] | phase_flags,
            left_labels,
            right_labels,
            base + first_rows,
            second[unsafe_offset=3],
            slots,
            stride,
            state,
            sparse_table,
            _span_descriptor(second, 4) if translated else UInt64(0),
            _span_descriptor(second, 5) if translated
            and not single_key else UInt64(0),
        )
