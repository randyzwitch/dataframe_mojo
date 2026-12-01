"""Exact distinct records shared by ordered submissions of independent input spans."""
from std.atomic import Atomic
from std.memory import Pointer, unsafe_stack_allocation
from max.gpu import global_idx, thread_idx, block_dim
from max.gpu.sync import barrier
from .fragment_descriptor import span_word
from .distinct_reduce import distinct_valid, add_distinct_sum
from .distinct_value import distinct_canonical, distinct_hash
from .group_hash import NO_GROUP, atomic_add_96_words
from .group_state import atomic_or
from .multi_reduce import Bytes
from .ordered_value import ordered_bits
from .word_group import claim_word_group
from ...group_layout import GROUP_CAPACITY_FAULT
from ...distinct_layout import DISTINCT_CAPACITY_FAULT, MAX_DISTINCT_PROBES

comptime Words = Pointer[UInt32, MutUntrackedOrigin]
comptime DISTINCT_BLOCK_ROWS = 256
# Half as many local entries as input lanes. Each entry holds a group ticket,
# a row count, a valid count and three limbs of the signed sum.
comptime LOCAL_GROUP_SLOTS = DISTINCT_BLOCK_ROWS // 2
comptime LOCAL_GROUP_WORDS = 6


def use_local_distinct_sums(sampled_groups: Int, span_rows: Int) -> Bool:
    # Amortize a flush over at least two rows per estimated group. Sampling
    # only selects a kernel. Unseen groups and hash collisions remain exact.
    return sampled_groups > 0 and 2 * sampled_groups <= min(
        span_rows, DISTINCT_BLOCK_ROWS
    )


@always_inline
def count_new_value(count: Words, control: Words, capacity: UInt32):
    if (
        Atomic[UInt32].fetch_add(control.unsafe_offset(3), UInt32(1))
        >= capacity // 2
    ):
        atomic_or(control.unsafe_offset(1), DISTINCT_CAPACITY_FAULT)
    else:
        _ = Atomic[UInt32].fetch_add(count, UInt32(1))


def chunked_distinct_partials(
    keys: Bytes,
    key_bits: Bytes,
    values: Bytes,
    value_bits: Bytes,
    key_descriptor: UInt64,
    value_descriptor: UInt64,
    base: UInt32,
    length: UInt32,
    groups: UInt32,
    capacity: UInt32,
    scratch: Words,
):
    scan_distinct[False](
        keys,
        key_bits,
        values,
        value_bits,
        key_descriptor,
        value_descriptor,
        base,
        length,
        groups,
        capacity,
        scratch,
        keys,
        key_bits,
        key_descriptor,
        0,
    )


@fieldwise_init
struct _Input(Copyable, Movable):
    var keys: Bytes
    var key_bits: Bytes
    var values: Bytes
    var value_bits: Bytes
    var key_descriptor: UInt64
    var value_descriptor: UInt64
    var base: UInt32
    var length: UInt32

    @always_inline
    def matches(
        self, ticket_row: UInt32, key_valid: Bool, key: UInt32, value: UInt64
    ) -> Bool:
        # Only non-null values claim distinct records. A current-dispatch
        # winner always refers to immutable, directly bound input storage.
        var row = Int(ticket_row - self.base)
        var tag = UInt32(self.value_descriptor >> 33)
        return (
            distinct_valid(self.key_bits, self.key_descriptor, row) == key_valid
            and (
                not key_valid
                or self.keys.unsafe_bitcast[UInt32]()[unsafe_offset=row] == key
            )
            and distinct_canonical(ordered_bits(self.values, tag, row), tag)
            == value
        )


def scan_distinct[
    mixed: Bool, local_sums: Bool = False
](
    keys: Bytes,
    key_bits: Bytes,
    values: Bytes,
    value_bits: Bytes,
    key_descriptor: UInt64,
    value_descriptor: UInt64,
    base: UInt32,
    length: UInt32,
    groups: UInt32,
    capacity: UInt32,
    scratch: Words,
    sum_values: Bytes,
    sum_bits: Bytes,
    sum_descriptor: UInt64,
    aggregate_stride: UInt32,
):
    var span = _Input(
        keys,
        key_bits,
        values,
        value_bits,
        key_descriptor,
        value_descriptor,
        base,
        length,
    )
    _scan_span[mixed, local_sums, False](
        global_idx.x,
        span,
        span,
        base,
        groups,
        capacity,
        scratch,
        sum_values,
        sum_bits,
        sum_descriptor,
        aggregate_stride,
    )


def scan_distinct_pair[
    mixed: Bool, local_sums: Bool
](
    left_keys: Bytes,
    left_key_bits: Bytes,
    left_values: Bytes,
    left_value_bits: Bytes,
    left_sum: Bytes,
    left_sum_bits: Bytes,
    right_keys: Bytes,
    right_key_bits: Bytes,
    right_values: Bytes,
    right_value_bits: Bytes,
    right_sum: Bytes,
    right_sum_bits: Bytes,
    left_kd: UInt64,
    left_vd: UInt64,
    left_sd: UInt64,
    right_kd: UInt64,
    right_vd: UInt64,
    right_sd: UInt64,
    base: UInt32,
    lengths: UInt64,
    groups: UInt32,
    capacity: UInt32,
    scratch: Words,
    aggregate_stride: UInt32,
):
    var left_rows = span_word[False](lengths)
    var left = _Input(
        left_keys,
        left_key_bits,
        left_values,
        left_value_bits,
        left_kd,
        left_vd,
        base,
        left_rows,
    )
    var right = _Input(
        right_keys,
        right_key_bits,
        right_values,
        right_value_bits,
        right_kd,
        right_vd,
        base + left_rows,
        span_word[True](lengths),
    )
    # Every workgroup binds one physical span. In a partial last block,
    # padded lanes return NO_GROUP and still join the local-SUM barriers.
    var split = (
        (Int(left_rows) + DISTINCT_BLOCK_ROWS - 1) // DISTINCT_BLOCK_ROWS
    ) * DISTINCT_BLOCK_ROWS
    var row = global_idx.x
    if row < split:
        _scan_span[mixed, local_sums, True](
            row,
            left,
            right,
            base,
            groups,
            capacity,
            scratch,
            left_sum,
            left_sum_bits,
            left_sd,
            aggregate_stride,
        )
    else:
        _scan_span[mixed, local_sums, True](
            row - split,
            right,
            left,
            base,
            groups,
            capacity,
            scratch,
            right_sum,
            right_sum_bits,
            right_sd,
            aggregate_stride,
        )


@always_inline
def _scan_span[
    mixed: Bool, local_sums: Bool, paired: Bool
](
    row: Int,
    span: _Input,
    peer: _Input,
    dispatch_base: UInt32,
    groups: UInt32,
    capacity: UInt32,
    scratch: Words,
    sum_values: Bytes,
    sum_bits: Bytes,
    sum_descriptor: UInt64,
    aggregate_stride: UInt32,
):
    var group = _scan_distinct_row[mixed, paired](
        row, span, peer, dispatch_base, groups, capacity, scratch
    )
    comptime if mixed:
        var wide = (UInt32(span.value_descriptor >> 33) & 3) == 1
        var states = scratch.unsafe_offset(
            4 + 4 * Int(groups) + (3 + Int(wide)) * Int(capacity)
        )
        comptime if local_sums:
            _publish_workgroup(
                row,
                group,
                states,
                aggregate_stride,
                sum_values,
                sum_bits,
                sum_descriptor,
            )
        else:
            if group != NO_GROUP:
                _add_row(
                    row,
                    states.unsafe_offset(Int(group) * Int(aggregate_stride)),
                    aggregate_stride,
                    sum_values,
                    sum_bits,
                    sum_descriptor,
                )


@always_inline
def _add_row(
    row: Int,
    state: MutPointer[UInt32, _, address_space=_],
    stride: UInt32,
    values: Bytes,
    bits: Bytes,
    descriptor: UInt64,
):
    if stride & 1:
        _ = Atomic[UInt32].fetch_add(state, UInt32(1))
    if stride >= 4:
        add_distinct_sum(
            state.unsafe_offset(Int(stride & 1)),
            values,
            bits,
            descriptor,
            row,
        )


@always_inline
def _publish_workgroup(
    row: Int,
    group: UInt32,
    states: Words,
    stride: UInt32,
    values: Bytes,
    bits: Bytes,
    descriptor: UInt64,
):
    var table = unsafe_stack_allocation[
        LOCAL_GROUP_SLOTS * LOCAL_GROUP_WORDS, UInt32, address_space=.shared
    ]()
    var lane = thread_idx.x
    for i in range(lane, LOCAL_GROUP_SLOTS * LOCAL_GROUP_WORDS, block_dim.x):
        table[unsafe_offset=i] = 0
    barrier()
    if group != NO_GROUP:
        var local = table.unsafe_offset(
            Int(group & (LOCAL_GROUP_SLOTS - 1)) * LOCAL_GROUP_WORDS
        )
        var ticket = group + 1
        var owner = Atomic[UInt32].load(local)
        if not owner:
            if Atomic[UInt32].compare_exchange[weak=True](local, owner, ticket):
                owner = ticket
        if owner == ticket:
            _add_row(
                row, local.unsafe_offset(1), stride, values, bits, descriptor
            )
        else:
            # One attempt bounds contention. A collision or spurious failure
            # contributes directly to the global slot for this same group.
            _add_row(
                row,
                states.unsafe_offset(Int(group) * Int(stride)),
                stride,
                values,
                bits,
                descriptor,
            )
    barrier()
    # Every lane, including rows beyond the end or after an insertion fault,
    # participates in both barriers before anyone reads a partial.
    for i in range(lane, LOCAL_GROUP_SLOTS, block_dim.x):
        var local = table.unsafe_offset(i * LOCAL_GROUP_WORDS)
        var ticket = local[unsafe_offset=0]
        if ticket:
            var state = states.unsafe_offset(Int(ticket - 1) * Int(stride))
            var row_words = Int(stride & 1)
            if row_words:
                _ = Atomic[UInt32].fetch_add(state, local[unsafe_offset=1])
            if stride >= 4:
                var count = local[unsafe_offset=1 + row_words]
                if count:
                    _ = Atomic[UInt32].fetch_add(
                        state.unsafe_offset(row_words), count
                    )
                    atomic_add_96_words(
                        state.unsafe_offset(row_words + 1),
                        local[unsafe_offset=row_words + 2],
                        local[unsafe_offset=row_words + 3],
                        local[unsafe_offset=row_words + 4],
                    )


@always_inline
def _scan_distinct_row[
    mixed: Bool, paired: Bool
](
    row: Int,
    span: _Input,
    peer: _Input,
    dispatch_base: UInt32,
    groups: UInt32,
    capacity: UInt32,
    scratch: Words,
) -> UInt32:
    var keys = span.keys
    var key_bits = span.key_bits
    var values = span.values
    var value_bits = span.value_bits
    var key_descriptor = span.key_descriptor
    var value_descriptor = span.value_descriptor
    var base = span.base
    var length = span.length
    if row >= Int(length):
        return NO_GROUP
    if row == 0:
        _ = Atomic[UInt32].fetch_add(scratch.unsafe_offset(2), UInt32(1))
    var group_table = scratch.unsafe_offset(4 + 3 * Int(groups))
    var key_valid = distinct_valid(key_bits, key_descriptor, row)
    var key = keys.unsafe_bitcast[UInt32]()[
        unsafe_offset=row
    ] if key_valid else UInt32(0)
    var value_valid = distinct_valid(value_bits, value_descriptor, row)
    var tag = UInt32(value_descriptor >> 33)
    var value = distinct_canonical(
        ordered_bits(values, tag, row), tag
    ) if value_valid else UInt64(0)
    # The first row of each equal (key, value) run publishes its exact pair.
    # Row zero always represents its own span; owners can change there.
    var repeated = False
    var same_key = False
    if row > 0:
        var prev = row - 1
        same_key = distinct_valid(
            key_bits, key_descriptor, prev
        ) == key_valid and (
            not key_valid
            or keys.unsafe_bitcast[UInt32]()[unsafe_offset=prev] == key
        )
        if (
            same_key
            and distinct_valid(value_bits, value_descriptor, prev)
            == value_valid
        ):
            if (
                not value_valid
                or distinct_canonical(ordered_bits(values, tag, prev), tag)
                == value
            ):
                comptime if mixed:
                    repeated = True
                else:
                    return NO_GROUP
    # Finish discovering groups even if the value table filled earlier.
    # The host can then retain the original group table on a value-only retry.
    var group = claim_word_group[GROUP_CAPACITY_FAULT](
        key, key_valid, group_table, groups, scratch
    )
    if group == NO_GROUP or repeated:
        return group
    var ticket = base + UInt32(row) + 1
    var first = scratch.unsafe_offset(4 + Int(group))
    # Only the first row of a key run can establish an earlier group.
    var first_ticket = ~(ticket - 1)
    if not same_key and first_ticket > Atomic[UInt32].load(first):
        _ = Atomic[UInt32].max(first, first_ticket)
    var count = first.unsafe_offset(Int(groups))
    if not value_valid:
        # Null participates in the original table's load limit and in the
        # all-values count exactly once per group, even across dispatches.
        var flag = count.unsafe_offset(Int(groups))
        var seen = Atomic[UInt32].load(flag)
        while seen == 0:
            if Atomic[UInt32].compare_exchange[weak=True](
                flag, seen, UInt32(1)
            ):
                count_new_value(count, scratch, capacity)
                break
        return group

    var wide = (tag & 3) == 1
    var record_words = 3 + Int(wide)
    var slot = distinct_hash(value, True, tag, group) & (capacity - 1)
    var records = group_table.unsafe_offset(Int(groups))
    var probes = 0
    while probes < MAX_DISTINCT_PROBES:
        if Atomic[UInt32].load(scratch.unsafe_offset(1)):
            return group
        var record = records.unsafe_offset(Int(slot) * record_words)
        var owner = Atomic[UInt32].load(record)
        if owner == 0:
            if Atomic[UInt32].compare_exchange[weak=True](
                record, owner, ticket
            ):
                record[unsafe_offset=1] = group
                record[unsafe_offset=2] = UInt32(value)
                if wide:
                    record[unsafe_offset=3] = UInt32(value >> 32)
                count_new_value(count, scratch, capacity)
                return group
            if owner == 0:
                continue

        # CAS publishes the row ticket before the remaining words. Threads
        # in its own dispatch compare immutable input rows. Once that dispatch
        # has finished, its compact record is ready for every later span.
        var previous = owner - 1
        if previous < dispatch_base:
            if (
                record[unsafe_offset=1] == group
                and record[unsafe_offset=2] == UInt32(value)
                and (not wide or record[unsafe_offset=3] == UInt32(value >> 32))
            ):
                return group
        else:
            comptime if paired:
                if previous < span.base or previous >= span.base + span.length:
                    if peer.matches(previous, key_valid, key, value):
                        return group
                elif span.matches(previous, key_valid, key, value):
                    return group
            else:
                if span.matches(previous, key_valid, key, value):
                    return group
        slot = (slot + 1) & (capacity - 1)
        probes += 1
    atomic_or(scratch.unsafe_offset(1), DISTINCT_CAPACITY_FAULT)
    return group
