"""How often each distinct value occurs in each group, for `mode` and
`value_counts`.

Every group's values share one open-addressing hash table of (group, value)
pairs, and each group's pairs are chained newest first. A group therefore
costs one word until a value reaches it, and one pair per distinct value
after that: no group allocates anything of its own, however many there are.
"""
from std.math import isnan
from std.memory import bitcast

from dataframe.kernels.distinct_statistics import _hash_bytes, _mix


@fieldwise_init
struct _Pair(Copyable, ImplicitlyCopyable, Movable):
    """One distinct value of one group."""

    # The value (an integer, a float's equality key), or a string's hash and
    # length.
    var key: Int128
    var group: Int
    # The group's pair made before this one, or -1.
    var next: Int
    var count: Int64


@fieldwise_init
struct _Ordered(Copyable, ImplicitlyCopyable, Movable):
    """A pair and what it sorts by."""

    var key: Int128
    var pair: Int


def _by_key(a: _Ordered, b: _Ordered) -> Bool:
    return a.key < b.key


def _float_order(value: Float64) -> Int128:
    """An integer that orders as `value` does, NaN above every number."""
    if isnan(value):
        return Int128(Int64.max)
    var bits = bitcast[DType.int64](value)
    return Int128(bits ^ ((bits >> 63) & Int64.max))


struct ValueCounts(Copyable, Movable):
    var pairs: List[_Pair]
    # Each group's newest pair, or -1.
    var newest: List[Int]
    # Each group's nulls.
    var nulls: List[Int64]
    # A pair's index plus one (0: free), found from the pair's hash.
    var slots: List[Int]
    # Per pair, the first value seen when values are floats (-0.0 and 0.0
    # are one value, as all NaNs are) or strings; else empty.
    var floats: List[Float64]
    var texts: List[String]

    def __init__(out self, groups: Int):
        self.pairs = List[_Pair]()
        self.newest = List[Int](length=groups, fill=-1)
        self.nulls = List[Int64](length=groups, fill=0)
        self.slots = List[Int]()
        self.floats = List[Float64]()
        self.texts = List[String]()

    def grow(mut self, groups: Int):
        """Room for groups up to `groups`, the new ones empty."""
        if groups > len(self.newest):
            self.newest.resize(groups, -1)
            self.nulls.resize(groups, 0)

    @staticmethod
    @always_inline
    def _hash(group: Int, key: Int128) -> Int:
        var bits = UInt128(key)
        var low = UInt64(bits & UInt128(0xFFFFFFFFFFFFFFFF))
        var high = UInt64(bits >> 64)
        return Int(
            _mix(
                low
                ^ (high * UInt64(0xC6A4A7935BD1E995))
                ^ (UInt64(group) * UInt64(0x9E3779B97F4A7C15))
            )
            >> 1
        )

    def _rebuild(mut self):
        """Twice the slots, every pair put back."""
        var capacity = max(16, 2 * len(self.slots))
        self.slots = List[Int](length=capacity, fill=0)
        var mask = capacity - 1
        for p in range(len(self.pairs)):
            ref pair = self.pairs[p]
            var slot = Self._hash(pair.group, pair.key) & mask
            while self.slots[slot] != 0:
                slot = (slot + 1) & mask
            self.slots[slot] = p + 1

    @always_inline
    def _add[
        text: Bool = False
    ](
        mut self, group: Int, key: Int128, count: Int64, value: StringSpan
    ) -> Bool:
        """`count` more of the value in the group; whether it is new there."""
        if 2 * len(self.pairs) >= len(self.slots):
            self._rebuild()
        var mask = len(self.slots) - 1
        var slot = Self._hash(group, key) & mask
        while True:
            var at = self.slots[slot] - 1
            if at < 0:
                self.slots[slot] = len(self.pairs) + 1
                self.pairs.append(_Pair(key, group, self.newest[group], count))
                self.newest[group] = len(self.pairs) - 1
                return True
            ref pair = self.pairs[at]
            if pair.key == key and pair.group == group:
                comptime if text:
                    if StringSpan(self.texts[at]) != value:
                        slot = (slot + 1) & mask
                        continue
                pair.count += count
                return False
            slot = (slot + 1) & mask

    @always_inline
    def add(mut self, group: Int, value: Int128, count: Int64 = 1):
        """`count` more of an integer (a Boolean as 0 or 1)."""
        _ = self._add(group, value, count, "")

    @always_inline
    def add_float(mut self, group: Int, value: Float64, count: Int64 = 1):
        var key = UInt64(0)
        if isnan(value):
            key = UInt64(0x7FF8000000000000)
        elif value != 0:
            key = bitcast[DType.uint64](value)
        if self._add(group, Int128(key), count, ""):
            self.floats.append(value)

    def add_text(mut self, group: Int, value: StringSpan, count: Int64 = 1):
        var bytes = value.as_bytes()
        var key = (Int128(len(bytes)) << 64) | Int128(_hash_bytes(bytes))
        if self._add[True](group, key, count, value):
            self.texts.append(String(value))

    def merge(mut self, group: Int, other: Self, source: Int):
        """The values of `other`'s group `source` into `group`."""
        self.nulls[group] += other.nulls[source]
        var at = other.newest[source]
        while at >= 0:
            ref pair = other.pairs[at]
            if len(other.texts) > 0:
                if self._add[True](
                    group, pair.key, pair.count, other.texts[at]
                ):
                    self.texts.append(other.texts[at])
            elif self._add(group, pair.key, pair.count, ""):
                if len(other.floats) > 0:
                    self.floats.append(other.floats[at])
            at = pair.next

    def ascending(self, group: Int) -> List[Int]:
        """The group's pairs in the order of their values."""
        var found = List[_Ordered]()
        var at = self.newest[group]
        while at >= 0:
            ref pair = self.pairs[at]
            found.append(
                _Ordered(
                    pair.key if len(self.floats)
                    == 0 else _float_order(self.floats[at]),
                    at,
                )
            )
            at = pair.next
        var out = List[Int](capacity=len(found))
        if len(self.texts) > 0:
            for item in found:
                out.append(item.pair)
            ref texts = self.texts

            def less(a: Int, b: Int) {imm texts} -> Bool:
                return texts[a] < texts[b]

            sort(out, less)
            return out^
        sort(found, _by_key)
        for item in found:
            out.append(item.pair)
        return out^

    def most_frequent(self, group: Int) -> List[Int]:
        """The group's pairs of its highest count, in the order of their
        values, then -1 when its nulls are as many."""
        var best = self.nulls[group]
        var at = self.newest[group]
        while at >= 0:
            best = max(best, self.pairs[at].count)
            at = self.pairs[at].next
        var out = List[Int]()
        if best == 0:
            return out^
        for pair in self.ascending(group):
            if self.pairs[pair].count == best:
                out.append(pair)
        if self.nulls[group] == best:
            out.append(-1)
        return out^

    def counts_of(self, group: Int, pair: Int) -> Int64:
        """How often a pair's value occurs; a null's (-1) count."""
        return self.pairs[pair].count if pair >= 0 else self.nulls[group]

    def every(self, group: Int, by_count: Bool) -> List[Int]:
        """The group's pairs in the order of their values, its nulls (-1)
        last, or with `by_count` the most frequent first, ties in that
        order."""
        var out = self.ascending(group)
        if self.nulls[group] > 0:
            out.append(-1)
        if not by_count:
            return out^
        var ranked = List[_Ordered](capacity=len(out))
        for k in range(len(out)):
            ranked.append(
                _Ordered(
                    (-Int128(self.counts_of(group, out[k])) << 64) + Int128(k),
                    out[k],
                )
            )
        sort(ranked, _by_key)
        for k in range(len(ranked)):
            out[k] = ranked[k].pair
        return out^
