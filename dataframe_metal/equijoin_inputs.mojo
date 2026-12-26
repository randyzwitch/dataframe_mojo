"""Bind tuple fields independently, resolving dictionary labels without decoding rows."""

from max.gpu.host import DeviceBuffer
from dataframe import DataFrame, DataType, Series, StringColumn
from .accelerator.faults import data_fault
from .accelerator.gpu.equijoin import encode_join_field
from .accelerator.gpu.target import MetalContext
from .accelerator.gpu.erased_input import NumericView, numeric_views
from .accelerator.gpu.query_scope import Scope
from .accelerator.gpu.typed_storage import NativeColumnAny
from .dictionary_domain import group_dictionary_domain
from .dictionary_group import _signed_group_codes
from .dictionary_numeric_metadata import DICTIONARY_MAP_STORAGE_BYTES
from .group_keys import tuple_descriptor


@fieldwise_init
struct JoinWindow(Copyable, Movable):
    var view: NumericView
    var descriptor: UInt64
    var base: Int
    var field: Int
    var build: Bool
    var domain: UInt32
    var lookup: UInt32


struct JoinInputs(Movable):
    var windows: List[JoinWindow]
    var owners: List[NativeColumnAny]
    var lut: List[UInt64]

    def __init__(out self):
        self.windows = List[JoinWindow]()
        self.owners = List[NativeColumnAny]()
        self.lut = List[UInt64]()

    def _bind(
        mut self,
        source: Series,
        field: Int,
        build: Bool,
        base: Int,
        scope: Scope,
        zero_copy: Bool,
        empty: DeviceBuffer[DType.uint8],
        domain: UInt32 = UInt32.max,
        lookup: UInt32 = 0,
    ) raises:
        var frame = DataFrame([source.copy()])
        var spans = numeric_views(
            frame,
            source.name(),
            scope,
            zero_copy,
            empty,
            self.owners,
            coalesce=True,
        )
        var consumed = 0
        for view in spans:
            var descriptor = tuple_descriptor(
                source.dtype(),
                view.tag,
                view.nullable,
                view.bit_offset,
                view.value_bit_offset,
                view.rows,
            )
            self.windows.append(
                JoinWindow(
                    view.copy(),
                    descriptor,
                    base + consumed,
                    field,
                    build,
                    domain,
                    lookup,
                )
            )
            consumed += view.rows
        if consumed != len(source):
            raise Error("Metal equijoin native windows do not cover the input")

    def bind_pair(
        mut self,
        probe: Series,
        build: Series,
        field: Int,
        scope: Scope,
        zero_copy: Bool,
        empty: DeviceBuffer[DType.uint8],
    ) raises:
        if probe.dtype() != DataType.STRING:
            self._bind(probe, field, False, 0, scope, zero_copy, empty)
            self._bind(build, field, True, 0, scope, zero_copy, empty)
            return
        # A single label union across both sides, independent of their chunk
        # boundaries or local code numbering. Only dictionary entries are read.
        var parts = List[Series]()
        for side in range(2):
            var src = build.copy() if side else probe.copy()
            for part in src.chunks():
                if len(part):
                    parts.append(
                        Series("key", part._data.copy(), DataType.STRING)
                    )
        var combined = Series._from_chunks(parts)
        var mapped = group_dictionary_domain(
            combined,
            map_budget=DICTIONARY_MAP_STORAGE_BYTES,
            allow_aliases=True,
        )
        if not mapped:
            raise data_fault("dictionary union exceeds bounded equijoin lookup")
        var binding = mapped.take()
        var maps = binding[1].copy()
        var lut_base = len(self.lut)
        if maps:
            if (
                lut_base + len(maps.value()[].values)
                > DICTIONARY_MAP_STORAGE_BYTES // 8
            ):
                raise data_fault(
                    "equijoin label translations exceed their bound"
                )
            for word in maps.value()[].values:
                self.lut.append(UInt64(word))
        for side in range(2):
            var src = build.copy() if side else probe.copy()
            var base = 0
            for part in src.chunks():
                if not len(part):
                    continue
                ref strings = part._data[StringColumn]
                var size = len(strings._codes.value()[].dtype.dictionary()[])
                var lookup = UInt32(0)
                if maps and maps.value()[].ends:
                    ref m = maps.value()[]
                    var span = m.span(base + (len(probe) if side else 0))
                    var descriptor = m.descriptors[span]
                    if Int(descriptor >> 32) != size:
                        raise Error(
                            "Metal join dictionary span differs from its source"
                        )
                    if UInt32(descriptor):
                        lookup = UInt32(lut_base) + UInt32(descriptor)
                self._bind(
                    _signed_group_codes(part),
                    field,
                    Bool(side),
                    base,
                    scope,
                    zero_copy,
                    empty,
                    UInt32(size),
                    lookup,
                )
                base += len(part)


def _encode_join_windows(
    ctx: MetalContext,
    scope: Scope,
    windows: List[JoinWindow],
    lut: DeviceBuffer[DType.uint64],
    probe_codes: DeviceBuffer[DType.uint64],
    build_codes: DeviceBuffer[DType.uint64],
    fault: DeviceBuffer[DType.uint32],
    probes: Int,
    builds: Int,
    *,
    build_only: Bool = False,
) raises:
    for window in windows:
        if build_only and not window.build:
            continue
        ref v = window.view
        var output = build_codes.copy() if window.build else probe_codes.copy()
        ctx.enqueue_function[encode_join_field](
            v.values,
            v.bits,
            lut,
            window.descriptor,
            window.domain,
            window.lookup,
            UInt32(v.rows),
            UInt32(window.base),
            UInt32(builds if window.build else probes),
            UInt32(window.field),
            output,
            fault,
            grid_dim=(v.rows + 255) // 256,
            block_dim=256,
        )
        scope.record_launches(1)
