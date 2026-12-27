"""The device service's scratch limits are metadata until a query runs."""
# contract-group: execution.backends
from std.testing import assert_equal, assert_raises, assert_true
from dataframe_metal.accelerator.gpu.query_scope import DeviceService
from dataframe_metal.accelerator.gpu.scratch_pool import ScratchPool
from dataframe_metal.accelerator.gpu.target import METAL_TARGET, MetalContext
from tests.support.metal_outcomes import require_metal


def test_mojo_gpu_scratch_limits_are_metadata_only() raises:
    var service = DeviceService(idle_scratch_bytes=24, idle_scratch_entries=1)
    assert_equal(service.cached_generations(), 0)
    assert_equal(service.scratch_info(), (0, 0, 0, 0))
    with assert_raises(contains="idle limit"):
        _ = DeviceService(idle_scratch_bytes=-1)
    with assert_raises(contains="idle limit"):
        _ = DeviceService(idle_scratch_entries=-1)


# requires: metal
def test_mojo_gpu_scratch_reuse_checks_runtime_context_identity() raises:
    _ = require_metal()
    comptime if METAL_TARGET:
        var owner = MetalContext()
        var other = MetalContext()
        var pool = ScratchPool(1024, 4)
        comptime for i in range(2):
            comptime dtype = DType.int64 if i == 0 else DType.uint32
            var buffer = owner.enqueue_create_buffer[dtype](8)
            owner.synchronize()
            with assert_raises(contains="context mismatch"):
                pool.put[dtype](other, buffer.copy())
            assert_equal(pool.idle_entries, 0)
            pool.put[dtype](owner, buffer.copy())
            assert_equal(pool.idle_entries, 1)
            with assert_raises(contains="context mismatch"):
                _ = pool.take[dtype](other, 8)
            assert_equal(pool.idle_entries, 1)
            var reused = pool.take[dtype](owner, 8)
            assert_true(Bool(reused))
            assert_equal(len(reused.value()), 8)
            assert_true(
                reused.value().context_unknown() == owner.into_unknown_target()
            )
            assert_equal(pool.idle_entries, 0)
            assert_equal(pool.idle_bytes, 0)
        assert_equal(pool.hits, 2)


# requires: metal
def test_scope_memory_separates_idle_from_active_scratch() raises:
    from dataframe_metal.accelerator.gpu.query_scope import Scope
    from dataframe_metal.accelerator.gpu.typed_storage import _NativeReservation

    _ = require_metal()
    var service = DeviceService(idle_scratch_bytes=64, idle_scratch_entries=1)
    for iteration in range(2):
        var scope = Scope(budget=64, service=service.copy())
        var hold = _NativeReservation(scope, 64, owned=64)
        var buffer = scope.scratch[DType.int64](8)
        var active = scope.memory_info()
        assert_equal(active.owned_device, 64)
        assert_equal(active.idle_scratch, 0)
        scope.synchronize()
        scope.recycle_scratch(buffer^)
        _ = hold^
        var idle = scope.memory_info()
        assert_equal(idle.live_reserved, 0)
        assert_equal(idle.idle_scratch, 64)
        assert_equal(idle.budget_headroom, 64)
        scope.mark_success()
        _ = scope^
    assert_equal(service.scratch_info(), (64, 1, 1, 1))


# requires: metal
def test_combined_memory_pressure_and_readback_recovery() raises:
    from dataframe import Column, Series
    from dataframe_metal.accelerator.gpu.query_scope import Scope
    from dataframe_metal.accelerator.gpu.typed_storage import (
        _NativeReservation,
        readback_float32,
        upload_float32,
        wrap_native,
    )

    _ = require_metal()
    # Choose a real, offset CPU buffer and measure its page-rounded charge.
    # The retained source stays live through both device placements.
    comptime N = 262144
    comptime BYTES = 4 * N
    var values = List[Float32](length=N + 1, fill=1)
    values[0] = -1
    values[N] = 7
    var source = Series("x", Column[Float32](values^)).slice(1, N)
    var probe = Scope()
    var view = wrap_native[DType.float32](probe, source)
    assert_true(Bool(view))
    var mapped_bytes = probe.memory_info().mapped_input
    assert_true(mapped_bytes >= BYTES)
    probe.synchronize()
    _ = view^
    probe.mark_success()
    _ = probe^

    var service = DeviceService(
        idle_scratch_bytes=BYTES, idle_scratch_entries=1
    )
    var budget = mapped_bytes + 2 * BYTES
    for iteration in range(2):
        var scope = Scope(budget=budget, service=service.copy())
        var mapped = wrap_native[DType.float32](scope, source)
        assert_true(Bool(mapped))
        var copied = upload_float32(scope, source)
        var hold = _NativeReservation(scope, BYTES, owned=BYTES)
        var scratch = scope.scratch[DType.uint32](N)
        scope.synchronize()
        var full = scope.memory_info()
        assert_equal(full.live_reserved, budget)
        assert_equal(full.budget_headroom, 0)
        assert_equal(full.mapped_input, mapped_bytes)
        assert_equal(full.owned_device, 2 * BYTES)
        assert_equal(full.idle_scratch, 0)
        ref proc = full.process
        assert_equal(
            proc.effective_used(),
            max(proc.owned, max(proc.resident, proc.footprint)),
        )
        assert_equal(
            proc.headroom(), max(0, proc.limit - proc.effective_used())
        )

        # A rejected transfer must leave both input owners intact. The CPU
        # source remains readable while the device budget is exhausted.
        with assert_raises(contains="memory budget"):
            _ = readback_float32(copied)
        assert_equal(scope.memory_info().live_reserved, budget)
        assert_equal(source.float32().value(0), Float32(1))
        assert_equal(source.float32().value(N - 1), Float32(7))

        scope.recycle_scratch(scratch^)
        _ = hold^
        var restored = Series("x", readback_float32(copied))
        assert_true(restored.equals(source))
        var idle = scope.memory_info()
        assert_equal(idle.idle_scratch, BYTES)
        assert_equal(idle.budget_headroom, BYTES)
        assert_equal(idle.peak_host_staging, BYTES)
        assert_equal(idle.peak_reserved, budget)
        _ = (mapped^, copied^)
        assert_equal(scope.memory_info().live_reserved, 0)
        scope.mark_success()
        _ = scope^
    assert_equal(service.scratch_info(), (BYTES, 1, 1, 1))
