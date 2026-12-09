"""Measure Metal startup phases in a fresh process, including real GPU work.

Build on Apple silicon against the same packages as the application:
    mojo build -j 1 -O3 -I dist benchmarks/metal/bench_metal_startup.mojo -o build/metal-startup
    build/metal-startup shared

Modes are shared (the query service), private (a fresh context per sample),
and enumerate (device discovery followed by the shared service). Run each
mode in a fresh process. This does not flush OS or driver caches. Device
enumeration remains included in the first sample's total. Kernel preparation
includes vendor function loading and pipeline creation, not just Mojo source
compilation. The wait completes a real kernel and checks its result.
"""
from std.sys import argv
from std.time import perf_counter_ns
from std.memory import Pointer
from max.gpu import global_idx
from dataframe_metal.accelerator.gpu.query_scope import Scope, shared_service
from dataframe_metal.accelerator.gpu.target import METAL_TARGET


def touch(output: Pointer[UInt32, MutUntrackedOrigin]):
    if global_idx.x == 0:
        output[0] = 1729


def once(private: Bool, sample: Int, enumeration_ns: Int) raises:
    var began = Int(perf_counter_ns())
    var scope = Scope() if private else Scope(service=shared_service())
    var scoped = Int(perf_counter_ns())
    var ctx = scope.context()
    var context = Int(perf_counter_ns())
    var kernel = ctx.compile_function[touch]()
    var compiled = Int(perf_counter_ns())
    var buffer = ctx.enqueue_create_buffer[DType.uint32](1)
    var answer = List[UInt32](length=1, fill=0)
    var allocated = Int(perf_counter_ns())
    ctx.enqueue_function(kernel, buffer, grid_dim=1, block_dim=32)
    ctx.enqueue_copy(answer.unsafe_ptr(), buffer)
    var submitted = Int(perf_counter_ns())
    scope.synchronize()
    var waited = Int(perf_counter_ns())
    if answer[0] != 1729:
        raise Error("native startup probe result mismatch")
    scope.mark_success()
    _ = (answer^, buffer^, kernel^, ctx^, scope^)
    var ended = Int(perf_counter_ns())
    print(
        "PHASE",
        sample,
        "private",
        private,
        "scope_ns",
        scoped - began,
        "context_ns",
        context - scoped,
        "compile_ns",
        compiled - context,
        "allocate_ns",
        allocated - compiled,
        "submit_ns",
        submitted - allocated,
        "wait_ns",
        waited - submitted,
        "release_ns",
        ended - waited,
        "enumeration_ns",
        enumeration_ns,
        "total_ns",
        ended - began + enumeration_ns,
    )


def main() raises:
    comptime assert METAL_TARGET
    var args = argv()
    if len(args) != 2:
        raise Error("Usage: metal-startup shared|private|enumerate")
    var mode = String(args[1])
    if mode not in ["shared", "private", "enumerate"]:
        raise Error("Mode must be shared, private or enumerate")
    var begin = Int(perf_counter_ns())
    if mode == "enumerate":
        var n = Scope.device_count()
        if n < 1:
            raise Error("no Metal device")
    var enumeration = Int(perf_counter_ns()) - begin
    print("ENUMERATION", mode, enumeration)
    for i in range(4):
        once(mode == "private", i, enumeration if i == 0 else 0)
    print("PASS real native startup phases")
