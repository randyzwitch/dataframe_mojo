"""Compile-time Metal eligibility without instantiating an unknown GPU target."""
from max.gpu.host.info import default_accelerator
from max.gpu.globals import WARP_SIZE
from max.gpu.host import DeviceContext
from std.sys import CompilationTarget
from std.sys.info import _accelerator_arch


def compiled_for_metal() -> Bool:
    # StaticString.startswith miscompiles in deep comptime instantiations.
    # Match the standard library's vendor classification with substring tests.
    # Only then ask `default_accelerator()`: it fails its architecture
    # constraint under `--target-accelerator=unknown` (the CPU-only build).
    comptime if "metal" in _accelerator_arch() or "apple" in _accelerator_arch():
        return default_accelerator().is_apple_gpu()
    else:
        return False


comptime METAL_TARGET = compiled_for_metal()


def _metal_simd32() -> Bool:
    # Layout and calibration queries instantiate planners even in CPU-only
    # builds. Reading WARP_SIZE specializes the default GPU architecture.
    comptime if METAL_TARGET:
        return WARP_SIZE == 32
    else:
        return False


comptime METAL_SIMD32 = _metal_simd32()


# The SDK context now has a target parameter. CPU-only builds still need a
# concrete declaration type, while the scope rejects GPU submission there.
comptime MetalContext = DeviceContext[
    CompilationTarget[
        _mlir_value=(
            default_accelerator()
            ._mlir_value if METAL_TARGET else CompilationTarget.current()
            ._mlir_value
        )
    ]()
]
