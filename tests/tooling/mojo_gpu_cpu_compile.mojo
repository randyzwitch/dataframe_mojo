"""Compile and exercise backend dispatch with no accelerator architecture.

Built with the default (Metal) provider and `--target-accelerator=unknown`."""
from std.testing import assert_true
from dataframe_metal.accelerator.gpu.target import (
    compiled_for_metal,
    METAL_SIMD32,
)
from tests.execution_modes.test_backends import (
    test_metal_cpu_only_target_keeps_cpu_dispatch_and_rejects_gpu_submission,
    test_registered_slot_cpu_fallback_and_absence_are_explicit,
    test_native_provider_configuration_and_unsupported_types_reject_before_driver_setup,
)


def main() raises:
    assert_true(not compiled_for_metal())
    assert_true(not METAL_SIMD32)
    test_metal_cpu_only_target_keeps_cpu_dispatch_and_rejects_gpu_submission()
    test_registered_slot_cpu_fallback_and_absence_are_explicit()
    test_native_provider_configuration_and_unsupported_types_reject_before_driver_setup()
    print(
        "PASS CPU-only Mojo provider compilation, CPU dispatch and explicit GPU rejection"
    )
