"""Run release-critical Metal contracts directly, without capability skips."""
from std.testing import assert_true
from dataframe_metal.accelerator.gpu.identity import runtime_build_id
from dataframe_metal.calibration import identity_json
from tests.support.metal_outcomes import require_metal
from tests.execution_modes.test_metal_handoff import (
    test_metal_automatic_placement_follows_measured_costs,
    test_metal_calibration_validates_all_identity_dimensions_and_layouts,
)
from tests.execution_modes.test_metal_composed_fault_budget import (
    test_metal_composed_fault_budget_declines_before_launch,
)
from tests.execution_modes.test_metal_reporting import (
    test_metal_adjudication_preserves_discarded_gpu_attempt,
)


def main() raises:
    _ = require_metal()
    var build = runtime_build_id()
    assert_true(
        build.startswith("dataframe-mojo-metal-v2;cpu=")
        and ";metal=" in build
        and "development" not in build,
        "Metal validation requires identified packages",
    )
    print("Identity " + identity_json())

    test_metal_automatic_placement_follows_measured_costs()
    print("PASS missing and calibrated placement with completed launches")
    test_metal_calibration_validates_all_identity_dimensions_and_layouts()
    print("PASS mismatched calibration identities")
    test_metal_composed_fault_budget_declines_before_launch()
    print("PASS memory budget and completed native work")
    test_metal_adjudication_preserves_discarded_gpu_attempt()
    print("PASS numeric replay and completed discarded launches")
