"""CPU and accelerator placement prices come from one validated document."""
# contract-group: planner.device_placement
from std.testing import assert_equal, assert_raises
from dataframe.placement import load_costs
from tests.support.group_strategy_reference import ScopedEnvironment


def test_placement_models_reject_invalid_second_table_and_recover() raises:
    var path = String("build/test-placement-models.json")
    var active = ScopedEnvironment("DATAFRAME_HANDOFF_CALIBRATION", path)
    var cpu = String('{"fixed_ns":1,"row_ns":2}')
    var accel = String('{"fixed_ns":3,"row_ns":4}')
    with open(path, "w") as target:
        target.write(
            '{"operators":{"both":{"cpu":'
            + cpu
            + ',"accel":{"fixed_ns":-1,"row_ns":0}}}}'
        )
    with assert_raises():
        _ = load_costs("cpu")
    # An incomplete load must not publish either table or poison the cache.
    with open(path, "w") as target:
        target.write(
            '{"operators":{"both":{"cpu":'
            + cpu
            + ',"accel":'
            + accel
            + '},"host":{"cpu":'
            + cpu
            + '},"device":{"accel":'
            + accel
            + '}},"evidence_file":"evidence/full.json"}'
        )
    var host = load_costs("cpu")
    var device = load_costs("accel")
    assert_equal(len(host), 2)
    assert_equal(len(device), 2)
    assert_equal(host["both"].ns(10), Float64(21))
    assert_equal(device["both"].ns(10), Float64(43))
    assert_equal(host["host"].fixed_ns, Float64(1))
    assert_equal(device["device"].fixed_ns, Float64(3))
    _ = active^
