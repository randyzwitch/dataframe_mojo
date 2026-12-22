"""Shared command and placement-cut handling for relational calibration."""

from std.sys import argv
from dataframe import DataFrame, LazyFrame
from dataframe.json.value import json_quote
from dataframe_metal.calibration import identity_json, calibration_status
from dataframe_metal.calibration_capture import _check
from dataframe_metal.handoff import layout_keys
from dataframe.planning.device_placement import plan_pipeline_cuts


@fieldwise_init
struct CaptureCase(Copyable, Movable):
    var audit: Bool
    var rows: Int
    var nullable: Bool
    var chunks: Int
    var mode: Int
    var repetitions: Int


def capture_case(minimum_rows: Int, modes: Int) raises -> CaptureCase:
    var args = argv()
    if len(args) != 7 or String(args[1]) not in ["capture", "audit"]:
        raise Error("Expected capture|audit ROWS NULLS CHUNKS MODE REPS")
    var audit = String(args[1]) == "audit"
    var rows = Int(String(args[2]))
    var nulls = Int(String(args[3]))
    var chunks = Int(String(args[4]))
    var mode = Int(String(args[5]))
    var repetitions = Int(String(args[6]))
    if (
        rows < minimum_rows
        or rows > 1_000_000
        or nulls not in [0, 1]
        or chunks not in [1, 4]
        or mode < 0
        or mode >= modes
        or repetitions < (1 if audit else 3)
    ):
        raise Error("Invalid relational Metal calibration geometry")
    return CaptureCase(audit, rows, Bool(nulls), chunks, mode, repetitions)


def placement_unit(query: LazyFrame, operator: Int) raises -> LazyFrame:
    var optimized = query._optimized()
    for unit in plan_pipeline_cuts(optimized._plan):
        ref nodes = unit.region._nodes
        if nodes[len(nodes) - 1].kind == operator:
            return LazyFrame(_context=unit.region.copy())
    raise Error(
        "Calibration query has no placement unit for the requested operator"
    )


def piece_end(rows: Int, piece: Int, chunks: Int, offset: Int) -> Int:
    if piece == chunks - 1:
        return rows
    return (piece + 1) * rows // chunks + offset


def audit_auto(
    query: LazyFrame,
    region: LazyFrame,
    expected: DataFrame,
    repetitions: Int,
    keys: List[String] = List[String](),
) raises:
    for rep in range(repetitions):
        var observed = query.profile(engine="auto")
        _check(observed[0], expected, keys)
        ref report = observed[1]
        for row in range(report.height()):
            var launched = report.item(row, "gpu_launches").int64()
            var completed = report.item(row, "gpu_completed_launches").int64()
            if launched != completed:
                raise Error("Incomplete GPU launches during calibration audit")
            print(
                '{"rep":'
                + String(rep)
                + ',"operator":'
                + json_quote(report.item(row, "operator").string())
                + ',"device":'
                + json_quote(report.item(row, "result_device").string())
                + ',"status":'
                + json_quote(report.item(row, "device_status").string())
                + ',"reason":'
                + json_quote(report.item(row, "fallback_reason").string())
                + ',"used":'
                + String(Int(report.item(row, "result_used").bool()))
                + ',"completed":'
                + String(completed)
                + "}"
            )
    print(
        '{"identity":'
        + identity_json()
        + ',"calibration_status":'
        + json_quote(calibration_status())
        + ',"layout_key":'
        + json_quote(layout_keys(region)[0])
        + "}"
    )
