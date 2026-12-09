"""Native entry points for pipeline."""
from dataframe._native import function_address
from dataframe.query_execution.pipeline import (
    _PlanStreamExecuteEntry,
    _impl_plan_stream_execute,
)
from dataframe.query_execution.pipeline import (
    _PlanExecuteInputsEntry,
    _impl_plan_execute_inputs,
)
from dataframe.query_execution.pipeline import (
    _PlanRunSharedEntry,
    _impl_plan_run_shared,
)


@export
def dataframe_export_plan_stream_execute() abi("C") -> Int:
    var entry: _PlanStreamExecuteEntry = _impl_plan_stream_execute
    return function_address(entry)


@export
def dataframe_export_plan_execute_inputs() abi("C") -> Int:
    var entry: _PlanExecuteInputsEntry = _impl_plan_execute_inputs
    return function_address(entry)


@export
def dataframe_export_plan_run_shared() abi("C") -> Int:
    var entry: _PlanRunSharedEntry = _impl_plan_run_shared
    return function_address(entry)
