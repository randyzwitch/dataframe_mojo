"""Native entry points for eager."""
from dataframe._native import function_address
from dataframe.query_execution.executor import (
    _PlanExecuteNodeEntry,
    _impl_plan_execute_node,
)


@export
def dataframe_export_plan_execute_node() abi("C") -> Int:
    var entry: _PlanExecuteNodeEntry = _impl_plan_execute_node
    return function_address(entry)
