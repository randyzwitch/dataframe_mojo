"""Complete-collection samples; answer exports and table loading are untimed.

A fresh process handles one query, engine and round. 'cold' is its first
query invocation after loading; it does not claim cold filesystem caches.
"""
from std.collections import Dict
from std.sys import argv
from std.time import perf_counter_ns
from dataframe import DataFrame, read_parquet
from dataframe.json.value import json_quote
from dataframe.execution_report import execution_trace_path
from dataframe_metal.calibration import calibration_status, identity_json
from suite_common import summary_value
from answer_exports import export_answer


def _clean(value: String) -> String:
    return value.replace("\n", " ").replace("\t", " ")


def _invoke[
    query: def(String, Dict[String, DataFrame]) raises thin -> DataFrame
](
    name: String,
    tables: Dict[String, DataFrame],
    phase: String,
    index: Int,
    answer_index: Int,
) raises:
    var trace = execution_trace_path()
    if trace:
        with open(trace, "a") as target:
            target.write(
                '{"sample_phase":'
                + json_quote(phase)
                + ',"sample_index":'
                + String(index)
                + "}\n"
            )
    var started = perf_counter_ns()
    var result = query(name, tables)
    var elapsed = perf_counter_ns() - started
    print("sample\t" + phase + "\t" + String(index) + "\t" + String(elapsed))
    try:
        export_answer(result, name, answer_index, "complete_answer")
        var values = String()
        var columns = String()
        for i in range(result.width()):
            if i > 0:
                values += ","
                columns += ","
            var column = result.columns()[i]
            values += String(summary_value(result, column))
            columns += column
        print(
            "answer\t"
            + phase
            + "\t"
            + String(index)
            + "\t"
            + String(result.height())
            + "\t"
            + values
            + "\t"
            + columns
        )
    except error:
        raise Error("untimed answer summary: " + String(error))
    # Release the completed answer before the next invocation starts.
    _ = result^


def run[
    query: def(String, Dict[String, DataFrame]) raises thin -> DataFrame
]() raises:
    var args = argv()
    var name = String(args[2])
    var repetitions = Int(String(args[4]))
    var warmups = Int(String(args[5]))
    var tables = Dict[String, DataFrame]()
    try:
        for i in range(6, len(args)):
            var argument = String(args[i]).split("=", 1)
            if len(argument) != 2:
                raise Error("expected table=path")
            tables[String(argument[0])] = read_parquet(String(argument[1]))
    except error:
        print("outcome\tinput_failed\t" + _clean(String(error)))
        return
    try:
        _invoke[query](name, tables, "cold", 0, 0)
        for i in range(warmups):
            _invoke[query](name, tables, "warmup", i, 1 + i)
        for i in range(repetitions):
            _invoke[query](name, tables, "warm", i, 1 + warmups + i)
    except error:
        var reason = _clean(String(error))
        var status = "answer_failed" if reason.startswith(
            "untimed answer summary:"
        ) else (
            "unsupported" if "unsupported" in reason
            or "do not support" in reason else "execution_failed"
        )
        print("outcome\t" + status + "\t" + reason)
        return
    if String(args[3]) == "auto":
        print(
            "calibration\t"
            + '{"identity":'
            + identity_json()
            + ',"status":'
            + json_quote(calibration_status())
            + "}"
        )
    print("outcome\tok\t")
