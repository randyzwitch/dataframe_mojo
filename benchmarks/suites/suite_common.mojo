"""Shared worker protocol for the Mojo side of the external suites.

Each suite runner is invoked as

    RUNNER SUITE QUERIES REPS name=path [name=path ...]

where QUERIES is a comma-separated list. It loads every named Parquet table
into memory once (untimed), then for each query runs it once to warm up and
times REPS runs, each producing a materialized DataFrame. It prints the same
lines as benchmarks/suites/engines.py, each tagged with its query:

    time<TAB>QUERY<TAB>NANOSECONDS                  one per timed run
    answer<TAB>QUERY<TAB>JSON                       typed snapshot receipt
    summary<TAB>QUERY<TAB>HEIGHT<TAB>V1,V2<TAB>N1,N2<TAB>P1 see engines.py `summary`
    unsupported<TAB>QUERY<TAB>REASON
    failed<TAB>QUERY<TAB>MESSAGE

On stderr, `dataframe-query: QUERY` starts each query and
`dataframe-query-done: QUERY` follows its last run, so traces
(DATAFRAME_TRACE_PATHS, DATAFRAME_EXECUTION_REPORT) leave out the plans
the summaries run.

With DATAFRAME_SUITE_ANSWER_DIR set by the driver, every timed result is
exported after stopping its timer. Summaries remain diagnostic only.

A query reports unsupported by raising an error that starts with
"unsupported:"; any other error fails that query alone.
"""
from std.collections import Dict
from std.sys import stderr
from std.sys import argv
from std.time import monotonic

from dataframe import DataFrame, DataType, Expr, col, lit, read_parquet
from answer_exports import export_answer


def unsupported(reason: String) -> Error:
    return Error("unsupported: " + reason)


def date_lit(text: String) -> Expr:
    """A Date literal from ISO text."""
    return lit(text).str().to_date()


def load_tables() raises -> Dict[String, DataFrame]:
    var args = argv()
    var tables = Dict[String, DataFrame]()
    for i in range(4, len(args)):
        var arg = String(args[i])
        var parts = arg.split("=", 1)
        if len(parts) != 2:
            raise Error("expected name=path, found " + arg)
        tables[String(parts[0])] = read_parquet(String(parts[1]))
    return tables^


def row_number(frame: DataFrame, name: String) raises -> Expr:
    """The per-row number a column contributes to the summary, matching
    engines.py's `_row_number`."""
    var dtype = frame.column(name).dtype()
    if dtype == DataType.STRING:
        return col(name).str().len_bytes().cast(DataType.FLOAT64)
    if dtype.is_date():
        return col(name).cast(DataType.INT64).cast(DataType.FLOAT64)
    if dtype.is_datetime():
        return (col(name).cast(DataType.INT64) // lit(dtype.per_second())).cast(
            DataType.FLOAT64
        )
    if dtype == DataType.BOOL or dtype.is_numeric():
        return col(name).cast(DataType.FLOAT64)
    return col(name).is_not_null().cast(DataType.FLOAT64)


def pair_value(frame: DataFrame, left: String, right: String) raises -> Float64:
    """The sum of the products of two columns' per-row numbers, a null
    counting as 0, matching engines.py's `summary` (it keeps rows
    together where column sums alone would not, #606)."""
    var product = (
        row_number(frame, left).fill_null(lit(0.0))
        * row_number(frame, right).fill_null(lit(0.0))
    ).sum()
    var cell = frame.select(product).item()
    if cell.is_null():
        return 0.0
    return cell.float64()


def summary_value(frame: DataFrame, name: String) raises -> Float64:
    """One number per column, matching engines.py's `summary`."""
    var dtype = frame.column(name).dtype()
    var expr: Expr
    if dtype == DataType.STRING:
        expr = col(name).str().len_bytes().sum()
    elif dtype.is_date():
        expr = col(name).cast(DataType.INT64).sum()
    elif dtype.is_datetime():
        # Whole elapsed seconds since the epoch; floor negative fractional
        # seconds rather than truncating toward zero.
        expr = (col(name).cast(DataType.INT64) // lit(dtype.per_second())).sum()
    elif dtype == DataType.BOOL or dtype.is_numeric():
        expr = col(name).cast(DataType.FLOAT64).sum()
    else:
        expr = col(name).is_not_null().cast(DataType.INT64).sum()
    var cell = frame.select(expr).item()
    if cell.is_null():
        return 0.0
    if cell.dtype() == DataType.INT64:
        return Float64(cell.int64())
    return cell.float64()


def run[
    query: def(String, Dict[String, DataFrame]) raises thin -> DataFrame
]() raises:
    """Load once, then warm up, time and summarize each query (module docs)."""
    var args = argv()
    if len(args) < 5:
        raise Error("usage: RUNNER SUITE QUERIES REPS name=path ...")
    var names = String(args[2]).split(",")
    var reps = Int(String(args[3]))
    var tables = load_tables()
    for part in names:
        var name = String(part)
        # Lets a trace (DATAFRAME_TRACE_PATHS) attribute paths to queries.
        print("dataframe-query:", name, file=stderr)
        try:
            var result = query(name, tables)
            if reps == 0:
                export_answer(result, name, 0)
            for repetition in range(reps):
                var start = monotonic()
                var next = query(name, tables)
                # Explicit replacement avoids retaining overwritten results
                # with the pinned compiler. Keep the previous result alive
                # during the query and include its cleanup in the timing.
                _ = result^
                result = next^
                print("time\t" + name + "\t" + String(monotonic() - start))
                export_answer(result, name, repetition)
            # The summaries below run their own plans; a trace stops
            # attributing paths and execution reports to the query here.
            print("dataframe-query-done:", name, file=stderr)
            var values = String()
            var columns = String()
            for i in range(result.width()):
                if i > 0:
                    values += ","
                    columns += ","
                values += String(summary_value(result, result.columns()[i]))
                columns += result.columns()[i]
            var pairs = String()
            for i in range(result.width() - 1):
                if i > 0:
                    pairs += ","
                pairs += String(
                    pair_value(
                        result, result.columns()[i], result.columns()[i + 1]
                    )
                )
            print(
                "summary\t"
                + name
                + "\t"
                + String(result.height())
                + "\t"
                + values
                + "\t"
                + columns
                + "\t"
                + pairs
            )
        except e:
            var message = String(e)
            if message.startswith("unsupported:"):
                print("unsupported\t" + name + "\t" + String(message[byte=13:]))
            else:
                print("failed\t" + name + "\t" + message.replace("\n", " "))
