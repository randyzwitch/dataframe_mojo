"""Run SQL files and keep their answers for tests/sql/check_answers.py.

    run_queries QUERY_DIR ANSWER_DIR REPS name=path.parquet ...

Each QUERY_DIR/q.sql becomes ANSWER_DIR/q.parquet, or ANSWER_DIR/q.error with
the message. Prints `query  plan  run` with the fastest of REPS times, in
microseconds.
"""
from std.collections import Dict
from std.os import listdir
from std.sys import argv
from std.time import perf_counter_ns

from dataframe import DataFrame, read_parquet, sql, write_parquet


def main() raises:
    var args = argv()
    if len(args) < 4:
        raise Error("usage: run_queries QUERY_DIR ANSWER_DIR REPS name=path...")
    var queries = String(args[1])
    var answers = String(args[2])
    var reps = Int(String(args[3]))
    var frames = Dict[String, DataFrame]()
    for i in range(4, len(args)):
        var arg = String(args[i])
        var at = arg.find("=").value()
        frames[String(arg[byte=0:at])] = read_parquet(
            String(arg[byte = at + 1 :])
        )
    for file in listdir(queries):
        if not file.endswith(".sql"):
            continue
        var name = String(file[byte = 0 : file.byte_length() - 4])
        var text: String
        with open(queries + "/" + file, "r") as source:
            text = source.read()
        try:
            var planning = Int.max
            var running = Int.max
            for rep in range(reps):
                var start = Int(perf_counter_ns())
                var plan = sql(text, frames)
                var planned = Int(perf_counter_ns())
                var result = plan.collect()
                running = min(running, Int(perf_counter_ns()) - planned)
                planning = min(planning, planned - start)
                if rep == 0:
                    write_parquet(result, answers + "/" + name + ".parquet")
            print(name, planning // 1000, running // 1000)
        except error:
            with open(answers + "/" + name + ".error", "w") as out:
                out.write(String(error))
