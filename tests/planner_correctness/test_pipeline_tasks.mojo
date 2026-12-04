"""How many tasks a pipeline's source is cut for: by the rows the pipeline
reads, the tables it joins included, not by the source's alone."""
# contract-group: planner.relational
from std.testing import assert_equal

from dataframe import Column, DataFrame, Expr, Series
from dataframe.join_type import JOIN_CROSS, JOIN_INNER
from dataframe.joins.hash_table import JoinHashTable
from dataframe.pipeline import (
    STEP_EXPLODE,
    STEP_FILTER,
    STEP_JOIN,
    Step,
    _reading_tasks,
)


def rows(count: Int) raises -> DataFrame:
    return DataFrame(
        [Series("k", Column[Int64](List[Int64](length=count, fill=1)))]
    )


def step(kind: Int, how: Int = JOIN_INNER) -> Step:
    return Step(
        kind, List[Expr](), [String("k")], 0, [String("k")], how, "", True
    )


def tasks(source: Int, build: Int, steps: List[Step]) raises -> Int:
    var joins: List[DataFrame] = [rows(build)]
    var indexes = List[Optional[JoinHashTable]]()
    indexes.append(None)
    return _reading_tasks(rows(source), steps, joins, indexes, 8)


def test_a_pipeline_is_shared_by_the_rows_it_reads() raises:
    # Small inputs are one task; large ones a task a thread.
    assert_equal(tasks(1000, 1000, [step(STEP_JOIN)]), 1)
    assert_equal(tasks(1000, 0, [step(STEP_FILTER)]), 1)
    assert_equal(tasks(100_000, 1000, [step(STEP_JOIN)]), 8)
    # A few rows that may each match many of a large table.
    assert_equal(tasks(300, 100_000, [step(STEP_JOIN)]), 8)
    # Steps that multiply their rows.
    assert_equal(tasks(1000, 1000, [step(STEP_JOIN, JOIN_CROSS)]), 8)
    assert_equal(tasks(1000, 0, [step(STEP_EXPLODE)]), 8)
