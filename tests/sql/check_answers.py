#!/usr/bin/env python3
"""Check this library's SQL answers against DuckDB's, for the same query text.

    pixi run -e oracle test-sql-answers [--clickbench | --tpch SCALE |
        --tpcds SCALE [--only 5,17] [--jobs N] [--timeout SECONDS]] [--reps N]

Runs the queries in queries.sql over small tables with nulls, dates and
decimals. With --clickbench it runs ClickBench's 43 queries, as the benchmark
publishes them, over the first million rows of its `hits` table (downloaded
on first use). With --tpch it runs TPC-H's 22 queries. With --tpcds it runs
TPC-DS's 99 queries, each in its own process so that one query that crashes
or hangs does not stop the rest, and prints one line per query: ok, wrong
answer, or error with the message. Values must be equal, floats to nine
digits; integer widths may differ. When rows tie at a LIMIT, any of the tied
rows is correct.
"""
import argparse
import concurrent.futures
import datetime
import decimal
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = {"t": """
select * from (values
 (1::int, 10::bigint, 1.5::double, 12.34::decimal(10,2), 'abc', date '2024-01-31', timestamp '2024-01-31 10:20:30', true, 'x', -3::tinyint),
 (2, -20, 2.5, -0.05, 'Abd', date '2024-02-29', timestamp '2024-02-29 23:59:59', false, 'x', 100),
 (null, 30, -2.5, null, null, null, null, null, 'y', 7),
 (4, null, null, 99.99, '', date '2013-07-01', timestamp '2013-07-01 00:00:00', true, 'y', 50),
 (2, 5, 0.5, 1.00, 'a%c_d', date '2013-07-14', timestamp '2013-07-14 12:00:00.5', false, null, 2),
 (7, 5, 3.5, 0.50, 'Ünï wörld', date '1969-12-31', timestamp '1969-12-31 23:00:00', null, null, 1)
 ) v(i,j,f,d,s,dt,ts,b,g,"Mixed Name")
""", "u": """
select * from (values
 (1::bigint, 'x', 100::int, 1.5::double, date '2024-01-31'),
 (2, 'x', 200, 2.5, date '2024-02-29'),
 (2, 'y', null, 0.5, null),
 (null, null, 400, null, date '2013-07-01'),
 (9, 'z', 5, 3.5, date '2013-07-02')
 ) v(i, g, k, f, "Day")
""", "w": """
select * from (values (1::int, 'one'), (2, 'two'), (5, 'five')) v(k, name)
"""}


def plain(value):
    """A value both libraries represent alike."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (decimal.Decimal, float)):
        return "nan" if math.isnan(value) else float(value)
    if isinstance(value, datetime.datetime):
        return value.replace(tzinfo=None).isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat() + "T00:00:00"
    return value


def rows(connection, query):
    return [tuple(map(plain, row)) for row in connection.execute(query).fetchall()]


def equal(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def same(left, right):
    return len(left) == len(right) and all(
        len(a) == len(b) and all(map(equal, a, b)) for a, b in zip(left, right)
    )


def any_order(found):
    return sorted(found, key=lambda row: [(v is None, str(v)) for v in row])


def agree(connection, query, ours, theirs):
    if same(ours, theirs) or same(any_order(ours), any_order(theirs)):
        return True
    unlimited = re.sub(r"\s+LIMIT \d+(\s+OFFSET \d+)?;?\s*$", "", query, flags=re.I)
    if unlimited == query or len(ours) != len(theirs):
        return False
    every = set(rows(connection, unlimited))
    return all(row in every for row in ours)


def run_alone(runner, scratch, name, reps, named, timeout):
    """Run one query in its own process, so a crash or a hang is that
    query's failure only."""
    alone = scratch / name
    alone.mkdir()
    (scratch / f"{name}.sql").rename(alone / f"{name}.sql")
    try:
        done = subprocess.run(
            [runner, alone, scratch, str(reps), *named],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        (scratch / f"{name}.error").write_text(f"no answer in {timeout} s")
        return
    if done.returncode and not (scratch / f"{name}.error").exists():
        last = done.stderr.strip().splitlines()[-3:]
        (scratch / f"{name}.error").write_text(
            f"crashed with exit code {done.returncode}: " + " | ".join(last)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clickbench", action="store_true")
    parser.add_argument("--tpch", type=float, metavar="SCALE")
    parser.add_argument("--tpcds", type=float, metavar="SCALE")
    parser.add_argument("--only", help="TPC-DS query numbers, e.g. 5,17")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=300, metavar="SECONDS")
    parser.add_argument("--reps", type=int, default=1)
    args = parser.parse_args()
    runner = ROOT / "build/run_queries"
    runner.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["mojo", "build", "-I", ".", "tests/sql/run_queries.mojo", "-o", runner],
        cwd=ROOT,
        check=True,
    )
    connection = duckdb.connect()
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as scratch:
        scratch = Path(scratch)
        sys.path.insert(0, str(ROOT / "benchmarks/suites"))
        if args.tpch:
            import datagen

            tables = datagen.pdsh(args.tpch, decimal=True)
            files = {table: tables / f"{table}.parquet" for table in datagen.PDSH_TABLES}
            connection.execute("INSTALL tpch; LOAD tpch")
            queries = connection.execute("SELECT query FROM tpch_queries()").fetchall()
            queries = [query for (query,) in queries]
        elif args.tpcds:
            import datagen

            tables = datagen.tpcds(args.tpcds, decimal=True)
            files = {table: tables / f"{table}.parquet" for table in datagen.TPCDS_TABLES}
            connection.execute("INSTALL tpcds; LOAD tpcds")
            queries = connection.execute(
                "SELECT query_nr, query FROM tpcds_queries() ORDER BY query_nr"
            ).fetchall()
            only = {int(n) for n in args.only.split(",")} if args.only else None
            labels = [f"q{n}" for n, _ in queries if not only or n in only]
            queries = [query for n, query in queries if not only or n in only]
        elif args.clickbench:
            import datagen
            from engines import CLICKBENCH_SQL as queries

            files = {"hits": datagen.clickbench(1)}
        else:
            lines = (HERE / "queries.sql").read_text().splitlines()
            queries = [line for line in lines if not line.startswith("--")]
            files = {name: scratch / f"{name}.parquet" for name in TABLES}
            for name, path in files.items():
                connection.execute(f"COPY ({TABLES[name]}) TO '{path}' (FORMAT parquet)")
        for number, query in enumerate(queries):
            (scratch / f"q{number:02}.sql").write_text(query)
        for name, path in files.items():
            connection.execute(f"CREATE VIEW {name} AS SELECT * FROM '{path}'")
        named = [f"{name}={path}" for name, path in files.items()]
        if args.tpcds:
            with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
                for number in range(len(queries)):
                    pool.submit(
                        run_alone, runner, scratch, f"q{number:02}",
                        args.reps, named, args.timeout,
                    )
        else:
            subprocess.run([runner, scratch, scratch, str(args.reps), *named], check=True)
        wrong = 0
        for number, query in enumerate(queries):
            answer = scratch / f"q{number:02}.parquet"
            if not answer.exists():
                found = "error: " + answer.with_suffix(".error").read_text()
            else:
                ours = rows(connection, f"SELECT * FROM '{answer}'")
                theirs = rows(connection, query)
                if agree(connection, query, ours, theirs):
                    if args.tpcds:
                        print(f"{labels[number]}: ok")
                    continue
                found = f"ours   {ours[:8]}\nDuckDB {theirs[:8]}"
                if args.tpcds:
                    found = f"wrong answer: {len(ours)} rows, DuckDB {len(theirs)}\n{found}"
            wrong += 1
            if args.tpcds:
                print(f"{labels[number]}: {found}")
            else:
                print(f"\nq{number}: {query}\n{found}")
    print(f"{len(queries) - wrong} of {len(queries)} queries agree")
    sys.exit(wrong > 0)


if __name__ == "__main__":
    main()
