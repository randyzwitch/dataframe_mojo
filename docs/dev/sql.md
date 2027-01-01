# SQL queries

`sql()` plans a SQL query over frames and files and returns a `LazyFrame`.
The query text becomes the same lazy plan the methods build, so the optimizer
and executor are the ones every other query uses, and SQL and methods can be
mixed freely.

```mojo
from dataframe import col, scan_parquet, sql


def main() raises:
    var totals = sql(
        """
        SELECT region, sum(amount) AS total
        FROM sales
        WHERE order_date >= DATE '2024-01-01'
        GROUP BY region
        ORDER BY total DESC
        """,
        frames={"sales": scan_parquet("sales.parquet")},
    )
    print(totals.filter(col("total") > 1000).collect())
```

[`examples/sql.mojo`](../../examples/sql.mojo) is a complete program;
`pixi run example` runs it.

## What `sql()` takes and returns

| Call | Tables the query can name |
| --- | --- |
| `sql(query, frames)` with a `Dict[String, LazyFrame]` | the frames, by key |
| `sql(query, frames)` with a `Dict[String, DataFrame]` | the same; each frame is read lazily |
| `sql(query)` | files and literals only |

Each form also takes `params`, the values of the query's
[parameters](#parameters).

- The result is a `LazyFrame`. Nothing is read or computed until `collect()`;
  `explain()` shows the plan.
- Only queries run: `SELECT`, `WITH`, `VALUES` and set operations. There are
  no stored tables or views, and no `CREATE`, `INSERT`, `UPDATE`, `DELETE` or
  `COPY`. Each call sees only the frames passed to it.
- Table, column and function names match without regard to case. Double
  quotes allow a name with a space or a keyword in it: `"Mixed Name"`.
- A syntax or name error gives the line and column:
  `SQL error at line 3, column 14: there is no column named 'regoin'; the
  columns are region, amount`.
- A form the library does not run yet raises an error that names the form
  and ends in `not supported yet`. It never returns a different answer
  instead. [The list](#forms-that-are-not-supported-yet) is below.

## Parameters

A value that comes from outside the program is passed beside the query, not
pasted into its text, so it cannot be read as SQL whatever it contains.

```mojo
var east = sql(
    "SELECT region, sum(amount) FROM sales WHERE order_date >= ? AND region = ?",
    frames,
    [AnyValue.temporal(DataType.DATE, 19723), AnyValue(String("east"))],
)
```

- `?` takes the values in order. `$1`, `$2` name a value by its position, and
  the same one may be used several times. A query uses one style or the
  other.
- The values are `AnyValue`s: integers, floats, decimals, text, booleans,
  dates, timestamps and nulls. A timestamp is held in microseconds, as a
  SQL `TIMESTAMP` is.
- A parameter stands where a literal can, `LIMIT` and `OFFSET` included, and
  the query is planned as if the value were written there. A whole number
  takes the type of the column it meets, text compared with a date is read
  as a date, and a filter on a parameter reaches the scan like any other.
- Every parameter needs a value and every value a parameter. A missing or
  unused value, or a value of the wrong type for its place, is an error at
  the parameter's line and column.
- A parameter cannot be a `GROUP BY` or `ORDER BY` key, where a whole number
  is a column position, nor a table, column or type name.

## What runs

### FROM

- A frame passed in `frames`, with or without an alias.
- A file, as a quoted path or a reader: `'events.parquet'`,
  `read_parquet('data/*.parquet')`, `read_csv('events.csv')`,
  `read_ndjson('events.ndjson')`, `read_ipc('events.arrow')`. A quoted path
  is read by its extension (`.parquet`, `.csv`, `.tsv`, `.ndjson`, `.jsonl`,
  `.arrow`, `.ipc`). The readers take the path alone; for reader options,
  scan the file with the matching `scan_*` function and pass the frame.
- A subquery, `VALUES (...), (...)` with an alias, and the tables of a `WITH`
  clause.
- Tables separated by commas, and `INNER`, `LEFT`, `RIGHT`, `FULL`, `CROSS`,
  `SEMI` and `ANTI` joins with `ON` or `USING`. Self-joins need aliases.

The order tables are written in does not fix the join order. Each equality
between two tables in `ON` or `WHERE` becomes a join key, a condition on one
table filters that table before it is joined, and the optimizer orders the
joins. Two tables are paired row by row only when no equality connects them.

### SELECT and WHERE

- Expressions with `+ - * / // %`, comparisons, `AND`, `OR`, `NOT`,
  `BETWEEN`, `IN (...)`, `IS [NOT] NULL`, `IS [NOT] DISTINCT FROM`, `CASE`,
  `CAST(x AS type)`, `x::type` and `TRY_CAST`.
- `LIKE`, `ILIKE`, `SIMILAR TO` and regular expressions
  (`regexp_matches`, `regexp_replace`).
- `SELECT *`, `t.*`, aliases, `DISTINCT` and `DISTINCT ON (...)`.
- Text: `length`, `lower`, `upper`, `trim`, `ltrim`, `rtrim`, `substring`,
  `left`, `right`, `replace`, `reverse`, `concat`, `||`, `contains`,
  `starts_with`, `ends_with`.
- Numbers: `abs`, `sign`, `round`, `floor`, `ceil`, `trunc`, `sqrt`, `cbrt`,
  `exp`, `ln`, `log`, `log2`, `log10`, `power`, `mod`, the trigonometric
  functions, `greatest`, `least`.
- Nulls: `coalesce`, `ifnull`, `nullif`.
- Dates: `DATE '2024-01-31'` and `TIMESTAMP` literals, `EXTRACT(part FROM x)`
  and `date_part`, `date_trunc`, `strftime`, the part names as functions
  (`year(x)`, `month(x)`), a date plus or minus a number of days or an
  `INTERVAL`, and the difference of two dates or timestamps.

### GROUP BY and aggregates

- `GROUP BY` expressions, positions (`GROUP BY 1`), SELECT aliases and
  `GROUP BY ALL`; `HAVING`.
- `ROLLUP`, `CUBE`, `GROUPING SETS` and `()`, alone or beside plain keys,
  with `GROUPING(...)` and `GROUPING_ID(...)`. The input is read once for all
  the sets.
- `count`, `sum`, `avg`, `min`, `max`, `median`, `quantile_cont`,
  `quantile_disc` (or `quantile`), `stddev`, `stddev_pop`, `variance`,
  `var_pop`, `product`, `first`, `last`, `any_value`, `arg_max`, `arg_min`,
  `max_by`, `min_by`, `bool_and`, `bool_or`, `approx_count_distinct`.
  `quantile_disc` picks the smallest value with at least that fraction of the
  values at or below it.
- `count(DISTINCT x)`, and `FILTER (WHERE ...)` after any aggregate.
- An aggregate of a constant, which has a value at every row: `sum(1)`
  counts the rows of each group, and `max(2 + 3)` is 5 for a group with rows
  and null for an input without any.

### Window functions

- Ranking: `row_number`, `rank`, `dense_rank`, `percent_rank`, `cume_dist`,
  `ntile(n)`.
- Offsets and values: `lag`, `lead` (with offset and default), `first_value`,
  `last_value`, `nth_value`. `lag`, `lead`, `first_value`, `last_value` and
  `nth_value` take `IGNORE NULLS`, written after the arguments:
  `lag(x, 2 IGNORE NULLS)`.
- Every aggregate above over a whole partition; `count`, `sum`, `avg`, `min`,
  `max`, `bool_and`, `bool_or`, `first` and `last` also over a frame, and
  over any `ROWS`, `RANGE` or `GROUPS` frame `median`, `quantile_cont`,
  `quantile_disc` (or `quantile`), `stddev`/`stddev_samp`, `stddev_pop`,
  `variance`/`var_samp` and `var_pop`. `median` and `quantile_cont` of a
  frame are Float64 (a decimal keeps its type, Float32 stays Float32) and
  take numbers; `quantile_disc` is a value of the frame, of any type that
  sorts: the smallest value with at least that fraction of the frame's
  values at or below it. The moments are Float64; a sample moment of one
  value is null and a population moment 0.
- Frames: `ROWS` between any of `UNBOUNDED PRECEDING`, `n PRECEDING`,
  `CURRENT ROW`, `n FOLLOWING` and `UNBOUNDED FOLLOWING`; `GROUPS` with the
  same bounds, counted in groups of rows that tie; `RANGE` with the same
  bounds, where `n` is a number measured in the single `ORDER BY`
  value (a number, a date, where it counts days, or a timestamp), or an
  `INTERVAL` literal for dates and timestamps:
  `RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND CURRENT ROW`. A row whose
  `ORDER BY` value is null (or NaN) has its peers as the frame of an offset
  edge, and no offset from another row reaches it. An integer `ORDER BY`
  whose value plus or minus the offset leaves its type is an overflow error.
  Without a frame clause the SQL
  default applies: with `ORDER BY`, from the partition's first row through
  the current row and the rows that tie with it; without, the whole
  partition.
- A frame's offset `n` may be any expression that reads no column, as
  `1 + 1 PRECEDING`. For `ROWS` and `GROUPS` a fraction rounds to the nearest
  whole number, halves away from zero (`1.5 PRECEDING` is 2). An offset that
  is null or below zero is an error.
- A frame whose offsets leave no rows between them, as in
  `ROWS BETWEEN 2 PRECEDING AND 3 PRECEDING`, is empty for every row: a count
  over it is 0 and every other function null. A frame written to run
  backward (`1 FOLLOWING AND 1 PRECEDING`) is an error.
- Named windows (`WINDOW w AS (...)`, `OVER w`, `OVER (w ORDER BY x)`) and
  `QUALIFY`.
- Windows over a grouped query, computed after `GROUP BY` and `HAVING`:
  `sum(sum(x)) OVER (...)`, `rank() OVER (ORDER BY sum(x) DESC)`, and windows
  that partition or order by `GROUPING(...)` over grouping sets.

### Subqueries

- In `FROM`, and as `WITH` tables, which may be read several times.
- `EXISTS`, `IN`, and comparisons with `ANY`, `SOME` and `ALL`, in `WHERE`,
  `HAVING`, `SELECT` and `ORDER BY`.
- A subquery used as a value. With no row it is null; with more than one row
  it raises an error.
- A subquery may read the query around it. It is planned as a join: `EXISTS`
  and `IN` as a semi or anti join, and a value as a group-by on the columns
  it compares, joined back. After `GROUP BY` it may read the grouping keys,
  and is planned the same way against the groups. A subquery inside a
  subquery may read the outermost query too, at any depth: the outer rows
  are numbered and paired with the middle query's rows, and the inner
  subquery reads each pair as it would read one row. A subquery tied to the
  outer query by equalities alone may have `LIMIT`, `OFFSET`, windows,
  `QUALIFY` and `DISTINCT ON`, which apply to the rows of each outer row:
  it is computed once for every value of the compared columns, which join
  its windows' partitions, its groups and its `DISTINCT ON`, and the first
  rows of each value are kept by number. Some shapes have no such plan yet
  and [raise an error](#subqueries-that-read-the-outer-query).

### Set operations, ORDER BY and LIMIT

- `UNION`, `INTERSECT` and `EXCEPT`, each with `ALL`.
- `ORDER BY` expressions, positions and aliases, with `ASC`, `DESC`,
  `NULLS FIRST` and `NULLS LAST`; `LIMIT` and `OFFSET`.

## Where SQL text differs from the methods

A query returns the values a SQL user expects, even where the methods follow
Python or Polars. The methods do not change.

| | In a SQL query | With the methods |
| --- | --- | --- |
| `-7 % 3` | -1 (the sign of the dividend) | 2 (the sign of the divisor) |
| `-7 // 2` | -3 (rounds toward zero) | -4 (rounds down) |
| `1 // 0`, `1 % 0` on integers and decimals | error | null |
| `ORDER BY x`, `ORDER BY x DESC` | nulls last, unless `NULLS FIRST` | nulls first, unless `nulls_last=True` |
| `max(x)` of floats with a NaN | NaN | the largest number, unless `nan_max` |
| `x IN (1, NULL)` when `x` is 2 | null | false |
| `x NOT IN (subquery)` | null if nothing matches and the subquery returns a null | no equivalent |
| `sum(x)` over no rows, or only nulls | null | 0, unless `min_count=1` |
| `product(x)` over no rows, or only nulls | null | 1 |
| Names | match without regard to case | match exactly |

`//` takes integers only; for floats and decimals use `/` or cast first.
`/` always gives a fraction: `7 / 2` is 3.5. A cast to an integer rounds to
the nearest one: a float halfway between two goes to the even one, and a
decimal halfway goes away from zero, so `CAST(2.5 AS INTEGER)` is 3.
`x ~ 'pattern'` is true when the pattern matches anywhere in `x`;
`SIMILAR TO` must match all of it.

## Integer results and overflow

Integer results are not widened to make room, because that would slow every
query for the few that need it. A result that does not fit its type raises an
error. It is never a wrapped or wrong value.

| Operation | Result type |
| --- | --- |
| `+`, `-`, `*` on integers | the operands' type, by the same promotion rules as the methods (Int32 with Int64 gives Int64) |
| `sum` of integers up to 32 bits, signed or unsigned | Int64 |
| `sum` of Int64 or UInt64 | the same type |
| `count`, `row_number`, `rank` | Int64 |
| `avg` | Float64, or a decimal for decimals |

When a result can overflow, cast the **input** to a wider type. Casting the
result is too late: the overflow has already happened.

```sql
-- price and quantity are INTEGER, and some products exceed 2,147,483,647
SELECT price * quantity FROM orders;                    -- error: Int32 multiplication overflow
SELECT CAST(price * quantity AS BIGINT) FROM orders;    -- the same error
SELECT price::BIGINT * quantity FROM orders;            -- runs
SELECT sum(amount::HUGEINT) FROM orders;                -- a BIGINT column whose total needs 128 bits
```

The error says the same: `... overflow; cast the input to a wider type
first`. An option that adds these casts for a whole query is
proposed in [#1901](https://github.com/randyzwitch/dataframe_mojo/issues/1901).

## Differences from DuckDB

Queries are checked against DuckDB's answers on the same text
(`pixi run -e oracle test-sql-answers`, with `--clickbench`, `--tpch SCALE`
and `--tpcds SCALE`). Values agree; these are the known differences:

- **Integer types.** DuckDB returns a 128-bit integer for every integer
  `sum`. Here `sum` is Int64 for signed inputs up to 64 bits and
  unsigned ones up to 32, and UInt64 stays UInt64. Compare values, not types.
- **Overflow.** DuckDB's wider sums rarely overflow; here a sum of Int64
  values past the Int64 range raises an error and asks for a cast.
- **Rows that tie.** When rows tie in `ORDER BY`, their order is not fixed,
  and with `LIMIT` either engine may keep any of the tied rows.
- **Float aggregates.** Sums and averages of floats are computed in
  parallel, so the last digits can differ from run to run and from DuckDB.
- **Parameters.** DuckDB lets one query mix `?` and `$1`, and also takes
  `$name`; here a query uses `?` or numbers.
- **Reader options.** `read_csv('file.csv', delim = '|')` and the other
  reader options are not read from SQL; pass a scanned frame instead.
- **Statements.** Anything that is not a query (`CREATE`, `INSERT`, `SET`,
  `PRAGMA`, `COPY`) is an error.

## Forms that are not supported yet

Each of these raises an error naming the form, with its line and column.

### Queries and tables

- `WITH RECURSIVE`.
- `NATURAL JOIN`, `ASOF JOIN`, `RIGHT SEMI JOIN` and `RIGHT ANTI JOIN` (swap
  the tables).
- A `FULL JOIN` whose `ON` is anything other than equalities between the two
  sides plus conditions on one side.
- Schema-qualified table names (`main.sales`).
- Options in `read_csv` and the other readers.
- Set operations `BY NAME`, and `ORDER BY ALL`.
- Named parameters (`$name`), and a parameter as an `INTERVAL`'s count.

### Expressions

- Lists, tuples and subscripts: `[1, 2]`, `(a, b) IN (...)`, `x[1]`.
- An `INTERVAL` on its own, outside date arithmetic.
- `sum(DISTINCT x)` and `DISTINCT` in any aggregate other than `count`,
  `min` and `max`.
- `ORDER BY` inside an aggregate call, as in `string_agg(x ORDER BY y)`.
- `round(x, n)` with a negative `n`; a negative length in `left`, `right`
  or `substring`.
- `SIMILAR TO ... ESCAPE`; options other than `g` and `i` in
  `regexp_replace`.
- Casts to list types, and type names the library has no type for.
- A function the library has no expression for, such as `string_agg`,
  `list`, `strpos`, `date_diff`, `epoch`, `now` or `if`: the error names it.

Syntax DuckDB adds to SQL and this parser does not read is a syntax error
at the place it starts: `LATERAL`, `PIVOT`, `* EXCLUDE (...)`,
`USING SAMPLE`, `current_date` without parentheses, and the bitwise
operators.

### Window functions

Tracked in [#1896](https://github.com/randyzwitch/dataframe_mojo/issues/1896).

- `product`, `any_value`, `arg_max`, `arg_min`, `approx_count_distinct` and
  `count(DISTINCT x)` over a frame that is part of the partition, and
  `median` or `quantile_cont` of dates and timestamps over one;
  `quantile_disc` of strings, dates and other values that are not numbers
  as a plain aggregate or over a whole partition (over a frame it works).
- Frame offsets that read a column, a different offset for each row
  (`RANGE BETWEEN x PRECEDING ...`), and `EXCLUDE` other than
  `EXCLUDE NO OTHERS`.

A window function in `WHERE`, `GROUP BY` or `HAVING`, or inside an aggregate
or another window, is an error in SQL itself; filter by a window with
`QUALIFY`.

### Subqueries that read the outer query

Tracked in [#1902](https://github.com/randyzwitch/dataframe_mojo/issues/1902).

- An outer query's columns read from a subquery in `FROM`, from a set
  operation or a join's `ON` inside a subquery, or from a subquery's
  `ORDER BY` alone. The error names the table or column.
- A value subquery that reads a query more than one level out and has
  `GROUP BY`, `HAVING` or `LIMIT`.
- After `GROUP BY`, a subquery with an aggregate of the outer query's
  columns, as `(SELECT count(*) FROM u WHERE u.i < max(t.i))`. Reading the
  grouping keys works.
- A subquery with `GROUP BY ALL` or grouping sets.
- `LIMIT`, `OFFSET`, window functions, `QUALIFY` or `DISTINCT ON` in a
  subquery tied to the outer query other than by equalities alone (in
  `WHERE`, between its own columns and the outer query's), or whose windows
  read the outer query. With equalities alone they work: they apply to the
  rows of each outer row apart, and so do `GROUP BY` and `HAVING` under `IN`
  and `ANY`/`ALL`.
- A subquery without `FROM` that has `GROUP BY`, `HAVING`, `LIMIT` or an
  aggregate.
- A value subquery whose `GROUP BY` or `ORDER BY` reads the outer query, or
  whose `HAVING` does with `GROUP BY`.
- A value subquery that compares the outer query other than by `=`, or
  selects its columns, and also has `GROUP BY`, `HAVING` or `LIMIT`.
- A count-like value subquery (one that is not null over no rows) whose
  aggregate reads the outer row, as `count(u.k + t.j)`.

## Checking a query against DuckDB

`tests/sql/check_answers.py` runs the same text here and in DuckDB and
compares the rows. See the [testing guide](testing.md).

```bash
pixi run -e oracle test-sql-answers              # tests/sql/queries.sql over small tables
pixi run -e oracle test-sql-answers --clickbench # 43 queries
pixi run -e oracle test-sql-answers --tpch 0.1   # 22 queries
pixi run -e oracle test-sql-answers --tpcds 1    # 99 queries, one process each
```
