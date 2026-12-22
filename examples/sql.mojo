"""Query a DataFrame and a CSV file with SQL, and continue with methods."""
from dataframe import Column, DataFrame, Series, col, sql


def main() raises:
    var targets = DataFrame(
        [
            Series("region", Column[String](["east", "west", "north"])),
            Series("target", Column[Int64]([50, 250, 10])),
        ]
    )
    # FROM reads the file; `targets` is the frame passed by that name.
    var totals = sql(
        """
        SELECT region,
               sum(amount) AS gross_sales,
               count(*) FILTER (WHERE amount < 0) AS refunds,
               rank() OVER (ORDER BY sum(amount) DESC) AS place
        FROM read_csv('examples/sales.csv') AS sales
        JOIN targets USING (region)
        WHERE amount IS NOT NULL
        GROUP BY region
        ORDER BY place
        """,
        frames={"targets": targets^},
    )
    # The result is a LazyFrame: nothing has run yet, and methods can follow.
    print(totals.filter(col("gross_sales") > 0).collect())
