# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43e e3: the DuckDB 1.5.6 results of ExecutesDateDifferences in flight_sql_tpch_test.cpp.

Run: python -I f43e_date_diff_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case after asserting equal results at
1, 4 and 16 threads.

MLFE uc06: `MAX(date) FILTER (...) OVER (...) - date AS ttf_int` compared with 1. DuckDB's DATE -
DATE is the BIGINT difference of the day numbers; gqe-cli plans it as gqe_date_diff_days (BIGINT)
and GQE subtracts the INT32 day numbers in INT64. The cases subtract a DATE literal from a column
and a column from a literal, two columns of a self join, in WHERE, SUM and MIN, and uc06's shape.
"""

import os
import sys

import duckdb

ROWS = "FROM orders JOIN customer ON o_custkey = c_custkey WHERE o_custkey IN (1, 5, 26)"
CASES = [
    # a column minus a literal and a literal minus a column
    ("literals", "SELECT o_orderkey, o_orderdate - DATE '1992-01-01' AS d, DATE '1998-12-31' - "
     "o_orderdate AS r FROM orders WHERE o_orderkey < 70 ORDER BY o_orderkey"),
    # two columns (a self join), negative differences included
    ("columns", "SELECT a.o_orderkey, b.o_orderkey AS k2, a.o_orderdate - b.o_orderdate AS d, "
     "b.o_orderdate - a.o_orderdate AS e FROM orders AS a JOIN orders AS b ON a.o_custkey = "
     "b.o_custkey WHERE a.o_custkey = 26 AND a.o_orderkey <> b.o_orderkey ORDER BY 1, 2"),
    # in WHERE, SUM and MIN
    ("aggregates", "SELECT o_orderstatus, count(*) AS n, sum(o_orderdate - DATE '1992-01-01') AS s, "
     "min(DATE '1998-08-02' - o_orderdate) AS m FROM orders WHERE o_orderdate - DATE '1995-01-01' > "
     "30 GROUP BY o_orderstatus ORDER BY o_orderstatus"),
    # uc06's shape: a MAX window with a FILTER minus a DATE, compared with an integer in a CASE
    ("uc06_shape", "WITH w AS (SELECT o_orderkey, o_shippriority, MAX(o_orderdate) FILTER (WHERE "
     "c_nationkey = 3) OVER (PARTITION BY o_orderstatus, o_orderpriority) - o_orderdate AS ttf " + ROWS +
     ") SELECT o_orderkey, CASE WHEN ttf = 0 THEN 1 ELSE o_shippriority END AS f, ttf FROM w ORDER "
     "BY o_orderkey"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table (no table for zero rows)."""
    if not rows:
        return [f"Results ({len(rows)} rows):"]
    cells = [[text(v) for v in row] for row in rows]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(columns)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    out = [f"Results ({len(rows)} rows):", line,
           "|" + "|".join(f" {c.ljust(w)} " for c, w in zip(columns, widths)) + "|", line]
    out += ["|" + "|".join(f" {v.ljust(w)} " for v, w in zip(r, widths)) + "|" for r in cells]
    out.append(line)
    return out


def cpp_string(sql, first, rest):
    """`sql` as adjacent C++ string literals of at most 100 columns, split after spaces."""
    lines, current, indent = [], "", first
    for word in sql.split(" "):
        piece = word if not current else current + " " + word
        if current and len(indent) + len(piece) + 3 > 100:
            lines.append(indent + '"' + current + ' "')
            current, indent = word, rest
        else:
            current = piece
    lines.append(indent + '"' + current + '"')
    return "\n".join(lines)


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["customer", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    # The premises: one customer of nation 3, partitions with and without its orders; BIGINT.
    assert con.execute("SELECT typeof(o_orderdate - o_orderdate) FROM orders LIMIT 1").fetchone()[0] == "BIGINT"
    assert con.execute("SELECT list(c_nationkey ORDER BY c_custkey) FROM customer WHERE c_custkey "
                       "IN (1, 5, 26)").fetchone()[0] == [15, 3, 22]
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        for threads in (1, 4, 16):
            con.execute(f"SET threads = {threads}")
            assert con.execute(sql).fetchall() == rows, name
        con.execute("RESET threads")
        assert rows, name
        if name == "columns":
            assert any(r[2] < 0 for r in rows) and any(r[2] > 0 for r in rows)
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
