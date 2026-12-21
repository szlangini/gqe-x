# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F43d: the DuckDB 1.5.6 results of ExecutesLowerAndIsoWeek in flight_sql_tpch_test.cpp.

Run: python -I f43d_lower_iso_week_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f43c_stddev_checks_duckdb.py
does, after asserting equal results at 1, 4 and 16 threads.

MLFE uc03: department keys `regexp_replace(lower(department), '[^a-z0-9_]+', '_', 'g')`, the ISO
week `EXTRACT(WEEK FROM date)` of a DATE and a year `CASE WHEN week > 51 AND month = 1 THEN year - 1
ELSE year END` as grouping keys, and a ROW_NUMBER over them. GQE computes `lower` only over ASCII
text (the fixture's text is ASCII; RejectsNonAsciiLower appends a non-ASCII letter) and the ISO
week as the day of the year of the week's Thursday. The orders' dates cross the ISO year
boundaries 1992/1993 (1993-01-01 to 01-03 are week 53 of 1992), 1996/1997 (1996-12-30 is week 1
of 1997) and 1997/1998 (1997-12-29 is week 1 of 1998).
"""

import os
import sys

import duckdb

CASES = [
    # the ISO weeks around three year boundaries
    ("iso_week_boundaries", "SELECT DISTINCT o_orderdate, EXTRACT(WEEK FROM o_orderdate) AS w, "
     "EXTRACT(YEAR FROM o_orderdate) AS y FROM orders WHERE o_orderdate BETWEEN DATE '1992-12-25' "
     "AND DATE '1993-01-05' OR o_orderdate BETWEEN DATE '1996-12-27' AND DATE '1997-01-06' OR "
     "o_orderdate BETWEEN DATE '1997-12-26' AND DATE '1998-01-05' ORDER BY o_orderdate"),
    # lower of ASCII text
    ("lower_ascii", "SELECT n_name, lower(n_name) AS l, lower(n_comment) = n_comment AS same FROM "
     "nation WHERE n_nationkey < 6 ORDER BY n_name"),
    # uc03's shape: normalized text keys, the week-based year and the week, a ROW_NUMBER over them
    ("uc03_shape", "WITH c AS (SELECT o_orderstatus AS store, regexp_replace(lower(o_orderpriority), "
     "'[^a-z0-9_]+', '_', 'g') AS prio, o_orderdate AS d, o_totalprice AS price FROM orders WHERE "
     "o_orderdate BETWEEN DATE '1992-12-21' AND DATE '1993-01-10'), g AS (SELECT store, prio, CASE "
     "WHEN EXTRACT(WEEK FROM d) > 51 AND EXTRACT(MONTH FROM d) = 1 THEN EXTRACT(YEAR FROM d) - 1 "
     "ELSE EXTRACT(YEAR FROM d) END AS year, EXTRACT(WEEK FROM d) AS week, SUM(price) AS total "
     "FROM c GROUP BY store, prio, year, week) SELECT ROW_NUMBER() OVER (PARTITION BY store, prio "
     "ORDER BY year, week) AS week_index, store, prio, year, week, CAST(total AS DOUBLE PRECISION) "
     "AS total FROM g ORDER BY store, prio, week_index"),
]

# RejectsNonAsciiLower: DuckDB answers; GQE fails instead of mapping a non-ASCII letter.
NON_ASCII = "SELECT n_name, lower(n_name || 'É') AS l FROM nation ORDER BY n_name"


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
    for table in ["nation", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    # The premises: ASCII text, dates at the three boundaries.
    for column, table in [("n_name", "nation"), ("n_comment", "nation"),
                          ("o_orderpriority", "orders"), ("o_orderstatus", "orders")]:
        assert con.execute(f"SELECT bool_and(octet_length(encode({column})) = length({column})) "
                           f"FROM {table}").fetchone()[0], column
    for day in ("1993-01-01", "1996-12-30", "1997-12-29"):
        assert con.execute(f"SELECT count(*) FROM orders WHERE o_orderdate = DATE '{day}'"
                           ).fetchone()[0] > 0, day
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        for threads in (1, 4, 16):
            con.execute(f"SET threads = {threads}")
            again = con.execute(sql).fetchall()
            assert again == rows, name
        con.execute("RESET threads")
        assert rows, name
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql.replace('"', '\\"'), "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')
    answered = len(con.execute(NON_ASCII).fetchall())
    print(f"// non-ASCII case: DuckDB answers {answered} rows")


if __name__ == "__main__":
    main()
