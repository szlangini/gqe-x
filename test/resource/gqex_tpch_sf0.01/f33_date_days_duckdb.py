# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F33: the DuckDB 1.5.6 results of ExecutesDateDays in flight_sql_tpch_test.cpp.

Run: python -I f33_date_days_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f32_exact_sort_sums_duckdb.py does.

DuckDB adds an INTEGER number of days to a DATE with a DATE result. DataFusion coerces the count
to an interval literal, which GQE's Substrait parser could not read (Prod-DS query_87: "literal
type 36"); gqe-cli now sends `gqe_date_add_days(d, n)` (experiment/design/F33-Q87-DATE-DAYS.md).
The cases shift o_orderdate (DATE NOT NULL) in query_87's inner-join residual form, as DATE
outputs, in WHERE with the count first, in BETWEEN bounds (one reached exactly), in a CASE and a
GROUP BY key, in aggregates, over NULL dates from a LEFT join, and by the largest count, 106751.
"""

import decimal
import os
import sys

import duckdb

CASES = [
    ("date_days_join_residual",
     "SELECT a.o_orderkey AS ak, b.o_orderkey AS bk, b.o_orderdate AS bd FROM orders AS a JOIN "
     "orders AS b ON a.o_custkey = b.o_custkey AND b.o_orderdate > a.o_orderdate + 5 WHERE "
     "a.o_custkey < 20 ORDER BY ak, bk LIMIT 40"),
    ("date_days_outputs",
     "SELECT o_orderkey, o_orderdate, o_orderdate + 5 AS plus5, o_orderdate - 30 AS minus30, "
     "o_orderdate + (-1) AS minus1 FROM orders WHERE 5 + o_orderdate < DATE '1992-01-08' ORDER BY "
     "o_orderkey"),
    ("date_days_between",
     "SELECT count(*) AS c, min(b.o_orderdate) AS lo, max(b.o_orderdate) AS hi FROM orders AS a "
     "JOIN orders AS b ON a.o_custkey = b.o_custkey AND b.o_orderdate BETWEEN a.o_orderdate AND "
     "a.o_orderdate + 30 WHERE a.o_orderkey <> b.o_orderkey"),
    ("date_days_between_exact",
     "SELECT o_orderkey, o_orderdate FROM orders WHERE DATE '1992-01-31' BETWEEN o_orderdate AND "
     "o_orderdate + 30 AND o_orderdate < DATE '1992-01-02' ORDER BY o_orderkey"),
    ("date_days_case_group",
     "SELECT CASE WHEN o_orderdate + 5 > DATE '1998-08-01' THEN 'late' ELSE 'early' END AS k, "
     "count(*) AS c FROM orders GROUP BY k ORDER BY k"),
    ("date_days_group_key",
     "SELECT o_orderdate + 7 AS w, count(*) AS c FROM orders WHERE o_orderdate < DATE '1992-01-06' "
     "GROUP BY o_orderdate + 7 ORDER BY w"),
    ("date_days_aggregates",
     "SELECT min(o_orderdate - 3) AS lo, max(o_orderdate + 3) AS hi, count(DISTINCT o_orderdate + "
     "1) AS days FROM orders"),
    ("date_days_left_join_nulls",
     "SELECT c.c_custkey, o.o_orderkey, o.o_orderdate + 5 AS shipped FROM customer AS c LEFT JOIN "
     "orders AS o ON o.o_custkey = c.c_custkey AND o.o_orderdate < DATE '1992-06-01' WHERE "
     "c.c_custkey < 30 ORDER BY c.c_custkey, o.o_orderkey"),
    ("date_days_largest_count",
     "SELECT o_orderkey, o_orderdate + 106751 AS far, o_orderdate - 106751 AS near FROM orders "
     "WHERE o_orderkey < 5 ORDER BY o_orderkey"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell. A DECIMAL prints as the DOUBLE
    that gqe-cli outputs, RN(K / 100)."""
    if v is None:
        return ""
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, float):
        return repr(v)
    return str(v)


def pretty(columns, rows):
    """gqe-cli's result banner and arrow pretty table."""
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
    for table in ["nation", "region", "customer", "orders", "part", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
