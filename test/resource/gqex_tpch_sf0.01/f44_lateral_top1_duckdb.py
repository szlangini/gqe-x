# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F44: the DuckDB 1.5.6 results of ExecutesLateralTopOne in flight_sql_tpch_test.cpp.

Run: python -I f44_lateral_top1_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f23b_distinct_on_duckdb.py
does.

A correlated top-1 LATERAL subquery `JOIN LATERAL (SELECT ... FROM orders o WHERE o.o_custkey =
c.c_custkey ORDER BY o ... LIMIT 1) ON true` (TSBS lastpoint), which gqe-cli plans as F19a's
ordered `ROW_NUMBER() OVER (PARTITION BY o_custkey ORDER BY o) = 1` joined on the key. Every
case has unique (key, ORDER BY) tuples over the subquery's rows, which the script asserts (the
engine raises otherwise): the latest order per customer (INNER), the last urgent order per
customer (LEFT: customers without one are NULL-padded), and lastpoint's shape (a DISTINCT ON over
the LATERAL).
"""

import os
import sys

import duckdb

# (name, SQL, (key, ORDER BY keys, FROM) whose uniqueness the script asserts)
CASES = [
    ("l_latest_inner",
     "SELECT count(*) AS n, sum(b.o_orderkey) AS s, sum(c.c_custkey) AS k FROM customer AS c JOIN "
     "LATERAL (SELECT o_orderkey FROM orders AS o WHERE o.o_custkey = c.c_custkey ORDER BY "
     "o_orderdate DESC, o_orderkey LIMIT 1) AS b ON true",
     ("o_custkey", "o_orderdate, o_orderkey", "orders")),
    ("l_urgent_left",
     "SELECT count(*) AS n, count(b.o_orderkey) AS m, sum(b.o_orderkey) AS s, sum(b.k) AS k FROM "
     "customer AS c LEFT JOIN LATERAL (SELECT o_orderkey, o_custkey AS k FROM orders AS o WHERE o.o_custkey = c.c_custkey AND o.o_orderpriority = '1-URGENT' ORDER BY "
     "o_orderkey DESC LIMIT 1) AS b ON true",
     ("o_custkey", "o_orderkey", "orders WHERE o_orderpriority = '1-URGENT'")),
    ("l_lastpoint_shape",
     "SELECT DISTINCT ON (c.c_nationkey) c.c_nationkey, c.c_custkey, b.o_orderdate, b.o_orderkey "
     "FROM customer AS c INNER JOIN LATERAL (SELECT * FROM orders AS o WHERE o.o_custkey = "
     "c.c_custkey ORDER BY o_orderkey DESC LIMIT 1) AS b ON true ORDER BY c.c_nationkey, "
     "b.o_orderkey DESC",
     ("o_custkey", "o_orderkey", "orders")),
]

def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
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
    for table in ["customer", "orders"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql, unique in CASES:
        if unique is not None:
            on, order, source = unique
            total, distinct = con.execute(f"SELECT count(*), count(DISTINCT ({on}, {order})) FROM {source}").fetchone()
            assert total == distinct, (name, total, distinct)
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
