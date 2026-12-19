# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F25b: the DuckDB 1.5.6 results of ExecutesExistsInExpressions in flight_sql_tpch_test.cpp.

Run: python -I f25b_exists_expressions_duckdb.py [FIXTURE_DIR] (default: this directory). Prints
the `exact_case` entry (gqe-cli's arrow pretty table) of every case, as
f35_rank_semi_anti_duckdb.py does.

An EXISTS in a SELECT list or an aggregate (SNB bi-13 `sum(CASE WHEN EXISTS ...)`, bi-14
`CASE WHEN EXISTS ...` with a nested EXISTS), which gqe-cli plans as the LeftMark join of F25a:
NULL keys on both sides, duplicate right keys, NOT, an EXISTS grouping key, a VARCHAR key, two
outer columns, a nested EXISTS, an empty right input. Every case aggregates to a few rows so that
the comparison does not depend on row order; the COUNT(*) of each counts every row (full fetch).
"""

import os
import sys

import duckdb

# Customers with a NULL key (BUILDING) and orders with a NULL customer key (5-LOW).
C = ("(SELECT CASE WHEN c_mktsegment = 'BUILDING' THEN NULL ELSE c_custkey END AS k, c_nationkey, "
     "c_mktsegment FROM customer) AS c")
O = ("(SELECT CASE WHEN o_orderpriority = '5-LOW' THEN NULL ELSE o_custkey END AS ck, o_orderkey, "
     "o_orderstatus FROM orders) AS o")
EXISTS_O = f"EXISTS (SELECT 1 FROM {O} WHERE o.ck = c.k)"

CASES = [
    # bi-13: the mark inside SUM, NULL keys on both sides, duplicate right keys.
    ("f25b_sum_exists",
     f"SELECT count(*) AS n, sum(CASE WHEN {EXISTS_O} THEN 1 ELSE 0 END) AS m, "
     f"sum(c.c_nationkey) AS s FROM {C}"),
    # Per group, with NOT EXISTS.
    ("f25b_grouped_not_exists",
     f"SELECT c.c_mktsegment, count(*) AS n, sum(CASE WHEN NOT {EXISTS_O} THEN c.c_nationkey "
     f"ELSE 0 END) AS s FROM {C} GROUP BY c.c_mktsegment ORDER BY c.c_mktsegment"),
    # The mark inside a grouping key.
    ("f25b_exists_key",
     f"SELECT CASE WHEN {EXISTS_O} THEN 1 ELSE 0 END AS e, count(*) AS n, sum(c.c_nationkey) AS "
     f"s FROM {C} GROUP BY e ORDER BY e"),
    # A SELECT list (a projection under the aggregate) with a VARCHAR key that is NULL on the
    # right.
    ("f25b_varchar_select",
     "SELECT count(*) AS n, sum(x.m) AS s FROM (SELECT CASE WHEN EXISTS (SELECT 1 FROM (SELECT "
     "CASE WHEN n_nationkey < 6 THEN NULL ELSE n_name END AS nm FROM nation WHERE n_regionkey <> "
     "2) AS y WHERE y.nm = n.n_name) THEN n.n_nationkey ELSE 100 END AS m FROM nation AS n) AS x"),
    # bi-14: correlated on two outer columns, with a nested EXISTS in the subquery's WHERE, and a
    # second mark.
    ("f25b_nested",
     "SELECT count(*) AS n, sum(x.score) AS s FROM (SELECT CASE WHEN EXISTS (SELECT 1 FROM orders "
     "AS o WHERE o.o_custkey = c.c_custkey AND o.o_orderpriority = c.p AND EXISTS (SELECT 1 FROM "
     "customer AS c2 WHERE c2.c_custkey = o.o_custkey AND c2.c_mktsegment = 'MACHINERY')) THEN 4 "
     "ELSE 0 END + CASE WHEN EXISTS (SELECT 1 FROM orders AS o WHERE o.o_custkey = c.c_custkey "
     "AND o.o_orderstatus = 'P') THEN 10 ELSE 0 END AS score FROM (SELECT c_custkey, CASE WHEN "
     "c_nationkey < 8 THEN '1-URGENT' WHEN c_nationkey < 16 THEN '2-HIGH' ELSE NULL END AS p "
     "FROM customer) AS c) AS x"),
    # An empty right input: no row is marked.
    ("f25b_empty_right",
     "SELECT count(*) AS n, sum(CASE WHEN EXISTS (SELECT 1 FROM orders WHERE o_custkey = "
     "c.c_custkey AND o_orderpriority = 'NONE') THEN 1 ELSE 0 END) AS m FROM customer AS c"),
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
    for table in ["nation", "customer", "orders"]:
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
