# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F42a: the DuckDB 1.5.6 results of ExecutesOneRowSubqueryLimits in flight_sql_tpch_test.cpp.

Run: python -I f42_one_row_limits_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f41_sliced_residual_join_duckdb.py
does.

Prod-DS query_7: a correlated scalar subquery `(select 1.3 * avg(...) ... limit 100)`. gqe-cli
removes a LIMIT n (n >= 1, no OFFSET) at the root of a scalar subquery over an aggregate without
grouping keys, which has exactly one row per evaluation. The script asserts the premises: the
DOUBLE comparisons have no near tie (GQE compares the stored DECIMALs as FLOAT64, as DuckDB compares
`CAST(x AS DOUBLE)`), each LIMIT case equals the case without its LIMIT, and the count case has
outer rows without a match (DuckDB's COUNT over no rows is 0).
"""

import os
import sys

import duckdb

# (name, SQL with the LIMIT, the same SQL without it)
CASES = [
    # query_7's shape: an outer filter, a correlation through the outer join, a join inside
    ("q7_shape", "SELECT count(*) AS c, sum(o_orderkey) AS s FROM orders, customer WHERE c_custkey = "
     "o_custkey AND c_nationkey < 10 AND o_totalprice > (SELECT 1.3 * avg(o2.o_totalprice) FROM orders "
     "AS o2 WHERE o2.o_custkey = c_custkey AND o2.o_orderdate < DATE '1997-01-01' LIMIT 100)"),
    # correlated on an integer key of the same table, LIMIT 1
    ("same_table", "SELECT count(*) AS c, sum(p_partkey) AS s FROM part WHERE p_retailprice > (SELECT "
     "avg(p2.p_retailprice) * 1.03 FROM part AS p2 WHERE p2.p_size = part.p_size LIMIT 1)"),
    # COUNT in the select list: 0 for nations without a match
    ("count_projection", "SELECT n_nationkey AS n, (SELECT count(*) FROM supplier WHERE s_nationkey = "
     "n_nationkey AND s_acctbal > 9000 LIMIT 1) AS c FROM nation WHERE n_nationkey < 8 ORDER BY n"),
    # uncorrelated, OFFSET 0
    ("uncorrelated", "SELECT count(*) AS c FROM orders WHERE o_totalprice > (SELECT 1.3 * "
     "avg(o_totalprice) FROM orders LIMIT 5 OFFSET 0)"),
]

TIES = [
    ("q7_shape", "SELECT min(abs(CAST(o.o_totalprice AS DOUBLE) - 1.3 * a)) FROM orders AS o, customer, "
     "(SELECT o_custkey AS k, avg(o_totalprice) AS a FROM orders WHERE o_orderdate < DATE '1997-01-01' "
     "GROUP BY o_custkey) AS t WHERE c_custkey = o.o_custkey AND c_nationkey < 10 AND t.k = c_custkey"),
    ("same_table", "SELECT min(abs(CAST(p_retailprice AS DOUBLE) - a * 1.03)) FROM part, (SELECT "
     "p_size AS k, avg(p_retailprice) AS a FROM part GROUP BY p_size) AS t WHERE t.k = p_size"),
    ("uncorrelated", "SELECT min(abs(CAST(o_totalprice AS DOUBLE) - 1.3 * (SELECT avg(o_totalprice) "
     "FROM orders))) FROM orders"),
]


def text(v):
    """arrow-rs's display of a value; NULL prints as an empty cell."""
    return "" if v is None else str(v)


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


def without_limit(sql):
    """`sql` without the LIMIT (and OFFSET) of its scalar subquery."""
    head, tail = sql.split(" LIMIT ", 1)
    return head + tail[tail.index(")"):]


def main():
    fixture = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    con = duckdb.connect()
    for table in ["orders", "customer", "part", "supplier", "nation"]:
        con.execute(
            f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in TIES:
        gap = con.execute(sql).fetchone()[0]
        assert gap > 1e-6, (name, gap)
    zeros = con.execute(
        "SELECT count(*) FROM nation WHERE n_nationkey < 8 AND (SELECT count(*) FROM supplier WHERE "
        "s_nationkey = n_nationkey AND s_acctbal > 9000) = 0").fetchone()[0]
    assert zeros > 0, zeros

    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        assert con.execute(without_limit(sql)).fetchall() == rows, name
        assert rows and any(v not in (0, None) for v in rows[0]), (name, rows)
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
