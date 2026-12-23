# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""P-CACHE: the DuckDB 1.5.6 results of SharesDeviceColumnsWithinARequest in flight_sql_tpch_test.cpp.

Run: python -I p_cache_device_columns_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f27_recursive_cte_duckdb.py
does.

Each case reads the same base-table columns several times within one client query. The task
managers' request-scoped device column cache only counts a column's first read and fills it on the
second, except where the plan proves the repeat: a column that several read nodes of one plan
project fills on its first read. Later reads copy the column device to device. The cases are a
table scanned three times in one plan and string columns scanned three times in one plan, which
use the cache, and a recursive CTE whose eight iterations (each its own execution on the task
managers) read the same base table, which bypasses the cache: a recursive request uses no cache in
any of its executions, so its result is the cache-off result. Every case aggregates on unique keys
so that the comparison does not depend on row order.
"""

import os
import sys

import duckdb

CASES = [
    # One plan scans orders three times; the key column is shared by all three scans.
    ("pcache_three_scans",
     "SELECT count(*) AS n, sum(o1.o_orderkey) AS sk, sum(o2.o_custkey) AS sc, min(o3.o_orderdate) "
     "AS md FROM orders AS o1 JOIN orders AS o2 ON o1.o_orderkey = o2.o_orderkey JOIN orders AS o3 "
     "ON o3.o_orderkey = o2.o_orderkey WHERE o3.o_orderpriority <> '5-LOW'"),
    # String columns (characters and offsets) scanned three times in one plan.
    ("pcache_strings_thrice",
     "SELECT count(*) AS n, min(c1.c_name) AS lo, max(c2.c_name) AS hi, sum(c2.c_nationkey) AS sn, "
     "min(c3.c_name) AS l3 FROM customer AS c1 JOIN customer AS c2 ON c1.c_custkey = c2.c_custkey "
     "JOIN customer AS c3 ON c3.c_custkey = c2.c_custkey WHERE c1.c_name <> c2.c_address"),
    # A recursive CTE whose static term and eight iterations each read orders in their own
    # execution, all within one request. Recursive requests bypass the cache.
    ("pcache_recursive_iterations",
     "WITH RECURSIVE t(k, d) AS (SELECT o_orderkey, 0 FROM orders WHERE o_orderkey < 10 UNION ALL "
     "SELECT o.o_orderkey, t.d + 1 FROM t JOIN orders AS o ON o.o_orderkey = t.k + 32 WHERE t.d < "
     "7) SELECT count(*) AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t"),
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
    for table in ["orders", "customer"]:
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
