# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""F29r: the DuckDB 1.5.6 results of ExecutesMaterializedCtes in flight_sql_tpch_test.cpp.

Run: python -I f29r_materialized_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, after asserting that DuckDB
returns the same rows without the keyword.

`WITH t AS MATERIALIZED (...)` with a deterministic body, which gqe-cli plans as any CTE (one
inlined copy per reference): q51's shape (an aggregating body read twice, slices on a key
column), a UNION ALL body with one reference, a lower-case keyword after a plain CTE the body
reads, and an empty body.
"""

import os
import re
import sys

import duckdb

CASES = [
    ("m_two_slices",
     "WITH t AS MATERIALIZED (SELECT o_custkey AS k, o_orderstatus AS st, count(*) AS n, "
     "max(o_orderkey) AS m FROM orders GROUP BY o_custkey, o_orderstatus) SELECT count(*) AS c, "
     "sum(a.n) AS na, sum(b.n) AS nb, sum(b.m) AS mb FROM t AS a, t AS b WHERE a.k = b.k AND a.st "
     "= 'F' AND b.st = 'O'"),
    ("m_union_one_ref",
     "WITH t AS MATERIALIZED (SELECT c_nationkey AS k, count(*) AS n, 'c' AS src FROM customer "
     "GROUP BY c_nationkey UNION ALL SELECT s_nationkey AS k, count(*) AS n, 's' AS src FROM "
     "supplier GROUP BY s_nationkey) SELECT src, count(*) AS g, sum(n) AS n, min(k) AS lo, max(k) "
     "AS hi FROM t GROUP BY src ORDER BY src"),
    ("m_chain_lower",
     "with a as (select o_custkey, o_orderkey from orders where o_orderpriority = '1-URGENT'), b "
     "as materialized (select o_custkey, count(*) as n, max(o_orderkey) as m from a group by "
     "o_custkey) select count(*) as c, sum(n) as sn, sum(m) as sm from b"),
    ("m_empty",
     "WITH t AS MATERIALIZED (SELECT o_custkey AS k, count(*) AS n FROM orders WHERE o_orderkey < "
     "0 GROUP BY o_custkey) SELECT count(*) AS c, count(t.n) AS m FROM customer LEFT JOIN t ON t.k "
     "= c_custkey"),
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
    for table in ["customer", "orders", "supplier"]:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{fixture}/{table}/*.parquet')")
    for name, sql in CASES:
        result = con.execute(sql)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        plain = con.execute(re.sub(r"(?i)\bas\s+materialized\b", "AS", sql)).fetchall()
        assert rows == plain, (name, rows, plain)
        table = pretty(columns, rows)
        print(f"    // {name}")
        print(cpp_string(sql, "    {", "     ") + ",")
        print("\n".join(f'     "{line}\\n"' for line in table[:-1]))
        print(f'     "{table[-1]}\\n"}},')


if __name__ == "__main__":
    main()
