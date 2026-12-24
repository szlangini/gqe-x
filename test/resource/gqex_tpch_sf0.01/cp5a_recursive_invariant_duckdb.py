# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CP5a: the DuckDB 1.5.6 results of HoistsRecursiveInvariantSubplans in flight_sql_tpch_test.cpp.

Run: python -I cp5a_recursive_invariant_duckdb.py [FIXTURE_DIR] (default: this directory). Prints the
`exact_case` entry (gqe-cli's arrow pretty table) of every case, as f27_recursive_cte_duckdb.py does.

Recursive terms with and without subplans that read no work table: a grouped join read twice by the
term (one subplan), an aggregate over the work table itself (changes every iteration), a nested
recursive CTE that reads no outer work table, a UNION (distinct) loop over a join, and a nested
recursive CTE whose static term reads the outer work table. Every case aggregates, so the comparison
does not depend on row order.
"""

import os
import sys

import duckdb

CASES = [
    # A grouped join that the recursive term reads twice (one subplan, read by both references).
    ("cp5a_invariant_twice",
     "WITH RECURSIVE inv(rk, c) AS (SELECT n.n_regionkey, count(*) FROM nation AS n JOIN region AS r "
     "ON r.r_regionkey = n.n_regionkey GROUP BY n.n_regionkey), t(k, r, d) AS (SELECT n_nationkey, "
     "n_regionkey, 0 FROM nation WHERE n_nationkey < 3 UNION ALL SELECT t.k + a.c + b.c, b.rk, t.d + 1 "
     "FROM t JOIN inv AS a ON a.rk = t.r JOIN inv AS b ON b.rk = a.rk WHERE t.d < 6) SELECT count(*) AS "
     "n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t"),
    # An aggregate over the work table: its value changes every iteration.
    ("cp5a_variant_aggregate",
     "WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 3 UNION ALL "
     "SELECT t.k + m.mk, t.d + 1 FROM t CROSS JOIN (SELECT max(k) AS mk FROM t) AS m WHERE t.d < 4) "
     "SELECT count(*) AS n, sum(k) AS sk, max(k) AS mk, max(d) AS md FROM t"),
    # A nested recursive CTE in the recursive term that reads no outer work table.
    ("cp5a_nested_invariant",
     "WITH RECURSIVE ch(k) AS (SELECT n_nationkey FROM nation WHERE n_nationkey < 2 UNION ALL SELECT "
     "k + 5 FROM ch WHERE k + 5 < 25), t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE "
     "n_nationkey < 3 UNION ALL SELECT ch.k, t.d + 1 FROM t JOIN ch ON ch.k = t.k + 5) SELECT count(*) "
     "AS n, sum(k) AS sk, sum(d) AS sd, max(d) AS md FROM t"),
    # UNION (distinct) over a join that reads no work table.
    ("cp5a_union_distinct",
     "WITH RECURSIVE e(s, d) AS (SELECT n.n_nationkey, m.n_nationkey FROM nation AS n JOIN nation AS "
     "m ON m.n_regionkey = n.n_regionkey AND m.n_nationkey > n.n_nationkey), r(k) AS (SELECT "
     "n_nationkey FROM nation WHERE n_nationkey < 2 UNION SELECT e.d FROM r JOIN e ON e.s = r.k) "
     "SELECT count(*) AS n, sum(k) AS sk, min(k) AS lo, max(k) AS hi FROM r"),
    # A nested recursive CTE whose static term reads the outer work table.
    ("cp5a_nested_variant",
     "WITH RECURSIVE t(k, d) AS (SELECT n_nationkey, 0 FROM nation WHERE n_nationkey < 2 UNION ALL "
     "SELECT u.k, u.d FROM (WITH RECURSIVE u(k, d) AS (SELECT k + 5, d + 1 FROM t WHERE d < 3 UNION "
     "ALL SELECT u.k + 1, u.d FROM u WHERE u.k < 3 * u.d + 5) SELECT k, d FROM u) AS u) SELECT "
     "count(*) AS n, sum(k) AS sk, sum(d) AS sd FROM t"),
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
    con.execute("SET memory_limit = '2GB'")
    con.execute("SET threads = 4")
    for table in ["nation", "region"]:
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
